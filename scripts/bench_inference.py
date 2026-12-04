"""SASRec inference optimisation: what do torch.compile, INT8 quantization and TensorRT buy?

    python scripts/bench_inference.py                    # CPU (laptop): eager, torch.compile, INT8, ONNX Runtime
    python scripts/bench_inference.py --device cuda      # GPU (e.g. Colab T4): adds CUDA eager / FP16 / TensorRT
    python scripts/bench_inference.py --synthetic        # fake data, checks the script runs (numbers meaningless)

One SASRec model (the best setting in results/eval_timestamp_sasrec.json) is trained once on
train + valid of the timestamp split, saved to models/sasrec_timestamp.pt (reused next time),
then the same weights are served by each backend. For every backend the script measures:
  - latency of one request (one user, batch 1): p50 / p95 over --requests calls after a warm-up
  - throughput: users per second scoring the whole test set in batches of --batch
  - model size on disk (state_dict / ONNX file)
  - test NDCG@10 and Recall@10 with the same top-10 code, and the per-user paired NDCG@10
    difference against FP32 eager, with a 95% bootstrap CI
A request = the transformer over the user's last 50 items + dot product with all item
embeddings; removing seen items and the top-10 sort are numpy, identical for every backend.
Results: results/inference_<device>.json and .md. No number is written anywhere else by hand.
"""
import argparse
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import data_amazon as da  # noqa: E402
from recsys import metrics as mt  # noqa: E402
from recsys.evaluate import relevant_items  # noqa: E402
from recsys.models.sasrec import SASRec  # noqa: E402

K = 10


# ---- data and model ----------------------------------------------------------------------
def synthetic_parts(n_users=3000, n_items=800, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.zipf(1.3, n_items * 4) % n_items                 # skewed popularity
    rows = []
    for u in range(n_users):
        n = rng.integers(6, 25)
        start = rng.integers(0, n_items)
        items = (start + np.cumsum(rng.integers(1, 4, n))) % n_items   # a sequential pattern to learn
        noise = rng.random(n) < 0.3
        items[noise] = rng.choice(pop, noise.sum())
        t0 = rng.integers(0, 10_000)
        for j, i in enumerate(items):
            rows.append((f"u{u}", f"i{i}", float(rng.integers(1, 6)), t0 + j * 10))
    df = pd.DataFrame(rows, columns=["userId", "itemId", "rating", "timestamp"]).drop_duplicates(["userId", "itemId"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="D", utc=True)
    df = df.sort_values(["userId", "timestamp"])
    last = df.groupby("userId").cumcount(ascending=False)
    return {"train": df[last >= 2], "valid": df[last == 1], "test": df[last == 0]}


def train_or_load(parts, params, path: Path, synthetic: bool):
    import torch

    train = pd.concat([parts["train"], parts["valid"]], ignore_index=True)
    model = SASRec(**params, verbose=True)
    if path.exists() and not synthetic:
        print(f"loading {path}")
        model.max_epochs = 0                                    # builds the id maps + sequences, no training
        model.fit(train)
        state = torch.load(path, map_location="cpu")
        model.net = __import__("recsys.models.sasrec", fromlist=["_Net"])._Net(
            len(model.item_ids) + 1, model.dim, model.layers, model.heads, model.max_len, model.dropout)
        model.net.load_state_dict(state)
        model.net.eval()
        model._dev = torch.device("cpu")
        return model, 0.0
    t = time.perf_counter()
    model.fit(train)
    fit_s = time.perf_counter() - t
    model.net = model.net.cpu()
    model._dev = torch.device("cpu")
    if not synthetic:
        path.parent.mkdir(exist_ok=True)
        torch.save(model.net.state_dict(), path)
    return model, fit_s


# ---- backends: each returns score(x: int64 (B, L) numpy) -> (B, n_items) numpy -----------
def scorer_module(net):
    import torch

    class Scorer(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            h = self.net(x)[:, -1, :]
            return h @ self.net.item.weight[1:].T

    return Scorer(net).eval()


def state_bytes(module) -> int:
    import torch
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.tell()


def build_backends(model, device: str, out_dir: Path, sample: np.ndarray, skip_onnx: bool):
    import copy

    import torch

    base = scorer_module(copy.deepcopy(model.net).cpu().eval())
    backends = {}

    def torch_backend(mod, dev, fp16=False):
        mod = mod.to(dev)

        def run(x):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                t = torch.as_tensor(x, device=dev)
                s = mod(t)
                return s.float().cpu().numpy()
        return run

    backends["fp32_eager"] = (torch_backend(base, "cpu"), state_bytes(base), "PyTorch FP32, eager, CPU")

    try:
        comp = torch.compile(copy.deepcopy(base))
        f = torch_backend(comp, "cpu")
        f(sample[:1]), f(sample[:64])                         # compile now, not inside the timing
        backends["fp32_compile"] = (f, state_bytes(base), "PyTorch FP32, torch.compile, CPU")
    except Exception as e:  # noqa: BLE001
        print(f"torch.compile unavailable: {type(e).__name__}: {e}")

    try:
        q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
        backends["int8_dynamic"] = (torch_backend(q, "cpu"), state_bytes(q),
                                    "PyTorch INT8 dynamic quantization of Linear layers, CPU")
    except Exception as e:  # noqa: BLE001
        print(f"INT8 dynamic quantization unavailable: {type(e).__name__}: {e}")

    if device == "cuda" and torch.cuda.is_available():
        g = copy.deepcopy(base)
        backends["cuda_fp32"] = (torch_backend(g, "cuda"), state_bytes(base), "PyTorch FP32, eager, CUDA")
        h = copy.deepcopy(base)
        backends["cuda_fp16"] = (torch_backend(h, "cuda", fp16=True), state_bytes(base),
                                 "PyTorch FP16 autocast, eager, CUDA")

    if not skip_onnx:
        try:
            import onnxruntime as ort
            path = out_dir / "sasrec_scorer.onnx"
            torch.onnx.export(base, torch.as_tensor(sample[:2]), str(path), input_names=["x"], output_names=["scores"],
                              dynamic_axes={"x": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17, dynamo=False)
            size = path.stat().st_size
            opts = ort.SessionOptions()
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            backends["onnx_cpu"] = (lambda x, s=sess: s.run(None, {"x": x})[0], size, "ONNX Runtime, CPU")
            if device == "cuda":
                try:
                    import tensorrt as trt
                    # TensorRT 10 networks are strongly typed: the FP16 builder flag no longer exists
                    for fp16 in (False, True) if hasattr(trt.BuilderFlag, "FP16") else (False,):
                        name = "tensorrt_fp16" if fp16 else "tensorrt_fp32"
                        backends[name] = (trt_backend(path, fp16, sample), size,
                                          f"TensorRT {'FP16' if fp16 else 'FP32'} engine (TensorRT Python API), CUDA")
                except Exception as e:  # noqa: BLE001
                    print(f"TensorRT unavailable: {type(e).__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ONNX export / runtime failed: {type(e).__name__}: {e}")
    return backends


def trt_backend(onnx_path: Path, fp16: bool, sample: np.ndarray, max_batch: int = 512):
    """Build a TensorRT engine from the ONNX file and run it on torch CUDA buffers.
    Raises if TensorRT is missing, so no backend is ever mislabelled as TensorRT."""
    import tensorrt as trt
    import torch

    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, log)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    L = sample.shape[1]
    prof = builder.create_optimization_profile()
    prof.set_shape("x", (1, L), (256, L), (max_batch, L))
    cfg.add_optimization_profile(prof)
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("engine build failed")
    engine = trt.Runtime(log).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    in_dtype = torch.int32 if engine.get_tensor_dtype("x") == trt.DataType.INT32 else torch.int64
    stream = torch.cuda.Stream()

    def run(x):
        xt = torch.as_tensor(x, device="cuda").to(in_dtype).contiguous()
        ctx.set_input_shape("x", tuple(xt.shape))
        out = torch.empty(tuple(ctx.get_tensor_shape("scores")), device="cuda", dtype=torch.float32)
        ctx.set_tensor_address("x", xt.data_ptr())
        ctx.set_tensor_address("scores", out.data_ptr())
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return out.cpu().numpy()

    run(sample[:1])
    return run


# ---- measurement --------------------------------------------------------------------------
def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def latency(fn, xs: np.ndarray, n: int, warmup: int = 30) -> dict:
    for i in range(warmup):
        fn(xs[i % len(xs)][None])
    sync()
    ts = []
    for i in range(n):
        x = xs[i % len(xs)][None]
        t = time.perf_counter()
        fn(x)
        sync()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3),
            "mean_ms": round(float(ts.mean()), 3)}


def score_all(fn, xs: np.ndarray, batch: int):
    out, t = [], time.perf_counter()
    for s in range(0, len(xs), batch):
        out.append(np.asarray(fn(xs[s:s + batch]), dtype=np.float32))
    sync()
    return np.concatenate(out), time.perf_counter() - t


def top10(model, scores: np.ndarray, rows: np.ndarray) -> list[list]:
    s = scores.copy()
    seen = model.seen[rows]
    r, c = seen.nonzero()
    s[r, c] = -np.inf
    top = np.argpartition(-s, kth=K, axis=1)[:, :K]
    order = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1, kind="stable"), 1)
    return [[model.item_ids[i] for i in row] for row in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--train-device", default=None, help="device for training only (e.g. cuda, mps); default cpu")
    args = ap.parse_args()
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.synthetic:
        parts = da.drop_cold(synthetic_parts())
        params = {"dim": 64, "layers": 2, "max_len": 50, "max_epochs": 3, "monitor_users": 200}
    else:
        parts = da.drop_cold(da.load_split("timestamp", da.CATEGORY))
        prev = json.loads((REPO / "results" / "eval_timestamp_sasrec.json").read_text())["models"]["sasrec"]
        params = {k: v for k, v in prev["best_params"].items() if k != "device"}
    params["device"] = args.train_device
    model, fit_s = train_or_load(parts, params, REPO / "models" / "sasrec_timestamp.pt", args.synthetic)

    history = pd.concat([parts["train"], parts["valid"]], ignore_index=True)
    rel, _ = relevant_items(parts["test"], history)
    users = [u for u in rel if u in model.uidx]
    rows = np.array([model.uidx[u] for u in users])
    xs = model._pad([model.seqs[r] for r in rows])
    print(f"test users: {len(users)}, items: {len(model.item_ids)}, params: {params}")

    out_dir = REPO / "models"
    out_dir.mkdir(exist_ok=True)
    backends = build_backends(model, args.device, out_dir, xs, args.skip_onnx)

    res, per_user_ndcg = {}, {}
    for name, (fn, size, desc) in backends.items():
        print(f"- {name}: {desc}")
        lat = latency(fn, xs, args.requests)
        scores, secs = score_all(fn, xs, args.batch)
        recs = dict(zip(users, top10(model, scores, rows)))
        pu = mt.per_user(recs, {u: rel[u] for u in users}, K)
        per_user_ndcg[name] = pu[f"ndcg@{K}"]
        res[name] = {"description": desc, "size_mb": round(size / 2**20, 2), **lat,
                     "users_per_s": round(len(users) / secs), f"ndcg@{K}": round(float(np.mean(list(pu[f'ndcg@{K}'].values()))), 5),
                     f"recall@{K}": round(float(np.mean(list(pu[f'recall@{K}'].values()))), 5)}
        print("   ", res[name])

    base = res["fp32_eager"]
    for name, r in res.items():
        r["speedup_p50_vs_fp32_eager"] = round(base["p50_ms"] / r["p50_ms"], 2)
        r["throughput_vs_fp32_eager"] = round(r["users_per_s"] / base["users_per_s"], 2)
        if name != "fp32_eager":
            d = mt.paired_bootstrap(per_user_ndcg[name], per_user_ndcg["fp32_eager"])
            r[f"ndcg@{K}_diff_vs_fp32_eager"] = d

    report = {"device": args.device, "synthetic": args.synthetic, "params": {k: v for k, v in params.items() if k != "device"}, "fit_seconds": round(fit_s),
              "test_users": len(users), "n_items": len(model.item_ids), "requests": args.requests, "batch": args.batch,
              "machine": {"platform": platform.platform(), "processor": platform.processor(),
                          "torch": torch.__version__, "threads": torch.get_num_threads(),
                          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              "backends": res}
    tag = args.device + ("_synthetic" if args.synthetic else "")
    (REPO / "results" / f"inference_{tag}.json").write_text(json.dumps(report, indent=2, default=str))
    md = markdown(report)
    (REPO / "results" / f"inference_{tag}.md").write_text(md)
    print(md)


def markdown(rep: dict) -> str:
    m = rep["machine"]
    lines = [f"# SASRec inference: {rep['device'].upper()}" + (" (SYNTHETIC DATA, numbers meaningless)" if rep["synthetic"] else ""),
             "", f"Machine: {m['gpu'] or m['processor'] or m['platform']}, torch {m['torch']}, {m['threads']} threads. "
             f"{rep['test_users']:,} test users, {rep['n_items']:,} items, model {rep['params']}.",
             f"Latency = one request (batch 1), {rep['requests']} requests after warm-up. Throughput = whole test set in batches of {rep['batch']}.",
             "", "| backend | size MB | p50 ms | p95 ms | speed-up (p50) | users/s | NDCG@10 | ΔNDCG@10 vs FP32 [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in rep["backends"].items():
        d = r.get("ndcg@10_diff_vs_fp32_eager")
        diff = "—" if d is None else f"{d['mean_diff']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]"
        lines.append(f"| {name} | {r['size_mb']} | {r['p50_ms']} | {r['p95_ms']} | {r['speedup_p50_vs_fp32_eager']}× "
                     f"| {r['users_per_s']:,} | {r['ndcg@10']:.4f} | {diff} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
