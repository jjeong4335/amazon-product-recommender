"""SASRec packaged as an MLflow pyfunc model.

The registered artifact is self-contained: the network weights, the item
vocabulary and the hyperparameters. Input is a DataFrame with a `history`
column (each row a list of itemIds, oldest first); output is the top-k itemIds
per row, never an item already in that row's history. This is the contract the
comparison step and any server use, so champion and challenger are always
scored by exactly the same code.
"""
import json

import mlflow.pyfunc
import numpy as np
import pandas as pd


class SASRecPyfunc(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        import torch

        from recsys.models.sasrec import _Net

        cfg = json.loads(open(context.artifacts["config"]).read())
        self.item_ids = np.array(cfg["item_ids"])
        self.iidx = {m: i for i, m in enumerate(self.item_ids)}
        self.max_len = cfg["max_len"]
        self.net = _Net(len(self.item_ids) + 1, cfg["dim"], cfg["layers"], cfg["heads"], cfg["max_len"], 0.0)
        self.net.load_state_dict(torch.load(context.artifacts["weights"], map_location="cpu"))
        self.net.eval()

    def _pad(self, seqs):
        out = np.zeros((len(seqs), self.max_len), dtype=np.int64)
        for r, s in enumerate(seqs):
            s = s[-self.max_len:]
            if len(s):
                out[r, -len(s):] = s
        return out

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None):
        import torch

        k = int((params or {}).get("k", 10))
        histories = [[self.iidx[i] for i in h if i in self.iidx] for h in model_input["history"]]
        out = []
        with torch.no_grad():
            emb = self.net.item.weight[1:]
            for start in range(0, len(histories), 512):
                chunk = histories[start:start + 512]
                x = torch.as_tensor(self._pad([np.array(h, dtype=np.int64) + 1 for h in chunk]))
                s = (self.net(x)[:, -1, :] @ emb.T).numpy()
                for r, h in enumerate(chunk):
                    if h:
                        s[r, h] = -np.inf
                    top = np.argpartition(-s[r], kth=min(k, s.shape[1] - 1))[:k]
                    top = top[np.argsort(-s[r, top], kind="stable")]
                    out.append([str(self.item_ids[i]) for i in top if np.isfinite(s[r, i])])
        return out


def save_artifacts(model, directory) -> dict:
    """Write weights + config for a fitted recsys.models.sasrec.SASRec; returns pyfunc artifacts."""
    import torch
    from pathlib import Path

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.net.state_dict(), d / "weights.pt")
    (d / "config.json").write_text(json.dumps({
        "dim": model.dim, "layers": model.layers, "heads": model.heads, "max_len": model.max_len,
        "item_ids": [str(i) for i in model.item_ids]}))
    return {"weights": str(d / "weights.pt"), "config": str(d / "config.json")}
