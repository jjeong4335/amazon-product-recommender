"""Cold start: how well can a few picked items stand in for a history?

    python scripts/coldstart_eval.py      # -> results/coldstart_timestamp.json, results/coldstart.md

Population: test users of the official timestamp split who never appear in
train or valid (cold-start users). Their test reviews, in time order, are
split into the first `seed` items (standing in for a wishlist the user would
fill in on sign-up) and the rest (what we try to predict). Only items known
from train + valid are used. Models are trained on train + valid.

Compared, for seed = 1, 2, 3:
  popular          all-time most reviewed (ignores the seed)
  recent_popular   most reviewed in the last 180 days (ignores the seed)
  wishlist_knn     sum of ItemKNN similarities to the seed items, top 20
                   neighbours per item (what the serving DB stores), filled
                   from recent_popular when fewer than 10 items have a score
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from recsys import coldstart  # noqa: E402
from recsys import data_amazon as da  # noqa: E402
from recsys.env import run_info  # noqa: E402
from recsys.metrics import bootstrap_ci, ndcg_at_k, paired_bootstrap, recall_at_k  # noqa: E402
from recsys.models import ItemKNN, Popular, RecentPopular  # noqa: E402

K, SEED, N_BOOT, PER_ITEM = 10, 0, 1000, 20


def cold_users(parts: dict) -> pd.DataFrame:
    hist = pd.concat([parts["train"], parts["valid"]], ignore_index=True)
    t = parts["test"]
    t = t[~t["userId"].isin(set(hist["userId"])) & t["itemId"].isin(set(hist["itemId"]))]
    return t.sort_values(["userId", "timestamp", "itemId"]), hist


def evaluate(parts: dict, seeds=(1, 2, 3), knn_params: dict | None = None, days: int = 180) -> dict:
    test, hist = cold_users(parts)
    knn = ItemKNN(**(knn_params or {"neighbors": 400, "shrink": 10})).fit(hist)
    sim = coldstart.top_neighbors(knn.sim, PER_ITEM)
    pop = Popular().fit(hist)
    rp = RecentPopular(days=days).fit(hist)
    pop_order, rp_order = np.argsort(-pop.pop, kind="stable"), np.argsort(-rp.pop, kind="stable")
    iidx = knn.iidx
    out = {"population": "timestamp-split test users absent from train + valid", "k": K,
           "per_item_neighbors": PER_ITEM, "recent_days": days, "knn": knn_params, "by_seed": {}}
    for s in seeds:
        per = {"popular": {}, "recent_popular": {}, "wishlist_knn": {}}
        for u, g in test.groupby("userId", sort=True):
            items = [iidx[i] for i in g["itemId"]]
            items = list(dict.fromkeys(items))               # repeat reviews count once
            if len(items) <= s:
                continue
            picked, target = items[:s], set(items[s:])
            recs = {
                "popular": [int(i) for i in pop_order if i not in picked][:K],
                "recent_popular": [int(i) for i in rp_order if i not in picked][:K],
                "wishlist_knn": coldstart.from_items(sim, picked, rp_order, K),
            }
            for name, r in recs.items():
                per[name][u] = (recall_at_k(r, target, K), ndcg_at_k(r, target, K))
        res = {"users": len(per["popular"]), "models": {}, "paired": {}}
        for name, d in per.items():
            rec = np.array([v[0] for v in d.values()])
            nd = np.array([v[1] for v in d.values()])
            res["models"][name] = {
                f"recall@{K}": {"mean": float(rec.mean()), "ci95": list(bootstrap_ci(rec, N_BOOT, SEED))},
                f"ndcg@{K}": {"mean": float(nd.mean()), "ci95": list(bootstrap_ci(nd, N_BOOT, SEED))}}
        for other in ("recent_popular", "popular"):
            res["paired"][f"wishlist_knn - {other}"] = {
                f"ndcg@{K}": paired_bootstrap({u: v[1] for u, v in per["wishlist_knn"].items()},
                                              {u: v[1] for u, v in per[other].items()}, N_BOOT, SEED),
                f"recall@{K}": paired_bootstrap({u: v[0] for u, v in per["wishlist_knn"].items()},
                                                {u: v[0] for u, v in per[other].items()}, N_BOOT, SEED)}
        out["by_seed"][str(s)] = res
    out["run"] = run_info(SEED)
    return out


def to_markdown(r: dict) -> str:
    lines = ["# Cold start: recommendations from a few picked items", "",
             f"Population: {r['population']}. The first `seed` reviews (in time order) stand in for a wishlist; "
             f"the rest are the answers. Mean [95% bootstrap CI]. K = {r['k']}.", "",
             "| seed items | users | model | Recall@10 | NDCG@10 |", "|---|---|---|---|---|"]
    for s, res in r["by_seed"].items():
        for name, m in res["models"].items():
            rc, nd = m[f"recall@{r['k']}"], m[f"ndcg@{r['k']}"]
            lines.append(f"| {s} | {res['users']} | {name} | {rc['mean']:.4f} [{rc['ci95'][0]:.4f}, {rc['ci95'][1]:.4f}] "
                         f"| {nd['mean']:.4f} [{nd['ci95'][0]:.4f}, {nd['ci95'][1]:.4f}] |")
    lines += ["", "Paired differences (same users), NDCG@10:", "", "| seed items | comparison | ΔNDCG@10 |", "|---|---|---|"]
    for s, res in r["by_seed"].items():
        for pair, d in res["paired"].items():
            x = d[f"ndcg@{r['k']}"]
            ns = "" if x["significant"] else " (n.s.)"
            lines.append(f"| {s} | {pair} | {x['mean_diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]{ns} |")
    return "\n".join(lines) + "\n"


def main():
    best = json.loads((REPO / "results" / "eval_timestamp.json").read_text())["models"]
    r = evaluate(da.load_split("timestamp", use_cache=False), knn_params=best["item_knn"]["best_params"],
                 days=best["recent_popular"]["best_params"]["days"])
    (REPO / "results" / "coldstart_timestamp.json").write_text(json.dumps(r, indent=2))
    (REPO / "results" / "coldstart.md").write_text(to_markdown(r))
    print(to_markdown(r))


if __name__ == "__main__":
    main()
