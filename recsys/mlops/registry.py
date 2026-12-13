"""Champion / challenger lifecycle in the MLflow Model Registry.

Aliases, not stages: `champion` is what serving loads, `challenger` is the
newest candidate, `previous` is the champion it replaced (the rollback target).
Every decision is written to the model version's tags, so the registry itself
is the audit log.
"""
from datetime import datetime, timezone

import mlflow
from mlflow.exceptions import MlflowException

from recsys.metrics import paired_bootstrap
from recsys.mlops import config as C
from recsys.mlops.evaluation import score_pyfunc


def _client():
    mlflow.set_tracking_uri(C.tracking_uri())
    return mlflow.MlflowClient()


def alias_version(alias: str) -> str | None:
    try:
        return str(_client().get_model_version_by_alias(C.MODEL_NAME, alias).version)
    except MlflowException:
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compare_and_promote(parts: dict, gates: C.Gates | None = None, max_users: int | None = 5000) -> dict:
    """Score champion and challenger on the same validation users and promote if every gate passes."""
    gates = gates or C.Gates()
    client = _client()
    chal = alias_version(C.CHALLENGER)
    if chal is None:
        raise SystemExit("no challenger registered: train first")
    champ = alias_version(C.CHAMPION)
    if champ == chal:
        return {"decision": "noop", "reason": f"v{chal} is already champion"}
    if "rolled_back_at" in client.get_model_version(C.MODEL_NAME, chal).tags:
        return {"decision": "noop", "reason": f"v{chal} was rolled back; train a new challenger"}

    load = lambda v: mlflow.pyfunc.load_model(f"models:/{C.MODEL_NAME}/{v}")  # noqa: E731
    hist, part = parts["train"], parts["valid"]
    c_ev = score_pyfunc(load(chal), hist, part, max_users=max_users)
    out = {"challenger": chal, "champion": champ, "challenger_valid": c_ev["summary"], "gates": gates.__dict__}
    failures = []
    if not c_ev["summary"]["ndcg@10"] >= gates.min_ndcg:
        failures.append(f"ndcg@10 {c_ev['summary']['ndcg@10']:.4f} < floor {gates.min_ndcg}")
    if not c_ev["summary"]["coverage"] >= gates.min_coverage:
        failures.append(f"coverage {c_ev['summary']['coverage']:.4f} < floor {gates.min_coverage}")
    if champ is not None:
        h_ev = score_pyfunc(load(champ), hist, part, max_users=max_users)
        pair = paired_bootstrap(c_ev["per_user"]["ndcg@10"], h_ev["per_user"]["ndcg@10"])
        out["champion_valid"], out["paired_ndcg@10"] = h_ev["summary"], pair
        delta = f"paired ΔNDCG@10 {pair['mean_diff']:+.4f} [{pair['ci95'][0]:+.4f}, {pair['ci95'][1]:+.4f}]"
        if pair["ci95"][1] < 0:
            failures.append(f"{delta}: significantly worse than v{champ}")
        limit = -gates.max_relative_drop * h_ev["summary"]["ndcg@10"]
        if pair["mean_diff"] < limit:
            failures.append(f"{delta}: mean drop larger than {gates.max_relative_drop:.0%} of the champion's NDCG")

    tag = lambda k, v: client.set_model_version_tag(C.MODEL_NAME, chal, k, str(v))  # noqa: E731
    tag("compared_at", _now())
    tag("compared_against", f"v{champ}" if champ else "none")
    if failures:
        tag("decision", "rejected")
        tag("decision_reason", "; ".join(failures)[:500])
        out.update(decision="rejected", reason=failures)
        return out
    if champ is not None:
        client.set_registered_model_alias(C.MODEL_NAME, C.PREVIOUS, champ)
        client.set_model_version_tag(C.MODEL_NAME, champ, "retired_at", _now())
    client.set_registered_model_alias(C.MODEL_NAME, C.CHAMPION, chal)
    tag("decision", "promoted")
    tag("promoted_at", _now())
    out.update(decision="promoted", reason="all gates passed")
    return out


def rollback(reason: str = "manual rollback") -> dict:
    """Point `champion` back at `previous`. The rolled-back version is kept, tagged, never deleted."""
    client = _client()
    champ, prev = alias_version(C.CHAMPION), alias_version(C.PREVIOUS)
    if prev is None:
        raise SystemExit("no previous champion to roll back to")
    client.set_registered_model_alias(C.MODEL_NAME, C.CHAMPION, prev)
    client.delete_registered_model_alias(C.MODEL_NAME, C.PREVIOUS)
    if champ:
        client.set_model_version_tag(C.MODEL_NAME, champ, "rolled_back_at", _now())
        client.set_model_version_tag(C.MODEL_NAME, champ, "rollback_reason", reason[:500])
    client.set_model_version_tag(C.MODEL_NAME, prev, "restored_at", _now())
    return {"from": champ, "to": prev, "reason": reason}


def status() -> dict:
    client = _client()
    try:
        versions = client.search_model_versions(f"name='{C.MODEL_NAME}'")
    except MlflowException:
        versions = []
    aliases = {a: alias_version(a) for a in (C.CHAMPION, C.CHALLENGER, C.PREVIOUS)}
    return {"aliases": aliases, "versions": [
        {"version": v.version, "run_id": v.run_id, "tags": dict(v.tags)} for v in
        sorted(versions, key=lambda v: int(v.version))]}
