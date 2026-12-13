"""The model lifecycle end to end on synthetic data, in a throwaway MLflow store:
train -> register -> promote, a broken retrain is rejected, a good one is promoted,
rollback restores the previous champion, and the monitor flags a drifted batch."""
import pytest

pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")

from recsys.mlops import config as C  # noqa: E402
from recsys.mlops import data as D  # noqa: E402
from recsys.mlops import registry  # noqa: E402
from recsys.mlops.monitor import drift_report, psi, run_monitor  # noqa: E402
from recsys.mlops.train import train_and_register  # noqa: E402

SMALL = {"dim": 16, "layers": 1, "max_len": 20, "max_epochs": 6, "monitor_users": 100, "batch": 128}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("mlflow")
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{d / 'mlruns.db'}")
    mp.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mp.setenv("DO_NOT_TRACK", "true")
    mp.chdir(d)                      # artifacts land next to the store, not in the repo
    yield d
    mp.undo()


@pytest.fixture(scope="module")
def parts():
    return D.time_split(D.synthetic(n_users=400, n_items=120, length=15, groups=4))


def test_psi():
    assert psi([50, 50], [50, 50]) == pytest.approx(0, abs=1e-9)
    assert psi([90, 10], [10, 90]) > 1


def test_fingerprint_is_stable_and_order_free(parts):
    a = D.fingerprint(parts["train"])
    assert a == D.fingerprint(parts["train"].sample(frac=1, random_state=1))
    assert a["sha256_16"] != D.fingerprint(parts["train"].iloc[1:])["sha256_16"]


def test_lifecycle(store, parts):
    gates = C.Gates(min_ndcg=0.05, min_coverage=0.01, max_relative_drop=0.05)

    # 1. first model: logged with params, per-epoch metrics, data hash; promoted (no champion yet)
    v1 = train_and_register(parts, SMALL, data_source="synthetic")
    run = mlflow.get_run(v1["run_id"])
    assert run.data.params["optimizer"].startswith("Adam") and "cross-entropy" in run.data.params["loss"]
    assert "valid_ndcg_at_10" in run.data.metrics and run.data.tags["data.sha256_16"]
    hist = mlflow.MlflowClient().get_metric_history(v1["run_id"], "train_loss")
    assert len(hist) == len(v1["history"]) >= 2
    assert registry.compare_and_promote(parts, gates)["decision"] == "promoted"
    assert registry.alias_version(C.CHAMPION) == str(v1["version"])

    # 2. a broken retrain (one epoch at a learning rate that barely moves the weights) is rejected
    bad = train_and_register(parts, {**SMALL, "max_epochs": 1, "lr": 1e-6, "seed": 1}, data_source="synthetic")
    res = registry.compare_and_promote(parts, gates)
    assert res["decision"] == "rejected" and res["paired_ndcg@10"]["mean_diff"] < 0
    assert registry.alias_version(C.CHAMPION) == str(v1["version"])
    tags = mlflow.MlflowClient().get_model_version(C.MODEL_NAME, str(bad["version"])).tags
    assert tags["decision"] == "rejected" and "worse" in tags["decision_reason"]

    # 3. a comparable retrain is promoted; the old champion becomes `previous`
    good = train_and_register(parts, {**SMALL, "seed": 2}, data_source="synthetic")
    assert registry.compare_and_promote(parts, gates)["decision"] == "promoted"
    assert registry.alias_version(C.CHAMPION) == str(good["version"])
    assert registry.alias_version(C.PREVIOUS) == str(v1["version"])

    # 4. rollback restores v1 and the rolled-back version cannot be re-promoted by accident
    rb = registry.rollback("test")
    assert (rb["from"], rb["to"]) == (str(good["version"]), str(v1["version"]))
    assert registry.alias_version(C.CHAMPION) == str(v1["version"])
    assert registry.compare_and_promote(parts, gates)["decision"] == "noop"

    # 5. the champion served through its alias gives recommendations with no seen items
    model = mlflow.pyfunc.load_model(f"models:/{C.MODEL_NAME}@{C.CHAMPION}")
    import pandas as pd
    hist_items = parts["train"].sort_values("timestamp").groupby("userId")["itemId"].agg(list).head(5)
    recs = model.predict(pd.DataFrame({"history": list(hist_items)}), params={"k": 5})
    assert all(len(r) == 5 and not set(r) & set(h) for r, h in zip(recs, hist_items))

    # 6. monitoring: the next period of the same process is stable, a drifted batch is flagged
    seen = pd.concat([parts["train"], parts["valid"]])
    calm = run_monitor(parts["train"], parts["test"], history=seen)
    assert calm["item_popularity_psi"] < 0.2 and calm["unseen_item_share"] == 0
    drifted = D.synthetic(n_users=400, n_items=120, length=15, groups=4, seed=5, drift=True)
    rep = run_monitor(parts["train"], drifted, history=seen)
    assert rep["retrain_recommended"] and rep["unseen_item_share"] > 0.2
    assert any("item_popularity_psi" in a for a in rep["alerts"])


def test_drift_report_same_data_is_stable(parts):
    rep = drift_report(parts["train"], parts["train"].tail(len(parts["test"])))
    assert rep["unseen_item_share"] == 0
