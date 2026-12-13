"""Names and thresholds shared by the MLOps commands. All can be overridden by env vars."""
import os
from dataclasses import dataclass, field

MODEL_NAME = os.environ.get("RECSYS_MODEL_NAME", "amazon-sasrec")
EXPERIMENT = os.environ.get("RECSYS_EXPERIMENT", "sasrec-training")
MONITOR_EXPERIMENT = os.environ.get("RECSYS_MONITOR_EXPERIMENT", "sasrec-monitoring")
CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous"
K = 10


def tracking_uri() -> str:
    # a local SQLite store keeps the registry working with no server; point
    # MLFLOW_TRACKING_URI at a shared server in a team setting
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")


@dataclass(frozen=True)
class Gates:
    """A challenger is promoted only if it clears every gate.

    min_ndcg / min_coverage   absolute floor: catches a broken model even with no champion
    max_relative_drop         the mean paired difference (challenger - champion) in NDCG@10 may
                              not be below -max_relative_drop x champion NDCG@10
    and, always               the challenger must not be significantly worse: the upper end of
                              the paired 95% bootstrap CI of the difference must be >= 0

    A stricter rule (CI lower bound above -margin) was tried first and rejected an
    equally good retrain on synthetic data: with a few hundred validation users the
    interval is wider than any sensible margin, so nothing could ever be promoted.
    """
    min_ndcg: float = field(default_factory=lambda: float(os.environ.get("GATE_MIN_NDCG", "0.005")))
    min_coverage: float = field(default_factory=lambda: float(os.environ.get("GATE_MIN_COVERAGE", "0.01")))
    max_relative_drop: float = field(default_factory=lambda: float(os.environ.get("GATE_MAX_RELATIVE_DROP", "0.05")))
