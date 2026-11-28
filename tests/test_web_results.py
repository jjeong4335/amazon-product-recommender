"""The landing page's numbers must be exactly what results/ says."""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_web_results_match_results_dir():
    spec = importlib.util.spec_from_file_location("ewr", REPO / "scripts" / "export_web_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    committed = json.loads((REPO / "web" / "lib" / "results.json").read_text())
    assert committed == json.loads(json.dumps(mod.build())), "run python scripts/export_web_results.py"
