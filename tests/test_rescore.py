import json

from src import rescore as rescore_module
from tests.test_factcheck import BRIEF, CONTEXT


def test_rescore_updates_summary_and_keeps_failed_generations(tmp_path, monkeypatch):
    for name in ("RESULTS_DIR", "RUNS_DIR", "CONTEXT_DIR"):
        monkeypatch.setattr(rescore_module, name, tmp_path / name)
        (tmp_path / name).mkdir()
    (tmp_path / "RUNS_DIR" / "old").mkdir()
    (tmp_path / "RUNS_DIR" / "old" / "1.json").write_text(json.dumps({"brief": BRIEF}))
    (tmp_path / "CONTEXT_DIR" / "1.json").write_text(json.dumps(CONTEXT))
    rows = [
        {"match_id": 1, "passed": False, "failed_generation": False, "errors": {"numbers": 2},
         "cost_usd": 0.001, "latency_s": 4.0, "attempts": 2},
        {"match_id": 2, "passed": False, "failed_generation": True, "errors": {}},
    ]
    results_file = tmp_path / "RESULTS_DIR" / "old.json"
    results_file.write_text(json.dumps({"summary": {}, "rows": rows}))

    rescore_module.rescore("old")

    summary = json.loads(results_file.read_text())["summary"]
    assert summary["pass_rate"] == 0.5
    assert summary["briefs_with_error"]["numbers"] == 0
    assert summary["generation_failures"] == 1
    assert summary["retries_needed"] == 1
