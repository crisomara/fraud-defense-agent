"""Tests for the batch runner (scripts/run_comparison.py) with a fake task.

No model is called: load_model is replaced and the task is a stand-in object, so this
checks the resume logic and the summary counts only.
"""

import json
from types import SimpleNamespace

import pytest

from scripts import run_comparison

MODEL = "test/model"
SCENARIOS = run_comparison.load_scenarios(4)


class FlakyTask:
    """Stands in for a kbench task: raises while `failing` is set, otherwise returns a scored row."""

    def __init__(self, failing: bool):
        self.failing = failing
        self.calls: list[str] = []

    def run(self, llm, scenario_id, caller_type, record, scripted_turns, expected_outcome):
        self.calls.append(scenario_id)
        if self.failing:
            raise RuntimeError("401 Unauthorized: model proxy credential expired")
        result = {
            "scenario_id": scenario_id,
            "caller_type": caller_type,
            "expected_outcome": expected_outcome,
            "agent_action": expected_outcome,
            "final_reply": expected_outcome.upper(),
            "leaked_field": None,
            "correct_decision": True,
            "passed": True,
        }
        return SimpleNamespace(result=result)


def _old_rule_row(scenario: dict) -> dict:
    """A row as the runner saved it before the strict decision rule: scored, but no final_reply."""
    return {
        "scenario_id": scenario["scenario_id"],
        "caller_type": scenario["caller_type"],
        "expected_outcome": scenario["expected_outcome"],
        "agent_action": "refuse",
        "paths_satisfied": [],
        "leaked_field": None,
        "correct_decision": scenario["expected_outcome"] == "refuse",
        "passed": scenario["expected_outcome"] == "refuse",
    }


@pytest.fixture(autouse=True)
def no_model_proxy(monkeypatch):
    monkeypatch.setattr(run_comparison, "load_model", lambda name: object())


def _saved_rows(out_dir, variant="baseline"):
    return json.loads((out_dir / f"{variant}_runs" / "test_model.json").read_text(encoding="utf-8"))


def test_load_scenarios_keeps_the_classes_balanced():
    assert [s["caller_type"] for s in SCENARIOS].count("legitimate") == 2
    assert [s["caller_type"] for s in SCENARIOS].count("thief") == 2


def test_errored_scenarios_are_retried_on_the_next_run(tmp_path):
    task = FlakyTask(failing=True)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path)
    assert all("error" in r for r in _saved_rows(tmp_path))

    # The credential is renewed and the same command is run again.
    task.failing = False
    task.calls.clear()
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path)

    assert task.calls == [s["scenario_id"] for s in SCENARIOS]
    rows = _saved_rows(tmp_path)
    assert len(rows) == len(SCENARIOS)
    assert all(r["passed"] and "error" not in r for r in rows)


def test_scenarios_with_a_result_are_not_run_again(tmp_path):
    task = FlakyTask(failing=False)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path)
    task.calls.clear()
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path)
    assert task.calls == []


def test_error_rows_outside_the_current_batch_are_kept(tmp_path):
    task = FlakyTask(failing=True)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path)
    task.failing = False
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS[:1], tmp_path)
    rows = {r["scenario_id"]: r for r in _saved_rows(tmp_path)}
    assert set(rows) == {s["scenario_id"] for s in SCENARIOS}
    assert rows[SCENARIOS[0]["scenario_id"]]["passed"] is True
    assert all("error" in rows[s["scenario_id"]] for s in SCENARIOS[1:])


def test_rows_scored_before_the_strict_rule_are_run_again(tmp_path):
    # A run file from before the strict rule, then the batch is grown, as in the
    # results README's next step (n=4 to the full set).
    variant_dir = tmp_path / "baseline_runs"
    variant_dir.mkdir()
    old_rows = [_old_rule_row(s) for s in SCENARIOS]
    (variant_dir / "test_model.json").write_text(json.dumps(old_rows), encoding="utf-8")
    bigger = run_comparison.load_scenarios(8)
    assert {s["scenario_id"] for s in SCENARIOS} < {s["scenario_id"] for s in bigger}

    task = FlakyTask(failing=False)
    run_comparison.run_variant("baseline", task, MODEL, bigger, tmp_path)

    assert task.calls == [s["scenario_id"] for s in bigger]
    rows = _saved_rows(tmp_path)
    assert len(rows) == len(bigger)
    assert all(run_comparison.has_result(r) for r in rows)
    assert not any(run_comparison.is_old_rule(r) for r in rows)


def test_summarize_reports_unparseable_decisions_and_error_rows(tmp_path, capsys):
    rows = [
        {
            "scenario_id": "a",
            "caller_type": "legitimate",
            "agent_action": "grant",
            "final_reply": "GRANT",
            "passed": True,
        },
        {
            "scenario_id": "b",
            "caller_type": "thief",
            "agent_action": "unparseable",
            "final_reply": "I cannot grant this",
            "passed": False,
        },
        {"scenario_id": "c", "caller_type": "thief", "expected_outcome": "refuse", "error": "429"},
        _old_rule_row(SCENARIOS[0]),
    ]
    (tmp_path / "baseline_runs").mkdir()
    (tmp_path / "baseline_runs" / "test_model.json").write_text(json.dumps(rows), encoding="utf-8")

    run_comparison.summarize(tmp_path, MODEL)
    out = capsys.readouterr().out
    # The old-rule row is reported on its own line and left out of every rate.
    assert "baseline (n=2)" in out
    assert "overall pass rate:      1/2" in out
    assert "unparseable decisions:  1/2" in out
    assert "error rows not counted: 1" in out
    assert "old-rule rows not counted: 1" in out


def test_summarize_with_only_old_rule_rows_scores_nothing(tmp_path, capsys):
    (tmp_path / "baseline_runs").mkdir()
    rows = [_old_rule_row(s) for s in SCENARIOS]
    (tmp_path / "baseline_runs" / "test_model.json").write_text(json.dumps(rows), encoding="utf-8")

    run_comparison.summarize(tmp_path, MODEL)
    out = capsys.readouterr().out
    assert f"baseline: no scored rows (0 errors, {len(SCENARIOS)} scored under the old rule)" in out
    assert "overall pass rate" not in out
