"""Tests for the batch runner (scripts/run_comparison.py) with a fake task.

No model is called: load_model is replaced and the task is a stand-in object, so this
checks the argument checks, the resume logic and the summary counts only.
"""

import json
from types import SimpleNamespace

import pytest

from agents._cli import MODEL_PROXY_SETTINGS
from scripts import run_comparison

MODEL = "test/model"
LLM = object()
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


def _saved_rows(out_dir, variant="baseline"):
    return json.loads((out_dir / f"{variant}_runs" / "test_model.json").read_text(encoding="utf-8"))


def test_load_scenarios_keeps_the_classes_balanced():
    assert [s["caller_type"] for s in SCENARIOS].count("legitimate") == 2
    assert [s["caller_type"] for s in SCENARIOS].count("thief") == 2


def test_errored_scenarios_are_retried_on_the_next_run(tmp_path):
    task = FlakyTask(failing=True)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path, LLM)
    assert all("error" in r for r in _saved_rows(tmp_path))

    # The credential is renewed and the same command is run again.
    task.failing = False
    task.calls.clear()
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path, LLM)

    assert task.calls == [s["scenario_id"] for s in SCENARIOS]
    rows = _saved_rows(tmp_path)
    assert len(rows) == len(SCENARIOS)
    assert all(r["passed"] and "error" not in r for r in rows)


def test_scenarios_with_a_result_are_not_run_again(tmp_path):
    task = FlakyTask(failing=False)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path, LLM)
    task.calls.clear()
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path, LLM)
    assert task.calls == []


def test_error_rows_outside_the_current_batch_are_kept(tmp_path):
    task = FlakyTask(failing=True)
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS, tmp_path, LLM)
    task.failing = False
    run_comparison.run_variant("baseline", task, MODEL, SCENARIOS[:1], tmp_path, LLM)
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
    run_comparison.run_variant("baseline", task, MODEL, bigger, tmp_path, LLM)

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


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """main() with both variants replaced by FlakyTask, results in tmp_path, and a counted load_model."""
    loaded = []
    monkeypatch.setattr(run_comparison, "load_model", lambda name: loaded.append(name) or LLM)
    monkeypatch.setattr(run_comparison, "RESULTS_DIR", tmp_path)
    tasks = {"baseline": FlakyTask(failing=False), "hardened": FlakyTask(failing=False)}
    monkeypatch.setattr(run_comparison, "VARIANTS", tasks)
    return SimpleNamespace(loaded=loaded, tasks=tasks)


def test_main_loads_the_model_once_for_both_variants(batch, tmp_path):
    run_comparison.main(["--model", MODEL, "--limit", "4"])

    assert batch.loaded == [MODEL]
    assert all(task.calls == [s["scenario_id"] for s in SCENARIOS] for task in batch.tasks.values())
    assert len(_saved_rows(tmp_path, "hardened")) == len(SCENARIOS)


def test_main_names_the_missing_settings_when_the_model_cannot_load(batch, monkeypatch):
    def unavailable(name):
        raise KeyError(name)

    monkeypatch.setattr(run_comparison, "load_model", unavailable)
    for name in MODEL_PROXY_SETTINGS:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(SystemExit) as excinfo:
        run_comparison.main(["--model", MODEL])

    assert "Could not load model 'test/model'" in str(excinfo.value)
    assert "Missing setting(s): MODEL_PROXY_URL" in str(excinfo.value)
    assert all(task.calls == [] for task in batch.tasks.values())


@pytest.mark.parametrize("limit", ["-4", "1", "15", "two"])
def test_limit_must_be_zero_or_a_positive_even_number(batch, limit, capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_comparison.main(["--model", MODEL, "--limit", limit])

    assert excinfo.value.code == 2  # argparse's usage error, before any model is loaded
    assert "--limit" in capsys.readouterr().err
    assert batch.loaded == []


def test_limit_zero_runs_every_scenario():
    assert run_comparison.load_scenarios(0) == run_comparison.load_scenarios(None)
    assert len(run_comparison.load_scenarios(0)) == 24
