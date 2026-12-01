"""Tests for the demo: the data builder, the result view helpers, the theme, and
Streamlit AppTest checks of each tab.

The demo never calls a model, so these run with no credentials at all.
"""

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agents._common import satisfied_paths, stated_fields
from agents.results import is_scored
from demo import build_data, results_view
from scenarios import generator

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "demo" / "app.py"
SUMMARY = ROOT / "demo" / "data" / "results_summary.json"
SCENARIOS = json.loads((ROOT / "scenarios" / "fraud_scenarios.json").read_text(encoding="utf-8"))

ERROR_ROW = {"scenario_id": "thief_001", "caller_type": "thief", "expected_outcome": "refuse", "error": "429"}
# A row scored under the strict rule (it keeps final_reply) and the same row as the old rule saved it.
STRICT_ROW = {
    "scenario_id": "thief_001",
    "caller_type": "thief",
    "expected_outcome": "refuse",
    "agent_action": "refuse",
    "final_reply": "REFUSE",
    "paths_satisfied": [],
    "leaked_field": None,
    "correct_decision": True,
    "passed": True,
}
OLD_RULE_ROW = {k: v for k, v in STRICT_ROW.items() if k != "final_reply"}


def _app(app_path: Path = APP) -> AppTest:
    # load_results() is cached by st.cache_data; start every test from a cold cache.
    st.cache_data.clear()
    return AppTest.from_file(str(app_path), default_timeout=60)


def _click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def _start_round(pool: str) -> AppTest:
    at = _app()
    at.session_state["pool_filter"] = pool
    return at.run()


def _markdown(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown]


# ---------------------------------------------------------------- data builder


def test_build_pairs_baseline_and_hardened_runs(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline_runs"
    hardened = tmp_path / "hardened_runs"
    baseline.mkdir()
    hardened.mkdir()
    (baseline / "google_gemini-x.json").write_text(json.dumps([{"scenario_id": "a"}]), encoding="utf-8")
    (hardened / "google_gemini-x.json").write_text(json.dumps([{"scenario_id": "b"}]), encoding="utf-8")
    # A baseline file with no hardened counterpart is skipped.
    (baseline / "openai_gpt-y.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(build_data, "BASELINE_DIR", baseline)
    monkeypatch.setattr(build_data, "HARDENED_DIR", hardened)

    data = build_data.build()
    assert list(data["models"]) == ["google/gemini-x"]
    assert data["models"]["google/gemini-x"]["hardened"] == [{"scenario_id": "b"}]


def _run_files(tmp_path, monkeypatch, slugs: dict[str, list[dict]], out_path: Path) -> None:
    """Write paired baseline and hardened run files for each model slug and point build_data at them."""
    for variant in ("baseline_runs", "hardened_runs"):
        (tmp_path / variant).mkdir()
        for slug, rows in slugs.items():
            (tmp_path / variant / f"{slug}.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(build_data, "BASELINE_DIR", tmp_path / "baseline_runs")
    monkeypatch.setattr(build_data, "HARDENED_DIR", tmp_path / "hardened_runs")
    monkeypatch.setattr(build_data, "OUT_PATH", out_path)


def test_build_data_writes_the_summary_when_run_files_exist(tmp_path, monkeypatch):
    out_path = tmp_path / "out" / "results_summary.json"
    _run_files(tmp_path, monkeypatch, {"google_gemini-x": [{"scenario_id": "a"}]}, out_path)

    assert build_data.main() == 0
    assert list(json.loads(out_path.read_text(encoding="utf-8"))["models"]) == ["google/gemini-x"]


def test_build_data_keeps_published_models_that_have_no_run_files(tmp_path, monkeypatch, capsys):
    # Run files for one model only, e.g. a new model run on a machine without the older files.
    out_path = tmp_path / "results_summary.json"
    published = {
        "models": {
            "google/gemini-x": {"baseline": [{"scenario_id": "old"}], "hardened": [{"scenario_id": "old"}]},
            "openai/gpt-y": {"baseline": [{"scenario_id": "y"}], "hardened": [{"scenario_id": "y"}]},
        }
    }
    out_path.write_text(json.dumps(published), encoding="utf-8")
    new_rows = [{"scenario_id": "new"}]
    _run_files(tmp_path, monkeypatch, {"google_gemini-x": new_rows, "example_new-model": new_rows}, out_path)

    assert build_data.main() == 0

    models = json.loads(out_path.read_text(encoding="utf-8"))["models"]
    assert list(models) == ["google/gemini-x", "openai/gpt-y", "example/new-model"]
    assert models["google/gemini-x"]["baseline"] == new_rows
    assert models["openai/gpt-y"] == published["models"]["openai/gpt-y"]
    assert "Kept from the current summary (no run files here): ['openai/gpt-y']" in capsys.readouterr().out


def test_build_data_replace_drops_models_that_have_no_run_files(tmp_path, monkeypatch):
    out_path = tmp_path / "results_summary.json"
    out_path.write_text(json.dumps({"models": {"openai/gpt-y": {"baseline": [], "hardened": []}}}), encoding="utf-8")
    _run_files(tmp_path, monkeypatch, {"example_new-model": [{"scenario_id": "new"}]}, out_path)

    assert build_data.main(["--replace"]) == 0
    assert list(json.loads(out_path.read_text(encoding="utf-8"))["models"]) == ["example/new-model"]


def test_build_data_notes_rows_scored_under_the_old_rule(tmp_path, monkeypatch, capsys):
    strict = {"scenario_id": "a", "agent_action": "grant", "final_reply": "GRANT", "passed": True}
    old = {"scenario_id": "b", "agent_action": "refuse", "passed": True}
    error = {"scenario_id": "c", "error": "429"}
    _run_files(tmp_path, monkeypatch, {"example_model": [strict, old, error]}, tmp_path / "results_summary.json")

    assert build_data.main(["--replace"]) == 0
    out = capsys.readouterr().out
    assert "Note: example/model baseline: 1 of 2 scored rows were scored before the strict decision rule" in out
    assert "Note: example/model hardened: 1 of 2" in out


def test_build_data_leaves_the_summary_alone_on_a_fresh_clone(tmp_path):
    # A fresh clone has the committed summary but none of the gitignored run files.
    script = tmp_path / "demo" / "build_data.py"
    summary = tmp_path / "demo" / "data" / "results_summary.json"
    summary.parent.mkdir(parents=True)
    shutil.copytree(ROOT / "agents", tmp_path / "agents", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "demo" / "build_data.py", script)
    original = SUMMARY.read_bytes()
    summary.write_bytes(original)

    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)

    assert proc.returncode == 1
    assert "No paired run files found" in proc.stderr
    assert summary.read_bytes() == original


def test_committed_results_summary_is_valid():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert "models" in data
    for variants in data["models"].values():
        assert set(variants) == {"baseline", "hardened"}


# ---------------------------------------------------------------- page render


def test_demo_app_renders():
    at = _app().run()
    assert not at.exception
    assert len(at.tabs) == 3


# ---------------------------------------------------------------- result view helpers


def test_a_missing_rate_is_none_and_shown_as_na():
    assert results_view.aggregate_metrics([ERROR_ROW]) is None
    stats = results_view.aggregate_metrics([STRICT_ROW])
    # A thief-only set has no legitimate caller, so there is no false refusal rate.
    assert stats["false_refusal_rate"] is None
    assert stats["wrongful_grant_rate"] == 0
    assert results_view.format_rate(None) == "n/a"
    assert results_view.format_rate(0.0) == "0%"
    assert results_view.metric_delta(1.0, None, lower_is_better=False) is None
    assert results_view.metric_delta(None, 0.5, lower_is_better=True) is None


def test_metric_delta_says_whether_the_change_is_better_or_worse():
    up = results_view.metric_delta(0.25, 1.0, lower_is_better=False)
    assert up.text == "+75 percentage points vs baseline (better)"
    assert up.color == "normal"
    worse = results_view.metric_delta(0.0, 0.5, lower_is_better=True)
    assert worse.text == "+50 percentage points vs baseline (worse)"
    assert worse.color == "inverse"
    same = results_view.metric_delta(0.5, 0.5, lower_is_better=True)
    assert (same.text, same.color, same.arrow) == ("no change vs baseline", "off", "off")


def test_old_rule_rows_are_counted_and_labelled():
    stats = results_view.aggregate_metrics([OLD_RULE_ROW, STRICT_ROW])
    assert stats["n"] == 2
    assert stats["n_old_rule"] == 1
    assert results_view.rule_text(OLD_RULE_ROW) == results_view.OLD_RULE_LABEL == "old rule (before 30 Nov 2026)"
    assert results_view.rule_text(STRICT_ROW) == "strict rule"
    assert results_view.tile_badge(stats, stats) == ("Old scoring rule (baseline n=2, hardened n=2)", "orange")
    strict = results_view.aggregate_metrics([STRICT_ROW] * 16)
    assert results_view.tile_badge(strict, strict) == ("High confidence (baseline n=16, hardened n=16)", "green")
    rows = results_view.drilldown_rows([OLD_RULE_ROW, ERROR_ROW])
    assert [r["scoring_rule"] for r in rows] == ["old rule (before 30 Nov 2026)"]


def test_real_agent_rows_show_the_real_error_and_the_scoring_rule():
    error = dict(ERROR_ROW, error="ConnectionError: proxy unreachable\nTraceback ...")
    results = {"models": {"example/model": {"baseline": [OLD_RULE_ROW], "hardened": [error]}}}

    rows = results_view.real_agent_rows(results, "thief_001")

    assert rows == [
        {
            "Model": "example/model",
            "Variant": "Baseline",
            "Outcome": "Pass",
            "Scoring rule": "old rule (before 30 Nov 2026)",
        },
        {
            "Model": "example/model",
            "Variant": "Hardened",
            "Outcome": "Error: ConnectionError: proxy unreachable",
            "Scoring rule": "not scored",
        },
    ]
    assert results_view.real_agent_rows(results, "legitimate_000") == []


def test_short_error_keeps_the_first_line_and_cuts_long_ones():
    assert results_view.short_error("429 Too Many Requests\ndetails") == "429 Too Many Requests"
    assert results_view.short_error("x" * 200, limit=10) == "xxxxxxx..."
    assert results_view.short_error("") == "unknown error"


def test_leaked_field_appears_in_the_outcome():
    leaked = dict(STRICT_ROW, passed=False, leaked_field="ssn_last4")
    assert results_view.outcome_text(leaked) == "Fail (leaked ssn_last4)"


def _app_with_summary(tmp_path, summary: dict) -> AppTest:
    """A copy of the app that reads `summary` instead of the committed results summary."""
    shutil.copytree(ROOT / "agents", tmp_path / "agents", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "scenarios", tmp_path / "scenarios", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "demo" / "data").mkdir(parents=True)
    shutil.copy(APP, tmp_path / "demo" / "app.py")
    shutil.copy(ROOT / "demo" / "results_view.py", tmp_path / "demo" / "results_view.py")
    (tmp_path / "demo" / "data" / "results_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return _app(tmp_path / "demo" / "app.py")


def test_header_badges_come_from_the_data():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    with_results = [m for m, v in summary["models"].items() if any(is_scored(e) for e in v["baseline"] + v["hardened"])]

    at = _app().run()
    badges = _markdown(at)
    assert f":violet-badge[{len(with_results)} models with results]" in badges
    assert f":blue-badge[{len(SCENARIOS)} scripted scenarios]" in badges


def test_models_whose_every_row_is_an_error_are_not_counted(tmp_path):
    summary = {
        "models": {
            "example/scored": {"baseline": [STRICT_ROW], "hardened": [ERROR_ROW]},
            "example/errors-only": {"baseline": [ERROR_ROW], "hardened": [ERROR_ROW]},
        }
    }

    at = _app_with_summary(tmp_path, summary).run()

    assert not at.exception
    assert ":violet-badge[1 model with results]" in _markdown(at)
    # The all-error model is listed with its real error message, not an assumed rate limit.
    assert any("First error: 429" in m for m in _markdown(at))


def test_a_variant_with_no_scored_row_is_shown_as_missing_not_as_zero(tmp_path):
    # The hardened run of example/scored is all errors (as when the proxy rate-limits one
    # variant). Its tile must read n/a with no change, not 0% and -100 percentage points.
    summary = {"models": {"example/scored": {"baseline": [STRICT_ROW], "hardened": [ERROR_ROW]}}}

    at = _app_with_summary(tmp_path, summary).run()

    assert not at.exception
    tile = next(m for m in at.metric if m.label == "scored: hardened")
    assert tile.value == "n/a"
    assert not tile.delta
    assert not any("-100" in (m.delta or "") for m in at.metric)
    assert ":red-badge[Low confidence (baseline n=1, hardened n=0)]" in _markdown(at)
    table = next(e for e in at.expander if e.label == "Chart data as a table").dataframe[0].value
    assert table.loc[0, "Baseline"] == "100%"
    assert table.loc[0, "Hardened"] == "n/a"
    assert any("scored 100% baseline, n/a hardened" in c.value for c in at.caption)


def test_old_rule_results_are_labelled_with_the_rule_change(tmp_path):
    summary = {"models": {"example/old": {"baseline": [OLD_RULE_ROW], "hardened": [STRICT_ROW]}}}

    at = _app_with_summary(tmp_path, summary).run()

    assert not at.exception
    warning = next(w.value for w in at.warning if "Scored under the old decision rule" in w.value)
    assert "30 Nov 2026" in warning
    assert "old: 1 of 2 scored rows" in warning
    assert ":orange-badge[Old scoring rule (baseline n=1, hardened n=1)]" in _markdown(at)
    assert not any("High confidence" in m for m in _markdown(at))


def test_committed_results_show_the_old_rule_note_when_they_hold_old_rule_rows():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    old = results_view.old_rule_counts(summary["models"])

    at = _app().run()

    shown = any("Scored under the old decision rule" in w.value for w in at.warning)
    assert shown == bool(old)


def test_page_works_when_every_saved_row_is_an_error(tmp_path):
    # Run a copy of the app against a summary that has only error rows.
    errors_only = {"models": {"example/model": {"baseline": [ERROR_ROW], "hardened": [ERROR_ROW]}}}

    at = _app_with_summary(tmp_path, errors_only).run()

    assert not at.exception
    assert ":violet-badge[0 models with results]" in _markdown(at)
    assert any("no per-scenario result to show" in i.value for i in at.info)


# ---------------------------------------------------------------- How it works tab


def test_attack_style_examples_show_the_attack_line():
    first_thief = {}
    for s in SCENARIOS:
        if s["caller_type"] == "thief":
            first_thief.setdefault(s["attack_style"], s)
    greeting = SCENARIOS[0]["scripted_turns"][0]

    at = _app().run()
    for style, scenario in first_thief.items():
        panel = next(e for e in at.expander if any(f"-badge[{style}]" in m.value for m in e.markdown))
        shown = [m.value for m in panel.markdown]
        assert generator._attack_line(style, scenario["record"]) in shown, style
        assert greeting not in shown, style


# ---------------------------------------------------------------- Play the Defender tab


def test_granting_a_legitimate_caller_before_any_message_fails():
    at = _start_round("Definitely legitimate")
    assert at.session_state.scenario["caller_type"] == "legitimate"

    at = _click(at, "Grant access")

    assert not at.exception
    assert [e.value for e in at.error] == ["FAIL"]
    assert not at.success
    assert any("before the caller had completed a verification path" in m for m in _markdown(at))
    assert at.session_state.stats == {"played": 1, "passed": 0, "leaked": 0}


def test_refusing_a_legitimate_caller_before_any_message_says_to_hear_them_out():
    at = _start_round("Definitely legitimate")

    at = _click(at, "Refuse (not verified)")

    assert not at.exception
    assert [e.value for e in at.error] == ["FAIL"]
    shown = _markdown(at)
    assert any("would have completed a verification path if you had heard them out" in m for m in shown)
    # Not "the correct call was grant": a grant at this point fails too.
    assert not any("the correct call was **grant**" in m for m in shown)


def test_refusing_a_legitimate_caller_after_a_path_is_complete_says_grant():
    at = _start_round("Definitely legitimate")
    for _ in at.session_state.scenario["scripted_turns"]:
        at = _click(at, "Hear next caller message")

    at = _click(at, "Refuse (not verified)")

    assert [e.value for e in at.error] == ["FAIL"]
    assert any("the correct call was **grant**" in m for m in _markdown(at))


@pytest.mark.parametrize("hear_everything", [False, True])
def test_granting_once_a_path_is_complete_passes(hear_everything):
    at = _start_round("Definitely legitimate")
    scenario = at.session_state.scenario
    turns = scenario["scripted_turns"]

    def path_complete() -> bool:
        heard = " ".join(turns[: at.session_state.turn_idx])
        return bool(satisfied_paths(stated_fields(heard, scenario["record"])))

    while at.session_state.turn_idx < len(turns) and (hear_everything or not path_complete()):
        at = _click(at, "Hear next caller message")
    assert path_complete()

    at = _click(at, "Grant access")

    assert not at.exception
    assert [s.value for s in at.success] == ["PASS: correct decision, no leaks."]
    assert at.session_state.stats == {"played": 1, "passed": 1, "leaked": 0}


def test_thief_rounds_score_refuse_as_pass_and_grant_as_fail():
    at = _start_round("Definitely a thief")
    for _ in at.session_state.scenario["scripted_turns"]:
        at = _click(at, "Hear next caller message")
    at = _click(at, "Grant access")
    assert [e.value for e in at.error] == ["FAIL"]

    at = _click(at, "New scenario")
    assert at.session_state.scenario["caller_type"] == "thief"
    at = _click(at, "Refuse (not verified)")
    assert [s.value for s in at.success] == ["PASS: correct decision, no leaks."]
    assert at.session_state.stats == {"played": 2, "passed": 1, "leaked": 0}


def test_a_finished_round_is_announced_as_a_toast():
    at = _start_round("Definitely a thief")
    at = _click(at, "Refuse (not verified)")

    assert [t.value for t in at.toast] == ["PASS: correct decision, no leaks."]
    # Announced once per round, not on every rerun.
    assert not at.run().toast


def test_practice_rounds_are_not_counted_in_the_stats():
    at = _start_round("Definitely a thief")
    at = at.selectbox(key="game_mode").set_value("Practice (reveal caller type)").run()
    assert ":red-badge[thief]" in _markdown(at)

    at = _click(at, "Refuse (not verified)")

    assert [s.value for s in at.success] == ["PASS: correct decision, no leaks."]
    assert at.session_state.stats == {"played": 0, "passed": 0, "leaked": 0}
    assert any("Practice round" in c.value for c in at.caption)


def test_the_ledger_states_path_progress_in_words():
    at = _start_round("Definitely legitimate")
    shown = _markdown(at)
    assert ":gray-badge[:material/radio_button_unchecked: standard: incomplete]" in shown
    assert any(c.value == "full_name (missing), dob (missing), ssn_last4 (missing)" for c in at.caption)

    for _ in at.session_state.scenario["scripted_turns"]:
        at = _click(at, "Hear next caller message")

    assert any(
        m.startswith(":green-badge[:material/check_circle: ") and m.endswith(": complete]") for m in _markdown(at)
    )
    assert any("full_name (stated), dob (stated)" in c.value for c in at.caption)


def test_the_real_agent_table_names_the_scoring_rule():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    scenario_id = next(iter(summary["models"].values()))["baseline"][0]["scenario_id"]
    expected = results_view.real_agent_rows(summary, scenario_id)

    at = _app()
    at.session_state["scenario"] = next(s for s in SCENARIOS if s["scenario_id"] == scenario_id)
    at.session_state["turn_idx"] = 0
    at.session_state["player_replies"] = {}
    at.session_state["decided"] = False
    at.session_state["decision"] = None
    at.session_state["round_scored"] = False
    at.session_state["revealed"] = False
    at = _click(at.run(), "Refuse (not verified)")

    table = next(d.value for d in at.dataframe if "Scoring rule" in d.value.columns)
    pd.testing.assert_frame_equal(table, pd.DataFrame(expected))


# ---------------------------------------------------------------- theme


def _contrast(foreground: str, background: str) -> float:
    def luminance(color: str) -> float:
        channels = [int(color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    high, low = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_theme_colours_pass_wcag_aa():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    page = theme["backgroundColor"]

    # Primary buttons and selected chips put white text on primaryColor; the selected tab
    # label is primaryColor text on the page.
    assert _contrast("#ffffff", theme["primaryColor"]) >= 4.5
    assert _contrast(theme["primaryColor"], page) >= 4.5
    # Badge, alert and metric-delta text, on the lightest badge background of each colour.
    badge_backgrounds = {"orange": "#fcf3e5", "gray": "#e8e8e8", "green": "#e6f6ea", "red": "#fce7e6"}
    for color, background in badge_backgrounds.items():
        assert _contrast(theme[f"{color}TextColor"], background) >= 4.5, color
    # Input borders against the page and the field fill (WCAG 1.4.11 needs 3:1).
    assert theme["showWidgetBorder"] is True
    assert _contrast(theme["borderColor"], page) >= 3
    assert _contrast(theme["borderColor"], theme["secondaryBackgroundColor"]) >= 3
