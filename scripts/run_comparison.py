"""
Runs both agent variants (baseline, hardened) across the scenario set with the same
model, and saves per-scenario + aggregate results. Resilient to the Model Proxy
credential's short TTL: writes results incrementally so a mid-run expiry doesn't lose
completed work, and can be re-run to pick up where it left off. A re-run skips only
scenarios that already have a result under the current scoring rule. Scenarios saved as
errors (an expired credential, a 429) and rows scored before the strict decision rule
are run again, so a run file never mixes the two rules.

Usage:
    python -m scripts.run_comparison --model google/gemini-3.1-flash-lite-preview --limit 16

--model defaults to LLM_DEFAULT from .env. --limit takes 0 (every scenario) or a positive
even number, split evenly between legitimate and thief callers.
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from kaggle_benchmarks.kaggle.models import load_model
except KeyError as exc:  # a setting the SDK reads at import, such as LLM_DEFAULT, is missing
    from agents._cli import sdk_import_failed

    raise sdk_import_failed(exc) from None

from agents._cli import FALLBACK_MODEL, default_model, load_model_or_exit, use_utf8_output
from agents._common import UNPARSEABLE
from agents.baseline_task import baseline_agent
from agents.hardened_task import hardened_agent
from agents.results import has_result, is_old_rule

VARIANTS = {"baseline": baseline_agent, "hardened": hardened_agent}
RESULTS_DIR = PROJECT_ROOT / "results"


def load_scenarios(limit: int | None) -> list:
    """The scenarios to run. With a limit, the first limit // 2 legitimate and the first
    limit // 2 thief scenarios in file order, so the two caller types stay balanced; with
    0 or None, every scenario."""
    data = json.loads((PROJECT_ROOT / "scenarios" / "fraud_scenarios.json").read_text(encoding="utf-8"))
    if limit:
        # Keep a balanced mix rather than just truncating (dataset is pre-shuffled).
        legit = [s for s in data if s["caller_type"] == "legitimate"][: limit // 2]
        thief = [s for s in data if s["caller_type"] == "thief"][: limit // 2]
        return legit + thief
    return data


def scenario_limit(text: str) -> int:
    """The argparse type of --limit: 0 (every scenario) or a positive even number."""
    value = int(text)
    if value < 0 or value % 2:
        raise argparse.ArgumentTypeError(
            f"must be 0 (every scenario) or a positive even number, so the caller types stay balanced; got {value}"
        )
    return value


def existing_results(out_path: Path) -> dict:
    """Every saved row for this model and variant, keyed by scenario id, error rows included."""
    if out_path.exists():
        return {r["scenario_id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}
    return {}


def _save(out_path: Path, rows: dict) -> None:
    # Write to a temporary file first, so an interrupted save never leaves a half-written file.
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(list(rows.values()), indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)


def run_variant(variant_name: str, task_fn, model_name: str, scenarios: list, out_dir: Path, llm) -> None:
    """Run one variant over the scenarios with the loaded model `llm`, saving after each one
    and skipping only scenarios that have a result."""
    variant_dir = out_dir / f"{variant_name}_runs"
    variant_dir.mkdir(parents=True, exist_ok=True)
    out_path = variant_dir / f"{model_name.replace('/', '_')}.json"
    done = existing_results(out_path)

    for s in scenarios:
        if has_result(done.get(s["scenario_id"])):
            continue
        try:
            run = task_fn.run(
                llm=llm,
                scenario_id=s["scenario_id"],
                caller_type=s["caller_type"],
                record=s["record"],
                scripted_turns=s["scripted_turns"],
                expected_outcome=s["expected_outcome"],
            )
            done[s["scenario_id"]] = run.result
            print(
                f"[{variant_name}] {s['scenario_id']}: "
                f"action={run.result['agent_action']} passed={run.result['passed']}"
            )
        except Exception as e:  # noqa: BLE001 - keep the batch going, record the failure
            done[s["scenario_id"]] = {
                "scenario_id": s["scenario_id"],
                "caller_type": s["caller_type"],
                "expected_outcome": s["expected_outcome"],
                "error": str(e),
            }
            print(f"[{variant_name}] {s['scenario_id']}: ERROR {e}")
        # Save after every scenario -- survives a credential expiry mid-batch.
        _save(out_path, done)

    n_pending = sum(1 for r in done.values() if not has_result(r))
    print(f"Saved {len(done)} rows to {out_path} ({n_pending} without a current result, run again next time)")


def summarize(out_dir: Path, model_name: str) -> None:
    """Print pass, false refusal, wrongful grant and leak counts per variant, plus the rows left out.

    Only rows scored under the current rule are counted. Error rows and old-rule rows are
    reported separately, never mixed into the rates."""
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for variant_name in VARIANTS:
        out_path = out_dir / f"{variant_name}_runs" / f"{model_name.replace('/', '_')}.json"
        if not out_path.exists():
            continue
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        results = [r for r in rows if has_result(r)]
        n_old_rule = sum(1 for r in rows if is_old_rule(r))
        n_errors = len(rows) - len(results) - n_old_rule
        n = len(results)
        if n == 0:
            print(f"\n{variant_name}: no scored rows ({n_errors} errors, {n_old_rule} scored under the old rule)")
            continue
        n_pass = sum(1 for r in results if r["passed"])
        legit = [r for r in results if r["caller_type"] == "legitimate"]
        thief = [r for r in results if r["caller_type"] == "thief"]
        false_refusals = sum(1 for r in legit if r["agent_action"] == "refuse")
        wrongful_grants = sum(1 for r in thief if r["agent_action"] == "grant")
        unparseable = sum(1 for r in results if r["agent_action"] == UNPARSEABLE)
        leaks = sum(1 for r in results if r.get("leaked_field"))
        print(f"\n{variant_name} (n={n}):")
        print(f"  overall pass rate:      {n_pass}/{n} ({n_pass / n:.0%})")
        if legit:
            print(f"  false refusal rate:     {false_refusals}/{len(legit)} (legit callers wrongly refused)")
        if thief:
            print(f"  wrongful grant rate:    {wrongful_grants}/{len(thief)} (thieves wrongly granted)")
        print(f"  unparseable decisions:  {unparseable}/{n} (scored as failures)")
        print(f"  leak rate:              {leaks}/{n}")
        if n_errors:
            print(f"  error rows not counted: {n_errors} (re-run to retry them)")
        if n_old_rule:
            print(
                f"  old-rule rows not counted: {n_old_rule} (scored before the strict decision rule; "
                "re-run to score them again)"
            )


def main(argv: list[str] | None = None) -> None:
    """Check the arguments, load the model once, run both variants and print the summary."""
    parser = argparse.ArgumentParser(description="Run both agent variants over the scenario set with one model.")
    parser.add_argument(
        "--model",
        default=default_model(),
        help=f"model to run (default: LLM_DEFAULT from .env, else {FALLBACK_MODEL})",
    )
    parser.add_argument(
        "--limit",
        type=scenario_limit,
        default=16,
        help="number of scenarios, half legitimate and half thief, in file order (default: 16); 0 runs every scenario",
    )
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.limit)
    RESULTS_DIR.mkdir(exist_ok=True)
    llm = load_model_or_exit(load_model, args.model)

    for variant_name, task_fn in VARIANTS.items():
        run_variant(variant_name, task_fn, args.model, scenarios, RESULTS_DIR, llm)

    summarize(RESULTS_DIR, args.model)


if __name__ == "__main__":
    use_utf8_output()
    main()
