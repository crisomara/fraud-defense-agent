"""
Regenerates demo/data/results_summary.json from the real per-scenario result files in
results/baseline_runs/ and results/hardened_runs/ (gitignored -- large, one file per
model). This script's OUTPUT is small and committed, so the demo never needs the raw
run files at deploy time, but every number in it is still traceable back to a real run.

Re-run this after any new `python -m scripts.run_comparison` against a new model --
the demo's results tab is fully data-driven off this file, so a new model just shows
up, no app.py changes needed.

The raw run files are gitignored, so a machine may hold them for only some models.
Models found in the run files are added or updated; models already in the summary that
have no run files here are kept as they are. Pass --replace to drop them instead. On a
fresh clone there are no run files at all, so this script stops without writing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.results import is_old_rule, is_scored

BASELINE_DIR = ROOT / "results" / "baseline_runs"
HARDENED_DIR = ROOT / "results" / "hardened_runs"
OUT_PATH = Path(__file__).parent / "data" / "results_summary.json"


def _load_model_file(path: Path) -> list[dict]:
    """Read one run file: the saved rows for one model and variant."""
    return json.loads(path.read_text(encoding="utf-8"))


def build() -> dict:
    """Pair each model's baseline and hardened run files into one summary dict."""
    model_files = sorted(BASELINE_DIR.glob("*.json"))
    models = {}
    for baseline_path in model_files:
        model_slug = baseline_path.stem
        hardened_path = HARDENED_DIR / baseline_path.name
        if not hardened_path.exists():
            continue
        model_name = model_slug.replace("_", "/", 1)  # e.g. google_gemini-x -> google/gemini-x
        models[model_name] = {
            "baseline": _load_model_file(baseline_path),
            "hardened": _load_model_file(hardened_path),
        }
    return {"models": models}


def old_rule_notes(models: dict) -> list[str]:
    """One line per model and variant that holds rows scored before the strict decision
    rule (scored rows without `final_reply`), so a mix of the two rules is never silent."""
    notes = []
    for model_name, variants in models.items():
        for variant_name, rows in variants.items():
            scored = [r for r in rows if is_scored(r)]
            old = [r for r in scored if is_old_rule(r)]
            if old:
                notes.append(
                    f"{model_name} {variant_name}: {len(old)} of {len(scored)} scored rows were scored "
                    "before the strict decision rule"
                )
    return notes


def main(argv: list[str] | tuple = ()) -> int:
    """Write the summary, or refuse (exit code 1) when there are no paired run files to build it from."""
    parser = argparse.ArgumentParser(description="Rebuild demo/data/results_summary.json from the run files.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="drop models that have no run files here instead of keeping them from the current summary",
    )
    args = parser.parse_args(list(argv))

    built = build()["models"]
    if not built:
        print(
            f"No paired run files found in {BASELINE_DIR} and {HARDENED_DIR}, so {OUT_PATH} was left "
            "unchanged. These files come from a real comparison run (python -m scripts.run_comparison, "
            "which needs Kaggle Model Proxy credentials) and are not in the repository.",
            file=sys.stderr,
        )
        return 1

    existing = {}
    if not args.replace and OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("models", {})
    kept = [m for m in existing if m not in built]
    # Existing models keep their place; models found in the run files replace them or are added.
    data = {"models": {**existing, **built}}

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} with {len(data['models'])} models: {list(data['models'])}")
    print(f"Rebuilt from run files: {list(built)}")
    if kept:
        print(f"Kept from the current summary (no run files here): {kept}. Pass --replace to drop them.")
    for note in old_rule_notes(data["models"]):
        print(f"Note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
