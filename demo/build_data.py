"""
Regenerates demo/data/results_summary.json from the real per-scenario result files in
results/baseline_runs/ and results/hardened_runs/ (gitignored -- large, one file per
model). This script's OUTPUT is small and committed, so the demo never needs the raw
run files at deploy time, but every number in it is still traceable back to a real run.

Re-run this after any new `python -m scripts.run_comparison` against a new model --
the demo's results tab is fully data-driven off this file, so a new model just shows
up, no app.py changes needed.

On a fresh clone the raw run files do not exist (they are gitignored), so this script
stops without writing rather than replace the committed summary with an empty one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "results" / "baseline_runs"
HARDENED_DIR = ROOT / "results" / "hardened_runs"
OUT_PATH = Path(__file__).parent / "data" / "results_summary.json"


def _load_model_file(path: Path) -> list[dict]:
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


def main() -> int:
    """Write the summary, or refuse (exit code 1) when there are no paired run files to build it from."""
    data = build()
    if not data["models"]:
        print(
            f"No paired run files found in {BASELINE_DIR} and {HARDENED_DIR}, so {OUT_PATH} was left "
            "unchanged. These files come from a real comparison run (python -m scripts.run_comparison, "
            "which needs Kaggle Model Proxy credentials) and are not in the repository.",
            file=sys.stderr,
        )
        return 1
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} with {len(data['models'])} models: {list(data['models'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
