"""
Pure helpers behind the demo's result views: the rates, labels and table rows that
demo/app.py shows. No Streamlit here, so the tests can call these directly. Which saved
rows count comes from agents/results.py, the same rules the batch runner uses.

Missing data stays missing: a rate with no rows behind it is None and is shown as "n/a",
never as 0%, and no change is computed against it. Rows scored under the old decision
rule are counted but always labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.results import OLD_RULE, STRICT_RULE_DATE, is_old_rule, is_scored

VARIANTS = ("baseline", "hardened")

METRIC_LABELS = {
    "pass_rate": "Pass rate",
    "false_refusal_rate": "False refusal rate",
    "wrongful_grant_rate": "Wrongful grant rate",
    "leak_rate": "Leak rate",
}
LOWER_IS_BETTER = {"false_refusal_rate", "wrongful_grant_rate", "leak_rate"}

OLD_RULE_LABEL = f"old rule (before {STRICT_RULE_DATE})"
STRICT_RULE_LABEL = "strict rule"


def short_name(model: str) -> str:
    """The model name without its provider prefix: "google/gemini-x" -> "gemini-x"."""
    return model.split("/")[-1]


def _share(rows: list[dict], condition) -> float | None:
    return sum(1 for r in rows if condition(r)) / len(rows) if rows else None


def aggregate_metrics(entries: list[dict]) -> dict | None:
    """Rates over the scored rows of one model and variant, or None when it has none.

    Computed live from the per-scenario rows, so this works the same for 2 models or 20.
    A rate is None when its caller type has no scored row. n_old_rule counts the rows
    scored under the old decision rule, which every view labels."""
    scored = [e for e in entries if is_scored(e)]
    if not scored:
        return None
    legit = [e for e in scored if e["caller_type"] == "legitimate"]
    thief = [e for e in scored if e["caller_type"] == "thief"]
    return {
        "n": len(scored),
        "n_legit": len(legit),
        "n_thief": len(thief),
        "n_old_rule": sum(1 for e in scored if is_old_rule(e)),
        "pass_rate": _share(scored, lambda e: e["passed"]),
        "false_refusal_rate": _share(legit, lambda e: e["agent_action"] == "refuse"),
        "wrongful_grant_rate": _share(thief, lambda e: e["agent_action"] == "grant"),
        "leak_rate": _share(scored, lambda e: bool(e.get("leaked_field"))),
    }


def variant_stats(all_models: dict, model: str) -> tuple[dict | None, dict | None]:
    """aggregate_metrics for the baseline and the hardened rows of one model."""
    return aggregate_metrics(all_models[model]["baseline"]), aggregate_metrics(all_models[model]["hardened"])


def metric_value(stats: dict | None, metric: str) -> float | None:
    """One rate from aggregate_metrics output, None when the variant or the rate has no data."""
    return stats[metric] if stats else None


def models_with_results(all_models: dict) -> dict:
    """The models with at least one scored row in either variant (all-error models left out)."""
    return {m: v for m, v in all_models.items() if any(is_scored(e) for e in v["baseline"] + v["hardened"])}


def old_rule_counts(all_models: dict) -> dict[str, tuple[int, int]]:
    """For each model with old-rule rows: (old-rule rows, scored rows), both variants together."""
    counts = {}
    for model, variants in all_models.items():
        rows = [r for name in VARIANTS for r in variants.get(name, [])]
        n_old = sum(1 for r in rows if is_old_rule(r))
        if n_old:
            counts[model] = (n_old, sum(1 for r in rows if is_scored(r)))
    return counts


def old_rule_warning(counts: dict[str, tuple[int, int]]) -> str:
    """The note above the results when any shown row was scored under the old rule."""
    models = "; ".join(f"{short_name(m)}: {n_old} of {n_scored} scored rows" for m, (n_old, n_scored) in counts.items())
    return (
        f"**Scored under the old decision rule.** These results were scored before the strict "
        f"decision rule replaced the old one on {STRICT_RULE_DATE} ({models}). Under the old rule "
        f"{OLD_RULE}, so read their pass rates as upper bounds and their false refusal rates as "
        f"lower bounds. They are marked as old-rule results below and in Play the Defender, until "
        f"the runs are repeated."
    )


def confidence_tier(n: int) -> tuple[str, str]:
    """(label, badge colour): a reliability signal for a result, not just a number.

    n is the number of scored rows behind it; on a metric tile, the smaller of the two
    variants. 16 is a `--limit 16` batch, 24 the full scenario set, under 5 is thin."""
    if n >= 15:
        return "High confidence", "green"
    if n >= 5:
        return "Medium confidence", "orange"
    return "Low confidence", "red"


def tile_badge(baseline: dict | None, hardened: dict | None) -> tuple[str, str]:
    """(text, colour) of the badge under a metric tile: the row count of each variant,
    labelled as old-rule results when any of them were scored under the old rule, and
    otherwise with the confidence tier of the smaller count."""
    n_baseline = baseline["n"] if baseline else 0
    n_hardened = hardened["n"] if hardened else 0
    sizes = f"baseline n={n_baseline}, hardened n={n_hardened}"
    if any(stats and stats["n_old_rule"] for stats in (baseline, hardened)):
        return f"Old scoring rule ({sizes})", "orange"
    label, color = confidence_tier(min(n_baseline, n_hardened))
    return f"{label} ({sizes})", color


def format_rate(value: float | None) -> str:
    """A rate as a whole percentage, or "n/a" when there is no data (never 0%)."""
    return "n/a" if value is None else f"{value:.0%}"


@dataclass(frozen=True)
class Delta:
    """The change shown on a metric tile, with st.metric's delta_color and delta_arrow."""

    text: str
    color: str
    arrow: str


def metric_delta(baseline: float | None, hardened: float | None, lower_is_better: bool) -> Delta | None:
    """The change from baseline to hardened, in words that say whether it is better or
    worse, or None when either value is missing (no change against a missing number)."""
    if baseline is None or hardened is None:
        return None
    points = round((hardened - baseline) * 100)
    if points == 0:
        return Delta("no change vs baseline", "off", "off")
    better = points < 0 if lower_is_better else points > 0
    return Delta(
        f"{points:+d} percentage points vs baseline ({'better' if better else 'worse'})",
        "inverse" if lower_is_better else "normal",
        "auto",
    )


def short_error(message: object, limit: int = 80) -> str:
    """The first line of an error message, cut to `limit` characters."""
    lines = str(message).strip().splitlines()
    first = lines[0] if lines else "unknown error"
    return first if len(first) <= limit else first[: limit - 3].rstrip() + "..."


def outcome_text(entry: dict) -> str:
    """A saved row in words: "Pass", "Fail", "Fail (leaked ssn_last4)" or "Error: <message>"."""
    if not is_scored(entry):
        return f"Error: {short_error(entry.get('error', 'no result saved'))}"
    outcome = "Pass" if entry["passed"] else "Fail"
    if entry.get("leaked_field"):
        outcome += f" (leaked {entry['leaked_field']})"
    return outcome


def rule_text(entry: dict) -> str:
    """Which decision rule scored a saved row."""
    if not is_scored(entry):
        return "not scored"
    return OLD_RULE_LABEL if is_old_rule(entry) else STRICT_RULE_LABEL


def find_entry(entries: list[dict], scenario_id: str) -> dict | None:
    """The saved row for `scenario_id`, or None."""
    return next((e for e in entries if e["scenario_id"] == scenario_id), None)


def real_agent_rows(results: dict, scenario_id: str) -> list[dict]:
    """The table under a finished Play the Defender round: one row per model and variant
    with a saved row for this scenario, with its outcome and the rule that scored it."""
    rows = []
    for model, variants in results.get("models", {}).items():
        for variant in VARIANTS:
            entry = find_entry(variants.get(variant, []), scenario_id)
            if entry is not None:
                rows.append(
                    {
                        "Model": model,
                        "Variant": variant.capitalize(),
                        "Outcome": outcome_text(entry),
                        "Scoring rule": rule_text(entry),
                    }
                )
    return rows


def drilldown_rows(entries: list[dict]) -> list[dict]:
    """The per-scenario drill-down table for one model and variant: scored rows only."""
    return [
        {
            "scenario_id": e["scenario_id"],
            "caller_type": e["caller_type"],
            "expected": e["expected_outcome"],
            "agent_action": e["agent_action"],
            "passed": "Pass" if e["passed"] else "Fail",
            "leaked_field": e.get("leaked_field") or "",
            "scoring_rule": rule_text(e),
        }
        for e in entries
        if is_scored(e)
    ]


def chart_table_rows(all_models: dict, models: list[str], metric: str) -> list[dict]:
    """The comparison chart's numbers as table rows, its text alternative."""
    old = old_rule_counts({m: all_models[m] for m in models})
    rows = []
    for model in models:
        baseline, hardened = variant_stats(all_models, model)
        rows.append(
            {
                "Model": model,
                "Baseline": format_rate(metric_value(baseline, metric)),
                "Hardened": format_rate(metric_value(hardened, metric)),
                "Baseline n": baseline["n"] if baseline else 0,
                "Hardened n": hardened["n"] if hardened else 0,
                "Scoring rule": OLD_RULE_LABEL if model in old else STRICT_RULE_LABEL,
            }
        )
    return rows


def chart_summary(all_models: dict, models: list[str], metric: str) -> str:
    """One sentence with every value the comparison chart draws."""
    parts = []
    for model in models:
        baseline, hardened = variant_stats(all_models, model)
        parts.append(
            f"{short_name(model)} {format_rate(metric_value(baseline, metric))} baseline, "
            f"{format_rate(metric_value(hardened, metric))} hardened"
        )
    return f"{METRIC_LABELS[metric]}: " + "; ".join(parts) + "."


def failed_model_text(variants: dict) -> str:
    """Why a model with no scored row is listed: its first saved error message."""
    errors = [e for name in VARIANTS for e in variants.get(name, []) if not is_scored(e)]
    first = short_error(errors[0].get("error", "no result saved")) if errors else "no rows saved"
    return (
        "Every saved row is an error, so nothing is counted; it is listed here rather than "
        f"silently dropped. First error: {first}"
    )
