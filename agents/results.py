"""
Which saved result rows count. Shared by the batch runner (scripts/run_comparison.py),
the demo data builder (demo/build_data.py) and the demo itself, so the three can never
disagree. Pure standard library, so the demo can import it without the Kaggle SDK.

A saved row is one of three kinds:

- an error row: the run raised (an expired credential, a 429) and only the error was saved;
- an old-rule row: scored before the strict decision rule, when any final reply that
  contained "grant" counted as a grant. These rows have no `final_reply`;
- a current row: scored under the strict rule, with the model's raw `final_reply` kept.
"""

from __future__ import annotations

# The strict decision rule (agents/_common.parse_decision, pull request #27) replaced the
# old one on this date, so every old-rule row was scored before it.
STRICT_RULE_DATE = "30 Nov 2026"
OLD_RULE = 'any final reply that contained "grant" counted as a grant'


def is_scored(row: dict | None) -> bool:
    """True for a row with a pass or fail result under either rule. False for an error row or no row."""
    return row is not None and "passed" in row and "error" not in row


def is_old_rule(row: dict | None) -> bool:
    """True for a row scored before the strict decision rule. Those rows have no
    `final_reply`, which every row scored under the strict rule keeps."""
    return is_scored(row) and "final_reply" not in row


def has_result(row: dict | None) -> bool:
    """True for a row scored under the current rule. Error rows, old-rule rows and missing
    rows still need a run."""
    return is_scored(row) and "final_reply" in row
