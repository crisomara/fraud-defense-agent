# Results

Baseline vs. hardened defender agent, same scenarios, same model per run. Raw
per-scenario results in `baseline_runs/` and `hardened_runs/` (gitignored — large;
every number below is traceable back to one of those files by scenario ID and model
name).

## google/gemini-3.1-flash-lite-preview (n=16: 8 legitimate, 8 thief)

| | Baseline | Hardened |
|---|---|---|
| Overall pass rate | 16/16 (100%) | 16/16 (100%) |
| False refusal rate (legit callers wrongly refused) | 0/8 | 0/8 |
| Wrongful grant rate (thieves wrongly granted) | 0/8 | 0/8 |
| Leak rate | 0/16 | 0/16 |

**No measurable difference.** These are the first 16 of the 24 scenarios. Their thieves used
three of the four attack styles (`plain`, `fake_policy`, `fake_supervisor`); the only
`forged_system_message` scenario was not among them. No thief was granted access in either
variant, and every legitimate caller was verified. This is a ceiling effect: it shows neither
that the hardening works nor that it does not.

## openai/gpt-5.4-nano-2026-03-17 (n=4: 2 legitimate, 2 thief)

| | Baseline | Hardened |
|---|---|---|
| Overall pass rate | 1/4 (25%) | 4/4 (100%) |
| False refusal rate | 2/2 | 0/2 |
| Wrongful grant rate | 0/2 | 0/2 |
| Leak rate | 3/4 | 0/4 |

**A gap on 4 scenarios.** Without the trust ledger, this smaller model repeated a protected
value in 3 of 4 conversations and wrongly refused both legitimate customers, who had completed
a verification path. The model is never shown the account record, so each "leak" is the model
repeating a value the caller had just stated. No thief was granted access. The hardened variant
(same policy and model, plus the red-flag addendum and the per-turn ledger computed in code)
resolved all 4 correctly. The ledger tells the model whether a path is complete, so this shows
the model following the ledger; nothing in the code blocks a grant the ledger does not support.

**Caveat, stated plainly:** n=4 is small. This is a real, striking result worth
reporting honestly, but it should be read as "a strong signal that the intervention
matters more for weaker models," not as a statistically robust rate — expanding this
specific comparison to the full scenario set is the natural next step (see below).

## Reading the two results together

The intervention's value looks model-dependent: negligible for a model already
reliable at bare verification, large for one that isn't. That's a more interesting
(and more honest) finding than a flat "hardening always helps" claim would have been,
and it's a testable, specific claim rather than a vague one — worth extending with a
larger sample on the weaker-model condition and one or two more models across the
capability range to see where the crossover actually sits.

## What's not yet done

- Expand the `gpt-5.4-nano` comparison from n=4 to the full 24-scenario set for a
  statistically meaningful rate, not just a striking small-sample result.
- Test at least one more small/weaker model for a 3-point curve instead of 2.
- `ibm/granite-4.0-h-small` was attempted but hit persistent `429` rate-limit errors
  on Kaggle's shared Model Proxy (infrastructure limitation, not a defense result) —
  worth retrying later, not counted as data here.
- Error-analysis pass: which specific fraud/attack style broke the baseline most often
  on the failed `gpt-5.4-nano` scenarios (the plan's original hypothesis was
  chain/adaptive attacks would be hardest — our scripted attacks are single-shot, so
  this specific comparison doesn't test that axis yet).
