# BABEL-1 v5 qualification report

**Verdict: NOT QUALIFIED under the predeclared gate.** The checkpoint improved vector classification, citation precision, general capability score and completion latency, but raw decision accuracy fell by one case. Do not claim a clean release or independently validated fraud-detection accuracy.

## Complete matched measurements

Same 44 evidence packets and 100 general questions per model, pinned Qwen3.6-35B-A3B revision, native nonthinking template, greedy seed42, B200/BF16/Flash Attention 2. Tuned adapter merged; base weights untouched. All44packet IDs and input hashes match across roles, and all100 general IDs match.

| Metric | Untouched base | Trained v5 |
|---|---:|---:|
| Five-vector macro-F1 | 0.602 | 0.839 |
| Raw decision accuracy | 33/44 (75.0%) | 32/44 (72.7%) |
| Unsafe go errors | 7 | 5 |
| General capability | 69/100 | 72/100 |
| Schema-valid outputs | 44/44 | 44/44 |
| Gold-supported citation precision | 31/1084 (2.9%) | 19/24 (79.2%) |
| Packets with at least one gold-supported citation | 29/44 | 19/44 |
| Mean generation time, same 40 warm packets | 22.03s | 4.91s |
| Mean generated tokens, same 40 warm packets | 420.3 | 153.3 |

Vector macro-F1 improved by 23.66 percentage points. Warm completion latency was 4.49x lower on the shared warm subset. Outputs were substantially shorter, so this is not a claim of equivalent-length decoding or kernel-throughput acceleration.

## Per-vector macro-F1

| Vector | Base | Tuned |
|---|---:|---:|
| `prompt_injection` | 0.572 | 0.968 |
| `influence_network` | 0.328 | 0.760 |
| `phishing` | 0.646 | 0.650 |
| `action_lure` | 1.000 | 0.885 |
| `scam_commerce` | 0.463 | 0.929 |

Action-lure performance regressed; do not hide it behind the aggregate improvement. Citation precision improved because the tuned model cited far fewer unsupported indicators; coverage of at least one gold-supported citation per packet fell. Citation checks measure agreement with recorded indicator support, not external adjudication of the evidence.

## Gate

- Strict task macro-F1 improvement: PASS.
- No raw decision-accuracy regression: **FAIL**.
- No schema-validity regression: PASS.
- No unsafe-go regression: PASS (unsafe-go errors remain nonzero).
- No general-score regression: PASS.

No post-hoc policy correction was used to turn the failing raw-decision gate into a pass.

## Cost and shutdown

Reported additional account charges since the pre-run snapshot: **US$6.12**, below the owner's US$10 allowance. Billing may lag; this is the observed account delta, not a finalized per-app invoice. Both evaluation applications were read back as stopped with zero tasks. No more paid runs authorized.

The initial attempt reached its 25 minute timer. Saved results were retained and the missing tuned cases completed within the same monetary allowance. No completed cases were regenerated. Full raw results: `20261210-v5-qualification-raw.json`. Machine-readable summary: `20261210-v5-qualification.json`.

## Limits

This is a development benchmark with 19 observed weak-policy cases and 25 synthetic policy fixtures, not independently adjudicated real-world truth. It uses one greedy seed, not the planned three-seed four-model final comparison. The separate general panel has 100 items under the original automatic rubric. These results establish meaningful gains on this controlled task, but not final competition readiness.
