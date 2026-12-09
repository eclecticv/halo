# Submission

<!-- PRIVATE WORKING DRAFT on the babel-1 branch. Every TBD is filled by the final_review commit.
     One page at most at final. -->

## Track

- Track: ft-hf
- Model: TBD <!-- dense Qwen, exact Hub ID fixed by the funded-GPU gate; the same value as extra.model -->
- Best-use tracks: none yet
- Team lead: @eclecticv
- Branch of the public fork that holds the final code: babel-1

## What changed and why

BABEL-1 turns one inert URL evidence file into a fixed-schema forensic risk assessment for AI agents: per vector (prompt_injection, influence_network, phishing, action_lure, scam_commerce) an assessed/not_assessed status, a probability range, cited indicator ids, and one go/caution/no_go decision. We post-train a dense Qwen with Halo LoRA SFT on 18,679 rows rendered from a 16,326-site evidence collection (rule- and curated-list-derived labels) mixed with a general-capability replay set sized by supervised tokens, not rows. Two earlier gpt-oss-20b fine-tunes converged on the task but destroyed general ability; they are recorded as negative results and drove the base-model and data redesign recorded in competition/babel-1/PLAN.md.

## Result

TBD with the final_review commit. Reported as: untouched base vs tuned on one download-only eval command, 3 seeds, plus the paired general-capability delta. No number appears here that the manifest does not hold.

## How to reproduce

```bash
# TBD: the one command from run.command in submission.yaml
```

GPUs: 1. GPU type and minutes: measured at the smoke run, recorded in the manifest.

## What it builds on

nothing

## Limits

TBD with the final numbers. Standing limits: labels derive from deterministic collectors, rules and curated lists, not human ground truth; the calibration pass sampled 684 items with many nulls; probability ranges are rule-derived risk bands, not calibrated probabilities; abstention means insufficient evidence, never clean.

## Acknowledgment

- Rules read and accepted by: @eclecticv, 2026-12-08
