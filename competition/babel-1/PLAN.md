# BABEL-1 working plan (private draft)

Owner: VJ. Manager: Astra (project manager via API). Executor: OpenCode agent.
Branch: babel-1 off competition commit 71fadc48. Track: ft-hf (dense Qwen). Track switch
verified as permitted without organizer approval; a separate private note to the organizers
covers the HF account reconciliation (two claim entries for one request, old-handle artifact).

## The product

BABEL-1 turns one inert URL evidence file into a fixed-schema forensic risk assessment for
AI agents. Per vector, an assessed/not_assessed status, a probability range, cited indicator
ids, and one decision:

- prompt_injection, influence_network, phishing, action_lure, scam_commerce -> go/caution/no_go

Ranges are rule-derived risk bands, not calibrated probabilities. Missing evidence is not a
clean result. Abstention means the file cannot speak to a vector.

## Data on hand

- 16,326 sites collected (deterministic collectors: DOM/static, registry/network, content).
  Text excerpts capped at 1500 chars or 20 percent.
- 18,679 risk rows: 13,969 train / 2,379 validation / 2,331 old test. Max reported row
  3,226 tokens (to remeasure per tokenizer).
- Labels derive from rules and curated lists (VIGINUM, CheckFirst, NewsGuard, DFRLab, ASP,
  CERT Polska and similar). A list feature can directly determine a target (for example the
  influence no-bylines indicator), so the task is evidence triage, not novel discovery.
- Calibration evidence: an independent-model pass sampled 300 items plus a 384-item sheet.
  Answered-item agreement with list/rule labels: injection 0.94 (recall 0.74, precision 1.0),
  phishing 0.84 (recall 0.16), influence 0.89 (recall 0), action_lure 0.98 (almost no
  positives found), scam_commerce 0.93 (recall 0.81, precision 0.65). Many nulls. No
  full-corpus pass was run. These are quality evidence, not ground truth; no numeric ceiling
  is inferred from them.
- Known split defect: 18,679 rows from 16,326 sites means some sites have multiple rows; the
  old test split is not group-disjoint. Demote the old test to development; seal a
  group-disjoint final split (by observation, registrable domain, mirror/network cluster)
  before any number is reported.

## Negative results (recorded, not hidden)

- Run 1 (gpt-oss-20b, rank-64 alpha-128 on all modules, embed/head/router saved, 100 percent
  risk data): task eval_loss 0.018, token accuracy 99.4 percent. General capability probe:
  0 of 12; the model emits risk JSON for everything.
- Run 2 (rank-16 alpha-32, attention only, no modules_to_save, 85/15 row mix, stopped at
  step 400 of 1000): task eval_loss 0.0197, token accuracy 99.3 percent. Capability probe:
  1 of 12 with incoherent answers.
- Verified after the fact: the saved checkpoint is the merged tuned model (41.83 GB, the
  resume adapter is saved separately), so the probes did measure the tuned weights. The
  training template renders every assistant turn with an empty analysis channel followed by
  the final answer, for risk rows and general rows alike; the 2,500 general rows carried
  roughly 0.8 percent of supervised tokens (2-6 tokens each vs 60-110 for risk answers), so
  the "15 percent mix" was 15 percent of rows and nearly nothing of gradient. The
  model-selection review had flagged the exposure before either run: a loss only on the
  final channel can erode reasoning, and we trained with no reasoning examples.
- Base model capability was never probed through the same harness; treat 0/12 and 1/12 as
  catastrophe evidence, not precise measurements.

## Current direction (gated, not launched)

- Base: a dense Qwen, exact Hub ID fixed by the funded SKU (H100 80 GB expected). Candidates
  in preference order: Qwen2.5-7B-Instruct; the documented dense Qwen3.5-9B if a support
  blocker appears; the worked Qwen3-4B recipe if only a smaller card is fundable. No MoE
  port, no third gpt-oss experiment.
- Recipe: rank-16 alpha-32, attention projections only, no modules_to_save, completions-only
  loss, max length 4096, checkpoints at 25/50/100/200 steps, then widen.
- Replay redesign: about 4,000 self-authored, programmatically checked conversations with
  60-140 supervised tokens on substantive answers, selected to 20-25 percent of measured
  supervised tokens under the collator. The toy capitals-and-arithmetic set is retired.
- Capability gates: a fixed 100-prompt development panel (no-system and neutral-system
  calls, verifiable instruction following, fresh math and string tasks, prose QA,
  extraction, small code with tests, multi-turn), a 12-item sentinel drawn from it, and a
  sealed disjoint final panel. Reject any checkpoint with a clear drop (working internal
  veto: more than 5 points on the panel), any category collapse, or recurrent degenerate
  output on ordinary prompts. Base is scored on the same pipeline before training.
- Eval: free generations, not teacher-forced tokens. Schema validity, per-vector precision
  and recall with support, decision confusion (unsafe go counted), citation validity and
  support, abstention never counted as a negative. Baselines: untouched base, rules-only,
  default predictor.
- Rights gate before anything is uploaded: per-source allowlist for redistribution, excerpts
  and list-derived features reviewed, live links and queries stripped, PII and secrets
  removed. If the real corpus does not clear, fall back to a clearly labeled original
  synthetic evidence-triage pilot with disjoint scenario families and narrow the claims.

## Compute and timeline

- Halo-legal training GPUs only: H100/H200/B200/B300/RTX 6000 PRO on x86_64 Linux. Participant
  training venues: Modal, HF Jobs, NVIDIA Brev, own hardware. Funded path: HF Jobs H100 on
  the 150 competition credits (claim submitted; grant pending batch). Zero personal-card
  spend; no payment method on the billing account.
- Gates before any pilot: funded smoke (longest-batch optimizer step, gradients, peak
  memory, private export, fresh-process reload with adapter fail-closed), collator label
  audit, untouched-base baseline.
- Hard cutoffs: a funded eligible trainer by Wed Dec 9 12:00 CST or no new training run;
  verified submission by Thu Dec 10 15:00 CST (deadline 16:59 CST, ties to earlier
  submissions, nothing pushed after the cutoff is judged on GitHub or HF).
