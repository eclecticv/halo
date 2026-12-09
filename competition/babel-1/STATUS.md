# BABEL-1 execution status

## Active direction

Complete the existing five-vector forensic product using its original collected evidence and output contract: `status`, `p_low`, `p_high`, indicator-ID citations, and `go/caution/no_go`. Retain the graph. The repository-local [PLAN.md](PLAN.md) is the execution plan. The earlier replacement classifier, grade/block-ID schema and unrun 4B recipe are superseded proposals, not the product.

## Execution completed on December 9

- Modal B200 / immutable `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` preflight passed: Halo imports, finite nonzero gradients and a tiny random-model optimizer step. Run: https://modal.com/apps/vj-51526/main/ap-aMM2633hMHwGXXUm9TgtLS . This was an infrastructure check, not pretrained-model training.
- Actual Halo SFT completed **8 steps** on `Qwen/Qwen3.6-35B-A3B`, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`, with attention-only rank-16 LoRA. All eight logged gradient norms were finite and nonzero. The exported checkpoint contains `adapter_model.safetensors`, tokenizer, saved chat template and trainer state.
- Training run ID: `native-attention-smoke-018dfc8dc738-164826`. Modal volume path: `halo-runs:/recovery-20261209/native-attention-smoke-018dfc8dc738-164826/adapter/checkpoint-8`. Total function elapsed: 294.593 seconds; trainer reported 133.3 seconds. Smoke only, not a quality/improvement result.
- Dataset: first 32 original training risk rows plus first 16 existing replay rows. Four original validation rows supplied as development data; original test never mounted. Train payload SHA256 `018dfc8dc7389ea88ce3abba584e3e1d59b033798e89cee62a3b9641721f35e8`.
- Native non-thinking render passed generation-prefix and target-span checks on all 48 rows. Maximum length: 3,258 tokens. Risk supervised tokens: 4,698; replay: 997. This small smoke does not establish the final replay balance.
- Firecrawl pilot completed for two existing original training observations using eight credits. Balance readback: 10,958 before, 10,950 after. Output: sibling `agentshield/evidence/out/factcheck_recovery_pilot.jsonl` and its manifest. These are provisional LLM-assisted claim checks, not human-verified labels; no dataset targets changed. Validate extracted claims against original wording and retained source text before promotion.
- A private training-reference evidence file has been materialized: sibling `agentshield/evidence/out/evidence_recovery_train.jsonl`, 11,602 original nonfatal training observations. It contains 7,975 observations with enough text for similarity, 6,844 screenshot hashes, 5,003 bundle-hash observations, 3,974 tracking-ID observations and 1,776 feed timestamp observations. Counts are observations, not distinct operators or positive risk labels.

## Reload verification completed

Fresh-process `modal_reload.py` completed successfully: 40 learned LoRA-B tensors are nonzero; all saved adapter tensors are finite. Base and tuned both produced `BANANA` and `Ottawa`. Both also generated parseable five-vector JSON on the same held-out development observation, with indicator citations and `decision: go`. The tuned output differs in AL citations and SC assessment; this has not been scored as an improvement. Peak allocated GPU memory was 70,794,544,128 bytes. Verified report: [results/20261209-smoke.json](results/20261209-smoke.json). No capability-retention or quality claim follows from these smoke cases. Reload app: https://modal.com/apps/vj-51526/main/ap-5Rs2dXJWPJt9PbaHjWM2J7 .

## Review status

The configured OpenCode reviewer failed before inspecting code because its key expired. Authenticated Codex CLI completed the replacement review. Its concrete run-selection issue in `modal_template_audit.py` was fixed with an explicit run ID; the corrected CPU audit passed all 48 training rows with zero prefix mismatches. Its deadline warning used stale local rules: fetched upstream commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` explicitly confirms December 13, 23:59 Pacific. Evidence is in [results/20261209-review-resolution.json](results/20261209-review-resolution.json). Independent follow-up review approved those fixes with no remaining findings. The subsequent corpus review found response-order assignment could misassociate vectors. That issue was reproduced in a reversed-response regression and fixed using response indices, with malformed/duplicate/missing indices rejected before cache writes. The follow-up Codex review approved the repair with no findings. All three embedding regressions passed inside the pinned Halo image with the two pipeline dependencies added, and Ruff passed on the six execution runners. Proof: [results/20261209-quality.json](results/20261209-quality.json).

## Running jobs

1. Indexed corpus enrichment: `modal_corpus.py::main`; local process `proc_f2b87a3f58e4`, log `.scratch/halo-recovery-20261209/corpus-indexed-launch.log`. The prior non-index-validated run was deliberately stopped after review. The new run uses the versioned project-local pipeline, token-aware 8,192-token clipping, at most 32 inputs per request, explicit response-index validation and the separate `emb_indexed_tokens_v1` cache namespace. Old cache files are preserved but not promoted as verified evidence. Outputs are isolated under `halo-runs:/recovery-20261209/corpus-training-reference-indexed-v1/`. Shared infrastructure, screenshot neighbours, lexical/semantic similarity, clone counts and publishing synchronisation still use the original feature algorithm, on original training observations only. Validation and test are excluded. CPU cap: 30 minutes, 64 GiB, one container. Completion, merging and downstream target changes have not been claimed.

Background completion notifications carry results. Retrieve exact run logs before updating these statuses. A submitted job is not a completed artifact.

## Commands and artifacts

From the Halo checkout:

```sh
modal run competition/babel-1/modal_preflight.py
modal run competition/babel-1/modal_halo_smoke.py
modal run competition/babel-1/modal_reload.py --run-id native-attention-smoke-018dfc8dc738-164826
modal run competition/babel-1/modal_corpus.py::main
```

The current runners use sibling private source/data paths and are execution tools, not yet the final clean-checkout reproduce command. Data/model publication and final one-command reproduction remain outstanding.

Local raw execution reports: sibling `.scratch/halo-recovery-20261209/gpu-preflight.json`, `halo-smoke-result.json`, `halo-smoke-launch-2.log`, `reload-launch.log`, `corpus-indexed-launch.log`. Durable GPU outputs are under the run ID on `halo-runs`.

## Failures resolved or scoped

- First GPU preflight returned a Torch-owned value the local SDK could not deserialize without Torch. Remote result serialization was changed to JSON and the complete preflight reran successfully.
- Modal imports runner modules under `/root`, not their original repository path. Local-only project-root resolution now uses `modal.is_local()` in the training runner.
- Transformers 5.24's tokenized template return was not a plain token-ID list. The original smoke assertion compared the wrong objects; explicit render-then-tokenize fixed the audit. A separate CPU native-template inspection confirmed non-thinking prompt parity. Do not report this harness bug as a diagnosed historical model failure.
- Halo correctly rejected inherited `num_eval_examples` with generation evaluation disabled. Removed the unused field; actual SFT then completed.
- The first corpus launcher declared a secret only locally, causing a Modal dependency-count mismatch at remote startup. Stopped that app and made the dependency declaration consistent; the replacement app is running. No embedding output from the failed launch is claimed.
- The second corpus run failed after progress: a 6,000-character non-Latin input exceeded the API's 8,192-token limit. A Modal probe reproduced HTTP 400 at input 70 in the first uncached batch; the same actual observation returned HTTP 200 after token-aware clipping. Regression coverage was red on the old request limits and green after clipping and 32-input batching. `test_embedding_limits.py` now exercises the versioned project-local `evidence/corpus.py`. That code plus its minimal existing dependencies are captured under this competition directory; raw data remains private. That third run was subsequently stopped when the response-index issue was found; the isolated indexed run replaces it. The current manifest explicitly records the transport corrections and cache namespace.
- The prior Qwen log ends in initial evaluation over 2,160 packed examples before training. This establishes where that log stopped, not the cause of the stop. The bounded new smoke omits startup evaluation; final matched evaluation remains required.

## Original assets and pending work

- Original risk rows: train 13,969; validation 2,379; test 2,331. No shared recorded group hashes or IDs found between split pairs. Source/domain/near-duplicate analysis still matters.
- Prepared Qwen v3.1 mixed file: 9,050 transformed risk rows plus 4,800 replay. It is not the original 13,969-row training set.
- Positive-band target collapse original to v3.1: PI 707→299, IN 463→3, PH 973→16, AL 325→0, SC 198→0. These are target counts, not validated real-world findings. Enrich support and repair specific target-generation defects rather than blindly restoring or removing labels.
- Next execution milestones: retrieve and validate full corpus enrichment; merge supported exhibits through the existing renderers; establish the actual full-data collator/token replay balance; run matched task/general baselines and development-led training. Then fresh three-seed evaluation, graph demo and public artifacts.
- New `data.py`/`eval_contract.py` helpers have 20 passing tests but implement a superseded schema and are excluded from the active path. Their tests do not validate original BABEL training or quality.
- The two graph-opt-in tests in sibling flag-bench were last failing; production graph behavior was not changed. Preserve graph functionality, do not silently remove it.

## Competition and release

- Track `ft-hf`; acknowledgment already recorded for @eclecticv on December 8. Do not ask again.
- Deadline December 13, 2026, 23:59 Pacific = December 14, 07:59 UTC. Results 35, usefulness 20, data/evals 20, writeup 25. Three matched evaluation seeds; fresh-item, contamination and general-capability checks. Small model recommended, not mandatory. Retraining/evaluation excluded from the 30-minute non-model overhead cap.
- Base `71fadc48426797d70e9f69a90944587dd86d839a` remains paired with Halo 1.3.0 image. Upstream 1.3.1 requires a matching code/image change; no merge performed. Current upstream rules explicitly accept the earlier pairing and extended deadline.
- Private origin verified `eclecticv/halo-private`; `halo` remote is `whitecircle/halo`; public fork exists separately. No public push, HF publication, X post or final release has occurred. `final_review` remains false and comparative result fields stay empty.
- User explicitly directed use of existing credits and execution. Modal and Firecrawl access are operational; HF login is not a prerequisite. Unused Modal grant balance is not exposed by checked CLI billing summaries. No billing setting was changed or personal-spend ceiling invented.
- Canonical plan/status are inside `halo/competition/babel-1/`. Earlier detailed plans outside the checkout are superseded references, not a separate active plan.
