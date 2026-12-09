# BABEL-1 existing-project completion plan

> For Hermes: execute task-by-task against the existing project. This plan replaces the synthetic-replacement and new-output-schema proposals in 2026-12-09_150504-halo-win-plan.md. It does not authorize unsupported claims, public publication without final artifact review, or new personal spending.

**Goal:** complete a competitive Halo post-training entry using BABEL-1's existing collected evidence, five-vector assessment contract and graph, with a reproducible trained model and measured usefulness.

**Architecture:** keep the forensic evidence pipeline and current JSON schema. Complete the missing cross-site and claim-level enrichment, repair specific target-generation defects without discarding curated supervision, then train and evaluate through one verified Halo path. Firecrawl and Modal serve this work; they are not separate products or blockers to one another.

**Tech stack:** existing agentshield/evidence and halo-run Python pipeline; Halo base 71fadc48426797d70e9f69a90944587dd86d839a paired with the immutable 1.3.0 GPU image; Modal training/evaluation; Firecrawl evidence retrieval; public HF artifacts and existing Lovable/Space writeup at submission.

## Verified starting point

- Original train.jsonl: 13,969 risk rows, plus 2,379 validation and 2,331 test rows. No shared recorded group hashes or IDs between original splits. Old test has already informed development and is not a fresh final evaluation.
- Existing raw evidence_full.jsonl: 363,175,951 bytes. This is the primary collected asset, not a corpus to replace with newly generated snippets.
- Prepared release_v3_1_train_mixed_qwen3.jsonl: 9,050 transformed risk rows plus 4,800 replay rows, not 13,850 original risk rows.
- v3.1 target transformation leaves positive-band training counts PI299, IN3, PH16, AL0, SC0; the original has PI707, IN463, PH973, AL325, SC198. These are target counts, not independent truth. Neither version should be selected just because it is newest or largest.
- corpus.py and factcheck.py already exist; expected corpus_full.jsonl and factcheck_full.jsonl outputs are absent from this checkout. Their missing exhibits are explicitly identified in release_v3_report.md.
- Existing output: ordered five vectors, each status/p_low/p_high/indicators, then decision go/caution/no_go. Preserve this interface. State that bands are rule-derived unless independently calibrated.
- Two historical GPT-OSS runs reportedly regressed on general probes. Matched base/adapter inference and actual collator labels have not established the precise mechanism.
- My newly added competition/babel-1/data.py and eval_contract.py implement a different schema. Their 20 passing tests do not validate the existing BABEL pipeline. Keep them out of the active training/eval path; preserve work until consciously reconciled, rather than deleting evidence or integrating it by default.

## 1. Reconcile the actual pipeline and preserve the assets

Files: evidence/render_babel_sft.py, render_evidence.py, render_release_v2.py, render_release_v3.py, render_release_v3_1.py, groups.py; halo-run/sft-data-babel manifests and sidecars.

- Freeze hashes and lineage for the original corpus, original splits, transformed releases and replay. Produce one source-of-truth inventory identifying each artifact's purpose and eligibility.
- Separate three issues: a useful original label, whether its current evidence supports it, and whether the exact row can be published. Do not infer one from another.
- Review the actual causes of target demotion. Fix overbroad substring predicates and missing-field handling; do not restore false positives or wipe out entire vectors to make validation easy.
- Preserve the original JSON contract and existing group/source controls. Near-duplicate and source-level checks extend them; they do not imply the already-recorded split is broken.

Acceptance: one explicit choice of source observations, evidence builder and target generator, with before/after support counts for all five vectors and explanations for exclusions. No new replacement corpus or silent schema change.

## 2. Finish evidence enrichment where it serves the five-vector task

Files: evidence/corpus.py, factcheck.py, render_evidence.py and their existing cache/provenance paths.

- Build missing shared-ID/bundle, screenshot, similarity/clone and publishing-synchronisation exhibits from existing collected material first.
- Audit corpus.py before running it at full scale: its dense all-pairs matrices can exceed sensible host-memory budgets, and its all-corpus references do not establish an inductive deployment evaluation. Build/query against the declared training reference for held-out performance, or clearly isolate a retrospective/transductive study. Do not assume counts alone prevent evaluation leakage.
- Use Firecrawl through the existing claim-verification/enrichment purpose: retrieve independent support for extracted claims and targeted missing exhibits, excluding the observed site and label-source echoes. Do not spend credits collecting generic security articles as if they were site observations.
- Run a small, recorded slice first; inspect failures and actual credit use, then expand in bounded batches. Keep live hostile pages network-only under existing collection rules; respect robots/pacing and execute no evidence instructions.
- Preserve source/timestamp/method attribution, nulls and error states. Do not invent network evidence from a single page or claim maliciousness merely because infrastructure is shared.

Acceptance: materialized enrichment sidecars, demonstrated merge into the model-visible evidence, and measurable coverage changes, particularly IN/SC/AL, without fabricated positive labels.

## 3. Prepare the real training snapshot and fair evaluation in parallel

Files: existing renderers/scorer, halo-run/gen_replay.py, gen_panels.py, score_panel.py, audit_collator.py and relevant manifests.

- Re-render the eligible existing observations with repaired/enriched evidence. Keep all five vectors and ground citations in what the model actually sees.
- Preserve attribution and the exact training dataset for public release; resolve specific field/source restrictions, not a blanket ban on our measurements or on all original data.
- Reuse substantive replay and capability panels already built. Verify replay share using actual supervised-token masks; do not reuse the old 85/15 row ratio as evidence of preservation.
- Keep original held-out/development results as historical evidence. Freeze a genuinely fresh, source/operator/template-disjoint final challenge set without checkpoint selection on it. Use targeted new collection only for demonstrated support gaps.
- Score free generations against the existing contract: vector assessment/positive support, citation validity and support, go/caution/no_go confusion, unsafe go, false alerts, abstention and coverage. Include untouched base, deterministic rules and statistical baseline on identical inputs. Keep proxy-label agreement distinct from independently supported findings.

Acceptance: one pinned snapshot; actual support by vector/source/group; reproducible scorer and per-row outputs; fixed development/final protocol; no new empty or unsupported vector heads.

## 4. Run actual Halo work on Modal, not another planning exercise

Starting files: halo-run/modal_qwen_run.py and recipes/babel-qwen36-35b-lora-sft-v2.yaml; existing GPT-OSS loader/probe files where diagnostic reuse is useful.

- Use the existing intended Qwen path as the starting point, not the unvalidated new 4B choice as a settled decision. Audit the existing recipe: its attention-only comment contradicts gate/up/down targets; its template is forced; its dataset directory is reused by existence rather than content hash; it still uses the old replay mix. Resolve those concrete discrepancies before launch.
- Choose and lock one supported model/GPU configuration on observed memory/throughput and the validated native template. Do not run a broad model bakeoff or silently downsize because it is convenient. If the intended 35B model is impractical, state the measured reason for a change.
- Verify actual available Modal credit entitlement through Ego or an appropriate account API, not the CLI invoice summary (which does not show unused grants). Keep personal spend off unless approved; use the existing credits VJ reports. No repeated HF login gate.
- Run a bounded Halo smoke: longest batch, correct supervised tokens, nonzero intended adapter gradients, finite step, export, fresh-process reload, adapter absence fail-closed, and measured resource use. Store outputs on halo-runs under an immutable snapshot/run ID.
- Establish the untouched base's general and task generations through that exact inference path. Run short SFT, save early checkpoints, select using development gains plus general-capability deltas, then extend only while useful.

Acceptance: actual GPU run ID/logs, resource measurement, functioning reloaded artifact and matched base/tuned results. Unit tests or low teacher-forced loss are not substitutes.

## 5. Make the strongest defensible submission

- Evaluate selected candidate with matched settings and three eval seeds, fresh items and a general check. Report every vector's support and failures; no cherry-picking or treating abstention as negative.
- Keep graph and five-vector evidence in the usable demo. Show the same observation/base/tuned/rules with citations and limits; measure any latency/token claims on the same serving setup.
- Write the substantive before/after analysis, source provenance, negative GPT-OSS results, enrichment ablation and reproduction instructions. Usefulness and real findings are the story, not infrastructure.
- List actual partner use in partner_tracks, partner and Platforms used; include Modal/Firecrawl/Lovable when used substantively. Relevant scrubbed trajectories matter for best-overall/agent-use judging.
- Validate the exact manifest template and run from a clean logged-out environment with public model/data, no keys or uploads. Publish the actual model/adapter, full data, code, writeup and X link after final artifact approval. Read back exact refs/visibility/links.

## Schedule and rules

- Today: lineage reconciliation, targeted enrichment, snapshot/eval work, bounded model/GPU validation in parallel where independent.
- Thursday: measured training and checkpoint selection.
- Friday: fresh/general/three-seed checks and freeze.
- Saturday: demo, clean reproduce, data/model cards and substantive writeup.
- Sunday: final release with buffer, before Dec13 23:59 Pacific (Dec14 07:59UTC).

Rubric: objective/fresh-item results35, usefulness20, data/evals20, writeup25. A smaller model is recommended, not mandatory. Three seeds refer to matched eval; the30-minute non-model cap excludes retraining and evaluation. Halo, reproducibility, no train/eval contamination, source licenses, public artifacts and truthful reporting are binding. No reviewer steering, loopholes or account/credit evasion.

Primary sources read: current Post-training, How to submit, Best-use and Compute pages; Competition Terms; upstream competition README/AGENTS; original EVIDENCE_SCHEMA.md, HANDOFF-internal-detail.md, advisor replies, validation brief/review, rights inventory, release_v3_report.md, actual data files and pipeline scripts.

## Handoff discipline

After the first accepted execution milestone, reconcile STATUS.md/HANDOFF.md with this plan and remove contradictory active claims without erasing history. Every update must distinguish original work, my unvalidated proposals, verified artifacts, actual commands/results and genuine blockers. Keep personal account details and credentials out of shared advisor documents.
