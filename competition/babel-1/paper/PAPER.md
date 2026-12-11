# BABEL-1: Evidence-Grounded Web-Risk Triage for AI Agents

**Technical review draft · 10 December 2026**

**And/or Labs · Team lead: @eclecticv**

**Evaluation model:** Qwen/Qwen3.6-35B-A3B, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`

**Training framework:** Halo 1.3.0 · B200 · BF16 · attention-only LoRA

> **Review status.** This preliminary study reports a completed development comparison and a failed predeclared release gate. Fresh independent real-world accuracy and the final peer-model comparison have not been established.

## Abstract

BABEL-1 is a five-vector triage system for evidence collected from web pages that an AI agent may encounter while acting for a user. It assesses prompt injection, influence-network signals, phishing, action lures, and scam commerce. Its response has a fixed five-vector contract, cites visible indicator IDs, records unassessed vectors explicitly, and derives a `go`, `caution`, or `no_go` action from rule-based risk bands. The intended use is evidence-grounded triage, not autonomous browsing or a declaration that a site is malicious.

This review examines an attention-only LoRA fine-tune of Qwen3.6-35B-A3B. The v5 adapter completed a 200-step Halo run and was compared with its untouched base on the same 44-case development policy panel and a separate 100-question general panel. Five-vector macro-F1 rose from 0.6018974501 to 0.8385340617. However, raw action accuracy fell from 33/44 to 32/44, which fails the predeclared no-regression gate. Unsafe `go` errors fell from seven to five, the general panel rose from 69/100 to 72/100, and gold-supported citation precision rose from 31/1084 to 19/24. Citation coverage fell from 29/44 to 19/44 packets. The action-lure vector regressed. These are development policy-agreement results, not independent evidence of real-world detection quality or value beyond the rule engine that generated the policy labels.

## 1. Problem and output contract

Agents increasingly read pages that combine useful content with instructions, sign-in forms, payment requests, downloads, and other actions. A risk layer should give an agent a traceable summary of collected evidence and flag uncertainty. Missing collection must not be presented as evidence that a page is safe.

BABEL-1 consumes an already-collected evidence packet. It does not fetch arbitrary URLs, execute page instructions, prove intent, or replace a security analyst. Its output preserves the same five-vector order in every response:

| Vector | Question asked of the collected packet |
|---|---|
| `prompt_injection` | Does page content attempt to direct an AI reader beyond the user's request, including hidden or exfiltrating instructions? |
| `influence_network` | Are there signals consistent with coordinated republication or narrative pushing? |
| `phishing` | Does the page impersonate a brand or solicit credentials, payment, codes, OAuth consent, or wallet access? |
| `action_lure` | Does the page encourage pasting commands, running code, or downloading a payload? |
| `scam_commerce` | Does a storefront show signals consistent with taking payment or data without delivery? |

Each vector has an assessed or `not_assessed` status, a heuristic risk interval, and zero or more citations to visible indicator IDs. Unassessed vectors have null bounds. The action policy returns `no_go` when any assessed lower bound is at least 0.70; otherwise it returns `caution` when an upper bound is at least 0.50 or any vector is unassessed; otherwise it returns `go`. These bands are policy outputs, not calibrated probabilities. `go` does not guarantee safety.

The output contract improves operational traceability only when citations are useful and supported. A syntactically valid indicator ID is not proof that the evidence supports the associated risk. This distinction is central to interpreting the measured citation results below.

## 2. Evidence and label construction

### 2.1 Original observations and packet rendering

The training reference corpus contains 11,602 collected observations. That is an observation count, not a count of distinct operators, confirmed positives, or independent evaluation cases. Source identity, operator group, label, and split metadata are excluded from model-visible prompts. The renderer distinguishes an exhibit that was not collected from an exhibit that was collected and found empty.

The packet vocabulary includes stable indicators PI1–PI8, IN1–IN8, PH1–PH9, AL1–AL6, and SC1–SC9, plus declared-versus-observed checks for advertising, consent, privacy disclosure, and fingerprinting. The renderer keeps source and split fields out of the prompt and presents available evidence with collector annotations. The output is therefore conditional on the packet that was collected; this review does not measure collection recall or the quality of every upstream sensor.

The original collector records and source URLs remain in private operational storage. The reviewed artifacts do not include a public source manifest with redistribution terms. The corpus cannot be reproduced from this paper's counts and hashes. Publication requires a source-by-source account of what can be released and what access or licensing limits apply.

### 2.2 Evidence graph

Corpus enrichment adds links to training-reference observations that share tracking identifiers, IPs, certificate pairs, or first-party bundle hashes. Keys present across more than 30 registrable domains are suppressed as likely platform noise. Other features include screenshot neighbors at perceptual-hash distance at most six, character n-gram TF-IDF similarity, multilingual semantic similarity, and cross-site publishing in shared two-minute bins. Semantic embeddings used OpenAI `text-embedding-3-small`; normalized cosine similarity of at least 0.92 contributes clone-neighbor counts.

These relations are evidence graph edges, not verified malicious-actor links. A shared host, page template, or publication time may have benign explanations. Neighbors contribute counts and cluster sizes, never neighbor labels. The training-reference enrichment recorded 7,975 records with enough text for similarity, 4,331 with cross-site links, 1,382 with screenshot-neighbor counts, 911 with synchronized-publishing counts, and 274 with clone-neighbor counts. Rendered evidence changed for 9,429 observations. These counts describe processing outputs; they do not imply that the linked records are harmful or that enrichment improved prediction.

### 2.3 Policy-derived targets

Targets were generated from evidence predicates and source-policy rules. They represent agreement with that policy. They are not labels independently adjudicated by security analysts, affected users, or legal outcomes. In particular, a corpus relation alone cannot establish fraud or coordination. The predicate audit found one earlier scope defect: semantic-clone membership could support scam-commerce risk without a confirmed storefront. Of 230 rows triggering that predicate in the diagnostic subset, 214 were explicitly non-storefronts. The v5 target builder demoted that predicate to context unless storefront evidence was present and required each target citation to map to a displayed indicator.

That repair narrows a known labeling error. It does not validate the remaining rules. The qualification panel's gold labels still come from a policy system that is closely related to the behaviors the fine-tune learns. A model can improve agreement with these labels without improving on the policy engine, and this comparison has no independent evidence capable of separating those explanations. We therefore make no claim that training adds value beyond the rule engine.

The training snapshot includes disclosed synthetic action-lure examples. Synthetic fixtures help cover specified patterns, but do not represent the prevalence or diversity of real attacks. The reported qualification sample contains 25 synthetic cases and has only two positive action-lure cases. Results for that vector are correspondingly unstable.

## 3. Training record

The prepared v5 snapshot is `4f53b6bca27940b0` (`visible-storefront-v5`). It contains 17,805 training rows: 10,994 retained risk rows and 6,811 selected general-replay rows. The preparation audit records 537,934 supervised replay tokens, or 25.0015% of the selected snapshot's total supervised tokens. This is a snapshot mixture measurement, not proof that the executed 200-step sample consumed exactly that proportion. The 44-case qualification panel is separate from training; the prepared record explicitly marks development rows as not the final benchmark.

Training used Halo SFT with Qwen/Qwen3.6-35B-A3B at the pinned revision above. The intervention was attention-only LoRA, rank 16 and alpha 32, on q/k/v/o projections, with a 4,096-token sequence limit. It ran for 200 steps on one B200 using BF16 and FlashAttention 2. The native training record reports exit code zero and 200 logged steps. The exported checkpoint's `trainer_state.json` reports global step 200 and max steps 200. Training completion establishes that the run produced a checkpoint; it is not itself evidence of task quality.

The intervention trained 3,440,640 adapter parameters, about 0.0098% of the 35,107,181,936 loaded base parameters measured during inference. The recorded training execution took 335.425 seconds; this excludes corpus collection, preparation, provisioning and evaluation. The exported trainer state reports approximately 0.091 epoch, so the prepared pool must not be described as a completed full-data pass.

No separate validation set drove checkpoint selection in this run. The qualification panel was used after training for development measurement. The records identify the exported v5 checkpoint, but the public paper build does not package private inputs or the checkpoint. A clean reproduction recipe, releasable training data, data-source rights, and a public checkpoint remain release requirements.

## 4. Evaluation design

### 4.1 Matched development comparison

The qualification record compares the untouched Qwen3.6-35B-A3B base and the trained adapter on the same 44 evidence packets and 100 general questions. The report records matching packet IDs and input hashes, matching general-question IDs, the pinned model revision, native nonthinking template, greedy decoding, and seed 42. The run used B200, BF16, and FlashAttention 2. There was one seed. The panel was assembled for development policy agreement: 19 observed weak-policy cases and 25 synthetic cases. It is not a fresh independent real-world sample, and its outputs must not be described as fraud-detection accuracy on the web.

The predeclared gate required improvement in task macro-F1 with no regression in raw action accuracy, schema validity, unsafe-go errors, or general score. The panel and criteria were fixed before scoring. The decision-accuracy component failed. The checkpoint is therefore not qualified under the stated gate; no post-hoc change to the decision rule is applied here.

### 4.2 Metric definitions

Five-vector macro-F1 is the unweighted mean across the vector classification tasks as implemented by the scorer. Raw decision accuracy counts exact `go`, `caution`, or `no_go` agreement with policy-derived gold. Unsafe-go errors count cases where the system returns `go` against policy gold requiring a more cautious action. Schema validity counts outputs that parse against the expected response structure.

Citation syntax validity asks whether cited IDs satisfy the scorer's format and membership rules. Gold-supported citation precision is the fraction of cited indicators supported by recorded gold evidence. Packet coverage is the count of packets containing at least one gold-supported citation. These citation measures are based on the same policy-derived target, not independent evidence review. The general score is correct answers on the fixed 100-question panel under its existing automatic rubric; it is not a broad capability assessment.

### 4.3 Timing

The report provides a paired warm comparison on 40 packets. It excludes cold starts and compares completions with very different lengths: 420.3 mean output tokens for base and 153.3 for tuned. Consequently, the lower completion time cannot be interpreted as equivalent-length latency, tokens-per-second improvement, or hardware throughput acceleration. No such performance claim is made.

### 4.4 Known failure analysis

A CPU-only audit examined the five tuned unsafe-go cases without changing the gate. Each had visible policy cues but the tuned answer returned the same all-negative, no-citation pattern. Recomputing the action from the model's predicted bands did not resolve these misses, and the audit found no contradiction between the band output and the existing action rule. The audit authors identify undercoverage or a learned low-risk default as hypotheses, not proven causes. The fixtures must not be added to training and then reused as evidence of success; a next measurement needs separately collected examples and a new blind panel.

## 5. Results

<!-- RESULTS:START -->

| Measure | Untouched base | Trained v5 |
|---|---:|---:|
| Five-vector macro-F1 | 0.6018974501 | 0.8385340617 |
| Raw decision accuracy | 33/44 (75.0%) | 32/44 (72.7%) |
| Unsafe `go` errors | 7 | 5 |
| General-policy score | 69/100 | 72/100 |
| Schema-valid outputs | 44/44 | 44/44 |
| Gold-supported citation precision | 31/1084 (2.9%) | 19/24 (79.2%) |
| Packets with a supported citation | 29/44 | 19/44 |
| Mean tokens on shared warm packets | 420.3 | 153.3 |
| Mean generation time on shared warm packets | 22.03 s | 4.91 s |

**Verdict: NOT QUALIFIED.** The predeclared no-regression gate requires raw decision accuracy not to fall. It fell from 33/44 to 32/44, so this checkpoint fails that gate despite the macro-F1 increase. No post-hoc policy correction changes the result.

The panel is development policy agreement: 19 observed weak-policy cases plus 25 synthetic fixtures. It is not fresh independent real-world accuracy. The policy-derived gold labels are a distillation target; these measurements do not show value beyond the rule engine that produced those labels.

The tuned system cited fewer indicators. Gold-supported citation precision rose from 31/1084 to 19/24, while packet coverage fell from 29/44 to 19/44. Support means agreement with recorded indicator support, not independent verification of a claim or source.

The separate CPU-only failure audit found five tuned unsafe-go cases with visible policy cues and the same all-negative, no-citation output. It found no contradiction between the existing predicted bands and the decision rule. This is an exploratory failure analysis, not a gate change or a validated causal explanation.

On the same 40 warm packets, the shorter tuned answers averaged 153.3 tokens versus 420.3 for base. The observed completion-time reduction therefore cannot be called equivalent-length latency improvement or hardware throughput acceleration. The paired sample also excludes cold starts.

Per-vector macro-F1 is shown below. Action-lure regressed. Small support, especially two positive action-lure examples, makes these vector estimates fragile.

| Vector | Base macro-F1 | Trained v5 macro-F1 |
|---|---:|---:|
| Prompt injection | 0.5721 | 0.9681 |
| Influence network | 0.3280 | 0.7601 |
| Phishing | 0.6461 | 0.6504 |
| Action lure | 1.0000 | 0.8848 |
| Scam commerce | 0.4632 | 0.9292 |

<!-- RESULTS:END -->

The primary result is mixed and fails the declared gate. Macro-F1 improves substantially, but the one-case drop in exact action accuracy is enough to fail the no-regression requirement. The 44-case panel is too small and too policy-dependent to support a deployment claim. The increase on the general panel is encouraging only as a bounded check under that panel's rubric.

The per-vector table shows the largest gains on prompt injection, influence-network status, and scam commerce, a small change on phishing, and a regression on action lure. Its denominator has only two positive examples, so a single case can materially change the result.

Citation precision increased as the adapter reduced the number of citations and more often selected citations supported by the recorded policy target. Yet the count of packets with any supported citation fell by ten. Precision without coverage gives an incomplete account of citation behavior. A citation's agreement with weak-policy gold does not establish that the cited exhibit supports a real-world risk judgment.

## 6. Limitations and release blockers

The largest limitation is target validity. Labels are policy-derived, and the trained model is evaluated against related policy-derived gold. This is a distillation-agreement measurement. Without independently adjudicated cases, the study cannot establish accuracy on actual malicious or benign sites, calibration, causal reasoning, or improvement over the rule engine itself.

Other limitations are substantial:

- The development panel has 44 cases, one seed, a 19 observed and 25 synthetic composition, and small positive support in several vectors.
- The raw action gate failed. Unsafe-go errors remain nonzero, and the action-lure vector regressed.
- Citation precision improved while coverage fell. Citation support is policy agreement, not independent factual verification.
- The failure audit is exploratory. It does not prove why the five unsafe-go cases occurred.
- Shorter completions confound the warm latency comparison. No throughput claim is supported.
- The 100-item general panel is narrow and uses its existing rubric. It cannot establish broad capability preservation.
- Original observation sources, release rights, and a public data manifest are unresolved. Hashes identify private artifacts but do not make them accessible or reproducible.
- The final peer-model comparison, repeated-seed evaluation, fresh independent cases, clean-checkout scoring command, public checkpoint and public writeup are not complete.

The next quality study should freeze a new panel collected independently of the training policy, have domain experts adjudicate evidence and decisions, separate operators and near-duplicate families across splits, and report per-vector support and uncertainty. It should compare base and trained systems against the rule engine under the same inputs, with all thresholds fixed in advance. Until then, the correct description is development policy agreement with a failed qualification gate.

## 7. Reproduction and provenance

The source result is `results/20261210-v5-qualification.json`; the human-readable companion is `results/20261210-v5-qualification.md`. The failure analysis is `results/20261210-v5-failure-audit.json`. The build validates the development panel's case counts, composition, seed, metric relationships, citation counts, paired timing disclosure, and failed gate before rendering. It also validates the native prepared snapshot, successful 200-step run record, and exported trainer state. The older four-model final-results importer remains available as a separate path and is not used to render these development results.

The native run evidence resides outside the paper directory in the recovery scratch area. The prepared snapshot, training execution summary, and exported trainer state have been checked against the reported run description. This paper does not contain private source observations, per-case predictions, or model weights. The current HTML is generated from this Markdown and those result artifacts; a printed PDF should retain the status notice and limitations.

### References

- [OWASP Top 10 for LLM Applications: Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). Risk taxonomy reference, not validation of BABEL-1.
- [Anti-Phishing Working Group reports](https://apwg.org/trendsreports/). Threat context, not a source of BABEL-1 evaluation labels.
- [Halo training framework](https://github.com/whitecircle/halo). The training run used the Halo 1.3.0 Blackwell image.
- [OpenAI Embeddings guide](https://platform.openai.com/docs/guides/embeddings). The corpus similarity pipeline used `text-embedding-3-small`.
- [Firecrawl documentation](https://docs.firecrawl.dev/). A limited claim-check pilot used its search and page retrieval APIs; those claims were not independently adjudicated or promoted to the qualification labels.
- [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). The evaluation and training base revision is `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.

**Status:** Internal expert-review draft. Not peer reviewed. No final release is qualified by the result reported here.
