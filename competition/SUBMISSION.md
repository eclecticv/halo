# BABEL-1 submission draft

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.6-35B-A3B, revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7
- Team lead: @eclecticv
- Intended final public branch: babel-1; final release not yet made

## Intervention

BABEL-1 assesses prompt injection, influence networks, phishing, action lures and scam commerce from collected forensic observations. It cites indicator IDs, emits per-vector status and rule-derived risk bands, and returns `go/caution/no_go`. The original evidence corpus and graph remain the product; shared infrastructure alone does not establish malicious coordination.

The active path uses Halo attention-only LoRA SFT and existing general-capability replay. Corpus-level enrichment is being completed against original training observations only. The repository-local [plan](babel-1/PLAN.md) and [status](babel-1/STATUS.md) hold execution details.

## Result and reproduction

A bounded Halo training smoke has exported a checkpoint. It is not a comparative quality result; final measurement fields remain empty. Full-data training, matched task/general evaluation, three evaluation seeds, fresh-case checks and a clean-checkout scoring command remain outstanding. Current execution runners use private sibling paths and are not the final reproduction command.

## Reuse and limits

Third-party model/data attribution and versions must match actual use. Historical rule/list labels and renderer-fidelity checks are not independent real-world truth. LLM-assisted claim checks remain provisional until their extracted wording and retrieved evidence have been validated. No calibrated-probability, general-capability-preservation or universal-safety claim is made. Final publication includes public model/data/code/writeup and required X link after owner approval. `final_review` remains false.

## Acknowledgment

- Rules read and accepted by: @eclecticv, 2026-12-08
