# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.6-35B-A3B
- Best-use tracks: baseten, lovable
- Team lead: @eclecticv
- Branch of the public fork that holds the final code: babel-1

## What changed and why

BABEL-1 is a LoRA adapter, trained with Halo 1.3.0 SFT on Qwen3.6-35B-A3B, that reads a collected evidence packet for one web page and returns five risk vectors (prompt injection, influence network, phishing, action lure, scam commerce) with cited indicator IDs and a go/caution/no_go decision. Browser agents need this call before they act on a page, and general models answer it with long, uncited text that misses the vector structure. Training data, the replay generator and the recipe live in `competition/babel-1/`; the model, data and eval bundle are on Hugging Face (`andorlabs/babel-1-v5`, `andorlabs/babel-1-data`, `andorlabs/babel-1-v5-job`).

## Result

Five-vector macro-F1 on `challenge_v1`, 33 packets frozen before any model output: base 0.414, BABEL-1 0.791 (mean of 3 seeds, 42/43/44). One H200, BF16, SDPA, greedy decoding, 768-token cap, base and tuned in the same job on the same packets and scorer. Paired bootstrap of tuned minus base: +0.377, 95% interval +0.294 to +0.430.

- macro-F1 per seed: 42: 0.422 → 0.791, 43: 0.411 → 0.791, 44: 0.409 → 0.791
- decision accuracy, 99 generations: 0.737 → 0.747
- unsafe go calls, 99 generations: 13 → 12
- macro-F1, observed cohort: 0.162 → 0.574; controlled cohort: 0.479 → 0.511
- supported-citation rate: 0.424 → 0.182 (a regression)
- development set macro-F1, 44 packets, seed 42: 0.602 → 0.839
- general capability, 100 prompts correct: 69 → 72

## How to reproduce

```bash
bash competition/babel-1/hf-job/evaluate.sh
```

One H200 on HF Jobs, measured at 61 minutes for base and tuned over 3 seeds. Training: `python scripts/training/sft.py competition/babel-1/recipe.yaml` in the Halo 1.3.0 Blackwell image on one B200.

## What it builds on

Qwen/Qwen3.6-35B-A3B; the third-party datasets and their licenses are tabled on the `andorlabs/babel-1-data` card. OpenAI models were used for project management and inference.

## Limits

Gold labels come from the same evidence policy as the training targets, so the score measures learning that policy, not real-world fraud accuracy. Decisions barely moved, and all 12 tuned unsafe-go calls are four suggestive cue packets missed in every seed. The model cites fewer supported indicators than the base. The observed cohort has no influence-network, action-lure or scam-commerce positives.

## Acknowledgment

- Rules read and accepted by: @eclecticv, 2026-12-08
