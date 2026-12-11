# challenge_v1 results

Packets: 33 ({'controlled': 20, 'observed': 13}), file sha256 `27577d6cdd1447117c458b232ef6f60bed706a0327fda1e414adb7c914b18641`.
Frozen before any model output. Labels come from the same evidence policy the training targets use;
the rules baseline reproduces that policy and is the label-source ceiling, not a competitor.

| System | Kind | Gens | Macro-F1 mean (min-max over seeds) | Decision acc. | Unsafe go | Schema valid |
|---|---|---:|---|---:|---:|---:|
| BABEL-1 v5 (Qwen3.6-35B-A3B + LoRA) | native H200 | 99 | 0.791 (0.791-0.791) | 0.747 | 12 | 1.000 |
| Qwen3.6-35B-A3B base | native H200 | 99 | 0.414 (0.409-0.422) | 0.737 | 13 | 1.000 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | hosted reference | 99 | 0.304 (0.304-0.306) | 0.778 | 12 | 1.000 |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | hosted reference | 99 | 0.271 (0.271-0.271) | 0.606 | 3 | 1.000 |
| openai/gpt-oss-120b | hosted reference | 99 | 0.354 (0.346-0.363) | 0.545 | 36 | 0.990 |
| zai-org/GLM-5.4 | hosted reference | 99 | 0.385 (0.357-0.407) | 0.515 | 35 | 1.000 |
| rules (label-policy ceiling) | baseline | 33 | 1.000 | 1.000 | 0 | 1.000 |
| always caution | baseline | 33 | 0.126 | 0.606 | 0 | 1.000 |

Paired bootstrap (controlled pairs by pair_family; each observed packet alone; 23 clusters, 2000 resamples, seed 20261212): tuned minus base macro-F1 +0.377, 95% interval +0.294 to +0.430.

