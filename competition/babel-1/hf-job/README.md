# BABEL v5 Hugging Face H200 benchmark worker

This is a bounded, inference-only job for the existing 44-packet development
set. It compares the pinned v5 adapter, its base model, and two pinned native
Qwen peers. Those packets have already been used during development; this run
is not a fresh final evaluation and does not establish a three-seed result.

## Image and runtime

Use the existing Halo Hopper 1.3.0 image on an H200:

```text
public.ecr.aws/whitecircle/halo:hopper-1.3.0
manifest digest: sha256:998024239e420d8f73134fe3a427ee276b7c9dddf6098e7727aca3e8fce7e63e
```

The parent verified this immutable image from local registry metadata. Its
metadata identifies CUDA 13.2.0 and PyTorch `2.11.0a0+a6c236b`. Halo's local
`uv.lock` pins Transformers 5.24.1 and PEFT 0.22.0; the image provides Halo
1.3.0, Transformers, PEFT, PyTorch, `huggingface_hub`, and the Hopper FA2
stack, so the worker installs no packages. At startup it records the versions
actually imported. Default attention is explicit SDPA for every role. Set
`--attention-backend flash_attention_2` only when collecting the complete run
with that backend; backend results are not mixed.

Select one H200, provide the private repository token as the job secret
`HF_TOKEN`, and set a provider timeout of **100 minutes maximum**, never an
unbounded allocation. The worker's own hard deadline is 5,400 seconds.
Keep automatic recharge off and retain startup/billing margin within the
owner's final $10 prepaid ceiling. Its preflight requires at least
220 GiB free cache disk for all three BF16 model snapshots, 128 GiB available
host RAM, and 100 GiB free H200 memory before downloading model weights. Set
the job's cache/storage mount so `HF_HOME` and `/data/results` have that free
space. No quantization or weight conversion is performed.

## Frozen bundle

Pin the private model repository to a full commit SHA. It contains:

```text
runtime.json
packets.json                 # exact development_v244 packet bytes
adapter/adapter_config.json
adapter/adapter_model.safetensors
adapter/tokenizer.json
adapter/tokenizer_config.json
adapter/chat_template.jinja
code/bench_contract.py
code/hf_benchmark_job.py
general/dev.jsonl            # optional; no answer key
```

The worker refuses a different base revision, runtime identity, packet count,
tokenizer template, or adapter file. The adapter file must have SHA-256
`a9f89a52f7b0a00107b260e134cd20466bc9526d2b50fd5f784f2cc77258e39f`. The
private bundle commit SHA is also part of the run protocol and output hash.
Keep `HF_TOKEN` in the job secret store; never put it in the command or bundle.

## Job command

The job's initial command must fetch the pinned code from the same private
bundle, then execute it. This bootstrap keeps code and packets on one immutable
revision; the worker separately downloads the complete frozen bundle and later
uploads results to that same private repository.

```bash
python -c 'import os,runpy; from huggingface_hub import snapshot_download; p=snapshot_download(repo_id="andorlabs/babel-1-v5-job",repo_type="model",revision="FULL_40_CHARACTER_COMMIT_SHA",token=os.environ["HF_TOKEN"],allow_patterns=["code/bench_contract.py","code/hf_benchmark_job.py"]); import sys; sys.path.insert(0,p+"/code"); runpy.run_path(p+"/code/hf_benchmark_job.py",run_name="__main__")' --bundle-repo andorlabs/babel-1-v5-job --bundle-revision FULL_40_CHARACTER_COMMIT_SHA --output-dir /data/results --max-wall-seconds 5400 --roles tuned,base,peer35,peer30 --seeds 42 --attention-backend sdpa --batch-size 1
```

The code and bundle revisions must be the same full SHA. The default is one
greedy, 768-token-cap generation per packet and role. `--smoke` uses only the
first two frozen packets but keeps the 768-token cap; it is a serialization and
runtime check, not a comparative result. Batch sizes above one are refused
until a fixed two-message pilot establishes predicted-class and decision
agreement.

To run the general capability panel without scoring it, add `--general-only`.
Only generated text and timing are saved for that panel. Packet scoring uses
the original `bench_contract.score_row` and `summarize_rows` contract.

## Results and resume

The worker creates a deterministic run ID from the exact source/protocol
hashes under `/data/results/RUN_ID`. It writes `run-manifest.json` before model
generation. `attempts.jsonl`, `raw-generations.jsonl`, and
`scored-rows.jsonl` are append-only; only a successful scored case resumes.
Partial JSON/JSONL artifacts are uploaded to
`results/RUN_ID/` in the same private repository every five successful cases,
on failure, and at completion. A run directory with a different protocol,
packet, source, or adapter hash is rejected. The result follows
`babel.packet-bench-results/1`, keeps observed and synthetic summaries, and
records H200, actual GPU identity, BF16, backend, parameter counts, token counts,
cold-load time, and client/generation timings. It is explicitly marked as
development reuse, not a fresh final comparison.
