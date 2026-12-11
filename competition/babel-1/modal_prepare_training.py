"""Audit actual Halo completion masks and materialize a token-balanced training snapshot on CPU."""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] if modal.is_local() else Path("/root")
SOURCE = Path(os.environ.get("BABEL_TRAIN_SOURCE", str(PROJECT / ".scratch/halo-recovery-20261209/training-v4-clean")))
app = modal.App("babel1-training-v4-prepare")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
         .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HALO_IN_CONTAINER": "1"})
         .add_local_dir(str(SOURCE), "/candidate")
         .add_local_file(str(PROJECT / "agentshield/halo-run/sft-data-babel/replay_v2.jsonl"), "/candidate/replay.jsonl"))


@app.function(image=image, cpu=8, memory=65536, timeout=900, retries=0,
              max_containers=1, volumes={"/mnt/halo": volume})
def prepare():
    import collections
    import hashlib
    import random
    import time

    import torch
    from datasets import Dataset, DatasetDict
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
    from transformers import AutoTokenizer

    start = time.monotonic()
    inputs = {name: Path(f"/candidate/{name}.jsonl") for name in ("risk", "replay", "development")}
    hashes = {name: hashlib.file_digest(path.open("rb"), "sha256").hexdigest() for name, path in inputs.items()}
    candidate = json.loads(Path("/candidate/manifest.json").read_text())
    assert hashes["risk"] == candidate["risk_sha256"]
    snapshot = hashlib.sha256(json.dumps({"inputs": hashes, "mask_audit": "halo-assistant-marker-v3-heldout-exclusion"}, sort_keys=True).encode()).hexdigest()[:16]
    root = Path("/mnt/halo/recovery-20261209") / ("training-v4-" + snapshot)
    assert not root.exists(), "preserve existing snapshot; do not silently reuse a different build"
    root.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B", revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7", local_files_only=True)
    tokenizer.chat_template = "{%- set enable_thinking = false -%}" + tokenizer.get_chat_template()
    marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    collator = DataCollatorForCompletionOnlyLM(response_prompt_template=marker, tokenizer=tokenizer)
    counts = collections.Counter()
    eligible = {name: [] for name in inputs}
    dropped = collections.Counter()
    risk_meta = [json.loads(line) for line in Path("/candidate/risk.meta.jsonl").open()]
    positive_kept = collections.Counter()
    max_lengths = collections.Counter()
    for name, path in inputs.items():
        rows = [json.loads(line) for line in path.open()]
        for offset in range(0, len(rows), 32):
            batch_rows = rows[offset:offset+32]
            texts = [tokenizer.apply_chat_template(row["messages"], tokenize=False) for row in batch_rows]
            ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
            kept = [(i, row, tokens) for i, (row, tokens) in enumerate(zip(batch_rows, ids, strict=True)) if len(tokens) <= 4096]
            dropped[name] += len(batch_rows) - len(kept)
            if not kept:
                continue
            batch = collator([{"input_ids": tokens} for _, _, tokens in kept])
            for position, (local_index, row, tokens) in enumerate(kept):
                messages = row["messages"]
                prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
                prompt = tokenizer(prompt_text, add_special_tokens=False).input_ids
                assert tokens[:len(prompt)] == prompt, "native train/inference prefix mismatch"
                labels = batch["labels"][position, :len(tokens)]
                n_supervised = int((labels != -100).sum())
                assert n_supervised > 0, f"empty supervised labels: {name}/{offset+local_index}"
                if sum(message["role"] == "assistant" for message in messages) == 1:
                    marker_start = len(prompt) - len(collator.response_token_ids)
                    assert tokens[marker_start:len(prompt)] == collator.response_token_ids
                    assert not bool((labels[:marker_start] != -100).any()), "user/system tokens were supervised"
                eligible[name].append((row, n_supervised))
                counts[name + "_supervised_tokens"] += n_supervised
                max_lengths[name] = max(max_lengths[name], len(tokens))
                if name == "risk":
                    for vector, kind in risk_meta[offset + local_index]["band_kinds"].items():
                        if kind in ("direct", "suggestive"):
                            positive_kept[vector] += 1
            if offset % 1024 == 0:
                print(json.dumps({"stage": "mask_audit", "pool": name, "audited": min(offset+32,len(rows)), "total": len(rows)}), flush=True)
    assert len(positive_kept) == 5 and all(n > 0 for n in positive_kept.values())
    assert dropped["risk"] < max(1, len(risk_meta) // 100), "risk-row length exclusions exceed 1%"
    replay = eligible["replay"]
    random.Random(42).shuffle(replay)
    train = [row for row, _ in eligible["risk"]]
    replay_tokens = 0
    replay_count = 0
    for cycle in range(4):
        for row, tokens in replay:
            if replay_tokens >= counts["risk_supervised_tokens"] / 3:
                break
            train.append(row)
            replay_tokens += tokens
            replay_count += 1
        if replay_tokens >= counts["risk_supervised_tokens"] / 3:
            break
    replay_share = replay_tokens / (counts["risk_supervised_tokens"] + replay_tokens)
    assert .249 <= replay_share <= .26, "replay pool did not reach the measured token share"
    assert len(eligible["development"]) == 32
    dev = [row for row, _ in eligible["development"]]
    def prompt_hash(row):
        return hashlib.sha256(json.dumps(row["messages"][:-1], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert not ({prompt_hash(row) for row in train} & {prompt_hash(row) for row in dev})
    dataset = root / "dataset"
    DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(dev)}).save_to_disk(str(dataset))
    template = root / "native-nonthinking.jinja"
    template.write_text(tokenizer.chat_template)
    result = {"snapshot": snapshot, "input_version": candidate.get("input_version", "v4"), "input_hashes": hashes, "source_candidate": candidate,
              "train_rows": len(train), "risk_rows_kept": len(eligible["risk"]), "replay_rows_selected": replay_count,
              "development_rows": len(dev), "development_is_not_final_benchmark": True,
              "actual_halo_completion_mask_tokens": dict(counts), "selected_replay_supervised_tokens": replay_tokens,
              "selected_replay_supervised_token_share": replay_share, "length_exclusions": dict(dropped),
              "max_sequence_tokens": dict(max_lengths), "positive_rows_kept": dict(positive_kept),
              "dataset": str(dataset), "chat_template": str(template), "assistant_message_template": marker,
              "elapsed_seconds": time.monotonic() - start}
    (root / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return json.dumps(result)


@app.local_entrypoint()
def main(output: str = ""):
    result = json.loads(prepare.remote())
    destination = Path(output) if output else PROJECT / ".scratch/halo-recovery-20261209/training-v4-prepared.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
