"""Capture the untouched base's existing 100-item development capability panel."""
import json
from pathlib import Path

import modal

volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env({
    "HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"})

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] if modal.is_local() else Path("/root")
PANEL = PROJECT / "agentshield/halo-run/sft-data-babel/panels/dev.jsonl"
app = modal.App("babel1-base-general-development")
panel_image = image.add_local_file(str(PANEL), "/baseline/dev.jsonl")


@app.function(image=panel_image, gpu="B200", cpu=8, memory=131072, timeout=1800,
              retries=0, max_containers=1, scaledown_window=2, volumes={"/mnt/halo": volume})
def generate():
    import hashlib
    import time

    import halo  # noqa: F401 - register kernel dispatch before transformers loads
    import torch
    from halo.model_loading.finalization import finalize_loaded_model
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    start = time.monotonic()
    raw = Path("/baseline/dev.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 100
    sha = hashlib.sha256(raw).hexdigest()
    root = Path("/mnt/halo/recovery-20261209/base-general-dev-seed42")
    root.mkdir(parents=True, exist_ok=False)
    checkpoint = Path("/mnt/halo/recovery-20261209/native-attention-smoke-018dfc8dc738-164826/adapter/checkpoint-8")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    assert "set enable_thinking = false" in tokenizer.get_chat_template()
    torch.manual_seed(42)
    model = AutoModelForImageTextToText.from_pretrained(
        "Qwen/Qwen3.6-35B-A3B", revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="flash_attention_2", local_files_only=True)
    finalize_loaded_model(model)
    model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=False)
    model.eval()
    manifest = {"model": "Qwen/Qwen3.6-35B-A3B", "revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
                "panel": "existing development panel, not final_sealed", "panel_sha256": sha,
                "rows_expected": 100, "seed": 42, "do_sample": False, "max_new_tokens": 256,
                "adapter_enabled": False, "purpose": "untouched-base development generations; no quality score yet"}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    count = 0
    try:
        with (root / "generations.jsonl").open("w") as handle, model.disable_adapter(), torch.inference_mode():
            for row in rows:
                text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
                begin = time.monotonic()
                output = model.generate(**inputs, max_new_tokens=256, do_sample=False, use_cache=True,
                                        eos_token_id=[248046, 248044], pad_token_id=248044)
                tokens = output[0, inputs["input_ids"].shape[1]:]
                record = {"id": row["id"], "category": row["category"], "text": tokenizer.decode(tokens, skip_special_tokens=True),
                          "generated_tokens": len(tokens), "terminated": int(tokens[-1]) in (248046, 248044),
                          "seconds": time.monotonic() - begin}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
                if count % 10 == 0:
                    volume.commit()
                    print(json.dumps({"completed": count, "total": len(rows), "elapsed_seconds": time.monotonic() - start}), flush=True)
    finally:
        manifest.update({"rows_completed": count, "elapsed_seconds": time.monotonic() - start,
                         "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        volume.commit()
    assert count == 100
    return json.dumps(manifest)


@app.local_entrypoint()
def main():
    result = json.loads(generate.remote())
    root = PROJECT / ".scratch/halo-recovery-20261209"
    (root / "base-general-dev-manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    with (root / "base-general-dev-generations.jsonl").open("wb") as handle:
        for chunk in volume.read_file("/recovery-20261209/base-general-dev-seed42/generations.jsonl"):
            handle.write(chunk)
    print(json.dumps(result, indent=2))
