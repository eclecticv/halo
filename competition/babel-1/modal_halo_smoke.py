"""Run bounded Halo SFT on existing BABEL observations and replay, with a native render."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] if modal.is_local() else Path("/root")
DATA = PROJECT / ".scratch/halo-recovery-20261209/smoke-data"
MODEL = "Qwen/Qwen3.6-35B-A3B"
REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
app = modal.App("babel1-halo-sft-smoke")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp",
          "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(DATA), remote_path="/recovery-data")
    .add_local_file(str(PROJECT / "agentshield/halo-run/recipes/babel-qwen36-35b-lora-sft-v2.yaml"),
                    remote_path="/recovery-recipe.yaml")
)


@app.function(image=image, gpu="B200", cpu=8, memory=131072, timeout=900,
              retries=0, max_containers=1, scaledown_window=2, volumes={"/mnt/halo": volume})
def smoke():
    import hashlib
    import os
    import shutil
    import subprocess
    import time

    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    started = time.monotonic()
    manifest = json.loads(Path("/recovery-data/manifest.json").read_text())
    run_id = "native-attention-smoke-" + manifest["train"]["sha256"][:12] + "-" + time.strftime("%H%M%S", time.gmtime())
    root = Path("/mnt/halo/recovery-20261209") / run_id
    root.mkdir(parents=True, exist_ok=False)
    os.chdir("/workspace")
    Path("/mnt/halo/tmp").mkdir(exist_ok=True)
    report = {"run_id": run_id, "model": MODEL, "revision": REVISION,
              "gpu": torch.cuda.get_device_name(0), "gpu_free_bytes": torch.cuda.mem_get_info()[0],
              "disk_free_bytes": shutil.disk_usage(root).free, "manifest": manifest,
              "purpose": "8-step train/export smoke, not a competition performance result"}
    assert report["gpu_free_bytes"] > 100_000_000_000
    assert report["disk_free_bytes"] > 100_000_000_000
    rows = {}
    for split in ("train", "validation"):
        raw = Path(f"/recovery-data/{split}.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest[split]["sha256"]
        rows[split] = [json.loads(line) for line in raw.splitlines()]
    dataset_path = root / "dataset"
    DatasetDict({"train": Dataset.from_list(rows["train"]),
                 "test": Dataset.from_list(rows["validation"])}).save_to_disk(str(dataset_path))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    native = tokenizer.get_chat_template()
    tokenizer.chat_template = "{%- set enable_thinking = false -%}" + native
    audits = []
    for row in rows["train"]:
        messages = row["messages"]
        full = tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False), add_special_tokens=False).input_ids
        prompt = tokenizer(tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
        assert full[:len(prompt)] == prompt, "training/inference prefix mismatch"
        target = tokenizer.decode(full[len(prompt):], skip_special_tokens=False)
        assert target.startswith(messages[-1]["content"]), "supervised span does not begin with target"
        assert full[-1] == tokenizer.eos_token_id or tokenizer.eos_token_id in full[-3:]
        assert len(full) <= 4096, "smoke row exceeds configured length"
        audits.append({"input_tokens": len(prompt), "supervised_tokens": len(full) - len(prompt)})
    report["token_audit"] = {"rows": len(audits), "max_sequence_tokens": max(a["input_tokens"] + a["supervised_tokens"] for a in audits),
                             "risk_supervised_tokens": sum(a["supervised_tokens"] for a in audits[:32]),
                             "replay_supervised_tokens": sum(a["supervised_tokens"] for a in audits[32:])}
    template_path = root / "native-nonthinking.jinja"
    template_path.write_text(tokenizer.chat_template)
    cfg = yaml.safe_load(Path("/recovery-recipe.yaml").read_text())
    cfg.update({"model_revision": REVISION, "dataset": [str(dataset_path)],
                "chat_template": str(template_path), "force_chat_template": True,
                "assistant_message_template": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "packing": False, "max_length": 4096, "max_steps": 8,
                "warmup_steps": 1, "gradient_accumulation_steps": 1,
                "eval_strategy": "no", "eval_on_start": False, "generate_eval_examples": False,
                "save_strategy": "steps", "save_steps": 8, "output_dir": str(root / "adapter"),
                "attn_implementation": "flash_attention_2", "report_to": "none"})
    cfg.pop("num_eval_examples", None)
    config_path = root / "recipe.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    (root / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    print(json.dumps(report, indent=2), flush=True)
    with (root / "training.log").open("w") as log:
        result = subprocess.run(["python", "scripts/training/sft.py", str(config_path)],
                                stdout=log, stderr=subprocess.STDOUT, timeout=720, check=False)
    report["training_exit_code"] = result.returncode
    report["elapsed_seconds"] = time.monotonic() - started
    report["adapter_files"] = sorted(str(p.relative_to(root)) for p in (root / "adapter").rglob("*") if p.is_file())
    report["log_tail"] = (root / "training.log").read_text()[-14000:]
    (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    print(json.dumps(report, indent=2), flush=True)
    return json.dumps(report)


@app.local_entrypoint()
def main():
    result = json.loads(smoke.remote())
    output = PROJECT / ".scratch/halo-recovery-20261209/halo-smoke-result.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    if result["training_exit_code"] != 0:
        raise SystemExit(result["training_exit_code"])
