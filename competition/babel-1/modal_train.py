"""Train the audited BABEL snapshot with bounded attention-LoRA Halo SFT."""
import json
from pathlib import Path

import modal

app = modal.App("babel1-training-v4")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
         .pip_install("whitehalo==1.3.0")
         .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
               "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))


@app.function(image=image, gpu="B200", cpu=8, memory=131072, timeout=7200, retries=0,
              max_containers=1, scaledown_window=2, volumes={"/mnt/halo": volume})
def train(prepared_json: str, steps: int):
    import math
    import os
    import re
    import shutil
    import time

    import torch
    import yaml
    import whitehalo as wh

    prepared = json.loads(prepared_json)
    assert 1 <= steps <= 400
    snapshot = prepared["snapshot"]
    assert re.fullmatch(r"[a-f0-9]{16}", snapshot)
    assert prepared["risk_rows_kept"] > 10000 and len(prepared["positive_rows_kept"]) == 5
    assert .249 <= prepared["selected_replay_supervised_token_share"] <= .26
    assert torch.cuda.mem_get_info()[0] > 100_000_000_000
    assert shutil.disk_usage("/mnt/halo").free > 100_000_000_000
    version = prepared.get("input_version", "v4")
    assert re.fullmatch(r"[a-z0-9-]+", version)
    root = Path("/mnt/halo/recovery-20261209") / (f"babel-{version}-{snapshot}-s{steps}")
    root.mkdir(parents=True, exist_ok=False)
    config = {
        "model_name_or_path": "Qwen/Qwen3.6-35B-A3B", "model_revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        "expert_parallel_size": 1, "use_grouped_gemm": True,
        "dataset": [prepared["dataset"]], "conversation_field": "messages",
        "chat_template": prepared["chat_template"], "force_chat_template": True,
        "assistant_message_template": prepared["assistant_message_template"], "eos_token": "<|im_end|>",
        "train_on_completions_only": True, "dataloader_num_workers": 0,
        "use_peft": True, "lora_r": 16, "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "packing": True, "max_length": 4096, "attn_implementation": "flash_attention_2",
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4, "gradient_checkpointing": True,
        "max_steps": steps, "warmup_steps": min(10, max(1, steps // 10)), "learning_rate": 5e-5,
        "lr_scheduler_type": "cosine", "seed": 42, "data_seed": 42,
        "eval_strategy": "no", "eval_on_start": False, "generate_eval_examples": False,
        "output_dir": str(root / "adapter"), "save_strategy": "steps", "save_steps": min(50, steps),
        "save_only_model": True, "logging_steps": 1, "logging_first_step": True, "report_to": "none",
    }
    recipe = root / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config))
    (root / "data-manifest.json").write_text(json.dumps(prepared, indent=2) + "\n")
    volume.commit()
    os.chdir("/workspace")
    start = time.monotonic()
    result = wh.sft(wh.config_file(recipe), nproc=1, overrides=(wh.override("report_to", "none"),))
    code = result.returncode
    log_path = root / "adapter/log/run.log"
    text = log_path.read_text() if log_path.exists() else ""
    losses = [float(value) for value in re.findall(r"'loss': '?([0-9.eE+-]+)", text)]
    norms = [float(value) for value in re.findall(r"'grad_norm': '?([0-9.eE+-]+)", text)]
    files = sorted(str(path.relative_to(root)) for path in (root / "adapter").rglob("*") if path.is_file())
    result = {"run": root.name, "snapshot": snapshot, "steps_requested": steps,
              "training_exit_code": code, "elapsed_seconds": time.monotonic() - start,
              "logged_steps": len(losses), "first_loss": losses[0] if losses else None,
              "last_loss": losses[-1] if losses else None,
              "finite_logged_losses": bool(losses) and all(map(math.isfinite, losses)),
              "finite_logged_gradient_norms": bool(norms) and all(map(math.isfinite, norms)),
              "adapter_files": files, "root": str(root),
              "checkpoint": str(root / "adapter" / f"checkpoint-{steps}"),
              "training_log_tail": text[-16000:], "purpose": "training execution; not a quality score"}
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    print(json.dumps({key: value for key, value in result.items() if key != "training_log_tail"}, indent=2), flush=True)
    return json.dumps(result)


@app.local_entrypoint()
def main(prepared: str, steps: int = 200):
    data = json.loads(Path(prepared).read_text())
    result = json.loads(train.remote(json.dumps(data), steps))
    output = Path(prepared).parent / f"training-v4-result-s{steps}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    if result["training_exit_code"]:
        raise SystemExit(result["training_exit_code"])
