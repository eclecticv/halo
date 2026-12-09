"""Bounded Halo-image GPU preflight on the existing private Modal volume."""
from pathlib import Path

import modal


app = modal.App("babel1-recovery-preflight")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HALO_IN_CONTAINER": "1"})
)


@app.function(image=image, gpu="B200", cpu=2, memory=16384, timeout=180,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={"/mnt/halo": volume})
def preflight():
    import importlib.util
    import json
    import platform
    import shutil
    import subprocess
    import time

    import torch
    from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM

    start = time.monotonic()
    report = {
        "purpose": "GPU/image/gradient preflight; not a pretrained-model training result",
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "python": platform.python_version(), "architecture": platform.machine(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "halo_importable": importlib.util.find_spec("halo") is not None,
        "gpu": torch.cuda.get_device_name(0),
        "free_gpu_bytes_before": torch.cuda.mem_get_info()[0],
        "scratch_free_bytes": shutil.disk_usage("/mnt/halo").free,
        "checkpoints_present": sorted(p.name for p in Path("/mnt/halo/checkpoints").iterdir()),
        "hf_cache_models": sorted(p.name for p in Path("/mnt/halo/hf/hub").glob("models--*")),
    }
    report["nvidia_smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, tie_word_embeddings=False, use_cache=False)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.manual_seed(42)
    inputs = torch.randint(0, 128, (1, 32), device="cuda")
    loss = model(input_ids=inputs, labels=inputs).loss
    loss.backward()
    report["tiny_random_qwen_loss"] = float(loss.detach())
    report["nonzero_finite_gradients"] = all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    ) and any(p.grad.abs().sum().item() > 0 for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(loss).item() and report["nonzero_finite_gradients"]
    optimizer.step()
    report["tiny_optimizer_step"] = "passed"
    report["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
    try:
        candidate = AutoConfig.from_pretrained("Qwen/Qwen3.6-35B-A3B", trust_remote_code=False)
        text_config = candidate.get_text_config()
        report["intended_model_config"] = {
            "model": "Qwen/Qwen3.6-35B-A3B", "model_type": candidate.model_type,
            "text_model_type": text_config.model_type,
        }
    except Exception as error:
        report["intended_model_config_error"] = type(error).__name__
    report["elapsed_seconds"] = round(time.monotonic() - start, 3)
    destination = Path("/mnt/halo/recovery-20261209")
    destination.mkdir(exist_ok=True)
    (destination / "gpu-preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    print(json.dumps(report, indent=2))
    return json.dumps(report)


@app.local_entrypoint()
def main():
    import json
    result = json.loads(preflight.remote())
    output = Path(__file__).resolve().parents[3] / ".scratch" / "halo-recovery-20261209"
    output.mkdir(parents=True, exist_ok=True)
    (output / "gpu-preflight.json").write_text(json.dumps(result, indent=2) + "\n")
