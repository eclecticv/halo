"""Inspect native Qwen render parity on CPU before allocating a training GPU."""
import json

import modal

app = modal.App("babel1-template-audit")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([]).env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace"})


@app.function(image=image, cpu=2, memory=8192, timeout=90, retries=0, volumes={"/mnt/halo": volume})
def audit(run_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B", revision="345d467b117d1fd5eda9b879a5988de9ae5f47a7", local_files_only=True)
    messages = [{"role": "user", "content": "Reply with OK"}, {"role": "assistant", "content": "OK"}]
    results = []
    for thinking in (False, True):
        for preserve in (False, True):
            options = {"enable_thinking": thinking, "preserve_thinking": preserve}
            full = tokenizer.apply_chat_template(messages, tokenize=False, **options)
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **options)
            ids = tokenizer(full, add_special_tokens=False).input_ids
            prefix = tokenizer(prompt, add_special_tokens=False).input_ids
            results.append({"options": options, "full": full, "prompt": prompt, "token_prefix_parity": ids[:len(prefix)] == prefix})
    native = tokenizer.get_chat_template()
    tokenizer.chat_template = "{%- set enable_thinking = false -%}" + native
    patched_full = tokenizer.apply_chat_template(messages, tokenize=False)
    patched_prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    results.append({"patched_full": patched_full, "patched_prompt": patched_prompt,
                    "native_thinking_lines": [line for line in native.splitlines() if "enable_thinking" in line]})
    from datasets import load_from_disk
    dataset = load_from_disk(f"/mnt/halo/recovery-20261209/{run_id}/dataset")
    failures = []
    for index, row in enumerate(dataset['train']):
        full = tokenizer(tokenizer.apply_chat_template(row['messages'], tokenize=False), add_special_tokens=False).input_ids
        prompt = tokenizer(tokenizer.apply_chat_template(row['messages'][:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
        if full[:len(prompt)] != prompt:
            at = next((i for i, pair in enumerate(zip(full, prompt)) if pair[0] != pair[1]), min(len(full), len(prompt)))
            failures.append({'index': index, 'mismatch_at': at, 'full_tokens': len(full), 'prompt_tokens': len(prompt),
                             'full_near': tokenizer.decode(full[max(0,at-8):at+8]),
                             'prompt_near': tokenizer.decode(prompt[max(0,at-8):at+8]),
                             'roles': [m['role'] for m in row['messages']]})
    assert not failures, 'native nonthinking token prefix mismatches in actual training rows'
    results.append({'run_id': run_id, 'actual_training_rows': len(dataset['train']), 'failures': failures})
    print(json.dumps(results, indent=2))
    return json.dumps(results)


@app.local_entrypoint()
def main(run_id: str = "native-attention-smoke-018dfc8dc738-164826"):
    print(audit.remote(run_id))
