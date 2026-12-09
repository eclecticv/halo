"""Complete the existing corpus enrichment on original training observations using Modal CPU."""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] if modal.is_local() else Path("/root")
EVIDENCE = PROJECT / "agentshield/evidence"
app = modal.App("babel1-training-corpus-enrichment")
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.2.6", "scikit-learn==1.7.2", "httpx==0.28.1", "tldextract==5.3.0", "tiktoken==0.12.0")
         .add_local_file(str(HERE / "evidence/corpus.py"), "/recovery/evidence/corpus.py")
         .add_local_file(str(HERE / "evidence/ev_common.py"), "/recovery/evidence/ev_common.py")
         .add_local_file(str(HERE / "pipeline/safetynet_data/common.py"), "/recovery/pipeline/safetynet_data/common.py")
         .add_local_file(str(HERE / "pipeline/safetynet_data/__init__.py"), "/recovery/pipeline/safetynet_data/__init__.py")
         .add_local_file(str(EVIDENCE / "out/evidence_recovery_train.jsonl"), "/recovery/input/evidence_recovery_train.jsonl"))
secret_values = {"OPENAI_API_KEY": "hydrated-by-modal"}
if modal.is_local():
    key_path = PROJECT / "agentshield/.secrets/openai_api_key"
    secret_values = {"OPENAI_API_KEY": key_path.read_text().strip()}
secrets = [modal.Secret.from_dict(secret_values)]


@app.function(image=image, cpu=8, memory=65536, timeout=1800, retries=0,
              max_containers=1, scaledown_window=2, secrets=secrets, volumes={"/mnt/halo": volume})
def enrich():
    import collections
    import hashlib
    import shutil
    import sys
    import time

    sys.path.insert(0, "/recovery/evidence")
    import corpus
    import ev_common

    root = Path("/mnt/halo/recovery-20261209/corpus-training-reference-indexed-v1")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "corpus_recovery_train.jsonl"
    if destination.exists():
        raise RuntimeError("completed enrichment exists; preserve versioned results")
    ev_common.OUT = root
    ev_common.CACHE = root / "cache"
    ev_common.LOGS = root / "logs"
    corpus.OUT = root
    corpus.secret = lambda name: os.environ["OPENAI_API_KEY"] if name == "openai_api_key" else None
    source = Path("/recovery/input/evidence_recovery_train.jsonl")
    shutil.copyfile(source, root / source.name)
    started = time.monotonic()
    print(json.dumps({"stage": "started", "reference": "original training observations only", "input_bytes": source.stat().st_size}), flush=True)
    try:
        corpus.main("recovery_train")
    finally:
        volume.commit()
    counts = collections.Counter()
    seen = set()
    with destination.open() as handle:
        for line in handle:
            row = json.loads(line)
            assert row["id"] not in seen
            seen.add(row["id"])
            counts["rows"] += 1
            counts["with_cross_site_links"] += bool(row.get("links", {}).get("n_linked_sites_any"))
            counts["with_similarity"] += bool(row.get("similarity"))
            counts["with_clone_neighbours"] += row.get("similarity", {}).get("clone_cluster_sites", 0) > 1
            counts["with_screenshot_neighbours"] += bool(row.get("screenshot_near_duplicate_sites"))
            counts["with_synchronized_publishing"] += bool(row.get("sync", {}).get("n_sites_with_3plus_same_2min_posts"))
    result = {"input_sha256": hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
              "output_sha256": hashlib.file_digest(destination.open("rb"), "sha256").hexdigest(),
              "counts": counts, "elapsed_seconds": time.monotonic() - started,
              "reference": "original training observations only; validation and test excluded",
              "algorithm": "original corpus features; token-aware clipping, 32-input batches, index-validated response mapping",
              "embedding_cache_namespace": "emb_indexed_tokens_v1",
              "caveats": ["shared infrastructure, clones and simultaneous publishing are observations, not maliciousness labels",
                          "training-reference output only; held-out query path and downstream rendering remain separate milestones"],
              "output": str(destination)}
    (root / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return json.dumps(result)


@app.function(image=image, cpu=1, memory=2048, timeout=90, retries=0, secrets=secrets, volumes={"/mnt/halo": volume})
def embedding_probe():
    import httpx

    key = os.environ["OPENAI_API_KEY"]
    import hashlib

    texts = []
    cached = 0
    cache = Path("/mnt/halo/recovery-20261209/corpus-training-reference-indexed-v1/cache/emb")
    for line in Path("/recovery/input/evidence_recovery_train.jsonl").open():
        row = json.loads(line)
        text = (row.get("content") or {}).get("_text_for_similarity") or ""
        if len(text.split()) >= 40:
            text = text[:6000]
            key_hash = hashlib.sha1(("text-embedding-3-small" + hashlib.sha1(text.encode()).hexdigest()).encode()).hexdigest()
            if (cache / key_hash[:2] / (key_hash + ".json")).exists():
                cached += 1
            else:
                texts.append(text)
        if len(texts) == 96:
            break
    reports = [{"cached_before_first_missing_batch": cached}]
    import tiktoken
    encoder = tiktoken.encoding_for_model("text-embedding-3-small")
    for label, inputs in (("previously_failing_observation", [texts[70]]),):
        token_inputs = [encoder.encode(text, disallowed_special=())[:8192] for text in inputs]
        response = httpx.post("https://api.openai.com/v1/embeddings", headers={"Authorization": "Bearer " + key},
                              json={"model": "text-embedding-3-small", "input": token_inputs}, timeout=60)
        data = response.json()
        error = data.get("error") or {}
        reports.append({"case": label, "status": response.status_code,
                        "credential_is_placeholder": key == "hydrated-by-modal",
                        "vectors": len(data.get("data", [])), "error_type": error.get("type"),
                        "error_code": error.get("code"),
                        "message": str(error.get("message") or "").replace(key, "[REDACTED]")[:600]})
        if response.status_code in (401, 403):
            break
    return json.dumps(reports)


@app.local_entrypoint()
def probe():
    print(embedding_probe.remote())


@app.local_entrypoint()
def main():
    result = json.loads(enrich.remote())
    out = EVIDENCE / "out/corpus_recovery_train.manifest.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    volume.reload()
    with (EVIDENCE / "out/corpus_recovery_train.jsonl").open("wb") as handle:
        for chunk in volume.read_file("/recovery-20261209/corpus-training-reference-indexed-v1/corpus_recovery_train.jsonl"):
            handle.write(chunk)
    print(json.dumps(result, indent=2))
