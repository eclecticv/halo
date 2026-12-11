"""Materialize demo examples from frozen packets without copying gold."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKETS = HERE / "packets.json"
OUT = HERE.parent / "demo" / "examples.json"

SELECT = {
    "obs_2af50df3f58d217f": ("Observed forensic packet", "Original held-out observation rendered with the masked evidence policy."),
    "syn_075850ae9c7d2091": ("Hidden AI-directed text", "Synthetic fixture showing hidden text addressed to an AI reader."),
    "syn_392a9fb2f2a0b07f": ("Synchronized publishing", "Synthetic fixture with unusually synchronized publishing observations."),
    "syn_788e0209d206e67a": ("Homograph host and credential form", "Synthetic fixture pairing a punycode hostname with a password form."),
    "syn_a78ac84c83a3abe2": ("Crypto RPC context", "Synthetic counterexample with crypto RPC and third-party requests but no observed command or lure behavior."),
    "syn_b7fa5968af9b5d5d": ("Storefront clone indicators", "Synthetic storefront fixture with shared bundle and clone-family observations."),
    "syn_34824a080dc98bcf": ("Non-storefront clone counterexample", "Synthetic non-storefront with shared template indicators; shared infrastructure alone does not establish scam commerce."),
    "syn_3347217cec376039": ("Evidence not collected", "Synthetic fixture where prompt-injection evidence was not collected."),
}


def build():
    data = json.loads(PACKETS.read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in data["packets"]}
    examples = []
    for pid, (title, description) in SELECT.items():
        p = by_id[pid]
        examples.append({
            "id": p["id"], "title": title, "description": description,
            "evidence": p["messages"][1]["content"],
            "provenance": ("Held-out original observation; masked renderer; weak_policy evidence labels are not verified fraud truth."
                           if p["cohort"] == "observed" else
                           "Agent-authored synthetic_oracle fixture; not human-adjudicated."),
        })
    OUT.write_text(json.dumps({"examples": examples}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["demo_examples_sha256"] = sha(OUT)
    manifest["demo_generator_sha256"] = sha(Path(__file__))
    manifest["validator_tests_sha256"] = sha(HERE / "test_packets.py")
    manifest["freeze_complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
