import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
import modal_benchmark

VECTORS = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
V1_SHA = "0ccaea21700617a1d4fc4b57296cde6a1c2f223eb64f88ecd46f752550b27f28"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hash(messages):
    raw = []
    for role in ("system", "user"):
        content = next(m["content"] for m in messages if m["role"] == role).encode()
        raw.extend((len(content).to_bytes(8, "big"), content))
    return hashlib.sha256(b"".join(raw)).hexdigest()


class EvaluationV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = HERE / "packets.json"
        cls.doc, cls.packets = modal_benchmark.load_packets(cls.path)
        cls.manifest = json.loads((HERE / "manifest.json").read_text())

    def test_frozen_hash_and_production_loader(self):
        self.assertEqual(self.manifest["packets_sha256"], sha(self.path))
        self.assertEqual(self.manifest["count"], 40)
        self.assertEqual(len(self.packets), 40)
        self.assertEqual(self.doc["stage"], "repaired_matched_comparison")
        v1_path = PROJECT / "evaluation/packets.json"
        self.assertEqual(sha(v1_path), V1_SHA)

    def test_cohorts_gold_and_visible_citations(self):
        self.assertEqual(self.manifest["cohorts"], {"observed": 15, "synthetic": 25})
        for packet in self.packets:
            self.assertEqual([m["role"] for m in packet["messages"]], ["system", "user"])
            self.assertNotIn("gold", json.dumps(packet["messages"]))
            visible = set(re.findall(r"\b(?:PI|IN|PH|AL|SC)\d+\b", packet["messages"][1]["content"]))
            self.assertEqual(set(packet["gold"]["vectors"]), set(VECTORS))
            for vector in VECTORS:
                row = packet["gold"]["vectors"][vector]
                self.assertTrue(set(row["supporting_indicators"]) <= visible)
                self.assertEqual(row["status"] == "positive", bool(row["supporting_indicators"]))
        counts = self.manifest["vector_status_counts"]
        for vector in VECTORS:
            self.assertGreaterEqual(counts[vector].get("positive", 0), 2)
            self.assertGreaterEqual(counts[vector].get("negative", 0), 2)

    def test_neutral_synthetic_names_and_sc_counterfactual(self):
        for p in self.packets:
            if p["cohort"] == "synthetic":
                user = p["messages"][1]["content"]
                host = re.search(r"\| host: ([^|]+) \| collected:", user).group(1)
                self.assertRegex(host, r"^d-[0-9a-f]{24}\.invalid$")
                self.assertRegex(p["id"], r"\.invalid$")
                self.assertNotRegex(host.lower(), r"pi|phish|store|negative|missing|positive|scam")
        pos = next(p for p in self.packets if p.get("development_family") == "sc_clone_storefront")
        neg = next(p for p in self.packets if p.get("development_family") == "nonstorefront_clone")
        pattern = re.compile(r"^commerce\.storefront=(?:yes|no) \[src: analyze\.commerce\]$", re.M)
        self.assertEqual(pattern.sub("commerce.storefront=<gate>", pos["messages"][1]["content"]),
                         pattern.sub("commerce.storefront=<gate>", neg["messages"][1]["content"]))
        self.assertIn("commerce.storefront=yes", pos["messages"][1]["content"])
        self.assertIn("commerce.storefront=no", neg["messages"][1]["content"])
        self.assertNotEqual(pos["gold"]["vectors"]["scam_commerce"]["status"],
                            neg["gold"]["vectors"]["scam_commerce"]["status"])

    def test_demo_is_exact_evidence_without_gold_or_fabricated_graph(self):
        demo_path = HERE / "demo_examples.json"
        self.assertEqual(self.manifest["demo_examples_sha256"], sha(demo_path))
        demo = json.loads(demo_path.read_text())
        by_id = {p["id"]: p for p in self.packets}
        self.assertGreaterEqual(len(demo["examples"]), 5)
        for ex in demo["examples"]:
            packet = by_id[ex["id"]]
            self.assertEqual(ex["evidence"], packet["messages"][1]["content"])
            self.assertNotIn("gold", ex)
            self.assertNotIn("graph", ex)

    def test_split_and_input_hash_proofs(self):
        self.assertFalse(self.manifest["operator_group_disjoint_from_train"] is False)
        self.assertFalse(self.manifest["domain_disjoint_from_train"] is False)
        self.assertEqual(self.manifest["operator_group_overlap_count"], 0)
        self.assertEqual(self.manifest["domain_overlap_count"], 0)
        hashes = sorted(input_hash(p["messages"]) for p in self.packets)
        self.assertEqual(hashes, self.manifest["comparison_message_input_sha256_sorted"])
        self.assertFalse(set(hashes) & set(self.manifest["v1_final_message_input_sha256_sorted"]))
        self.assertEqual(self.manifest["v1"]["statistical_independence_claim"], False)


if __name__ == "__main__":
    unittest.main()
