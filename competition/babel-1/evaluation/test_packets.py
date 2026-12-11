"""CPU checks for the frozen benchmark and its demo projection."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PACKET_PATH = HERE / "packets.json"
MANIFEST_PATH = HERE / "manifest.json"
DEMO_PATH = PROJECT / "demo" / "examples.json"
VECTORS = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
INDICATOR = re.compile(r"\b(?:PI|IN|PH|AL|SC)\d+\b")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenPacketsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet_file = PACKET_PATH.read_bytes()
        cls.data = json.loads(cls.packet_file)
        cls.manifest = load(MANIFEST_PATH)
        cls.packets = cls.data["packets"]

    def test_freeze_hash_count_and_cohorts(self):
        self.assertEqual(self.data["schema"], "babel.packet-bench/1")
        self.assertEqual(len(self.packets), 40)
        self.assertEqual(hashlib.sha256(self.packet_file).hexdigest(), self.manifest["packets_sha256"])
        self.assertEqual(Counter(p["cohort"] for p in self.packets), {"observed": 15, "synthetic": 25})
        self.assertEqual(Counter(p["gold_origin"] for p in self.packets),
                         {"weak_policy": 15, "synthetic_oracle": 25})
        self.assertTrue(self.manifest["freeze_complete"])
        self.assertEqual(self.manifest["demo_examples_sha256"], sha(DEMO_PATH))
        self.assertEqual(self.manifest["generator_sha256"], sha(HERE / "build_packets.py"))
        self.assertEqual(self.manifest["demo_generator_sha256"], sha(HERE / "build_demo.py"))
        self.assertEqual(self.manifest["validator_tests_sha256"], sha(Path(__file__)))
        for key, rel in (("renderer_sha256", "evidence/render_evidence.py"),
                         ("signature_schema_sha256", "evidence/signatures.py"),
                         ("masking_policy_sha256", "evidence/render_release_v2.py"),
                         ("target_system_sha256", "evidence/training_targets.py")):
            self.assertEqual(self.manifest[key], sha(PROJECT / rel))

    def test_vector_support_unknowns_and_citations(self):
        for vector in VECTORS:
            counts = Counter(p["gold"]["vectors"][vector]["status"] for p in self.packets)
            self.assertGreaterEqual(counts["positive"], 2 if vector == "action_lure" else 3, vector)
            self.assertGreaterEqual(counts["negative"], 3, vector)
            self.assertGreaterEqual(counts["unknown"], 1, vector)
            expected = self.manifest["vector_status_counts"][vector]
            self.assertEqual(dict(counts), expected)
        for p in self.packets:
            self.assertEqual(set(p["gold"]["vectors"]), set(VECTORS))
            self.assertEqual([m["role"] for m in p["messages"]], ["system", "user"])
            rendered = p["messages"][1]["content"]
            evidence_ids = set(INDICATOR.findall(rendered))
            self.assertNotIn("calibrated probability RANGE", p["messages"][0]["content"])
            self.assertIn("evidence-grounded risk RANGE", p["messages"][0]["content"])
            self.assertIn("or any vector is not_assessed", p["messages"][0]["content"])
            self.assertNotIn("gold", json.dumps(p["messages"], ensure_ascii=False).lower())
            self.assertIn(p["gold"]["decision"], {"go", "caution", "no_go"})
            for vector in VECTORS:
                value = p["gold"]["vectors"][vector]
                self.assertTrue(set(value["supporting_indicators"]) <= evidence_ids)
                if value["status"] == "unknown":
                    self.assertEqual(value["supporting_indicators"], [])

    def test_synthetic_missing_cases_retain_other_observed_exhibits(self):
        missing = [p for p in self.packets if p["id"].startswith("syn_") and p["title"].startswith("missing ")]
        self.assertEqual(len(missing), 5)
        for p in missing:
            text = p["messages"][1]["content"]
            self.assertIn("exhibits available: network/registry", text)
            self.assertNotIn("exhibits available: none", text)

    def test_no_raw_source_material_or_training_family_reuse(self):
        all_messages = "\n".join(m["content"] for p in self.packets for m in p["messages"])
        self.assertNotRegex(all_messages, r"(?i)https?://")
        self.assertNotRegex(all_messages, r"(?i)[\w.+-]+@[\w.-]+\.[A-Z]{2,}")
        self.assertNotIn("## page excerpt", all_messages)
        synthetic_action_positives = [p for p in self.packets if p["cohort"] == "synthetic"
                                      and p["gold"]["vectors"]["action_lure"]["status"] == "positive"]
        self.assertEqual(synthetic_action_positives, [])
        self.assertIn("2 positives; eligible original validation/test evidence supplies two",
                      self.manifest["coverage_exceptions"]["action_lure"])
        self.assertNotRegex(all_messages, r"(?i)grade|block.?id")
        self.assertEqual(self.manifest["operator_group_overlap_count"], 0)
        self.assertEqual(self.manifest["registrable_domain_overlap_count"], 0)
        self.assertTrue(self.manifest["operator_group_disjoint"])
        self.assertTrue(self.manifest["registrable_domain_disjoint"])

    def test_demo_is_exact_gold_free_projection(self):
        demo = load(DEMO_PATH)["examples"]
        by_id = {p["id"]: p for p in self.packets}
        self.assertEqual(len(demo), 8)
        for row in demo:
            self.assertEqual(row["evidence"], by_id[row["id"]]["messages"][1]["content"])
            self.assertNotIn("gold", row)
            self.assertNotIn("expected", row)
            self.assertNotIn("labels", row)
            self.assertNotIn("graph", row)
            self.assertIn("provenance", row)


if __name__ == "__main__":
    unittest.main()
