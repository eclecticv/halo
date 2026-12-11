import hashlib
import json
import re
import sys
import unittest
from collections import Counter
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


class DevelopmentV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = HERE / "packets.json"
        cls.doc, cls.packets = modal_benchmark.load_packets(cls.path)
        cls.manifest = json.loads((HERE / "manifest.json").read_text())
        cls.eval_path = PROJECT / "evaluation_v2/packets.json"
        cls.eval_doc, cls.eval_packets = modal_benchmark.load_packets(cls.eval_path)

    def test_stage_hash_count_and_production_loaders(self):
        self.assertEqual(self.manifest["packets_sha256"], sha(self.path))
        self.assertEqual(self.manifest["count"], 44)
        self.assertEqual(len(self.packets), 44)
        self.assertEqual(self.doc["stage"], "development_only")
        self.assertEqual(self.manifest["cohorts"], {"observed": 19, "synthetic": 25})
        self.assertEqual(sha(PROJECT / "evaluation/packets.json"), V1_SHA)
        self.assertEqual(self.manifest["v4_selection"]["selected_observed_rows"], 19)
        self.assertEqual(self.manifest["v4_selection"]["unresolved_rows"], 19)
        self.assertEqual(self.manifest["v4_selection"]["fresh_matched_replacements"], 19)

    def test_synthetic_focus_support_and_neutral_identifiers(self):
        synthetic = [p for p in self.packets if p["cohort"] == "synthetic"]
        focused = {v: Counter() for v in VECTORS}
        for p in synthetic:
            vector, expected = p["focus_vector"], p["expected_focus_status"]
            focused[vector][expected] += 1
            self.assertEqual(p["gold"]["vectors"][vector]["status"], expected)
            self.assertEqual(p["gold"]["decision"], p["expected_assessment"]["decision"])
            self.assertEqual(set(p["expected_assessment"]), {*VECTORS, "decision"})
            self.assertNotIn("expected_assessment", json.dumps(p["messages"]))
            user = p["messages"][1]["content"]
            host = re.search(r"\| host: ([^|]+) \| collected:", user).group(1)
            self.assertRegex(host, r"^d-[0-9a-f]{24}\.invalid$")
            self.assertRegex(p["id"], r"\.invalid$")
            self.assertNotRegex(host.lower(), r"pi|phish|store|negative|missing|positive|scam|al_")
            visible = set(re.findall(r"\b(?:PI|IN|PH|AL|SC)\d+\b", user))
            for v in VECTORS:
                row = p["gold"]["vectors"][v]
                self.assertEqual(row["status"] == "positive", bool(row["supporting_indicators"]))
                self.assertTrue(set(row["supporting_indicators"]) <= visible)
        for v in VECTORS:
            self.assertEqual(focused[v], Counter(positive=2, negative=2, unknown=1))

    def test_visible_storefront_and_development_family_disclosure(self):
        families = {p["development_family"]: p for p in self.packets if p["cohort"] == "synthetic"}
        self.assertIn("AL training-family mechanisms", self.manifest["synthetic_family_reuse"])
        for yes_name, no_name in (("sc_semantic_cluster_only", "sc_nonstorefront_clone"),):
            yes, no = families[yes_name], families[no_name]
            yes_text, no_text = yes["messages"][1]["content"], no["messages"][1]["content"]
            self.assertIn("commerce.storefront=yes", yes_text)
            self.assertIn("commerce.storefront=no", no_text)
        self.assertTrue(any("commerce.storefront=not collected" in p["messages"][1]["content"]
                            for p in families.values() if p["focus_vector"] == "scam_commerce" and p["expected_focus_status"] == "unknown"))

    def test_byte_level_train_development_final_exclusions(self):
        dev_hashes = sorted(input_hash(p["messages"]) for p in self.packets)
        eval_hashes = sorted(input_hash(p["messages"]) for p in self.eval_packets)
        self.assertEqual(dev_hashes, self.manifest["development_input_sha256_sorted"])
        self.assertEqual(eval_hashes, self.manifest["evaluation_input_sha256_sorted"])
        train_hashes = set(self.manifest["training_inputs"]["input_sha256_sorted"])
        v1_hashes = set(self.manifest["v1_final_message_input_sha256_sorted"])
        self.assertFalse(set(dev_hashes) & set(eval_hashes))
        self.assertFalse(set(dev_hashes) & v1_hashes)
        self.assertFalse(set(eval_hashes) & v1_hashes)
        self.assertFalse(set(dev_hashes) & train_hashes)
        self.assertFalse(set(eval_hashes) & train_hashes)
        self.assertEqual(self.manifest["exclusion_overlap_counts"]["development_comparison_exact_input"], 0)
        self.assertEqual(self.manifest["exclusion_overlap_counts"]["development_training_exact_input"], 0)
        self.assertEqual(self.manifest["exclusion_overlap_counts"]["development_comparison_domain"], 0)
        self.assertFalse(set(self.manifest["training_operator_group_sha256_sorted"]) &
                         set(self.manifest["comparison_operator_group_sha256_sorted"]))
        self.assertFalse(set(self.manifest["training_operator_group_sha256_sorted"]) &
                         {x["operator_group_sha256"] for x in self.manifest["observed_lineage"]})
        self.assertEqual(self.manifest["v1_final_message_input_sha256_sorted"],
                         json.loads((PROJECT / "evaluation_v2/manifest.json").read_text())["v1_final_message_input_sha256_sorted"])

    def test_synthetic_is_policy_not_fraud_truth(self):
        self.assertEqual(self.manifest["synthetic_truth_limit"], "Synthetic policy agreement only; not human-adjudicated fraud truth.")
        self.assertTrue(all(p["gold_origin"] == "weak_policy" for p in self.packets if p["cohort"] == "observed"))
        self.assertTrue(all(p["gold_origin"] == "synthetic_oracle" for p in self.packets if p["cohort"] == "synthetic"))


if __name__ == "__main__":
    unittest.main()
