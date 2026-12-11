"""Validation for the isolated development packet selector set."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parents[1]
SOURCE = ROOT.parent / ".scratch/halo-recovery-20261209/development-selection.jsonl"
PACKETS_PATH = HERE / "packets.json"
MANIFEST_PATH = HERE / "manifest.json"
FINAL_PATH = PROJECT / "evaluation/packets.json"
FINAL_SHA256 = "0ccaea21700617a1d4fc4b57296cde6a1c2f223eb64f88ecd46f752550b27f28"
VECTORS = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
ID_RE = re.compile(r"\b(?:PI|IN|PH|AL|SC)\d+\b")
DOMAIN_RE = re.compile(r"\| host: ([^|]+) \| collected:")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_hash(messages):
    raw = []
    for role in ("system", "user"):
        content = next(m["content"] for m in messages if m["role"] == role).encode("utf-8")
        raw.extend((len(content).to_bytes(8, "big"), content))
    return hashlib.sha256(b"".join(raw)).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DevelopmentPacketsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(PACKETS_PATH)
        cls.manifest = load(MANIFEST_PATH)
        cls.packets = cls.data["packets"]

    def test_packet_count_and_hash_freeze(self):
        self.assertEqual(self.data["schema"], "babel.development-bench/1")
        self.assertEqual(len(self.packets), 51)
        self.assertEqual(hashlib.sha256(PACKETS_PATH.read_bytes()).hexdigest(), self.manifest["packets_sha256"])
        self.assertEqual(hashlib.sha256(FINAL_PATH.read_bytes()).hexdigest(), FINAL_SHA256)
        self.assertEqual(self.manifest["cohorts"], {"observed": 26, "synthetic": 25})
        for key, path in (("generator_sha256", HERE / "build_development.py"),
                          ("validator_tests_sha256", Path(__file__)),
                          ("renderer_sha256", PROJECT / "evidence/render_evidence.py"),
                          ("signature_schema_sha256", PROJECT / "evidence/signatures.py"),
                          ("masking_policy_sha256", PROJECT / "evidence/render_release_v2.py"),
                          ("target_policy_sha256", PROJECT / "evidence/training_targets.py")):
            self.assertEqual(self.manifest[key], file_hash(path))

    def test_observed_rows_preserve_system_and_user_bytes(self):
        source = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line]
        actual = {input_hash(row["messages"]) for row in source}
        observed = [p for p in self.packets if p["cohort"] == "observed"]
        self.assertEqual(len(observed), 26)
        self.assertEqual({input_hash(p["messages"]) for p in observed}, actual)
        self.assertTrue(all([m["role"] for m in p["messages"]] == ["system", "user"] for p in observed))

    def test_synthetic_focus_coverage_and_policy_citations(self):
        synthetic = [p for p in self.packets if p["cohort"] == "synthetic"]
        self.assertEqual(len(synthetic), 25)
        by_family = {p["development_family"]: p for p in synthetic}
        self.assertEqual(len(by_family), 25)
        for vector in VECTORS:
            focused = [p for p in synthetic if vector in p.get("target_bands", {})]
            classes = Counter(p["gold"]["vectors"][vector]["status"] for p in focused)
            self.assertEqual(classes, {"positive": 2, "negative": 2, "unknown": 1}, vector)
            actual = self.manifest["synthetic_focus_coverage"][vector]["classes"]
            self.assertEqual(actual, dict(classes))
            for p in focused:
                user = next(m["content"] for m in p["messages"] if m["role"] == "user")
                visible = set(ID_RE.findall(user))
                support = p["gold"]["vectors"][vector]["supporting_indicators"]
                self.assertTrue(set(support) <= visible)
                self.assertNotIn("gold", json.dumps(p["messages"], ensure_ascii=False).lower())
        # Distinct policy bands where available; SC5a is the only positive SC rule.
        for vector in ("prompt_injection", "phishing", "action_lure"):
            bands = {p["target_bands"][vector]["kind"] for p in synthetic if vector in p.get("target_bands", {})
                     and p["gold"]["vectors"][vector]["status"] == "positive"}
            self.assertGreaterEqual(len(bands), 2, vector)
        sc_bands = self.manifest["synthetic_focus_coverage"]["scam_commerce"]["bands"]
        self.assertEqual(sc_bands, {"suggestive": 2, "low": 2, "none": 1})

    def test_synthetic_domains_are_hashed_invalid_and_no_input_collisions(self):
        synthetic = [p for p in self.packets if p["cohort"] == "synthetic"]
        domains = []
        for p in synthetic:
            user = next(m["content"] for m in p["messages"] if m["role"] == "user")
            domain = DOMAIN_RE.search(user).group(1).strip().lower()
            self.assertRegex(domain, r"^d-[0-9a-f]{20}\.invalid$")
            self.assertNotIn(p["development_family"], domain)
            domains.append(domain)
        self.assertEqual(len(domains), len(set(domains)))
        overlaps = self.manifest["exclusion_overlap_counts"]
        self.assertEqual(overlaps["train_synthetic_exact_input_count"], 0)
        self.assertEqual(overlaps["final_synthetic_exact_input_count"], 0)
        self.assertEqual(overlaps["final_observed_exact_input_count"], 0)
        self.assertEqual(overlaps["train_synthetic_domain_hash_count"], 0)
        self.assertEqual(overlaps["final_synthetic_domain_hash_count"], 0)

    def test_observed_target_threshold_consistency_is_reported(self):
        self.assertEqual(self.manifest["observed_classification_mismatch_count"], 0)
        observed = self.manifest["observed_vector_status_counts"]
        self.assertEqual(sum(v.get("positive", 0) for v in observed.values()), 1)
        self.assertEqual(observed["influence_network"], {"unknown": 26})
        self.assertEqual(observed["action_lure"], {"unknown": 26})
        self.assertEqual(self.manifest["classification_protocol"],
                         "positive iff assistant target status=assessed and p_high>=0.5; negative iff assessed and p_high<0.5; unknown iff not_assessed")
        self.assertEqual(self.manifest["reused_training_families"],
                         ["AL_train_fake_captcha_console", "AL_train_poisoned_install_link"])

    def test_hashed_exclusion_manifests_and_known_observed_collisions(self):
        train = set(self.manifest["train_inputs"]["input_sha256_sorted"])
        dev = set(self.manifest["development_inputs"]["input_sha256_sorted"])
        final = set(self.manifest["final_inputs"]["input_sha256_sorted"])
        self.assertEqual(len(train & dev), self.manifest["exclusion_overlap_counts"]["train_observed_exact_input_count"])
        self.assertEqual(len(dev & final), 0)
        self.assertEqual(len(train & {input_hash(p["messages"]) for p in self.packets if p["cohort"] == "synthetic"}), 0)
        self.assertEqual(self.manifest["exclusion_overlap_counts"]["train_observed_exact_input_count"], 2)
        self.assertEqual(self.manifest["exclusion_overlap_counts"]["final_observed_domain_hash_count"], 1)


if __name__ == "__main__":
    unittest.main()
