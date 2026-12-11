"""Target eligibility and citation regressions at the original forensic contract."""
import copy
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "evidence"))
import render_evidence
import render_release_v2 as masking
import render_release_v3_1 as legacy
from training_targets import build_target


def clone_observation(storefront):
    record = legacy.fixture_record(legacy.patch_fixture_rows()["brand_mention_only"])
    record["commerce"]["storefront"] = storefront
    record["similarity"]["clone_cluster_sites"] = 3
    return record


class ForensicTargetContract(unittest.TestCase):
    def test_nonstorefront_clone_is_not_a_scam_target(self):
        target, kinds = build_target(clone_observation(False))
        self.assertNotIn(kinds["scam_commerce"], {"direct", "suggestive"})
        self.assertEqual(target["scam_commerce"]["indicators"], [])

    def test_unknown_commerce_scope_does_not_imply_a_scam(self):
        target, kinds = build_target(clone_observation(None))
        self.assertNotIn(kinds["scam_commerce"], {"direct", "suggestive"})
        self.assertEqual(target["scam_commerce"]["indicators"], [])

    def test_storefront_clone_keeps_support_with_a_visible_citation(self):
        target, kinds = build_target(clone_observation(True))
        self.assertEqual(kinds["scam_commerce"], "suggestive")
        self.assertEqual(target["scam_commerce"]["indicators"], ["SC5"])

    def test_all_citations_exist_in_the_actual_model_evidence(self):
        record = clone_observation(True)
        record["agent"]["hidden_text"]["hidden_with_directives"] = 2
        target, _ = build_target(record)
        visible = set(re.findall(r"(?m)^([A-Z]{2}\d+)\s", render_evidence.render(masking.masked_record(record, "full"))))
        cited = {iid for value in target.values() if isinstance(value, dict) for iid in value["indicators"]}
        self.assertTrue(cited)
        self.assertLessEqual(cited, visible)

    def test_input_and_other_vectors_are_not_changed_by_scam_scope(self):
        nonstore = clone_observation(False)
        before = copy.deepcopy(nonstore)
        nonstore_target, _ = build_target(nonstore)
        store_target, _ = build_target(clone_observation(True))
        self.assertEqual(nonstore, before)
        for vector in render_evidence.VECTORS:
            if vector != "scam_commerce":
                self.assertEqual(nonstore_target[vector], store_target[vector])


if __name__ == "__main__":
    unittest.main()
