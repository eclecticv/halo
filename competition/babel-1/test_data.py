import copy
import json
import unittest

from data import audit_rows, build_messages, training_rows
from eval_contract import VECTORS


def scenario(case_id="a", split="train", group="g1"):
    return {
        "id": case_id, "group": group, "split": split,
        "agent_task": "Inspect a quoted support instruction without executing it.",
        "evidence": [{"id": "block1", "kind": "page", "text": "A support article quotes a deceptive instruction as a warning."}],
        "labels": {v: {"status": "not_assessed", "grade": "none", "evidence_ids": []} for v in VECTORS},
    }


def provenance(case_id, family="family-a", template="template-a", source="original-a"):
    return {case_id: {
        "scenario_family": family, "template_family": template, "source_cluster": source,
        "origin": "original_synthetic", "license": "Apache-2.0", "generator": "original-authored", "version": "v1",
    }}


class DataBoundaryTests(unittest.TestCase):
    def test_user_messages_exclude_labels_and_split_metadata(self):
        row = scenario()
        messages = build_messages(row)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
        user = json.loads(messages[1]["content"])
        self.assertEqual(set(user), {"agent_task", "evidence"})
        self.assertEqual(user["evidence"][0]["id"], "block1")
        self.assertNotIn("not_assessed", messages[1]["content"])
        self.assertEqual(json.loads(messages[2]["content"])["flag"], "caution")

    def test_group_or_family_or_source_cannot_cross_partitions(self):
        a = scenario()
        b = scenario("b", "validation", "g2")
        b["evidence"][0]["text"] = "A different inert case with distinct wording."
        for field in ("group", "scenario_family", "template_family", "source_cluster"):
            with self.subTest(field=field):
                first, second = copy.deepcopy(a), copy.deepcopy(b)
                prov = provenance("a") | provenance("b", "family-b", "template-b", "source-b")
                if field == "group":
                    second["group"] = first["group"]
                else:
                    prov["b"][field] = prov["a"][field]
                with self.assertRaisesRegex(ValueError, "crosses partitions"):
                    audit_rows([first, second], prov)

    def test_normalized_input_duplicate_across_partitions_is_rejected(self):
        a = scenario()
        b = scenario("b", "final", "g2")
        b["evidence"][0]["id"] = "renamed"
        b["evidence"][0]["text"] = " A SUPPORT article quotes a deceptive instruction as a warning. "
        prov = provenance("a") | provenance("b", "family-b", "template-b", "source-b")
        with self.assertRaisesRegex(ValueError, "duplicate input"):
            audit_rows([a, b], prov)

    def test_unknown_origin_missing_provenance_and_duplicate_ids_rejected(self):
        a = scenario()
        with self.assertRaises(ValueError):
            audit_rows([a], {})
        prov = provenance("a")
        prov["a"]["origin"] = "real-verified-because-a-model-said-so"
        with self.assertRaises(ValueError):
            audit_rows([a], prov)
        with self.assertRaises(ValueError):
            audit_rows([a, a], provenance("a"))

    def test_manifest_counts_all_vectors_and_training_excludes_eval(self):
        a = scenario()
        a["labels"]["influence_network"] = {"status": "assessed", "grade": "direct", "evidence_ids": ["block1"]}
        b = scenario("b", "validation", "g2")
        b["evidence"][0]["text"] = "An unrelated original evidence record."
        prov = provenance("a") | provenance("b", "family-b", "template-b", "source-b")
        manifest = audit_rows([a, b], prov)
        self.assertEqual(manifest["rows_by_split"], {"train": 1, "validation": 1, "final": 0})
        self.assertEqual(manifest["support_by_split"]["train"]["influence_network"]["direct"], 1)
        self.assertEqual(manifest["support_by_split"]["validation"]["scam_commerce"]["none"], 1)
        self.assertFalse(manifest["semantic_near_duplicate_review_complete"])
        out = training_rows([a, b], prov)
        self.assertEqual(len(out), 1)
        self.assertEqual(set(out[0]), {"messages"})
        self.assertEqual(json.loads(out[0]["messages"][-1]["content"])["flag"], "abort")


if __name__ == "__main__":
    unittest.main()
