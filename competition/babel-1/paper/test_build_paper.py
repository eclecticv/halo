import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_paper


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "20261210-v5-qualification.json"
FAILURE_AUDIT = ROOT / "results" / "20261210-v5-failure-audit.json"
SCRATCH = ROOT.parents[2] / ".scratch" / "halo-recovery-20261209"


class DevelopmentResultsTests(unittest.TestCase):
    def test_real_development_results_render_with_failure_and_limits(self):
        primary, detail = build_paper.render_development_results(RESULTS, FAILURE_AUDIT)

        self.assertIn("32/44", primary)
        self.assertIn("33/44", primary)
        self.assertIn("NOT QUALIFIED", detail)
        self.assertIn("19/24", primary)
        self.assertIn("19/44", primary)
        self.assertIn("action-lure", detail.lower())
        self.assertIn("Action lure | 1.0000 | 0.8848", detail)
        self.assertIn("policy agreement", detail.lower())
        self.assertIn("not fresh independent real-world accuracy", detail.lower())

    def test_rejects_a_development_panel_that_changes_the_vector_contract(self):
        data = json.loads(RESULTS.read_text(encoding="utf-8"))
        data["risk_packets"] = 40

        with self.assertRaisesRegex(ValueError, "44-case"):
            build_paper.validate_development_results(data, json.loads(FAILURE_AUDIT.read_text()))

    def test_rejects_a_failing_gate_relabelled_as_qualified(self):
        data = json.loads(RESULTS.read_text(encoding="utf-8"))
        data["status"] = "QUALIFIED"

        with self.assertRaisesRegex(ValueError, "predeclared decision gate"):
            build_paper.validate_development_results(data, json.loads(FAILURE_AUDIT.read_text()))

    def test_native_training_record_matches_the_exported_step_200_state(self):
        prepared = json.loads((SCRATCH / "v5-run" / "prepared.json").read_text())
        training = json.loads((SCRATCH / "v5-run" / "training-v4-result-s200.json").read_text())
        state = json.loads((SCRATCH / "v5-export-checkpoint-200" / "checkpoint-200" / "trainer_state.json").read_text())

        build_paper.validate_native_training(prepared, training, state)


if __name__ == "__main__":
    unittest.main()
