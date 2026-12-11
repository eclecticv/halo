import unittest
from select_checkpoints import choose_candidate


def candidate(step, task_f1, general_correct=72):
    return {"step": step, "task_metrics": {"macro_f1": task_f1, "decision_accuracy": .8, "schema_valid_rate": 1.0},
            "general": {"correct": general_correct, "n": 100}}


class TestSelection(unittest.TestCase):
    def test_chooses_measured_task_quality_not_latest_checkpoint(self):
        reports = [candidate(50, .9), candidate(200, .8)]
        self.assertEqual(choose_candidate(reports, .72), reports[0])

    def test_rejects_task_gain_that_breaks_general_capability_gate(self):
        reports = [candidate(200, .99, 60), candidate(100, .85, 72)]
        self.assertEqual(choose_candidate(reports, .72), reports[1])

    def test_tie_prefers_earlier_checkpoint_and_all_ineligible_is_failure(self):
        reports = [candidate(200, .9), candidate(50, .9)]
        self.assertEqual(choose_candidate(reports, .72), reports[1])
        with self.assertRaisesRegex(ValueError, "general-capability"):
            choose_candidate([candidate(200, .99, 60)], .72)


if __name__ == '__main__':
    unittest.main()
