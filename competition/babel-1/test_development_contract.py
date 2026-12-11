import json
import unittest
from pathlib import Path


class DevelopmentGoldContractTest(unittest.TestCase):
    def test_every_development_packet_has_action_gold_before_scoring(self):
        packets = json.loads((Path(__file__).parent / 'development/packets.json').read_text())['packets']
        missing = [p['id'] for p in packets if p['gold'].get('decision') not in ('go', 'caution', 'no_go')]
        self.assertEqual(missing, [], 'Action gold must come from the original target, not model predictions')
