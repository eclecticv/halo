import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from development.build_development import base_record, set_path, masking, render_evidence, training_targets


class TestVisibleStorefront(unittest.TestCase):
    def test_storefront_gate_is_visible_when_it_changes_scam_target(self):
        left = base_record('neutral-counterfactual')
        set_path(left, 'similarity.clone_cluster_sites', 4)
        set_path(left, 'links.n_sites_sharing_bundle', 2)
        right = copy.deepcopy(left)
        set_path(right, 'commerce.storefront', True)
        low, _ = training_targets.build_target(left)
        high, _ = training_targets.build_target(right)
        self.assertNotEqual(low['scam_commerce'], high['scam_commerce'])
        a = render_evidence.render(masking.masked_record(left, 'full'), 'full')
        b = render_evidence.render(masking.masked_record(right, 'full'), 'full')
        self.assertNotEqual(a, b, 'Opposite targets must not depend on an invisible storefront flag')
        self.assertIn('commerce.storefront=no', a)
        self.assertIn('commerce.storefront=yes', b)

    def test_uncollected_storefront_is_not_filled_with_false(self):
        record = base_record('unknown-storefront')
        record['commerce'].pop('storefront')
        rendered = render_evidence.render(masking.masked_record(record, 'full'), 'full')
        self.assertIn('commerce.storefront=not collected', rendered)
