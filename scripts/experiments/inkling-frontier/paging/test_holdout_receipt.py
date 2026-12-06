import tempfile
import unittest
from pathlib import Path
from holdout_receipt import disposition, receipt


class DispositionTests(unittest.TestCase):
    def test_open_cohort_cannot_be_a_result(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / '1-control').mkdir()
            self.assertEqual(receipt(Path(d))['result'], 'incomplete: no closed pair')

    def test_critical_loss_stops_without_reading_next_cohort(self):
        self.assertTrue(disposition('1', {'critical_losses': ['a']}).startswith('stopped'))

    def test_size_and_bound_only_matter_after_workflows(self):
        pair = dict(critical_losses=[], baseline_passing_retrieval_units=60, unit_lower_bound=-.049)
        self.assertTrue(disposition('3', pair).startswith('incomplete'))
        self.assertTrue(disposition('workflows', pair).startswith('passed'))
        for change in ({'baseline_passing_retrieval_units': 59}, {'unit_lower_bound': -.05}):
            self.assertTrue(disposition('workflows', {**pair, **change}).startswith('stopped'))
