import unittest
from selector_trial import describe, summarize, PLAN


class SummaryTests(unittest.TestCase):
    def test_p95_at_small_n_is_descriptive(self):
        self.assertEqual(describe([3, 5, 1, 2, 4]), {'samples': [3, 5, 1, 2, 4], 'median': 3, 'p95_nearest_rank': 5, 'n': 5})

    def test_entry_is_not_a_warm_repeat(self):
        rows = {f'{c}-{n}': {'wall_s': t, 'usage': {'prefill_ms': t, 'generate_ms': t}, 'decode_bytes_per_output_token': 2}
                for c in PLAN['cases'] for n,t in [('warmup', 90), (0, 5), (1, 3)]}
        for phases in summarize(rows, 2).values():
            self.assertEqual(phases['entry']['wall_s']['samples'], [90])
            self.assertEqual(phases['warm']['wall_s']['median'], 4)
