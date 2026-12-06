import unittest
from selector_trial import describe, summarize, launch_script, PLAN


class SummaryTests(unittest.TestCase):
    def test_harness_can_observe_activation_after_environment_scrub(self):
        import subprocess
        for mode in ('cpu','shadow','metal','gather'):
            script = launch_script('/usr/bin/env', mode)
            env = dict(x.split('=',1) for x in subprocess.check_output(['/bin/sh','-c',script], env={},text=True).splitlines())
            self.assertEqual(env['VMLX_DIAGNOSTICS_STDERR'], '1')
            self.assertEqual(env.get('VMLX_INKLING_SPILL_SELECTOR'), mode if mode in ('shadow','metal') else None)
            self.assertEqual(env.get('VMLX_INKLING_SPILL_GATHER'), '1' if mode=='gather' else None)

    def test_p95_at_small_n_is_descriptive(self):
        self.assertEqual(describe([3, 5, 1, 2, 4]), {'samples': [3, 5, 1, 2, 4], 'median': 3, 'p95_nearest_rank': 5, 'n': 5})

    def test_entry_is_not_a_warm_repeat(self):
        rows = {f'{c}-{n}': {'wall_s': t, 'usage': {'prefill_ms': t, 'generate_ms': t}, 'decode_bytes_per_output_token': 2}
                for c in PLAN['cases'] for n,t in [('warmup', 90), (0, 5), (1, 3)]}
        for phases in summarize(rows, 2).values():
            self.assertEqual(phases['entry']['wall_s']['samples'], [90])
            self.assertEqual(phases['warm']['wall_s']['median'], 4)
