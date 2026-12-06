import json
from pathlib import Path
import tempfile
import unittest
from holdout_gate import PLAN, check
from smoke_gate import VISITS


class CohortReceiptTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.p=Path(temp.name)
        (self.p/'run.json').write_text(json.dumps(dict(pages=24,policy_receipt_sha256='frozen',
            metal_sha256=PLAN['package']['mlx.metallib'],config_sha256=PLAN['checkpoint']['config.json'],tokenizer_sha256=PLAN['checkpoint']['tokenizer.json'])))
        (self.p/'host-end.json').write_text('{"peak_footprint": 100}')
        (self.p/'server.log').write_text('\n'.join(f'paging-int8 visit={v} pages=32 compact=32 indexBytes=68000' for v in VISITS))

    def test_candidate_requires_actual_activation(self):
        self.assertGreater(check(self.p,'candidate')['minimum_index_reduction'],.7)
        with self.assertRaises(SystemExit): check(self.p,'control')
        (self.p/'server.log').write_text('')
        self.assertIsNone(check(self.p,'control')['minimum_index_reduction'])
        with self.assertRaises(SystemExit): check(self.p,'candidate')

    def test_guard_stop_rejects_complete_logs(self):
        (self.p/'guard-stop.txt').write_text('pressure')
        with self.assertRaises(SystemExit): check(self.p,'candidate')
