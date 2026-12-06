import json
from pathlib import Path
import tempfile
import unittest
from holdout_gate import PLAN, POLICY, check
import hashlib
from smoke_gate import VISITS
from index_timing import launcher


class CohortReceiptTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.p=Path(temp.name)
        (self.p/'run.json').write_text(json.dumps(dict(pages=24,policy_receipt_sha256=POLICY, binary_sha256=PLAN['package']['mei'],
            chat_template_sha256=PLAN['checkpoint']['chat_template.jinja'], checkpoint_manifest_sha256=PLAN['checkpoint']['checksums.json'],
            metal_sha256=PLAN['package']['mlx.metallib'],config_sha256=PLAN['checkpoint']['config.json'],tokenizer_sha256=PLAN['checkpoint']['tokenizer.json'])))
        (self.p/'host-end.json').write_text('{"peak_footprint": 100}')
        (self.p/'server.log').write_text('\n'.join(f'paging-int8 visit={v} pages=32 compact=32 indexBytes=68000' for v in VISITS))

    def arm(self, candidate):
        run=json.loads((self.p/'run.json').read_text());binary=Path(__file__).resolve().parents[5]/'paging-private/build/release/mei'
        wrapper=launcher(binary, 'int8')
        run['binary_sha256']=hashlib.sha256(wrapper.encode()).hexdigest() if candidate else PLAN['package']['mei']
        (self.p/'run.json').write_text(json.dumps(run))

    def test_candidate_requires_actual_activation(self):
        self.arm(True)
        self.assertGreater(check(self.p,'candidate')['minimum_index_reduction'],.7)
        with self.assertRaises(SystemExit): check(self.p,'control')
        (self.p/'server.log').write_text('')
        self.arm(False)
        self.assertIsNone(check(self.p,'control')['minimum_index_reduction'])
        with self.assertRaises(SystemExit): check(self.p,'candidate')

    def test_guard_stop_rejects_complete_logs(self):
        self.arm(True)
        (self.p/'guard-stop.txt').write_text('pressure')
        with self.assertRaises(SystemExit): check(self.p,'candidate')

    def test_rejects_substituted_binary_and_nonempty_wrong_policy(self):
        with self.assertRaisesRegex(SystemExit, 'Wrong int8 launcher'):
            check(self.p, 'candidate')
        self.arm(True)
        run=json.loads((self.p/'run.json').read_text()); run['policy_receipt_sha256']='some-other-receipt'
        (self.p/'run.json').write_text(json.dumps(run))
        with self.assertRaisesRegex(SystemExit, 'frozen 24-page policy'):
            check(self.p, 'candidate')
