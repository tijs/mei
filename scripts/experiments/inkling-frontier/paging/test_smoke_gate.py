import unittest
from smoke_gate import check, VISITS

class SmokeGateTests(unittest.TestCase):
    def setUp(self):
        self.data=dict(mode='int8',binary_sha256='a',metallib_sha256='b',activation=[[v,40,40,40*2100] for v in VISITS],pairs={f'case-{s}':dict(passed=True,prompt_matched=True,same_choice=True,baseline_read_per_token=1,int8_read_per_token=1) for s in ('warmup','0')})
    def test_control(self): self.assertTrue(check(self.data,['case'],'a','b')['admit_holdout'])
    def test_empty_or_wrong(self):
        for change in (dict(activation=[]),dict(pairs={}),dict(mode='float'),dict(binary_sha256='other')):
            self.assertFalse(check({**self.data,**change},['case'],'a','b')['admit_holdout'])
    def test_failed_answer(self):
        self.data['pairs']['case-0']['passed']=False;self.assertFalse(check(self.data,['case'],'a','b')['admit_holdout'])
    def test_unsaved_bytes(self):
        self.data['activation'][0][-1]=8192*40;self.assertFalse(check(self.data,['case'],'a','b')['admit_holdout'])
