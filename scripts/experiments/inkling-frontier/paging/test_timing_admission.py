import copy
import unittest
from timing_admission import assess


class FixedOutputScreenTests(unittest.TestCase):
    def setUp(self):
        a={'case':dict(choice={'text':'same'},decode_bytes_per_output_token=9,prompt_sha256='p',reply_budget=48,
            seed=17,expected=['3'],passed=True,usage=dict(completion_tokens=48,prompt_tokens_details={'cached_tokens':0}))}
        self.a=a;self.b=copy.deepcopy(a);self.c=copy.deepcopy(a)

    def test_is_not_an_accuracy_gate(self):
        self.assertTrue(assess(self.a,self.b,self.c)['admit_balanced_fixed_output'])
        self.c['case']['choice']['text']='different'
        self.assertFalse(assess(self.a,self.b,self.c)['admit_balanced_fixed_output'])

    def test_rejects_bad_observer_or_changed_prompt(self):
        self.b['case']['choice']['text']='observer changed'
        with self.assertRaises(SystemExit): assess(self.a,self.b,self.c)
        self.c['case']['seed']=99
        with self.assertRaises(SystemExit): assess(self.a,self.a,self.c)
