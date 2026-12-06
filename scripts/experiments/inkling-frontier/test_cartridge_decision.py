import unittest
from cartridge_decision import CASES, TAILS, grade


def suite():
    out={name:dict(mounts=[dict(source=s,ids_equal=True,first_8_logits_bit_exact=True) for s in ['ram','disk','disk']],raw_equals_c1_ids=False,raw_visible='x',expected='x',warm_to_first_id_s={'raw':[3]*10,'ram':[1]*10,'file':[4]*10},raw_prefix_s=2,encode_s=1,write_s=1) for name in CASES}
    out['edited-prefix']['splice']=[dict(tail=k,max_abs_logit_delta=0.1,first_greedy_mismatch=1,visible='y',raw_visible='x',initial_logits_bit_exact=False) for k in TAILS]
    return out

class DecisionTests(unittest.TestCase):
    def test_paired_amortization_and_negative_splice(self):
        r=grade(suite()); w=r['cases']['whole']['warm']; self.assertEqual(w['ram']['warm_build_break_even_uses'],2);self.assertIsNone(w['file']['warm_build_break_even_uses']);self.assertFalse(r['tested_changed_prefix'][0]['initial_logits_bit_exact'])
    def test_rejects_partial_or_bad_raw_control(self):
        r=suite();r.pop('slice');self.assertRaises(ValueError,grade,r)
        r=suite();r['edited-prefix']['splice'][0]['raw_visible']='y';self.assertRaises(ValueError,grade,r)
    def test_rejects_missing_repeated_or_nonfinite_tail(self):
        for fault in ('missing','repeated','nan'):
            with self.subTest(fault=fault):
                r=suite(); rows=r['edited-prefix']['splice']
                if fault=='missing': rows.pop()
                elif fault=='repeated': rows[-1]=rows[0]
                else: rows[0]['max_abs_logit_delta']=float('nan')
                self.assertRaises(ValueError,grade,r)
    def test_rejects_incomplete_mount_and_nonfinite_sample(self):
        r=suite();r['slice']['mounts'].pop();self.assertRaises(ValueError,grade,r)
        r=suite();r['whole']['warm_to_first_id_s']['raw'][0]=float('nan');self.assertRaises(ValueError,grade,r)
