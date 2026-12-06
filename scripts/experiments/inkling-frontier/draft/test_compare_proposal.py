import json, struct, tempfile, unittest
from pathlib import Path
import numpy as np
from compare_proposal import TAG, grade, load

class ProposalParityTests(unittest.TestCase):
    def test_exact_and_wrong_convention(self):
        a=np.array([[[1.,2.]]]); shapes=dict(hidden=a.shape); n=dict(hidden=a)
        self.assertTrue(grade(n,{TAG+'hidden':a},shapes)['passed'])
        receipt=grade(n,{TAG+'hidden':a*1.1,'normalized_target_input_hidden':a},shapes)
        self.assertFalse(receipt['passed']); self.assertEqual(receipt['checks']['hidden']['first'],[0,0,0])
    def test_ids_are_exact(self):
        a=np.array([[42,48]]); b=np.array([[42,49]])
        self.assertFalse(grade(dict(proposal=a),{TAG+'proposal':b},dict(proposal=a.shape))['passed'])
    def test_reject_nonfinite_and_bad_shape(self):
        a=np.ones((1,2)); n=dict(features=a)
        for b in (a.T,a*np.nan):
            with self.assertRaises(ValueError): grade(n,dict(features=b),dict(features=a.shape))
    def test_bfloat_payload(self):
        h=json.dumps(dict(x=dict(shape=[2],dtype='BF16',data_offsets=[0,4]))).encode()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data';p.write_bytes(struct.pack('<Q',len(h))+h+struct.pack('<HH',0xc000,0x3f80))
            np.testing.assert_array_equal(load(p)['x'],[-2,1])
