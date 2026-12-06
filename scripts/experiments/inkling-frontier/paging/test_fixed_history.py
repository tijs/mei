import unittest
import numpy as np
from fixed_history import grade

class FixedHistoryTests(unittest.TestCase):
    def test_exact_and_shifted_logits(self):
        x=np.array([[10000.,9999.],[-999.,-995.]])
        self.assertEqual(grade(x,x+128)['kl_per_position'],[0.,0.])
    def test_direction_and_first_bad_step(self):
        p=np.log([[.5,.5],[.9,.1]]);q=np.log([[.5,.5],[.2,.8]])
        r=grade(p,q);self.assertEqual(r['top1_changes'],[1]); self.assertEqual(r['worst_position'],1)
        self.assertAlmostEqual(r['max_kl'],.9*np.log(.9/.2)+.1*np.log(.1/.8))
    def test_rejects_bad_geometry_or_nan(self):
        for b in (np.ones((2,1)),np.array([[np.nan,np.inf]])):
            with self.assertRaises(ValueError):grade(np.ones((1,2)),b)
