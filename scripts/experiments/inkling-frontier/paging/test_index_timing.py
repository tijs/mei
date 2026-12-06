from pathlib import Path
import unittest
from index_timing import decision,launcher,reduction,PLAN,VISITS

class TimingTests(unittest.TestCase):
    def test_require_both_orders_and_lengths(self):
        r={c:[1,1.05] for c in PLAN['cases']};self.assertTrue(decision(r,[.10,.74]));self.assertFalse(decision(r,[.09,.74]));r[next(iter(r))][1]=1.051;self.assertFalse(decision(r,[.74,.74]))
    def test_observe_all_visits(self):
        self.assertIsNone(reduction('','float'));text='\n'.join(f'paging-int8 visit={v} pages=32 compact=32 indexBytes=68000' for v in VISITS);self.assertGreater(reduction(text,'int8'),.7)
        with self.assertRaises((ValueError,RuntimeError,AssertionError,SystemExit)):reduction(text,'float')
    def test_shim_resets_switch_and_does_not_spawn_child(self):
        for mode,expected in [('int8','1'),('float','0')]:
            sh=launcher(Path('/a b'),mode);self.assertIn('MEI_PAGING_INT8_SUMMARIES='+expected,sh);self.assertIn('exec /usr/bin/stdbuf -oL',sh)
