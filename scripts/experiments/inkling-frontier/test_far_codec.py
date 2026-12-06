import math
import random
import struct
import unittest
from far_codec import expand_u3, pack_u3, q4, unpack_q4


class FarCodecTests(unittest.TestCase):
    def test_external_layout(self):
        values = list(range(-8, 8))*8
        self.assertEqual(q4(values), (b'\x00\x3c' + bytes(i*17 for i in range(16))) * 4)
        self.assertEqual(unpack_q4(q4(values)), values)

    def test_all_codes_cross_byte_boundaries(self):
        # 0..7, low bit first, occupy exactly three bytes per eight codes.
        packet = struct.pack('<e', 0.5) + bytes.fromhex('88c6fa')*16
        self.assertEqual(unpack_q4(expand_u3(packet)), [(i%8-3.5)*0.5 for i in range(128)])

    def test_secondary_quantization(self):
        rng = random.Random(17)
        for values in ([0]*128, [rng.gauss(0,1) for _ in range(128)], [9]+[0]*127):
            baseline = q4(values)
            pkt = pack_u3(baseline)
            self.assertEqual((len(baseline), len(pkt)), (72, 50))
            d, = struct.unpack_from('<e', pkt)
            expected = [(min(7,max(0,math.floor(x/d+4)))-3.5)*d if d else 0 for x in unpack_q4(baseline)]
            self.assertEqual(unpack_q4(expand_u3(pkt)), expected)

    def test_reject_bad_inputs(self):
        for x in ([0]*127, [math.inf]*128, [math.nan]*128):
            with self.assertRaises(ValueError): q4(x)
        for x in (bytes(49), b'\x00\x7c'+bytes(48), b'\x01\x00'+bytes(48)):
            with self.assertRaises(ValueError): expand_u3(x)
