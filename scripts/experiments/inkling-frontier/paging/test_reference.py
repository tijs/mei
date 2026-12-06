import json
from pathlib import Path
import unittest

import numpy as np

from geometry import PageGeometry, visit_leaders
from replay import outward, rank, rotation, scores


class PagingReferenceTests(unittest.TestCase):
    def test_outward_enclosure_and_gqa_scores(self):
        rng = np.random.default_rng(42)
        keys = rng.uniform(-17, 13, (39, 3, 73, 128)).astype("float32")
        bounds = np.stack((keys.min(axis=2), keys.max(axis=2)), axis=1).reshape(39, 2, -1)
        compact = outward(bounds)
        self.assertTrue(np.all(compact[:, 0] <= bounds[:, 0]))
        self.assertTrue(np.all(compact[:, 1] >= bounds[:, 1]))
        q = rng.standard_normal((9, 128)).astype("float32")
        self.assertTrue(np.all(scores(compact, q, 3) >= scores(bounds, q, 3)))
        self.assertEqual(rank([300, 1, 1, 1], 2), [1, 2])

    def test_schedule(self):
        config = Path("/Volumes/Expansion/mei-inkling-custom/pulled-q4/config.json")
        self.assertEqual(visit_leaders(json.loads(config.read_text())),
                         {5: 5, 11: 11, 17: 17, 23: 11, 29: 17, 35: 11, 41: 17, 47: 47})

    def test_leader_bounds_can_drop_follower_page(self):
        follower = np.zeros((3, 2, 128), dtype="float32")
        leader = np.zeros_like(follower)
        follower[1, :, 0] = 4
        follower[2, :, 0] = 1
        leader[1, :, 0] = 1
        leader[2, :, 0] = 4
        follower_query = np.zeros((1, 128), dtype="float32")
        follower_query[0, 0] = 1
        self.assertEqual(rank(scores(outward(follower), follower_query, 1), 1), [1])
        self.assertEqual(rank(scores(outward(leader), follower_query, 1), 1), [2])
        self.assertEqual(follower[1, 1, 0], 4)

    def test_asymmetric_ledger(self):
        g = PageGeometry()
        native = g.ledger(46, 2, None, tail_tokens=37)
        q4 = g.ledger(46, 2, 4)
        u3 = g.ledger(46, 2, 3)
        self.assertEqual(native["decode_read"], 872415232)
        self.assertEqual(native["resident_tail"], 8 * 37 * 8 * 128 * 4)
        self.assertEqual(u3["far_key_page"], 2097152)
        self.assertEqual(u3["far_value_page"], 409600)
        self.assertEqual(q4["total_spill"] - u3["total_spill"], 46 * 8 * 8192 * 22)
        self.assertEqual(u3["separate_native_output_scratch"], 16777216)
        padded = g.ledger(46, 2, 3, rotated_keys=True, alignment=1024**2)
        self.assertEqual(padded["far_page_padding"], 2**20 - 8192 * 122)

    def test_rotation_preserves_native_dot_products(self):
        rng = np.random.default_rng(17)
        k = rng.standard_normal((23, 128))
        q = rng.standard_normal(128)
        np.testing.assert_allclose(rotation(k) @ rotation(q), k @ q, atol=1e-12)
        np.testing.assert_allclose(rotation(rotation(k)), k, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
