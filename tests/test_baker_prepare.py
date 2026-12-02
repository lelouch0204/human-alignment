import unittest
import numpy as np
from human_alignment.baker_prepare import canvas, serrate

class PreparationTests(unittest.TestCase):
    def test_serration_preserves_hole_and_coarse_shape(self):
        mask = np.zeros((896,896), np.uint8)
        mask[200:700,250:650] = 1
        mask[350:450,350:450] = 0
        changed = serrate(mask)
        self.assertGreater(np.count_nonzero(mask != changed), 0)
        self.assertFalse(changed[370:430,370:430].any())
        self.assertFalse(changed[:180].any())
        intersection = np.count_nonzero(mask & changed)
        union = np.count_nonzero(mask | changed)
        self.assertGreater(intersection/union, .9)

    def test_shared_scale_preserves_relative_dimensions(self):
        a = canvas(np.ones((100,200), np.uint8), 2.)
        b = canvas(np.ones((50,100), np.uint8), 2.)
        self.assertEqual(int(a.sum()), 4*int(b.sum()))
        self.assertFalse(a[0].any())

if __name__ == '__main__':
    unittest.main()
