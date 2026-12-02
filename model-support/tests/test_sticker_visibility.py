"""Run with the project's Python: python -m unittest discover -s model-support/tests."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sticker_visibility import clear_sticker_support, coverage_at_point


class ClearSupportTests(unittest.TestCase):
    def test_faint_blur_cannot_accumulate_into_a_visible_sticker(self):
        mask = np.full((20, 20), 0.2, dtype=np.float32)
        clear, summary = clear_sticker_support(mask)
        self.assertGreater(summary["visible_area_pixels"], 25)
        self.assertEqual(summary["largest_clear_component_pixels"], 0)
        self.assertFalse(clear.any())

    def test_disconnected_specks_do_not_combine_into_one_patch(self):
        mask = np.zeros((20, 20), dtype=np.float32)
        mask[::3, ::3] = 1
        _, summary = clear_sticker_support(mask)
        self.assertGreater(summary["clear_visible_pixels"], 25)
        self.assertEqual(summary["largest_clear_component_pixels"], 0)

    def test_thin_sliver_requires_a_solid_core(self):
        mask = np.zeros((10, 40), dtype=np.float32)
        mask[5, 3:33] = 1
        _, summary = clear_sticker_support(mask)
        self.assertEqual(summary["clear_visible_pixels"], 30)
        self.assertEqual(summary["largest_clear_component_pixels"], 0)

    def test_clear_patch_preserves_full_component_area(self):
        mask = np.zeros((12, 12), dtype=np.float32)
        mask[2:7, 3:8] = 0.8
        clear, summary = clear_sticker_support(mask)
        self.assertEqual(summary["largest_clear_component_pixels"], 25)
        self.assertEqual(int(clear.sum()), 25)
        self.assertAlmostEqual(coverage_at_point(mask, (5.5, 4.5)), 0.8)
        self.assertEqual(coverage_at_point(mask, (10, 10)), 0)

    def test_center_sampling_uses_pixel_centers_and_bilinear_edges(self):
        mask = np.array([[0, 1], [0, 1]], dtype=np.float32)
        self.assertEqual(coverage_at_point(mask, (0.5, 0.5)), 0)
        self.assertEqual(coverage_at_point(mask, (1.5, 0.5)), 1)
        self.assertEqual(coverage_at_point(mask, (1, 0.5)), 0.5)

    def test_invalid_thresholds_are_rejected(self):
        for threshold in (0, -1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                clear_sticker_support(None, threshold)


if __name__ == "__main__":
    unittest.main()
