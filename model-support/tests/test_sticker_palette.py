"""Run with the project's Python: python -m unittest discover -s model-support/tests."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sticker_palette import (
    PALETTE_SEPARATION_CHECKS,
    STICKER_COLOR_PALETTES,
    has_clear_separation,
    palette_separation,
    sample_sticker_palette,
)


class StickerPaletteTests(unittest.TestCase):
    def test_nearby_red_and_orange_fail_separation_check(self):
        palette = {**STICKER_COLOR_PALETTES["full_bright"], "Orange": (233, 37, 1)}
        self.assertFalse(has_clear_separation(palette_separation(palette)))

    def test_reference_and_procedural_palettes_keep_all_six_colors_separated(self):
        rng = random.Random(313)
        sources = set()
        shades = {name: set() for name in STICKER_COLOR_PALETTES["classic"]}
        for _ in range(200):
            palette, metadata = sample_sticker_palette(rng)
            self.assertEqual(palette.keys(), shades.keys())
            distances = palette_separation(palette)
            self.assertEqual(metadata["minimum_oklab_distance"], distances)
            for name, (_gains, minimum) in PALETTE_SEPARATION_CHECKS.items():
                self.assertGreaterEqual(distances[name], minimum)
            sources.add(metadata["palette"])
            for name, color in palette.items():
                shades[name].add(color)
        self.assertEqual(sources, {"procedural", *STICKER_COLOR_PALETTES})
        self.assertTrue(all(len(colors) > 100 for colors in shades.values()))
