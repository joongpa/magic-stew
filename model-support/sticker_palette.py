"""Sample six-color cube palettes and reject colors with overlapping appearances."""

from __future__ import annotations

import colorsys
import math
import random
from itertools import combinations

RGB = tuple[int, int, int]

# Display-space RGB samples taken from the flat sticker centers in the six
# predefined GAN sticker-set images on TheCubicle's product page. These are
# visual references rather than manufacturer color specifications; the page
# itself says the product images are intended to represent the shades.
STICKER_COLOR_PALETTES = {
    "full_bright": {
        "White": (255, 255, 255),
        "Yellow": (245, 238, 0),
        "Red": (231, 32, 1),
        "Orange": (242, 146, 0),
        "Blue": (101, 177, 227),
        "Green": (80, 227, 1),
    },
    "full_bright_sky_blue": {
        "White": (255, 255, 255),
        "Yellow": (245, 238, 0),
        "Red": (231, 32, 1),
        "Orange": (242, 146, 0),
        "Blue": (0, 118, 205),
        "Green": (80, 227, 1),
    },
    "half_bright": {
        "White": (255, 255, 255),
        "Yellow": (249, 240, 1),
        "Red": (154, 0, 0),
        "Orange": (242, 148, 0),
        "Blue": (0, 62, 195),
        "Green": (79, 226, 0),
    },
    "half_bright_sky_blue": {
        "White": (255, 255, 255),
        "Yellow": (249, 240, 1),
        "Red": (154, 0, 0),
        "Orange": (242, 148, 0),
        "Blue": (1, 123, 208),
        "Green": (79, 226, 0),
    },
    "factory_half_bright": {
        "White": (255, 255, 255),
        "Yellow": (245, 238, 0),
        "Red": (154, 0, 0),
        "Orange": (238, 83, 1),
        "Blue": (0, 54, 128),
        "Green": (80, 227, 1),
    },
    "classic": {
        "White": (255, 255, 255),
        "Yellow": (236, 203, 0),
        "Red": (154, 0, 0),
        "Orange": (203, 53, 0),
        "Blue": (0, 61, 188),
        "Green": (30, 133, 24),
    },
}
STICKER_COLOR_PALETTE_SOURCE = "https://www.thecubicle.com/products/gan-3x3-ff-sticker-set"


def srgb_channel_to_linear(channel: int) -> float:
    """Convert an 8-bit sRGB channel to Blender's linear color value."""
    normalized = channel / 255.0
    if normalized <= 0.04045:
        return normalized / 12.92
    return ((normalized + 0.055) / 1.055) ** 2.4


# HSV ranges in display sRGB. The hue bands preserve the nominal color names,
# and the Oklab check catches close pairs even when their hue bands differ.
STICKER_HSV_RANGES = {
    "Yellow": ((43.0, 64.0), (0.80, 1.0), (0.86, 1.0)),
    "Red": ((-13.0, 12.0), (0.76, 1.0), (0.58, 1.0)),
    "Orange": ((18.0, 38.0), (0.81, 1.0), (0.80, 1.0)),
    "Blue": ((192.0, 231.0), (0.59, 1.0), (0.55, 0.97)),
    "Green": ((81.0, 146.0), (0.69, 1.0), (0.51, 0.96)),
}
REFERENCE_PALETTE_PROBABILITY = 0.25
PALETTE_SAMPLE_ATTEMPTS = 24
# These are channel-gain checks on linear material colors, not simulated
# renders. The warm and cool cases represent moderate spectral imbalance.
PALETTE_SEPARATION_CHECKS = {
    "neutral": ((1.0, 1.0, 1.0), 0.125),
    "warm": ((1.0, 0.85, 0.65), 0.110),
    "cool": ((0.68, 0.84, 1.0), 0.110),
}


def linear_srgb_to_oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert linear sRGB using https://bottosson.github.io/posts/oklab/."""
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def palette_separation(palette: dict[str, RGB]) -> dict[str, float]:
    linear_colors = [tuple(srgb_channel_to_linear(channel) for channel in color)
                     for color in palette.values()]
    distances = {}
    for name, (gains, _minimum) in PALETTE_SEPARATION_CHECKS.items():
        lab_colors = [linear_srgb_to_oklab(tuple(channel * gain for channel, gain in zip(rgb, gains)))
                      for rgb in linear_colors]
        distances[name] = min(math.dist(left, right) for left, right in combinations(lab_colors, 2))
    return distances


def has_clear_separation(distances: dict[str, float]) -> bool:
    return all(distances[name] >= minimum for name, (_gains, minimum) in PALETTE_SEPARATION_CHECKS.items())


REFERENCE_PALETTES = [
    (name, palette, distances)
    for name, palette in STICKER_COLOR_PALETTES.items()
    if has_clear_separation(distances := palette_separation(palette))
]


def sample_sticker_palette(rng: random.Random) -> tuple[dict[str, RGB], dict[str, object]]:
    if rng.random() >= REFERENCE_PALETTE_PROBABILITY:
        for _ in range(PALETTE_SAMPLE_ATTEMPTS):
            white = rng.randint(231, 255)
            palette = {"White": tuple(min(255, white + rng.randint(-7, 7)) for _ in range(3))}
            for name, (hue, saturation, value) in STICKER_HSV_RANGES.items():
                rgb = colorsys.hsv_to_rgb(rng.uniform(*hue) % 360 / 360,
                                          rng.uniform(*saturation), rng.uniform(*value))
                palette[name] = tuple(round(channel * 255) for channel in rgb)
            distances = palette_separation(palette)
            if has_clear_separation(distances):
                return palette, {
                    "palette": "procedural",
                    "palette_source": "class-specific shade ranges",
                    "minimum_oklab_distance": distances,
                }

    name, palette, distances = rng.choice(REFERENCE_PALETTES)
    return dict(palette), {
        "palette": name,
        "palette_source": STICKER_COLOR_PALETTE_SOURCE,
        "minimum_oklab_distance": dict(distances),
    }
