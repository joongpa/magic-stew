"""Practical sticker support from render coverage, independent of model scores."""


def clear_sticker_support(coverage, minimum_coverage=0.6):
    """Keep coherent dominant-coverage patches, excluding faint trails/slivers.

    A component must contain a 3x3 clear patch. Its full clear area can then
    be compared with the caller's absolute pixel-count gate.
    """
    import cv2
    import numpy as np

    if not 0 < minimum_coverage <= 1:
        raise ValueError("Minimum render coverage must be in (0, 1]")
    empty = {"visible_area_pixels": 0.0, "max_render_coverage": 0.0,
             "clear_visible_pixels": 0, "largest_clear_component_pixels": 0}
    if coverage is None:
        return None, empty
    clear = (coverage >= minimum_coverage).astype(np.uint8)
    count = int(np.count_nonzero(clear))
    summary = {
        "visible_area_pixels": float(coverage.sum(dtype=np.float64)),
        "max_render_coverage": float(coverage.max()),
        "clear_visible_pixels": count,
        "largest_clear_component_pixels": 0,
    }
    if not count:
        return clear, summary
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(clear, connectivity=8)
    core = cv2.erode(clear, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    usable = np.unique(labels[core != 0])
    usable = usable[usable != 0]
    if len(usable):
        summary["largest_clear_component_pixels"] = int(stats[usable, cv2.CC_STAT_AREA].max())
        clear = np.isin(labels, usable).astype(np.uint8)
    else:
        clear.fill(0)
    return clear, summary


def coverage_at_point(coverage, point):
    """Bilinear sample in continuous image coordinates (pixel centers at .5)."""
    import math

    if coverage is None:
        return 0.0
    height, width = coverage.shape
    x = max(0.0, min(width - 1.0, float(point[0]) - 0.5))
    y = max(0.0, min(height - 1.0, float(point[1]) - 0.5))
    x0, y0 = math.floor(x), math.floor(y)
    x1, y1 = min(width - 1, x0 + 1), min(height - 1, y0 + 1)
    fx, fy = x - x0, y - y0
    return float((1 - fy) * ((1 - fx) * coverage[y0, x0] + fx * coverage[y0, x1])
                 + fy * ((1 - fx) * coverage[y1, x0] + fx * coverage[y1, x1]))
