"""Render matched sharp/exposure/rolling-shutter previews and labeled samples.

blender synthetic-assets/cube.blend --background --python render_blur_samples.py -- \
    --count 8 --backend METAL --output-dir runs/native-blur-samples

The extra RGB renders are diagnostic comparisons, not part of normal dataset
generation. Each normal training image still needs just one Cycles RGB render.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply_blender_cube_moves as generator
import bpy
import cv2
import numpy as np


VARIANTS = (
    ("sharp", "Sharp reference", False, "NONE", 1.0),
    ("exposure", "Exposure blur", True, "NONE", 1.0),
    ("rolling", "Rolling: 75% exposure", True, "TOP", 0.75),
    ("rolling_strong", "Rolling: 35% exposure", True, "TOP", 0.35),
)


def configure_backend(backend):
    if backend == "CPU":
        bpy.context.scene.cycles.device = "CPU"
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = backend
    prefs.get_devices()
    found = False
    for device in prefs.devices:
        device.use = device.type == backend
        found |= device.use
    if not found:
        raise RuntimeError(f"No Cycles {backend} device found")
    bpy.context.scene.cycles.device = "GPU"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--preview-size", type=int, default=320)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--backend", choices=("CPU", "METAL", "CUDA", "OPTIX"), default="CPU")
    parser.add_argument("--seed", type=int, default=311)
    parser.add_argument("--output-dir", type=Path, default=generator.PROJECT / "runs/native-blur-samples")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    if args.count < 1 or args.preview_size < 128 or args.samples < 1:
        parser.error("count/samples must be positive; preview-size must be at least 128")
    output = args.output_dir.resolve()
    previews = output / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    configure_backend(args.backend)
    generator.DEFAULT_CYCLES_SAMPLES = args.samples
    gallery = []

    def preview(image_path, animation):
        scene = bpy.context.scene
        render = scene.render
        saved = (render.resolution_x, render.resolution_y, render.use_motion_blur,
                 scene.cycles.rolling_shutter_type, scene.cycles.rolling_shutter_duration)
        try:
            render.resolution_x = render.resolution_y = args.preview_size
            animation.set_time(0.5)
            paths = []
            for suffix, title, enabled, mode, fraction in VARIANTS:
                render.use_motion_blur = enabled
                scene.cycles.rolling_shutter_type = mode
                scene.cycles.rolling_shutter_duration = fraction
                path = previews / f"{image_path.stem}_{suffix}.png"
                generator.render_png(path)
                paths.append(str(path))
            gallery.append({"sample": image_path.stem, "images": paths,
                            "motion": animation.metadata})
        finally:
            (render.resolution_x, render.resolution_y, render.use_motion_blur,
             scene.cycles.rolling_shutter_type, scene.cycles.rolling_shutter_duration) = saved
            animation.set_time(0.5)

    # Each seed is a distinct scene. Variants within a row share geometry,
    # lighting, the reference pose, and exactly the same animated trajectory.
    for index in range(args.count):
        seed = args.seed + index * 97
        random.seed(seed)
        generator.ACTIVE_RANDOM_SEED = seed
        generator.generate_dataset(
            output, 1, 30, generator.DEFAULT_IMAGE_SIZE, generator.DEFAULT_IMAGE_SIZE, 5, 1.0, 20.0, 3, 0.0,
            rolling_shutter_probability=1.0, preview_callback=preview,
        )
        print(f"Completed scene {index + 1}/{args.count}", flush=True)

    generator.atomic_write_text(output / "gallery.json", json.dumps(gallery, indent=2) + "\n")
    # Four scene rows per sheet keep the individual renders readable.
    size, gap, header, row_label = args.preview_size, 12, 70, 28
    for first in range(0, len(gallery), 4):
        rows = gallery[first:first + 4]
        sheet = np.full((header + len(rows) * (size + row_label + gap), 4 * (size + gap) + gap, 3), 24, np.uint8)
        for column, (_, title, *_rest) in enumerate(VARIANTS):
            cv2.putText(sheet, title, (gap + column * (size + gap), 25), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(sheet, "Same scene and motion; rolling columns trade exposure for readout time.", (gap, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
        for row_index, record in enumerate(rows):
            top = header + row_index * (size + row_label + gap)
            motion = record["motion"]
            label = f"Scene {record['sample']} | body {motion['global_magnitude_degrees']:.1f} deg | layer {motion['local_magnitude_degrees']:.1f} deg"
            cv2.putText(sheet, label, (gap, top + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA)
            for column, path in enumerate(record["images"]):
                tile = cv2.imread(path)
                left = gap + column * (size + gap)
                sheet[top + row_label:top + row_label + size, left:left + size] = tile
        cv2.imwrite(str(output / f"comparison-{first // 4 + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])

    columns, tile_size = 4, 256
    overlays = np.full((((len(gallery) + columns - 1) // columns) * (tile_size + 30), columns * tile_size, 3), 24, np.uint8)
    for index, record in enumerate(gallery):
        tile = cv2.imread(str(output / "masks" / f"{record['sample']}.png"))
        tile = cv2.resize(tile, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
        top, left = index // columns * (tile_size + 30), index % columns * tile_size
        overlays[top + 30:top + 30 + tile_size, left:left + tile_size] = tile
        cv2.putText(overlays, f"Labels {record['sample']}", (left + 8, top + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(output / "label-overlays.png"), overlays)
    print(f"Saved {len(gallery) * len(VARIANTS)} previews plus {len(gallery)} labeled training samples to {output}", flush=True)


if __name__ == "__main__":
    main()
