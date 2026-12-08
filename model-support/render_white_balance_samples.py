"""Export matched white-balance variants from the same Cycles render."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply_blender_cube_moves as generator
from render_blur_samples import configure_backend

import bpy
import cv2
import numpy as np


VARIANTS = (
    ("lower-temperature", generator.WHITE_BALANCE_TEMPERATURE_RANGE[0], 10.0),
    ("higher-temperature", generator.WHITE_BALANCE_TEMPERATURE_RANGE[1], 10.0),
    ("lower-tint", 6500.0, generator.WHITE_BALANCE_TINT_RANGE[0]),
    ("higher-tint", 6500.0, generator.WHITE_BALANCE_TINT_RANGE[1]),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=311)
    parser.add_argument("--backend", choices=("CPU", "METAL", "CUDA", "OPTIX"), default="CPU")
    parser.add_argument("--output-dir", type=Path, default=generator.PROJECT / "runs/white-balance-preview")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    if args.count < 1 or args.samples < 1:
        parser.error("count and samples must be positive")

    output = args.output_dir.resolve()
    variants_dir = output / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    configure_backend(args.backend)
    generator.DEFAULT_CYCLES_SAMPLES = args.samples
    generator.ACTIVE_RANDOM_SEED = args.seed
    random.seed(args.seed)
    size = generator.DEFAULT_IMAGE_SIZE
    gallery = []

    def save_variants(image_path, _animation):
        scene = bpy.context.scene
        rendered = bpy.data.images["Render Result"]
        row = [{"title": "Control / WB off", "image": str(image_path.relative_to(output))}]
        for name, temperature, tint in VARIANTS:
            path = variants_dir / f"{image_path.stem}-{name}.png"
            with generator.camera_white_balance(scene, temperature, tint):
                rendered.save_render(str(path), scene=scene)
            row.append({"title": f"{temperature:g} K / tint {tint:g}", "image": str(path.relative_to(output)),
                        "temperature_kelvin": temperature, "tint": tint})
        gallery.append(row)

    # All five outputs use the same linear pixels, and thus share the control's labels.
    bpy.context.scene.view_settings.use_white_balance = False
    generator.generate_dataset(
        output_dir=output, count=args.count, scramble_length=generator.DEFAULT_SCRAMBLE_LENGTH,
        width=size, height=size, background_object_count=generator.DEFAULT_BACKGROUND_OBJECT_COUNT,
        cube_rotational_blur_probability=0.0, max_cube_rotational_blur_degrees=0.0,
        cube_rotational_blur_samples=3, degrade_probability=0.0,
        preview_callback=save_variants, write_mask_previews=False,
    )
    generator.atomic_write_text(output / "gallery.json", json.dumps(gallery, indent=2) + "\n")

    gap, header = 10, 30
    width = (size + gap) * len(gallery[0]) + gap
    sheet = np.full((header + (size + gap) * len(gallery), width, 3), 24, np.uint8)
    for column, entry in enumerate(gallery[0]):
        left = gap + column * (size + gap)
        cv2.putText(sheet, entry["title"], (left, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (240, 240, 240), 1, cv2.LINE_AA)
    for index, row in enumerate(gallery):
        top = header + index * (size + gap)
        for column, entry in enumerate(row):
            left = gap + column * (size + gap)
            tile = generator.read_image_file(output / entry["image"], cv2, np, cv2.IMREAD_COLOR)
            sheet[top:top + size, left:left + size] = tile
    path = output / "comparison.png"
    if not generator.write_image_file(path, sheet, cv2):
        raise RuntimeError(f"Could not write comparison sheet: {path}")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
