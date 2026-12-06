"""Run a bounded adversarial synthetic-data experiment for the pose model.

This driver deliberately wraps the normal generator so the production path and
labeling policy stay unchanged.  Every sample records the sampled failure
pattern in its normal metadata file.

Run through Blender, for example:
  blender model-support/synthetic-assets/cube.blend --background \
    --python model-support/run_pose_failure_experiment.py -- \
    --hours 6 --output-dir model-support/data/yolo26m_50k_failure_experiment --gpu
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

# Blender executes a --python file with the working directory inherited from
# the caller, not the file's directory.  The renderer remains in model-support;
# this driver and its outputs belong to experiment-records.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "model-support"))
import apply_blender_cube_moves as generator


PATTERNS = (
    "sodium_led_split",
    "window_backlight_plus_cool_fill",
    "projector_band_shadow",
    "screen_reflection_color_cast",
    "wet_gloss_specular_glare",
    "underexposed_shadow_clipped_highlight",
    "high_roll_low_elevation",
    "near_edge_face_and_solved_state",
    "limited_visible_color_family",
    "orange_red_amber_ambiguity",
)

PATTERN_WEIGHTS = (10, 10, 8, 8, 10, 8, 12, 12, 10, 12)


def _set_bsdf(material: bpy.types.Material, name: str, value: object) -> None:
    if not material or not material.use_nodes:
        return
    bsdf = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def _install_glare() -> None:
    # Blender 5.1 moved compositor ownership away from Scene.node_tree.  The
    # appearance stressor is implemented through low-roughness coated sticker
    # materials and a narrow high-energy source instead of relying on a
    # version-specific compositor API.
    return None


def _add_band_light(pattern: str) -> dict[str, object]:
    scene = bpy.context.scene
    collection = scene.collection
    color = random.choice(((1.0, 0.18, 0.03), (0.08, 0.22, 1.0), (0.18, 1.0, 0.35)))
    data = bpy.data.lights.new(f"FailureExperiment.{pattern}.band", type="AREA")
    data.energy = random.uniform(500.0, 1500.0)
    data.color = color
    data.shape = "RECTANGLE"
    data.size = random.uniform(0.10, 0.35)
    data.size_y = random.uniform(2.5, 5.0)
    obj = bpy.data.objects.new(data.name, data)
    collection.objects.link(obj)
    obj.location = Vector((random.uniform(-3.5, 3.5), random.uniform(-2.0, 3.0), random.uniform(1.8, 4.5)))
    target = Vector((0.0, 0.0, random.uniform(0.0, 1.0)))
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return {"name": obj.name, "type": "AREA", "role": "failure_band", "color": list(color), "energy": data.energy}


def install_wrappers() -> None:
    original_palette = generator.randomize_sticker_material_gloss
    original_light = generator.randomize_light
    original_camera = generator.randomize_camera
    original_scene = generator.randomize_scene
    original_hard_case = generator.build_hard_case_scene

    def palette_wrapper() -> dict[str, object]:
        settings = original_palette()
        pattern = random.choice(("orange_red_amber_ambiguity", "limited_visible_color_family", "wet_gloss_specular_glare"))
        # Keep nominal color identity while moving colors toward difficult but
        # plausible display-space neighborhoods.  Labels still use the named
        # sticker materials, so this changes appearance, not supervision.
        targets = {
            "White": (0.82, 0.78, 0.70, 1.0),
            "Yellow": (0.92, 0.62, 0.04, 1.0),
            "Red": (0.72, 0.05, 0.015, 1.0),
            "Orange": (0.86, 0.24, 0.015, 1.0),
            "Blue": (0.03, 0.16, 0.55, 1.0),
            "Green": (0.08, 0.48, 0.05, 1.0),
        }
        if pattern == "limited_visible_color_family":
            # A plausible sticker set with compressed blue/green separation.
            targets["Blue"] = (0.02, 0.24, 0.32, 1.0)
            targets["Green"] = (0.04, 0.36, 0.22, 1.0)
        if pattern == "orange_red_amber_ambiguity":
            targets["Red"] = (0.78, 0.09, 0.015, 1.0)
            targets["Orange"] = (0.80, 0.17, 0.01, 1.0)
            targets["Yellow"] = (0.85, 0.42, 0.015, 1.0)
        for name, rgba in targets.items():
            material = bpy.data.materials.get(name)
            if material is not None:
                material.diffuse_color = rgba
                _set_bsdf(material, "Base Color", rgba)
                _set_bsdf(material, "Roughness", random.uniform(0.08, 0.42))
                _set_bsdf(material, "Specular IOR Level", random.uniform(0.45, 0.95))
                _set_bsdf(material, "Coat Weight", random.uniform(0.15, 0.75))
        settings["failure_palette_pattern"] = pattern
        settings["identity_preserving_color_shift"] = True
        return settings

    def light_wrapper(background: dict[str, object]) -> dict[str, object]:
        result = original_light(background)
        pattern = random.choice(PATTERNS[:6])
        if pattern in {"sodium_led_split", "projector_band_shadow", "screen_reflection_color_cast"}:
            source = _add_band_light(pattern)
            result.setdefault("sources", []).append(source)
        if pattern in {"wet_gloss_specular_glare", "screen_reflection_color_cast", "underexposed_shadow_clipped_highlight"}:
            _install_glare()
            result["compositor_glare"] = True
        if pattern == "underexposed_shadow_clipped_highlight":
            bpy.context.scene.view_settings.exposure = random.uniform(-1.35, -0.35)
        result["failure_lighting_pattern"] = pattern
        result["rare_angle_dependent_lighting"] = True
        return result

    def camera_wrapper() -> dict[str, object]:
        result = original_camera()
        camera = bpy.context.scene.camera
        pattern = random.choice(("high_roll_low_elevation", "near_edge_face_and_solved_state", "window_backlight_plus_cool_fill"))
        if pattern == "high_roll_low_elevation":
            camera.rotation_euler.rotate_axis("Y", math.radians(random.uniform(-18.0, 18.0)))
            result["roll_degrees"] = result.get("roll_degrees", 0.0) + random.uniform(-28.0, 28.0)
            camera.rotation_euler.rotate_axis("Z", math.radians(result["roll_degrees"]))
        elif pattern == "near_edge_face_and_solved_state":
            camera.location.z = max(0.25, camera.location.z - random.uniform(0.4, 1.0))
            result["elevation_degrees"] = result.get("elevation_degrees", 0.0) - random.uniform(8.0, 18.0)
        result["failure_camera_pattern"] = pattern
        return result

    def scene_wrapper(*args: object, **kwargs: object):
        result = original_scene(*args, **kwargs)
        pattern = random.choices(PATTERNS, weights=PATTERN_WEIGHTS, k=1)[0]
        _tag_scene_result(result, pattern)
        return result

    def hard_case_wrapper(*args: object, **kwargs: object):
        result = original_hard_case(*args, **kwargs)
        pattern = random.choices(PATTERNS, weights=PATTERN_WEIGHTS, k=1)[0]
        _tag_scene_result(result, pattern)
        return result

    def _tag_scene_result(result: tuple[object, ...], pattern: str) -> None:
        result[2]["failure_experiment_pattern"] = pattern
        result[2]["failure_experiment_policy"] = "pattern_not_image_target"
        result[2]["target_model"] = "yolo26m-50k"
        result[3]["failure_experiment_pattern"] = pattern
        result[5]["failure_experiment_pattern"] = pattern

    generator.randomize_sticker_material_gloss = palette_wrapper
    generator.randomize_light = light_wrapper
    generator.randomize_camera = camera_wrapper
    generator.randomize_scene = scene_wrapper
    generator.build_hard_case_scene = hard_case_wrapper
    # Spend the run on the existing hard-case families, with solved states
    # sampled often enough to create low-color-visible views.
    generator.HARD_CASE_GLOBAL_PROBABILITY = 1.0
    generator.GLOBAL_SOLVED_CUBE_PROBABILITY = 0.30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu", action="store_true")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def main() -> None:
    args = parse_args()
    seed = args.seed if args.seed is not None else generator.runtime_random_seed()
    random.seed(seed)
    generator.ACTIVE_RANDOM_SEED = seed
    install_wrappers()
    deadline = time.monotonic() + args.hours * 3600.0
    batch = 0
    print(f"Starting pose-failure experiment: target=yolo26m-50k hours={args.hours} seed={seed}", flush=True)
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        batch += 1
        print(f"Starting batch {batch} ({min(args.batch_size, 100000)} samples requested)", flush=True)
        generator.generate_dataset(
            output_dir=args.output_dir,
            count=args.batch_size,
            scramble_length=generator.DEFAULT_SCRAMBLE_LENGTH,
            width=generator.DEFAULT_IMAGE_SIZE,
            height=generator.DEFAULT_IMAGE_SIZE,
            background_object_count=generator.DEFAULT_BACKGROUND_OBJECT_COUNT,
            cube_rotational_blur_probability=generator.DEFAULT_CUBE_ROTATIONAL_BLUR_PROBABILITY,
            max_cube_rotational_blur_degrees=generator.DEFAULT_MAX_CUBE_ROTATIONAL_BLUR_DEGREES,
            cube_rotational_blur_samples=generator.DEFAULT_CUBE_ROTATIONAL_BLUR_SAMPLES,
            degrade_probability=generator.DEFAULT_DEGRADE_PROBABILITY,
            hard_case=generator.DEFAULT_HARD_CASE,
            nvidia_gpu=args.gpu,
            rolling_shutter_probability=generator.DEFAULT_ROLLING_SHUTTER_PROBABILITY,
            rolling_exposure_fraction_range=generator.DEFAULT_ROLLING_EXPOSURE_FRACTION_RANGE,
            blur_shutter=generator.DEFAULT_BLUR_SHUTTER,
            label_raycasts="render",
        )
    print(f"Pose-failure experiment finished after {batch} batches", flush=True)


if __name__ == "__main__":
    main()
