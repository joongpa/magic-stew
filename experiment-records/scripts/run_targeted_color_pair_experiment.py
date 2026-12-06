"""Generate explicit color-pair ambiguity cases for yolo26m-50k.

``--targeted-confusion-rate 1.0`` enables the targeted appearance sampler for
every image; lower values mix it with the normal renderer.  A rate of ``0``
therefore produces no targeted pair perturbations while retaining the same
dataset-writing path.
"""

from __future__ import annotations

import argparse
import colorsys
import math
import random
import sys
import time
from pathlib import Path

import bpy

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_SUPPORT_ROOT = REPO_ROOT / "model-support"
EXPERIMENT_SCRIPTS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_SUPPORT_ROOT))
sys.path.append(str(EXPERIMENT_SCRIPTS_ROOT))
import apply_blender_cube_moves as generator
from sticker_palette import STICKER_HSV_RANGES
from run_pose_failure_experiment import _set_bsdf
from run_pose_failure_experiment import _add_band_light


PAIRS = (
    ("yellow", "green"),
    ("white", "blue"),
    ("yellow", "white"),
    ("green", "white"),
    ("green", "blue"),
    ("red", "orange"),
    ("orange", "yellow"),
)
# Balanced discovery design: every named pair and both directions occur once
# per cycle.  This prevents the current matrix from starving less-observed pairs.
DIRECTIONS = tuple(
    (source, target)
    for a, b in PAIRS
    for source, target in ((a, b), (b, a))
)
MECHANISMS = (
    "underexposed_channel_clip", "warm_cool_adaptation_split",
    "colored_shadow_cast", "specular_bleach", "metameric_low_saturation",
    "surround_contrast_cast", "cool_white_balance_bleed",
    "warm_white_balance_bleed",
)

BASE = {
    "White": (0.78, 0.78, 0.76, 1.0),
    "Yellow": (0.72, 0.58, 0.05, 1.0),
    "Orange": (0.72, 0.25, 0.015, 1.0),
    "Red": (0.62, 0.045, 0.02, 1.0),
    "Blue": (0.04, 0.22, 0.52, 1.0),
    "Green": (0.10, 0.43, 0.12, 1.0),
}

# The color neighborhood already used by the existing failure-pattern
# generator.  Targeted experiments may move within this neighborhood, but do
# not collapse colors toward arbitrary cross-class RGB values.
CURRENT_RANGE = {
    "White": (0.82, 0.78, 0.70, 1.0),
    "Yellow": (0.92, 0.62, 0.04, 1.0),
    "Orange": (0.86, 0.24, 0.015, 1.0),
    "Red": (0.72, 0.05, 0.015, 1.0),
    "Blue": (0.03, 0.16, 0.55, 1.0),
    "Green": (0.08, 0.48, 0.05, 1.0),
}

CURRENT_RANGE_PAIR_PROFILES = {
    # Values remain in the existing renderer's plausible display neighborhood;
    # they only compress the relevant family before lighting is applied.
    "green_yellow": {
        "Yellow": (0.80, 0.57, 0.05, 1.0),
        "Green": (0.08, 0.50, 0.08, 1.0),
    },
    "blue_green": {
        "Blue": (0.03, 0.21, 0.42, 1.0),
        "Green": (0.06, 0.39, 0.14, 1.0),
    },
    "blue_white": {
        "Blue": (0.05, 0.20, 0.48, 1.0),
        "White": (0.68, 0.78, 0.90, 1.0),
    },
    "green_white": {
        "Green": (0.08, 0.50, 0.08, 1.0),
        "White": (0.62, 0.80, 0.56, 1.0),
    },
    "white_yellow": {
        "White": (0.90, 0.76, 0.52, 1.0),
        "Yellow": (0.90, 0.60, 0.05, 1.0),
    },
    "orange_red": {
        "Red": (0.78, 0.09, 0.015, 1.0),
        "Orange": (0.74, 0.12, 0.010, 1.0),
    },
    "orange_yellow": {
        "Orange": (0.84, 0.25, 0.015, 1.0),
        "Yellow": (0.88, 0.48, 0.03, 1.0),
    },
}


def install_wrappers(direction_offset: int = 0, mechanism_offset: int = 0,
                     baseline_palette: bool = False,
                     current_range_palette: bool = False,
                     direction_step: int = 1,
                     reference_style: bool = False,
                     visible_color_search: bool = False,
                     targeted_confusion_rate: float = 1.0,
                     generator_module: object | None = None) -> None:
    generator = generator_module or globals()["generator"]
    original_palette = generator.randomize_sticker_material_gloss
    original_light = generator.randomize_light
    original_scene = generator.randomize_scene
    original_camera = generator.randomize_camera
    original_hard_case = generator.build_hard_case_scene
    state = {"pair": PAIRS[0], "direction": (PAIRS[0][0], PAIRS[0][1]), "direction_index": direction_offset, "mechanism_offset": mechanism_offset, "mechanism": MECHANISMS[(direction_offset + mechanism_offset) % len(MECHANISMS)], "enabled": False}

    def palette_wrapper() -> dict[str, object]:
        settings = original_palette()
        sample_direction_index = state["direction_index"] % len(DIRECTIONS)
        source, target = DIRECTIONS[sample_direction_index]
        state["mechanism"] = MECHANISMS[(sample_direction_index + state["mechanism_offset"]) % len(MECHANISMS)]
        state["direction_index"] += direction_step
        state["enabled"] = random.random() < targeted_confusion_rate
        mechanism = state["mechanism"]
        pair = tuple(sorted((source, target)))
        state["direction"] = (source, target)
        state["pair"] = pair
        settings["targeted_confusion_enabled"] = state["enabled"]
        settings["targeted_confusion_rate"] = targeted_confusion_rate
        if not state["enabled"]:
            return settings
        if baseline_palette:
            # Keep the renderer's normal class-specific palette and gloss
            # distribution.  The pair remains a labeled hypothesis, while
            # only the physical lighting mechanism is allowed to create the
            # ambiguity.
            settings["failure_palette_pattern"] = "baseline_renderer_palette"
            settings["targeted_ambiguity_pair"] = list(pair)
            settings["targeted_ambiguity_direction"] = {"true": source, "toward_prediction": target}
            settings["targeted_color_mechanism"] = mechanism
            # Move only toward the edge of the source class's existing HSV
            # band.  This preserves the renderer's normal color family and
            # never blends a sticker into the competing class's RGB value.
            if source.title() in STICKER_HSV_RANGES:
                material = bpy.data.materials.get(source.title())
                band = STICKER_HSV_RANGES[source.title()]
                if material is not None and material.diffuse_color:
                    lr, lg, lb = material.diffuse_color[:3]
                    srgb = tuple(max(0.0, min(1.0, x)) ** (1.0 / 2.4) for x in (lr, lg, lb))
                    hue, sat, val = colorsys.rgb_to_hsv(*srgb)
                    hue_deg = hue * 360.0
                    lo, hi = band[0]
                    target_hue = colorsys.rgb_to_hsv(*bpy.data.materials.get(target.title()).diffuse_color[:3])[0] * 360.0 if bpy.data.materials.get(target.title()) else hue_deg
                    if target_hue > hue_deg:
                        hue_deg = min(hi - 0.5, hue_deg + random.uniform(2.0, 7.0))
                    else:
                        hue_deg = max(lo + 0.5, hue_deg - random.uniform(2.0, 7.0))
                    sat = max(band[1][0], min(band[1][1], sat + random.uniform(-0.08, 0.03)))
                    val = max(band[2][0], min(band[2][1], val + random.uniform(-0.06, 0.04)))
                    rgb = colorsys.hsv_to_rgb((hue_deg % 360.0) / 360.0, sat, val)
                    rgba = tuple(max(0.0, min(1.0, x ** 2.4)) for x in rgb) + (1.0,)
                    material.diffuse_color = rgba
                    _set_bsdf(material, "Base Color", rgba)
                    settings["bounded_palette_shift"] = {"class": source, "hue_degrees": hue_deg, "saturation": sat, "value": val}
            settings["identity_preserving_color_shift"] = True
            return settings
        if current_range_palette:
            colors = dict(CURRENT_RANGE)
            profile_key = "_".join(sorted(pair))
            colors.update(CURRENT_RANGE_PAIR_PROFILES.get(profile_key, {}))
            source_name, target_name = source.title(), target.title()
            sr, sg, sb, sa = colors[source_name]
            tr, tg, tb, _ = colors[target_name]
            # Keep the source in the existing renderer neighborhood while
            # nudging it toward the target by at most 18 percent.
            if source_name == "White":
                amount = random.uniform(0.70, 0.80) if target_name == "Green" else random.uniform(0.45, 0.55)
            elif set(pair) == {"yellow", "green"}:
                amount = random.uniform(0.58, 0.68)
            elif source_name == "Orange" and target_name == "Yellow":
                amount = random.uniform(0.75, 0.85)
            elif set(pair) in ({"yellow", "green"}, {"orange", "red"}, {"orange", "yellow"}) or (source_name == "Green" and set(pair) == {"green", "white"}):
                amount = random.uniform(0.36, 0.48)
            else:
                amount = random.uniform(0.22, 0.32)
            colors[source_name] = (
                (1.0 - amount) * sr + amount * tr,
                (1.0 - amount) * sg + amount * tg,
                (1.0 - amount) * sb + amount * tb,
                sa,
            )
            if mechanism in {"metameric_low_saturation", "surround_contrast_cast"}:
                r, g, b, a = colors[source_name]
                y = 0.2126 * r + 0.7152 * g + 0.0722 * b
                colors[source_name] = (0.90 * y + 0.10 * r,
                                       0.90 * y + 0.10 * g,
                                       0.90 * y + 0.10 * b, a)
            elif mechanism == "specular_bleach":
                r, g, b, a = colors[source_name]
                colors[source_name] = (min(1.0, r * 1.08), min(1.0, g * 1.08), min(1.0, b * 1.08), a)
            for name, rgba in colors.items():
                material = bpy.data.materials.get(name)
                if material is not None:
                    material.diffuse_color = rgba
                    _set_bsDF = _set_bsdf
                    _set_bsDF(material, "Base Color", rgba)
                    _set_bsDF(material, "Roughness", random.uniform(0.08, 0.42))
                    _set_bsDF(material, "Specular IOR Level", random.uniform(0.45, 0.95))
                    _set_bsDF(material, "Coat Weight", random.uniform(0.15, 0.75))
            if source_name == "White":
                material = bpy.data.materials.get("White")
                if material is not None:
                    _set_bsdf(material, "Roughness", random.uniform(0.025, 0.075))
                    _set_bsdf(material, "Specular IOR Level", 1.0)
                    _set_bsdf(material, "Coat Weight", random.uniform(0.80, 0.98))
            settings["failure_palette_pattern"] = "current_failure_generator_range"
            settings["targeted_ambiguity_pair"] = list(pair)
            settings["targeted_ambiguity_direction"] = {"true": source, "toward_prediction": target}
            settings["targeted_color_mechanism"] = mechanism
            settings["bounded_palette_shift_fraction"] = amount
            settings["current_range_pair_profile"] = profile_key
            settings["identity_preserving_color_shift"] = True
            return settings
        colors = dict(BASE)
        a, b = (name.title() for name in pair)
        # Keep identities semantically correct while compressing display-space
        # distance, then vary the shared cast and gloss independently.
        cast = random.choice((0.86, 0.94, 1.06, 1.14))
        for name in (a, b):
            r, g, bl, alpha = colors[name]
            colors[name] = (min(1.0, r * cast), min(1.0, g * cast), min(1.0, bl * cast), alpha)
        if set(pair) == {"yellow", "green"}:
            colors["Yellow"] = (0.48, 0.47, 0.08, 1.0)
            colors["Green"] = (0.24, 0.42, 0.16, 1.0)
        elif set(pair) == {"white", "blue"}:
            colors["White"] = (0.48, 0.56, 0.62, 1.0)
            colors["Blue"] = (0.20, 0.34, 0.48, 1.0)
        elif set(pair) == {"yellow", "white"}:
            colors["Yellow"] = (0.66, 0.62, 0.30, 1.0)
            colors["White"] = (0.70, 0.68, 0.58, 1.0)
        elif set(pair) == {"green", "white"}:
            colors["Green"] = (0.32, 0.48, 0.31, 1.0)
            colors["White"] = (0.62, 0.68, 0.58, 1.0)
        elif set(pair) == {"red", "orange"}:
            colors["Red"] = (0.63, 0.10, 0.025, 1.0)
            colors["Orange"] = (0.65, 0.16, 0.02, 1.0)
        elif set(pair) == {"orange", "yellow"}:
            colors["Orange"] = (0.68, 0.31, 0.02, 1.0)
            colors["Yellow"] = (0.70, 0.42, 0.03, 1.0)
        for name, rgba in colors.items():
            material = bpy.data.materials.get(name)
            if material is not None:
                material.diffuse_color = rgba
                _set_bsdf(material, "Base Color", rgba)
                _set_bsdf(material, "Roughness", random.uniform(0.05, 0.28))
                _set_bsdf(material, "Specular IOR Level", random.uniform(0.65, 1.0))
                _set_bsdf(material, "Coat Weight", random.uniform(0.35, 0.9))
        settings["failure_palette_pattern"] = f"targeted_pair_{pair[0]}_{pair[1]}"
        settings["targeted_ambiguity_pair"] = list(pair)
        settings["targeted_ambiguity_direction"] = {"true": source, "toward_prediction": target}
        settings["targeted_color_mechanism"] = mechanism
        # Directional bias: make the true source appearance move toward the
        # competing target while leaving the target as the stable attractor.
        source_name, target_name = source.title(), target.title()
        sr, sg, sb, sa = colors[source_name]
        tr, tg, tb, _ = colors[target_name]
        colors[source_name] = (
            0.35 * sr + 0.65 * tr,
            0.35 * sg + 0.65 * tg,
            0.35 * sb + 0.65 * tb,
            sa,
        )
        if mechanism == "metameric_low_saturation":
            for name in (source_name, target_name):
                r, g, b, alpha = colors[name]
                y = 0.2126 * r + 0.7152 * g + 0.0722 * b
                colors[name] = (0.72 * y + 0.28 * r, 0.72 * y + 0.28 * g, 0.72 * y + 0.28 * b, alpha)
        elif mechanism == "warm_cool_adaptation_split":
            r, g, b, alpha = colors[source_name]
            colors[source_name] = (min(1.0, r * 1.12), g * 0.92, b * 0.82, alpha)
            r, g, b, alpha = colors[target_name]
            colors[target_name] = (r * 0.84, g * 0.96, min(1.0, b * 1.14), alpha)
        elif mechanism == "underexposed_channel_clip":
            colors[source_name] = tuple(max(0.0, min(1.0, x * 0.55)) for x in colors[source_name][:3]) + (1.0,)
            colors[target_name] = tuple(max(0.0, min(1.0, x * 1.28)) for x in colors[target_name][:3]) + (1.0,)
        elif mechanism == "cool_white_balance_bleed":
            r, g, b, alpha = colors[source_name]
            colors[source_name] = (r * 0.76, min(1.0, g * 0.92), min(1.0, b * 1.42), alpha)
            r, g, b, alpha = colors[target_name]
            colors[target_name] = (r * 0.86, g * 0.94, min(1.0, b * 1.06), alpha)
        elif mechanism == "warm_white_balance_bleed":
            r, g, b, alpha = colors[source_name]
            colors[source_name] = (min(1.0, r * 1.28), min(1.0, g * 1.16), b * 0.58, alpha)
            r, g, b, alpha = colors[target_name]
            colors[target_name] = (r * 0.94, g * 0.92, b * 0.72, alpha)
        if source_name == "White" and target_name == "Yellow":
            # Rare but plausible amber overexposure can make nominal white
            # stickers land inside the yellow display neighborhood.
            sr, sg, sb, sa = colors[source_name]
            tr, tg, tb, _ = colors[target_name]
            colors[source_name] = (0.10 * sr + 0.90 * tr,
                                   0.10 * sg + 0.90 * tg,
                                   0.10 * sb + 0.90 * tb, sa)
        # Reapply the transformed palette after all directional/mechanism
        # changes.  The initial palette pass above establishes base gloss, but
        # without this second pass the altered RGB values would remain only in
        # metadata and never reach the rendered material nodes.
        for name, rgba in colors.items():
            material = bpy.data.materials.get(name)
            if material is not None:
                material.diffuse_color = rgba
                _set_bsdf(material, "Base Color", rgba)
                _set_bsdf(material, "Roughness", random.uniform(0.05, 0.28))
                _set_bsdf(material, "Specular IOR Level", random.uniform(0.65, 1.0))
                _set_bsdf(material, "Coat Weight", random.uniform(0.35, 0.9))
        source = source.lower()
        target = target.lower()
        settings["identity_preserving_color_shift"] = True
        return settings

    def light_wrapper(background: dict[str, object]) -> dict[str, object]:
        result = original_light(background)
        if not state["enabled"]:
            return result
        base_lighting_pattern = result.get("failure_lighting_pattern")
        result["targeted_pair_light_cast"] = random.choice(("warm", "cool", "greenish", "blueish"))
        result["targeted_pair_gloss"] = True
        result["targeted_color_mechanism"] = state["mechanism"]
        if reference_style and not visible_color_search:
            world = bpy.context.scene.world
            if world and world.use_nodes:
                node = world.node_tree.nodes.get("Background")
                if node is not None:
                    node.inputs["Color"].default_value = random.choice(
                        ((0.004, 0.006, 0.010, 1.0), (0.010, 0.006, 0.004, 1.0), (0.012, 0.018, 0.025, 1.0))
                    )
                    node.inputs["Strength"].default_value = random.uniform(0.03, 0.10)
            result["reference_capture_style"] = "tight_hand_dominated_dark_background"
        if state["mechanism"] == "colored_shadow_cast":
            # Two opposing colored sources create locally different chromatic
            # adaptations across otherwise identical stickers.
            for light in (obj for obj in bpy.data.objects if obj.type == "LIGHT"):
                if "floor" in light.name.lower() or "lamp" in light.name.lower():
                    light.data.color = random.choice(((1.0, 0.42, 0.18), (0.18, 0.42, 1.0)))
                else:
                    light.data.color = random.choice(((0.55, 0.78, 1.0), (1.0, 0.70, 0.40)))
        elif state["mechanism"] == "surround_contrast_cast":
            # A near-complementary table/world cast changes perceived hue while
            # preserving the semantic sticker material identity.
            world = bpy.context.scene.world
            if world and world.use_nodes:
                background_node = world.node_tree.nodes.get("Background")
                if background_node is not None:
                    background_node.inputs["Color"].default_value = random.choice(
                        ((0.035, 0.075, 0.11, 1.0), (0.12, 0.055, 0.025, 1.0))
                    )
        elif state["mechanism"] == "cool_white_balance_bleed":
            for light in (obj for obj in bpy.data.objects if obj.type == "LIGHT"):
                light.data.color = (0.52, 0.72, 1.0)
        elif state["mechanism"] == "warm_white_balance_bleed":
            for light in (obj for obj in bpy.data.objects if obj.type == "LIGHT"):
                light.data.color = (1.0, 0.72, 0.42)
        if state["mechanism"] == "underexposed_channel_clip":
            bpy.context.scene.view_settings.exposure = random.uniform(-1.6, -0.55)
        if baseline_palette:
            # Direction-specific illumination is the only appearance change
            # in baseline-palette mode.  These profiles model plausible
            # dominant sources (colored display spill, cool/green fluorescent
            # light, amber sodium/LED light, and glare-driven neutral lift).
            source, target = state["direction"]
            profiles = {
                "green": ((0.18, 1.00, 0.28), random.uniform(1.20, 1.55)),
                "blue": ((0.42, 0.68, 1.00), random.uniform(1.05, 1.30)),
                "white": ((1.00, 0.98, 0.94), random.uniform(1.35, 1.75)),
                "yellow": ((1.00, 0.78, 0.28), random.uniform(1.05, 1.30)),
                "orange": ((1.00, 0.52, 0.18), random.uniform(1.00, 1.22)),
                "red": ((1.00, 0.16, 0.10), random.uniform(1.15, 1.45)),
            }
            profile_color, energy_scale = profiles[target]
            band_info = _add_band_light("targeted_pair_directional")
            band_obj = bpy.data.objects.get(band_info["name"])
            if band_obj is not None:
                band_obj.data.color = profile_color
                band_energy = random.uniform(2600.0, 4600.0) if source == "white" else random.uniform(650.0, 1350.0)
                band_obj.data.energy = band_energy * energy_scale
            result["targeted_directional_band_light"] = {
                "name": band_info["name"],
                "color": profile_color,
                "energy": band_obj.data.energy if band_obj is not None else None,
            }
            for light in (obj for obj in bpy.data.objects if obj.type == "LIGHT"):
                # Leave one secondary source neutral so the cast reads as a
                # localized environmental light, not a uniformly recolored
                # scene.
                if source == "white":
                    light.data.color = profile_color
                    light.data.energy *= random.uniform(1.15, 1.55)
                elif "floor" in light.name.lower() or "lamp" in light.name.lower():
                    light.data.color = profile_color
                    light.data.energy *= energy_scale
                else:
                    light.data.color = tuple(0.78 * c + 0.22 for c in profile_color)
            if target == "white":
                bpy.context.scene.view_settings.exposure += random.uniform(0.35, 0.80)
            elif target in {"yellow", "orange"}:
                bpy.context.scene.view_settings.exposure += random.uniform(0.10, 0.35)
            if source == "white" and target != "white":
                bpy.context.scene.view_settings.exposure -= random.uniform(0.70, 1.20)
            result["targeted_directional_light_profile"] = {
                "true_source": source,
                "target_cast": target,
                "profile_rgb": profile_color,
                "energy_scale": energy_scale,
            }
        # Preserve the underlying rare-light hypothesis so targeted-pair
        # results remain separable by screen reflection, sodium split, or
        # projector band instead of collapsing into one generic label.
        result["targeted_pair_lighting_pattern"] = base_lighting_pattern or "targeted_pair_mixed_cast_glare"
        result["failure_lighting_pattern"] = base_lighting_pattern or "targeted_pair_mixed_cast_glare"
        return result

    def tag(result: tuple[object, ...]) -> None:
        pair = state["pair"]
        source, target = state["direction"]
        label = f"targeted_pair_{pair[0]}_{pair[1]}_true_{source}_toward_{target}"
        result[2]["failure_experiment_pattern"] = label
        result[2]["targeted_ambiguity_pair"] = list(pair)
        result[2]["targeted_ambiguity_direction"] = {"true": source, "toward_prediction": target}
        result[2]["targeted_color_mechanism"] = state["mechanism"]
        result[2]["targeted_confusion_rate"] = targeted_confusion_rate
        result[2]["target_model"] = "yolo26m-50k"
        result[3]["failure_experiment_pattern"] = label
        result[5]["failure_experiment_pattern"] = label

    def scene_wrapper(*args: object, **kwargs: object):
        result = original_scene(*args, **kwargs)
        if state["enabled"]:
            tag(result)
        return result

    def camera_wrapper() -> dict[str, object]:
        result = original_camera()
        if not state["enabled"]:
            return result
        source, target = state["direction"]
        if reference_style and not visible_color_search:
            camera = bpy.context.scene.camera
            camera.data.lens *= random.uniform(1.10, 1.32)
            camera.location *= random.uniform(0.82, 0.92)
            camera.rotation_euler.rotate_axis("Z", math.radians(random.uniform(-8.0, 8.0)))
            if hasattr(camera.data, "dof"):
                camera.data.dof.use_dof = True
                camera.data.dof.focus_distance = random.uniform(1.0, 2.5)
                camera.data.dof.aperture_fstop = random.uniform(1.2, 2.4)
            result["reference_camera_pattern"] = "tight_crop_shallow_dof_hand_occlusion"
        if (baseline_palette or current_range_palette) and source == "white" and state["mechanism"] == "specular_bleach":
            camera = bpy.context.scene.camera
            camera.location.z = max(0.25, camera.location.z - random.uniform(0.35, 0.85))
            camera.rotation_euler.rotate_axis("Y", math.radians(random.uniform(-12.0, 12.0)))
            result["targeted_camera_pattern"] = "near_edge_low_elevation_white_source"
        return result

    def hard_case_wrapper(*args: object, **kwargs: object):
        result = original_hard_case(*args, **kwargs)
        if state["enabled"]:
            tag(result)
        return result

    generator.randomize_sticker_material_gloss = palette_wrapper
    generator.randomize_light = light_wrapper
    generator.randomize_scene = scene_wrapper
    generator.randomize_camera = camera_wrapper
    generator.build_hard_case_scene = hard_case_wrapper
    # Color-confusion search needs visible stickers often enough to score a
    # matched class substitution.  Keep hard cases available, but do not force
    # every probe into hand/occlusion scenes.
    generator.HARD_CASE_GLOBAL_PROBABILITY = 0.0 if visible_color_search else (0.45 if reference_style else (0.35 if (baseline_palette or current_range_palette) else 1.0))
    if reference_style:
        generator.DEFAULT_MAX_CUBE_ROTATIONAL_BLUR_DEGREES = max(
            generator.DEFAULT_MAX_CUBE_ROTATIONAL_BLUR_DEGREES, 11.0
        )
    generator.GLOBAL_SOLVED_CUBE_PROBABILITY = 0.25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=26051206)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--targeted-confusion-rate",
        type=float,
        default=1.0,
        help="Fraction of images receiving targeted pair appearance changes (0..1).",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    targeted_confusion_rate = args.targeted_confusion_rate
    if not 0.0 <= targeted_confusion_rate <= 1.0:
        parser.error("--targeted-confusion-rate must be between 0 and 1")
    random.seed(args.seed)
    generator.ACTIVE_RANDOM_SEED = args.seed
    # The bounded current-range behavior is the generator default.
    install_wrappers(0, 0, False, True, 1, False, False, targeted_confusion_rate)
    deadline = time.monotonic() + args.hours * 3600.0
    batch = 0
    generated = 0
    print(f"Starting targeted color-pair experiment: hours={args.hours} seed={args.seed}", flush=True)
    while time.monotonic() < deadline:
        batch += 1
        print(f"Starting targeted pair batch {batch}", flush=True)
        count = args.batch_size
        generator.generate_dataset(
            output_dir=args.output_dir,
            count=count,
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
        generated += count
    print(f"Targeted color-pair experiment finished after {batch} batches", flush=True)


if __name__ == "__main__":
    main()
