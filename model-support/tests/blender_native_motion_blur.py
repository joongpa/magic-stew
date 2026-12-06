"""Run: blender --background --factory-startup --python this_file.py."""

import sys
import unittest
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_motion_blur import NativeMotionBlur


class NativeBlurTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.resolution_x = scene.render.resolution_y = 128
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(camera)
        camera.location = (0, -12, 4)
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = camera
        bpy.ops.mesh.primitive_cube_add(location=(1, 0, 0.6))
        self.cubie = bpy.context.object
        self.cubie.rotation_mode = "QUATERNION"
        bpy.context.view_layer.update()
        self.reference = self.cubie.matrix_world.copy()

    def motion(self, **kwargs):
        return NativeMotionBlur(
            [self.cubie], pivot=(0, 0, 0), global_axis=(0, 0, 1),
            global_degrees=30, local_axes={self.cubie.name: (Vector((1, 0, 0)), 1)},
            local_degrees=40, **kwargs,
        )

    def assertMatrix(self, left, right):
        self.assertLess(max(abs(a - b) for row1, row2 in zip(left, right) for a, b in zip(row1, row2)), 2e-5)

    def test_layer_and_global_motion_compose_and_restore(self):
        objects, actions = len(bpy.data.objects), len(bpy.data.actions)
        with self.motion() as motion:
            self.assertMatrix(self.cubie.matrix_world, self.reference)
            motion.set_time(1)
            import math
            expected = Quaternion((0, 0, 1), math.radians(15)).to_matrix().to_4x4() @ Quaternion((1, 0, 0), math.radians(20)).to_matrix().to_4x4() @ self.reference
            self.assertMatrix(self.cubie.matrix_world, expected)
        self.assertMatrix(self.cubie.matrix_world, self.reference)
        self.assertIsNone(self.cubie.parent)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.actions)), (objects, actions))
        self.assertFalse(bpy.context.scene.render.use_motion_blur)

    def test_off_origin_pivot_and_existing_parent_survive_exception(self):
        parent = bpy.data.objects.new("ExistingParent", None)
        bpy.context.scene.collection.objects.link(parent)
        parent.location = (3, 2, 1)
        bpy.context.view_layer.update()
        self.cubie.parent = parent
        self.cubie.matrix_world = self.reference
        bpy.context.view_layer.update()
        original = self.cubie.matrix_world.copy()
        objects, actions = len(bpy.data.objects), len(bpy.data.actions)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with NativeMotionBlur([self.cubie], pivot=(3, 2, 1), global_axis=(0, 0, 1), global_degrees=30) as motion:
                self.assertMatrix(self.cubie.matrix_world, original)
                motion.set_time(1)
                self.assertAlmostEqual((self.cubie.matrix_world.translation - Vector((3, 2, 1))).length,
                                       (original.translation - Vector((3, 2, 1))).length, places=5)
                raise RuntimeError("injected")
        self.assertIs(self.cubie.parent, parent)
        self.assertMatrix(self.cubie.matrix_world, original)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.actions)), (objects, actions))

    def test_rolling_label_matches_evaluated_geometry_at_its_row(self):
        spec = {"source_object": self.cubie.name, "point": self.reference @ Vector((0.5, -0.5, 0.5)),
                "normals": [Vector((0, -1, 0))]}
        with self.motion(rolling=True, exposure_fraction=0.3) as motion:
            transformed, xy, metadata = motion.project_spec(spec)
            self.assertIsNotNone(xy)
            self.assertAlmostEqual(metadata["capture_time"], motion.row_time(xy[1]), places=5)
            self.assertLess((transformed["point"] - self.cubie.matrix_world @ Vector((0.5, -0.5, 0.5))).length, 1e-5)
            self.assertGreater(sum((a - b) ** 2 for a, b in zip(xy, metadata["reference_pixel_point"])), 0.01)
            self.assertGreater(metadata["exposure_motion_px"], 0)
            self.assertAlmostEqual(transformed["normals"][0].length, 1)

    def test_global_shutter_label_keeps_reference_midpoint(self):
        spec = {"source_object": self.cubie.name, "point": self.reference.translation.copy()}
        with self.motion() as motion:
            transformed, xy, metadata = motion.project_spec(spec)
            self.assertIsNotNone(xy)
            self.assertEqual(metadata["capture_time"], 0.5)
            self.assertLess((transformed["point"] - spec["point"]).length, 1e-5)

    def test_sharp_mode_temporarily_disables_inherited_blur(self):
        bpy.context.scene.render.use_motion_blur = True
        objects = len(bpy.data.objects)
        with self.motion(enabled=False):
            self.assertFalse(bpy.context.scene.render.use_motion_blur)
            self.assertEqual(len(bpy.data.objects), objects)
        self.assertTrue(bpy.context.scene.render.use_motion_blur)

    def test_metadata_snapshot_streams_completed_records_on_resume(self):
        import json
        import tempfile
        from itertools import chain

        from apply_blender_cube_moves import iter_metadata_records, write_metadata_snapshot

        completed = [
            {"pose_label": "pose/000000.txt", "details": 'a"\\{}[]' * 200_000},
            {"pose_label": "pose/000001.txt"},
        ]
        new_record = {"pose_label": "pose/000002.txt"}
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "metadata.json"
            snapshot.write_text(
                "[\n" + ",\n".join(map(json.dumps, completed)) + ',\n{"pose_label":',
                encoding="utf-8",
            )
            write_metadata_snapshot(
                snapshot, chain(iter_metadata_records(snapshot), [new_record]),
            )
            self.assertEqual(list(iter_metadata_records(snapshot)), [*completed, new_record])

    def test_global_shutter_masks_evaluate_each_exposure_time_once(self):
        import apply_blender_cube_moves as generator

        # The mask still samples exposure start/middle/end at every pixel,
        # but a global shutter only needs three distinct scene evaluations.
        scene = bpy.context.scene
        scene.render.resolution_x = scene.render.resolution_y = 64
        with self.motion() as motion:
            set_time = motion.set_time
            evaluations = []

            def counted_time(time):
                previous = scene.frame_current_final
                set_time(time)
                if abs(scene.frame_current_final - previous) > 1e-6:
                    evaluations.append(time)

            motion.set_time = counted_time
            generator.render_visibility_class_map([self.cubie], [], 64, 64, motion=motion)
            self.assertEqual(evaluations, [0.0, 0.5, 1.0, 0.5])

    def test_sticker_bounds_preserve_masks_through_rotating_occlusion(self):
        import numpy as np
        import apply_blender_cube_moves as generator

        self.cubie.data.materials.append(bpy.data.materials.new("White"))
        bpy.ops.mesh.primitive_cube_add(location=(0.6, -1.4, 0.7), scale=(0.3, 0.2, 0.65))
        occluder = bpy.context.object
        bpy.context.view_layer.update()
        for rolling in (False, True):
            with self.subTest(rolling=rolling), NativeMotionBlur(
                [self.cubie, occluder], pivot=(0, 0, 0), global_axis=(0, 0, 1), global_degrees=30,
                local_axes={self.cubie.name: (Vector((1, 0, 0)), 1)}, local_degrees=40,
                rolling=rolling, exposure_fraction=0.3,
            ) as motion:
                bounds = generator.sticker_visibility_query_bounds([self.cubie], 128, 128, motion)
                self.assertLess((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]), 128 * 128)
                _, cropped = generator.render_visibility_class_map(
                    [self.cubie], [occluder], 128, 128, motion=motion, sticker_only=True,
                )
                swept = motion.sticker_exposure_masks
                _, full = generator.render_visibility_class_map(
                    [self.cubie], [occluder], 128, 128, motion=motion,
                )
                self.assertEqual(cropped.keys(), full.keys())
                for name in full:
                    np.testing.assert_array_equal(cropped[name], full[name])
                    np.testing.assert_array_equal(swept[name], motion.sticker_exposure_masks[name])

    def test_cached_raycasts_preserve_masks_with_overlapping_colored_surfaces(self):
        import numpy as np
        import apply_blender_cube_moves as generator
        from label_raycast import LabelRaycaster

        self.cubie.data.materials.append(bpy.data.materials.new("Red"))
        shell = self.cubie.copy()
        shell.data = self.cubie.data.copy()
        bpy.context.scene.collection.objects.link(shell)
        shell.parent = self.cubie
        shell.matrix_world = self.cubie.matrix_world
        shell.data.materials.clear()
        shell.data.materials.append(bpy.data.materials.new("Blue"))
        bpy.ops.mesh.primitive_cube_add(location=(0.6, -1.4, 0.7), scale=(0.3, 0.2, 0.65))
        occluder = bpy.context.object
        bpy.context.view_layer.update()
        for rolling in (False, True):
            with self.subTest(rolling=rolling), NativeMotionBlur(
                [self.cubie, occluder], pivot=(0, 0, 0), global_axis=(0, 0, 1), global_degrees=30,
                local_axes={self.cubie.name: (Vector((1, 0, 0)), 1)}, local_degrees=40,
                rolling=rolling, exposure_fraction=0.3,
            ) as motion:
                motion.label_raycaster = LabelRaycaster.build(
                    bpy.context.evaluated_depsgraph_get(), motion, [self.cubie],
                    generator.sticker_polygon_keys([self.cubie]),
                )
                self.assertIsNotNone(motion.label_raycaster)
                cached, cached_stickers = generator.render_visibility_class_map([self.cubie], [occluder], 128, 128, motion=motion)
                swept = motion.sticker_exposure_masks
                self.assertGreater(motion.label_raycaster.fallback_queries, 0)
                motion.label_raycaster = None
                reference, reference_stickers = generator.render_visibility_class_map([self.cubie], [occluder], 128, 128, motion=motion)
                np.testing.assert_array_equal(cached, reference)
                self.assertEqual(cached_stickers.keys(), reference_stickers.keys())
                for name in cached_stickers:
                    np.testing.assert_array_equal(cached_stickers[name], reference_stickers[name])
                    np.testing.assert_array_equal(swept[name], motion.sticker_exposure_masks[name])

    def test_cache_falls_back_for_independently_animated_geometry(self):
        from label_raycast import LabelRaycaster

        self.cubie.keyframe_insert("location", frame=1)
        self.cubie.location.x += 1
        self.cubie.keyframe_insert("location", frame=2)
        bpy.context.scene.frame_set(1)
        with self.motion() as motion:
            self.assertIsNone(LabelRaycaster.build(bpy.context.evaluated_depsgraph_get(), motion, [self.cubie]))

    def test_sticker_pixel_gate_uses_clear_patch_and_center_support(self):
        import apply_blender_cube_moves as generator

        self.assertEqual(generator.sticker_point_visibility(False, 7.99, 8), 0)
        self.assertEqual(generator.sticker_point_visibility(True, 7.99, 8), 0)
        self.assertEqual(generator.sticker_point_visibility(False, 8, 8), 2)
        self.assertEqual(generator.sticker_point_visibility(True, 8, 8), 1)
        self.assertEqual(generator.sticker_point_visibility(False, 25, 25, False), 1)
        self.assertEqual(generator.sticker_point_visibility(False, 24, 25, True), 0)

    def test_cryptomatte_id_conversion_preserves_finite_hash_bits(self):
        from rendered_visibility import cryptomatte_bits

        self.assertEqual(cryptomatte_bits("00000001"), 0x00800001)
        self.assertEqual(cryptomatte_bits("7f800001"), 0x7f000001)
        self.assertEqual(cryptomatte_bits("3f800000"), 0x3f800000)

    def test_native_rolling_render_matches_row_timed_raycast_silhouette(self):
        """Compare actual Cycles pixels to geometric scanline annotations."""
        import tempfile
        import numpy as np
        import apply_blender_cube_moves as generator

        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 32
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0
        scene.view_settings.gamma = 1
        size = 128
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.camera.data.lens = 70
        scene.render.image_settings.file_format = "PNG"
        scene.world = bpy.data.worlds.new("Black")
        scene.world.use_nodes = True
        next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND").inputs["Strength"].default_value = 0
        material = bpy.data.materials.new("White emission")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs[0], output.inputs[0])
        self.cubie.data.materials.clear()
        self.cubie.data.materials.append(material)
        from rendered_visibility import RenderedVisibility

        with self.motion(rolling=True, exposure_fraction=0.001) as motion:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "rolling.png"
                scene.render.filepath = str(path)
                original_crypto = scene.view_layers[0].use_pass_cryptomatte_object
                with RenderedVisibility(scene) as capture:
                    bpy.ops.render.render(write_still=True)
                    coverage = capture.read([self.cubie.name])[self.cubie.name]
                self.assertEqual(scene.view_layers[0].use_pass_cryptomatte_object, original_crypto)
                self.assertEqual(scene.render.image_settings.file_format, "PNG")
                image = bpy.data.images.load(str(path))
                pixels = np.asarray(image.pixels[:]).reshape(size, size, 4)[::-1, :, :3]
                # Byte-backed PNG pixels are display encoded; Cryptomatte
                # coverage is linear. Decode the factory sRGB display first.
                pixels = np.where(pixels <= 0.04045, pixels / 12.92, ((pixels + 0.055) / 1.055) ** 2.4)
                # White emission on black produces the same linear pixel
                # intensity as object coverage, including AA and rolling
                # shutter. This checks decoding, orientation and hash lookup.
                self.assertLess(float(np.max(np.abs(coverage - pixels[:, :, 0]))), 0.01)
                # Threshold at half the opaque object's linear intensity.
                intensity = pixels.max(axis=2)
                rendered = intensity > intensity.max() * 0.5
                bpy.data.images.remove(image)
            ownership, _ = generator.render_visibility_class_map([self.cubie], [], size, size, motion=motion)
            expected = ownership == 1
            iou = np.count_nonzero(rendered & expected) / np.count_nonzero(rendered | expected)
            # A frozen reference mask must fit worse, so the test verifies
            # row timing rather than merely a similar static silhouette.
            row_time = motion.row_time
            motion.row_time = lambda y, phase=0.5: 0.5
            reference, _ = generator.render_visibility_class_map([self.cubie], [], size, size, motion=motion)
            motion.row_time = row_time
            reference = reference == 1
            reference_iou = np.count_nonzero(rendered & reference) / np.count_nonzero(rendered | reference)
            print(f"Rolling silhouette IoU: {iou:.4f}; frozen reference: {reference_iou:.4f}")
            self.assertGreater(iou, reference_iou + 0.01)
            self.assertGreater(iou, 0.95, f"Native renderer / annotation timing mismatch: IoU={iou}")


suite = unittest.defaultTestLoader.loadTestsFromTestCase(NativeBlurTests)
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():
    raise SystemExit(1)
