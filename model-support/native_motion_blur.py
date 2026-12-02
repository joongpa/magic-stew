"""Temporary Cycles animation and row-timed geometric pose annotations.

No RGB subframes are rendered. Cycles integrates the exposure in one render;
annotation queries evaluate the same animation without shading an image.
"""

from __future__ import annotations

import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector


class NativeMotionBlur:
    """Compose layer and whole-cube motion using disposable animated pivots.

    ``shutter`` spans the complete motion interval, in Blender frames. With
    rolling shutter, ``exposure_fraction`` is Cycles' rolling_shutter_duration:
    per-row exposure = shutter * fraction, readout = shutter * (1 - fraction).
    Timing follows intern/cycles/kernel/camera/camera.h (camera_sample).
    The scan runs across this rendered image, which represents the pose ROI.
    """

    def __init__(
        self, objects, *, pivot, global_axis, global_degrees, local_axes=None,
        local_degrees=0.0, enabled=True, rolling=False, shutter=0.5,
        exposure_fraction=0.7, motion_steps=3,
    ):
        self.scene = bpy.context.scene
        self.objects = list(dict.fromkeys(objects))
        self.pivot = Vector(pivot)
        self.global_axis = Vector(global_axis).normalized()
        self.global_degrees = global_degrees
        self.local_axes = local_axes or {}
        self.local_degrees = local_degrees
        self.enabled = enabled
        self.rolling = enabled and rolling
        self.shutter = shutter
        self.exposure_fraction = exposure_fraction if self.rolling else 1.0
        self.motion_steps = motion_steps
        self.reference_frame = self.scene.frame_current + self.scene.frame_subframe
        self.pivots = []
        self.parents = []
        self.mesh_settings = []
        self.base_world = {}
        self.sticker_exposure_masks = {}
        self.label_raycaster = None

    @property
    def metadata(self):
        if not self.enabled:
            return None
        return {
            "method": "cycles_native_animation", "rgb_render_count": 1,
            "global_axis": list(self.global_axis),
            "pivot": list(self.pivot),
            "global_magnitude_degrees": self.global_degrees,
            "local_magnitude_degrees": self.local_degrees,
            "local_object_count": len(self.local_axes),
            "shutter_frames": self.shutter,
            "rolling_shutter": self.rolling,
            "exposure_fraction": self.exposure_fraction,
            "exposure_frames": self.shutter * self.exposure_fraction,
            "readout_frames_across_roi": self.shutter * (1 - self.exposure_fraction),
            "reference_frame": self.reference_frame,
            "motion_steps": self.motion_steps,
            "label_policy": "row_exposure_midpoint",
            "bbox_policy": "visible_support_at_exposure_start_mid_end",
        }

    def set_time(self, time):
        frame = self.reference_frame + (time - 0.5) * self.shutter
        if abs(self.scene.frame_current_final - frame) > 1e-6:
            integer = math.floor(frame)
            self.scene.frame_set(integer, subframe=frame - integer)
        if self.label_raycaster is not None:
            self.label_raycaster.update()

    def set_label_time(self, time):
        if self.label_raycaster is None:
            self.set_time(time)
        else:
            self.label_raycaster.set_frame(self.reference_frame + (time - 0.5) * self.shutter)

    def row_time(self, y, phase=0.5):
        if not self.rolling:
            return phase
        height = self.scene.render.resolution_y
        # Cycles uses an integer, bottom-origin scanline. Our coordinates are
        # top-origin, so its `1 - y / height` becomes `(top_row + 1) / height`.
        row = min(height - 1, max(0, math.floor(y)))
        return (row + 1) / height * (1 - self.exposure_fraction) + phase * self.exposure_fraction

    def _pivot(self, name, axis, degrees, parent=None):
        obj = bpy.data.objects.new(name, None)
        self.scene.collection.objects.link(obj)
        self.pivots.append(obj)
        obj.rotation_mode = "QUATERNION"
        if parent is None:
            obj.location = self.pivot
        else:
            obj.parent = parent
        for time in (0.0, 0.25, 0.5, 0.75, 1.0):
            obj.rotation_quaternion = Quaternion(axis, math.radians(degrees) * (time - 0.5))
            obj.keyframe_insert("rotation_quaternion", frame=self.reference_frame + (time - 0.5) * self.shutter)
        # Quaternion component interpolation is smooth with closely spaced
        # samples. Explicit linear interpolation avoids Bezier easing.
        action = obj.animation_data.action
        curves = []
        if hasattr(action, "slots"):
            for slot in action.slots:
                for layer in action.layers:
                    for strip in layer.strips:
                        bag = strip.channelbag(slot)
                        if bag:
                            curves.extend(bag.fcurves)
        else:
            curves.extend(action.fcurves)
        for curve in curves:
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
        obj.rotation_quaternion = Quaternion()
        return obj

    def __enter__(self):
        scene = self.scene
        self.saved_settings = (
            scene.render.use_motion_blur, scene.render.motion_blur_shutter,
            scene.render.motion_blur_position, scene.cycles.rolling_shutter_type,
            scene.cycles.rolling_shutter_duration,
        )
        try:
            scene.render.use_motion_blur = self.enabled
            if not self.enabled:
                return self
            scene.render.motion_blur_shutter = self.shutter
            scene.render.motion_blur_position = "CENTER"
            scene.cycles.rolling_shutter_type = "TOP" if self.rolling else "NONE"
            scene.cycles.rolling_shutter_duration = self.exposure_fraction
            # Use a rectangular exposure; do not inherit a source file's
            # artistic shutter curve. Restore it when the context exits.
            curve = scene.render.motion_blur_shutter_curve
            self.saved_curve = [(p.location.copy(), p.handle_type) for p in curve.curves[0].points]
            for point in curve.curves[0].points:
                point.location.y = 1.0
            curve.update()
            self.base_world = {obj.name: obj.matrix_world.copy() for obj in bpy.data.objects}
            root = self._pivot("SyntheticBlur.Global", self.global_axis, self.global_degrees)
            groups = {}
            for obj in self.objects:
                parent = root
                if obj.name in self.local_axes:
                    axis, scale = self.local_axes[obj.name]
                    key = (*tuple(round(float(v), 6) for v in axis), scale)
                    if key not in groups:
                        groups[key] = self._pivot(
                            "SyntheticBlur.Layer", axis, self.local_degrees * scale, root,
                        )
                    parent = groups[key]
                self.parents.append((obj, obj.parent, obj.matrix_parent_inverse.copy(), obj.matrix_basis.copy()))
                obj.parent = parent
                obj.matrix_parent_inverse = Matrix.Translation(-self.pivot)
                obj.matrix_basis = self.base_world[obj.name]
            for obj in bpy.data.objects:
                if obj.type == "MESH" and self._moving_ancestor(obj):
                    self.mesh_settings.append((obj, obj.cycles.use_motion_blur, obj.cycles.motion_steps))
                    obj.cycles.use_motion_blur = True
                    obj.cycles.motion_steps = self.motion_steps
            # Force dependency evaluation even if the reference time did not change.
            scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
            self.set_time(0.5)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _moving_ancestor(self, obj):
        while obj is not None:
            if obj in self.pivots:
                return True
            obj = obj.parent
        return False

    def __exit__(self, *_):
        self.set_time(0.5)
        self.label_raycaster = None
        for obj, parent, inverse, basis in self.parents:
            obj.parent = parent
            obj.matrix_parent_inverse = inverse
            obj.matrix_basis = basis
        for obj, enabled, steps in self.mesh_settings:
            obj.cycles.use_motion_blur = enabled
            obj.cycles.motion_steps = steps
        for obj in reversed(self.pivots):
            action = obj.animation_data.action if obj.animation_data else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if action is not None and action.users == 0:
                bpy.data.actions.remove(action)
        (self.scene.render.use_motion_blur, self.scene.render.motion_blur_shutter,
         self.scene.render.motion_blur_position, self.scene.cycles.rolling_shutter_type,
         self.scene.cycles.rolling_shutter_duration) = self.saved_settings
        if hasattr(self, "saved_curve"):
            curve = self.scene.render.motion_blur_shutter_curve
            for point, (location, handle) in zip(curve.curves[0].points, self.saved_curve):
                point.location = location
                point.handle_type = handle
            curve.update()
        self.scene.frame_set(math.floor(self.reference_frame), subframe=self.reference_frame % 1)
        return False

    def project_spec(self, spec, occlusion_query=None):
        """Attach the reference geometry to its source, then solve scanline time.

        Label geometry remains at the returned point's capture time for ray tests.
        Points with a non-convergent scanline solution are flagged for omission.
        """
        obj = bpy.data.objects[str(spec["source_object"])]
        inverse = self.base_world[obj.name].inverted()
        local_point = inverse @ spec["point"]
        camera = self.scene.camera
        width, height = self.scene.render.resolution_x, self.scene.render.resolution_y

        def evaluate(time):
            self.set_label_time(time)
            matrix = self.label_raycaster.matrix_for(obj.name) if self.label_raycaster is not None else obj.matrix_world.copy()
            point = matrix @ local_point
            ndc = world_to_camera_view(self.scene, camera, point)
            return matrix, point, (ndc.x * width, (1 - ndc.y) * height), ndc.z

        time = 0.5
        for _ in range(12):
            matrix, point, projected, depth = evaluate(time)
            next_time = self.row_time(projected[1])
            if abs(next_time - time) < 1e-6:
                break
            time = next_time
        else:
            # Bisection handles fast vertical movement that defeats fixed-point
            # iteration. The final residual still rejects scanline discontinuities.
            lo, hi = 0.0, 1.0
            for _ in range(24):
                time = (lo + hi) / 2
                matrix, point, projected, depth = evaluate(time)
                if self.row_time(projected[1]) > time:
                    lo = time
                else:
                    hi = time
        matrix, point, projected, depth = evaluate(time)
        residual = abs(self.row_time(projected[1]) - time)
        delta = matrix @ inverse
        normal_matrix = delta.to_3x3().inverted().transposed()
        transformed = {**spec, "point": point}
        if "normals" in spec:
            transformed["normals"] = [(normal_matrix @ n).normalized() for n in spec["normals"]]
        if "normal" in spec:
            transformed["normal"] = (normal_matrix @ spec["normal"]).normalized()
        if "world_polygons" in spec:
            transformed["world_polygons"] = [[delta @ v for v in poly] for poly in spec["world_polygons"]]
        reference = world_to_camera_view(self.scene, camera, spec["point"])
        ends = []
        occluders = []
        for phase in (0.0, 1.0):
            _, endpoint, xy, _ = evaluate(self.row_time(projected[1], phase))
            ends.append(xy)
            if occlusion_query is not None:
                occluders.append(occlusion_query(endpoint))
        self.set_label_time(time)
        if occlusion_query is not None:
            occluders.insert(1, occlusion_query(point))
        valid = depth > 0 and residual < 1e-5 and 0 <= projected[0] < width and 0 <= projected[1] < height
        metadata = {
            "reference_world_point": list(spec["point"]),
            "reference_pixel_point": [reference.x * width, (1 - reference.y) * height],
            "capture_time": time, "scanline_time_residual": residual,
            "exposure_motion_px": math.dist(*ends),
            "large_exposure_motion": math.dist(*ends) > 8 * min(width, height) / 128,
            "exposure_occluders_start_mid_end": occluders,
            "visibility_changes_during_exposure": len({value is not None for value in occluders}) > 1,
            "label_policy": "row_exposure_midpoint", "motion_label_valid": valid,
        }
        return transformed, projected if valid else None, metadata
