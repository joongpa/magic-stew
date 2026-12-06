"""Reference-pose BVHs for label rays under rigid animated blur pivots."""

import math

from mathutils import Matrix, Quaternion
from mathutils.bvhtree import BVHTree


def independently_animated(data):
    animation = getattr(data, "animation_data", None)
    if animation is None:
        return False
    return bool(animation.drivers or animation.nla_tracks or (
        animation.action and animation.action.frame_range[1] > animation.action.frame_range[0]
    ))


class LabelRaycaster:
    @classmethod
    def build(cls, depsgraph, motion, cube_roots, sticker_keys=None):
        import numpy as np

        pivots = {obj.name for obj in motion.pivots}
        roots = {obj.name for obj in cube_roots}
        objects = []
        if independently_animated(motion.scene.camera):
            return None
        for instance in depsgraph.object_instances:
            if instance.is_instance:
                return None
            if instance.object.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                objects.append(instance.object.original)
        for obj in objects:
            ancestor = obj
            cube_family = False
            while ancestor is not None:
                cube_family |= ancestor.name in roots
                if ancestor.name not in pivots and independently_animated(ancestor):
                    return None
                ancestor = ancestor.parent
            if independently_animated(obj.data) or independently_animated(getattr(obj.data, "shape_keys", None)):
                return None
            for modifier in obj.modifiers:
                if cube_family and modifier.type not in {"ARMATURE", "WEIGHTED_NORMAL"}:
                    return None
                if modifier.type not in {"ARMATURE", "SUBSURF", "BEVEL", "WEIGHTED_NORMAL", "SOLIDIFY", "DECIMATE", "TRIANGULATE"}:
                    return None
                if modifier.type == "ARMATURE" and independently_animated(modifier.object):
                    return None
        result = cls()
        result.groups = []
        result.families = {}
        result.family_for_object = {}
        result.depsgraph = depsgraph
        result.scene = motion.scene
        result.sticker_keys = sticker_keys or {}
        result.fallback_queries = 0
        result.reference_world = {obj.name: obj.matrix_world.copy() for obj in objects}
        result.object_group = {}
        result.pivot_inputs = []
        for pivot in motion.pivots:
            action = pivot.animation_data.action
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
            curves = sorted((curve for curve in curves if curve.data_path == "rotation_quaternion"), key=lambda curve: curve.array_index)
            result.pivot_inputs.append((pivot.name, pivot.parent.name if pivot.parent else None, pivot.location.copy(), curves))
        geometry = {}
        for obj in objects:
            if obj.hide_render or not obj.visible_camera or not obj.visible_get():
                continue
            ancestor = obj
            family = None
            while ancestor is not None:
                if ancestor.name in roots:
                    family = ancestor
                    break
                ancestor = ancestor.parent
            if family is not None:
                result.family_for_object[obj.name] = family.name
                result.families.setdefault(family.name, []).append({
                    "object": obj, "tree": BVHTree.FromObject(obj, depsgraph),
                    "keys": result.sticker_keys.get(obj.name),
                })
            ancestor = obj
            while ancestor is not None and ancestor.name not in pivots:
                ancestor = ancestor.parent
            result.object_group[obj.name] = ancestor
            group = geometry.setdefault(ancestor, {"vertices": [], "triangles": [], "owners": []})
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            if mesh is None:
                return None
            try:
                mesh.calc_loop_triangles()
                vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
                mesh.vertices.foreach_get("co", vertices.ravel())
                transform = np.asarray(evaluated.matrix_world, dtype=np.float32)[:3]
                # Keep the same float32 multiply/add order as Matrix @ Vector.
                world = vertices[:, :1] * transform[:, 0]
                world += vertices[:, 1:2] * transform[:, 1]
                world += vertices[:, 2:] * transform[:, 2]
                world += transform[:, 3]
                triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
                mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
                triangles += len(group["vertices"])
                polygons = np.empty(len(triangles), dtype=np.int32)
                mesh.loop_triangles.foreach_get("polygon_index", polygons)
                group["vertices"].extend(world.tolist())
                group["triangles"].extend(triangles.tolist())
                group["owners"].extend((obj, polygon) for polygon in polygons.tolist())
            finally:
                evaluated.to_mesh_clear()
        for name, family in result.families.items():
            family.sort(key=lambda member: member["object"].name != name)
        for pivot, group in geometry.items():
            if group["triangles"]:
                result.groups.append({
                    "pivot": pivot, "reference_inverse": pivot.matrix_world.inverted() if pivot else None,
                    "tree": BVHTree.FromPolygons(group["vertices"], group["triangles"], all_triangles=True),
                    "owners": group["owners"],
                })
        result.group_by_pivot = {group["pivot"]: group for group in result.groups}
        result.update()
        return result

    def update(self):
        self.frame = self.scene.frame_current_final
        self.matrix_cache = {}
        for group in self.groups:
            if group["pivot"] is not None:
                delta = group["pivot"].matrix_world @ group["reference_inverse"]
                group["delta"] = delta
                group["inverse"] = delta.inverted()
                group["rotation_inverse"] = group["inverse"].to_3x3()
        for family in self.families.values():
            for member in family:
                matrix = member["object"].matrix_world.copy()
                member["matrix"] = matrix
                member["inverse"] = matrix.inverted()
                member["rotation_inverse"] = member["inverse"].to_3x3()
                member["normal_matrix"] = member["rotation_inverse"].transposed()

    def set_frame(self, frame):
        """Evaluate the same quaternion curves without reevaluating the scene."""
        if abs(frame - self.frame) < 1e-6:
            return
        self.frame = frame
        self.matrix_cache = {}
        worlds = {}
        for name, parent, location, curves in self.pivot_inputs:
            rotation = Quaternion(tuple(curve.evaluate(frame) for curve in curves)).normalized()
            matrix = Matrix.Translation(location) @ rotation.to_matrix().to_4x4()
            worlds[name] = worlds[parent] @ matrix if parent in worlds else matrix
        self.deltas = {}
        for group in self.groups:
            if group["pivot"] is not None:
                delta = worlds[group["pivot"].name] @ group["reference_inverse"]
                self.deltas[group["pivot"]] = delta
                group["delta"] = delta
                group["inverse"] = delta.inverted()
                group["rotation_inverse"] = group["inverse"].to_3x3()
        for family in self.families.values():
            for member in family:
                matrix = self.matrix_for(member["object"].name)
                member["matrix"] = matrix
                member["inverse"] = matrix.inverted()
                member["rotation_inverse"] = member["inverse"].to_3x3()
                member["normal_matrix"] = member["rotation_inverse"].transposed()

    def matrix_for(self, name):
        if name not in self.matrix_cache:
            pivot = self.object_group[name]
            if pivot is None:
                self.matrix_cache[name] = self.reference_world[name]
            else:
                group = self.group_by_pivot[pivot]
                self.matrix_cache[name] = group["delta"] @ self.reference_world[name]
        return self.matrix_cache[name]

    def ray_cast(self, origin, direction, distance=1e30):
        max_distance = distance
        closest = None
        for group in self.groups:
            if group["pivot"] is None:
                ray_origin, ray_direction = origin, direction
            else:
                ray_origin = group["inverse"] @ origin
                ray_direction = group["rotation_inverse"] @ direction
            location, normal, index, hit_distance = group["tree"].ray_cast(ray_origin, ray_direction, distance)
            if index is not None:
                distance = hit_distance
                obj, polygon = group["owners"][index]
                closest = group, location, normal, obj, polygon
        if closest is None:
            return False, None, None, -1, None, None
        group, location, normal, obj, polygon = closest
        family = self.families.get(self.family_for_object.get(obj.name))
        if family is not None:
            # Body meshes and their colored shells overlap. Resolve that
            # family in each original mesh's local coordinates, matching
            # Blender's intersection precision rather than merged-world BVH
            # precision at coincident colored surfaces.
            best = None
            distance += 1e-4
            candidates = []
            for member in family:
                local_direction = member["rotation_inverse"] @ direction
                scale = local_direction.length
                local_direction /= scale
                hit, hit_normal, hit_polygon, hit_distance = member["tree"].ray_cast(
                    member["inverse"] @ origin, local_direction, (distance + 1e-4) * scale,
                )
                if hit_polygon is not None:
                    hit_distance /= scale
                    key = member["keys"][hit_polygon] if member["keys"] is not None else member["object"].name
                    candidates.append((hit_distance, key))
                    if best is None or hit_distance < distance:
                        distance = hit_distance
                        best = member, hit, hit_normal, hit_polygon
            if best is not None:
                identities = {key for hit_distance, key in candidates if abs(hit_distance - distance) <= 1e-4}
                if len(identities) > 1:
                    self.fallback_queries += 1
                    if abs(self.scene.frame_current_final - self.frame) > 1e-6:
                        self.scene.frame_set(math.floor(self.frame), subframe=self.frame % 1)
                    return self.scene.ray_cast(self.depsgraph, origin, direction, distance=max_distance)
                member, hit, normal, polygon = best
                obj = member["object"]
                return True, member["matrix"] @ hit, (member["normal_matrix"] @ normal).normalized(), polygon, obj, member["matrix"]
        if group["pivot"] is not None:
            location = group["delta"] @ location
            normal = group["delta"].to_3x3() @ normal
        return True, location, normal, polygon, obj, self.matrix_for(obj.name)
