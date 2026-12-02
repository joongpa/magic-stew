"""Read sticker coverage from the same Cycles render used for training RGB.

The small EXR reader handles only the uncompressed scanline files we write,
including Blender 5 multipart output. No optional OpenEXR package is needed.
Layout: openexr.com/en/latest/OpenEXRFileLayout.html
IDs/coverage: github.com/Psyop/Cryptomatte/specification
"""

from __future__ import annotations

import io
import json
import struct
import tempfile
from pathlib import Path

import bpy


def _string(stream):
    value = bytearray()
    while True:
        byte = stream.read(1)
        if not byte:
            raise ValueError("Truncated EXR string")
        if byte == b"\0":
            return value.decode("utf-8")
        value.extend(byte)


def cryptomatte_bits(value):
    bits = int(value, 16)
    if ((bits >> 23) & 255) in (0, 255):
        bits ^= 1 << 23
    return bits


def read_object_coverage(path, object_names, layer_name):
    import numpy as np

    with Path(path).open("rb") as stream:
        magic, version = struct.unpack("<II", stream.read(8))
        if magic != 20000630 or version & (0x200 | 0x800):
            raise ValueError("Expected a scanline OpenEXR render")
        multipart = bool(version & 0x1000)
        headers = []
        while True:
            header = {}
            while name := _string(stream):
                _type = _string(stream)
                size = struct.unpack("<I", stream.read(4))[0]
                header[name] = stream.read(size)
            headers.append(header)
            if not multipart:
                break
            if stream.peek(1)[:1] == b"\0":
                stream.read(1)
                break
        channels = {}
        manifest = None
        shape = None
        for part, header in enumerate(headers):
            if header["compression"] != b"\0":
                raise ValueError("Expected uncompressed EXR render passes")
            x0, y0, x1, y1 = struct.unpack("<4i", header["dataWindow"])
            width, height = x1 - x0 + 1, y1 - y0 + 1
            count = struct.unpack("<I", header["chunkCount"])[0] if multipart else height
            offsets = struct.unpack(f"<{count}Q", stream.read(count * 8))
            header["_offsets"] = offsets
            for name, value in header.items():
                if name.endswith("/name") and isinstance(value, bytes) and value.decode() == layer_name:
                    manifest = json.loads(header[name[:-4] + "manifest"])
            source = io.BytesIO(header["channels"])
            descriptors = []
            while name := _string(source):
                pixel_type, _linear, xs, ys = struct.unpack("<iB3xii", source.read(16))
                if xs != 1 or ys != 1:
                    raise ValueError("Subsampled render channels are unsupported")
                descriptors.append((name, pixel_type))
            selected = [name for name, _type in descriptors if name.startswith(layer_name)]
            if not selected:
                continue
            shape = height, width
            arrays = {name: np.empty(shape, dtype=np.float32) for name in selected}
            saved = stream.tell()
            for offset in offsets:
                stream.seek(offset)
                if multipart and struct.unpack("<I", stream.read(4))[0] != part:
                    raise ValueError("Unexpected EXR part index")
                y, byte_count = struct.unpack("<iI", stream.read(8))
                row = stream.read(byte_count)
                cursor = 0
                for name, pixel_type in descriptors:
                    dtype = {0: "<u4", 1: "<f2", 2: "<f4"}[pixel_type]
                    size = width * np.dtype(dtype).itemsize
                    if name in arrays:
                        if pixel_type != 2:
                            raise ValueError("Cryptomatte IDs must retain 32-bit precision")
                        arrays[name][y - y0] = np.frombuffer(row, dtype=dtype, count=width, offset=cursor)
                    cursor += size
                if cursor != byte_count:
                    raise ValueError("Unexpected EXR scanline size")
            channels.update(arrays)
            stream.seek(saved)
    if manifest is None or shape is None:
        raise ValueError("Object Cryptomatte passes are missing from the render")
    masks = {name: np.zeros(shape, dtype=np.float32) for name in object_names}
    for channel in channels:
        suffix = channel.rsplit(".", 1)[-1].lower()
        if suffix not in ("r", "b"):
            continue
        prefix = channel.rsplit(".", 1)[0]
        coverage_name = prefix + (".g" if suffix == "r" else ".a")
        if coverage_name not in channels:
            coverage_name = prefix + (".G" if suffix == "r" else ".A")
        ids = channels[channel].view(np.uint32)
        coverage = channels[coverage_name]
        for name, mask in masks.items():
            if name in manifest:
                mask += np.where(ids == cryptomatte_bits(manifest[name]), coverage, 0)
    for mask in masks.values():
        np.clip(mask, 0, 1, out=mask)
    return masks


class RenderedVisibility:
    def __init__(self, scene):
        self.scene = scene
        self.layer = bpy.context.view_layer

    def __enter__(self):
        self.saved = (self.layer.use_pass_cryptomatte_object, self.layer.pass_cryptomatte_depth,
                      self.layer.use_pass_cryptomatte_accurate)
        self.layer.use_pass_cryptomatte_object = True
        self.layer.pass_cryptomatte_depth = 16
        self.layer.use_pass_cryptomatte_accurate = True
        return self

    def read(self, object_names):
        settings = self.scene.render.image_settings
        saved = (getattr(settings, "media_type", None), settings.file_format, settings.color_depth,
                 settings.exr_codec, settings.color_mode)
        try:
            if saved[0] is not None:
                settings.media_type = "MULTI_LAYER_IMAGE"
            settings.file_format = "OPEN_EXR_MULTILAYER"
            settings.color_depth = "32"
            settings.exr_codec = "NONE"
            with tempfile.TemporaryDirectory(prefix="cube-visibility-") as directory:
                path = Path(directory) / "coverage.exr"
                bpy.data.images["Render Result"].save_render(str(path), scene=self.scene)
                return read_object_coverage(path, object_names, f"{self.layer.name}.CryptoObject")
        finally:
            if saved[0] is not None:
                settings.media_type = saved[0]
            settings.file_format, settings.color_depth, settings.exr_codec = saved[1:4]
            settings.color_mode = saved[4]

    def __exit__(self, *_):
        (self.layer.use_pass_cryptomatte_object, self.layer.pass_cryptomatte_depth,
         self.layer.use_pass_cryptomatte_accurate) = self.saved
