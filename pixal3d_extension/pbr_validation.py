"""Check that an exported test-branch GLB retains its embedded UV/PBR maps."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


def inspect_glb_pbr(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("PBR output must be a regular GLB file")
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError("PBR output is a truncated GLB")
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("PBR output has an invalid GLB header")
    offset, document, binary_length = 12, None, 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("PBR output has a truncated chunk header")
        size, kind = struct.unpack_from("<II", data, offset)
        offset += 8
        if size % 4 or offset + size > len(data):
            raise ValueError("PBR output has an invalid chunk length")
        if kind == 0x4E4F534A:
            if document is not None:
                raise ValueError("PBR output has multiple JSON chunks")
            document = json.loads(data[offset:offset + size])
        elif kind == 0x004E4942:
            binary_length += size
        offset += size
    if not isinstance(document, dict) or not binary_length:
        raise ValueError("PBR output requires a JSON document and embedded binary data")
    buffers = document.get("buffers", [])
    if len(buffers) != 1 or buffers[0].get("uri") or buffers[0].get("byteLength", 0) > binary_length:
        raise ValueError("PBR output must contain a self-contained embedded buffer")

    def indexed(items: list, index: Any, label: str) -> dict:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(items):
            raise ValueError(f"PBR output has an invalid {label} index")
        value = items[index]
        if not isinstance(value, dict):
            raise ValueError(f"PBR output has an invalid {label}")
        return value

    def embedded_texture(slot: dict, label: str) -> None:
        texture = indexed(document.get("textures", []), slot.get("index"), label)
        source = texture.get("source")
        for extension in ("EXT_texture_webp", "KHR_texture_basisu"):
            if source is None:
                source = texture.get("extensions", {}).get(extension, {}).get("source")
        image = indexed(document.get("images", []), source, "texture image")
        if image.get("uri") or not image.get("mimeType", "").startswith("image/"):
            raise ValueError(f"PBR output {label} must be an embedded image")
        view = indexed(document.get("bufferViews", []), image.get("bufferView"), "image buffer view")
        start, size = view.get("byteOffset", 0), view.get("byteLength", 0)
        if view.get("buffer", 0) != 0 or start < 0 or size <= 0 or start + size > binary_length:
            raise ValueError(f"PBR output {label} references an empty or out-of-range image")

    primitives = [primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])]
    if not primitives:
        raise ValueError("PBR output contains no mesh primitives")
    for primitive in primitives:
        attributes = primitive.get("attributes", {})
        if primitive.get("mode", 4) != 4 or "POSITION" not in attributes or "TEXCOORD_0" not in attributes:
            raise ValueError("PBR output must retain a triangle mesh and UV coordinates")
        for name in ("POSITION", "TEXCOORD_0"):
            accessor = indexed(document.get("accessors", []), attributes[name], name)
            if accessor.get("count", 0) <= 0:
                raise ValueError(f"PBR output contains no {name} data")
        material = indexed(document.get("materials", []), primitive.get("material"), "material")
        pbr = material.get("pbrMetallicRoughness", {})
        for name in ("baseColorTexture", "metallicRoughnessTexture"):
            if not isinstance(pbr.get(name), dict):
                raise ValueError(f"PBR output lost its {name}; vertex-color export is not accepted")
            embedded_texture(pbr[name], name)
    return {"format": "glb", "primitives": len(primitives), "uv": True,
            "base_color_texture": True, "metallic_roughness_texture": True,
            "embedded_images": len(document.get("images", [])), "bytes": len(data)}
