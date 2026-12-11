"""MPS adapters for the pinned Pixal3D Python core, including its MV overlay.

Setup patches only audited Python call sites. It never replaces checkpoint
configurations, weights, model classes, the MV projection algorithm, or CUDA
APIs process-wide. Native modules come from the pinned Pixal3D-mac extern tree.
See docs/metal-source-notice.md for source attribution and hardware limits.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any


PATCH_VERSION = 1
PATCH_MARKER = ".modly-mps-core.json"
MAC_DONOR_COMMIT = "0be9e69a729432323dfb60a418801e5e9e7a1437"
CORE_SOURCE_HASHES = {
    "models/sc_vaes/fdg_vae.py": "9e082e783ae86174ca2671ae33b6a1134a980fcbea8f168fa35a6800d19eebcb",
    "modules/sparse/basic.py": "99dbcb7298238fdb6b6d47918ec068f618c68067653489d22b32c136c1ae0e78",
    "modules/sparse/attention/full_attn.py": "3b1720ef5bc19bcb95c1926228c5c433375f002dc151d0618e25626443953483",
    "pipelines/pixal3d_image_to_3d.py": "3f4c70d25159f8cd204c951e56287cf7b1c2c0f70749318eaa2e7b7a43839db8",
    "pipelines/rembg/BiRefNet.py": "f0d1148ad4f8ac8dcfeea5f5eb296913d009a5230feb6708a28a50f070a22487",
    "trainers/flow_matching/mixins/image_conditioned_proj.py": "3e02246e00a047d1bc8be170a4313632c32a4077b22447f044956b9810340f56",
    "representations/mesh/base.py": "b3f91a0c59f2614271773b2fe3c5dcf3b66332a006366265b93456de7fb5eb4d",
}


def _core_root() -> Path:
    # Resolving the top-level spec does not execute Pixal3D or import CUDA deps.
    spec = importlib.util.find_spec("pixal3d")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Pixal3D core is missing. Run extension Repair.")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    if source.count(old) != count:
        raise RuntimeError(f"Audited MPS patch anchor changed: {old[:90]!r}")
    return source.replace(old, new)


def _patched_source(relative: str, source: str) -> str:
    if relative == "models/sc_vaes/fdg_vae.py":
        source = _replace(source,
            "from o_voxel.convert import flexible_dual_grid_to_mesh",
            "from pixal3d_extension.metal_fdg import flexible_dual_grid_to_mesh")
    elif relative == "modules/sparse/basic.py":
        source = _replace(source,
            "red = torch.segment_reduce(red, reduce=op, lengths=self.seqlen)",
            "from pixal3d_extension.metal_backend import segment_reduce\n"
            "        red = segment_reduce(red, op, self.seqlen)")
    elif relative == "modules/sparse/attention/full_attn.py":
        source = _replace(source,
            "from torch.nn.functional import scaled_dot_product_attention as _sdpa",
            "from pixal3d_extension.metal_backend import sparse_sdpa as _sdpa")
    elif relative == "pipelines/pixal3d_image_to_3d.py":
        source = _replace(source, "from .base import Pipeline",
            "from .base import Pipeline\n"
            "from pixal3d_extension.metal_backend import empty_cache, synchronize")
        source = _replace(source, "torch.cuda.synchronize()", "synchronize(self.device)")
        source = _replace(source, "torch.cuda.empty_cache()", "empty_cache(self.device)", 5)
    elif relative == "pipelines/rembg/BiRefNet.py":
        source = _replace(source, '.unsqueeze(0).to("cuda")',
            '.unsqueeze(0).to(next(self.model.parameters()).device)')
    elif relative == "trainers/flow_matching/mixins/image_conditioned_proj.py":
        source = _replace(source, "with torch.amp.autocast('cuda', enabled=False):",
            "with torch.amp.autocast(transform_matrix.device.type, enabled=False):")
        source = _replace(source, "torch.linalg.inv(C0f)",
            "_modly_matrix_inverse(C0f)")
        source = _replace(source, "import torch\n",
            "import torch\nfrom pixal3d_extension.metal_backend import matrix_inverse as _modly_matrix_inverse\n")
        # Both projection extractors construct a list batch here. Their model
        # parameters already identify the correct runtime device, including
        # CPU while a low-memory stage is offloaded.
        old = "image = torch.stack(image).cuda()"
        first = source.find(old)
        if first < 0 or source.count(old) != 2:
            raise RuntimeError("Projection extractor device anchors changed")
        source = source[:first] + source[first:].replace(old,
            "image = torch.stack(image).to(next(self.model.parameters()).device)", 1)
        source = _replace(source, old,
            "image = torch.stack(image).to(next(self.dino_model.parameters()).device)")
    elif relative == "representations/mesh/base.py":
        # Metal CuMesh accepts CPU buffers on unified memory. Preserve all
        # cleaning operations and move returned tensors to the original device.
        source = _replace(source, "self.vertices.clone().cuda().contiguous()",
            "self.vertices.detach().to('cpu').contiguous()", 3)
        source = _replace(source, "self.faces.clone().cuda().contiguous()",
            "self.faces.detach().to('cpu').contiguous()", 3)
        source = _replace(source, "mesh.remove_faces(face_mask)",
            "mesh.remove_faces(face_mask.to('cpu'))")
    else:
        raise RuntimeError(f"Unknown MPS core file: {relative}")
    return "# Modly audited MPS compatibility patch v1\n" + source


def apply_mps_core_patches(core_root: Path | None = None) -> dict[str, Any]:
    """Apply an atomic, hash-guarded overlay to the installed MV Python core.

    A source mismatch fails before any file is written. Repair may reinstall
    the wheel and call this again. Only the extension's own venv is patched by
    setup; no source files in another extension or model directory are touched.
    """
    root = Path(core_root).resolve() if core_root is not None else _core_root()
    marker_path = root / PATCH_MARKER
    old_marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    planned: dict[str, bytes] = {}
    for relative, expected in CORE_SOURCE_HASHES.items():
        data = (root / relative).read_bytes()
        if _sha(data) == expected:
            planned[relative] = _patched_source(relative, data.decode("utf-8")).encode("utf-8")
        elif (old_marker.get("version") == PATCH_VERSION
              and old_marker.get("files", {}).get(relative) == _sha(data)):
            planned[relative] = data
        else:
            raise RuntimeError(f"Unsupported Pixal3D core bytes in {relative}; "
                               "Repair must install the pinned MV wheel before MPS patching.")
    # Verify both MV classes remain present; this guards against accidentally
    # replacing the September MV core with the older single-view Mac fork.
    if not (root / "pipelines/pixal3d_mv_image_to_3d.py").is_file():
        raise RuntimeError("MPS setup requires the Pixal3D multiview core overlay")
    if b"class DinoV3ProjMultiViewFeatureExtractor" not in planned[
            "trainers/flow_matching/mixins/image_conditioned_proj.py"]:
        raise RuntimeError("Pixal3D multiview projection class is missing")
    for relative, data in planned.items():
        compile(data, str(root / relative), "exec")
    for relative, data in planned.items():
        target = root / relative
        if target.read_bytes() != data:
            temporary = target.with_name(target.name + ".modly-mps-tmp")
            temporary.write_bytes(data)
            temporary.replace(target)
    report = {"version": PATCH_VERSION, "donor": MAC_DONOR_COMMIT,
              "files": {name: _sha(data) for name, data in planned.items()}}
    temporary = marker_path.with_name(marker_path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(marker_path)
    return report


def verify_mps_core_patches(core_root: Path | None = None) -> None:
    root = Path(core_root).resolve() if core_root is not None else _core_root()
    marker = root / PATCH_MARKER
    if not marker.is_file():
        raise RuntimeError("The MPS core overlay is missing. Run extension Repair.")
    report = json.loads(marker.read_text())
    if report.get("version") != PATCH_VERSION or set(report.get("files", {})) != set(CORE_SOURCE_HASHES):
        raise RuntimeError("The MPS core overlay is outdated. Run extension Repair.")
    for relative, expected in report["files"].items():
        if _sha((root / relative).read_bytes()) != expected:
            raise RuntimeError(f"MPS core changed after setup ({relative}). Run extension Repair.")


def empty_cache(device: Any) -> None:
    import torch
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.empty_cache()
    elif kind == "cuda":
        torch.cuda.empty_cache()


def synchronize(device: Any) -> None:
    import torch
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.synchronize()
    elif kind == "cuda":
        torch.cuda.synchronize()


def matrix_inverse(matrix: Any) -> Any:
    """Small camera inverses on CPU; preserve fp32 computation and MV formula."""
    import torch
    if matrix.device.type == "mps":
        return torch.linalg.inv(matrix.cpu()).to(matrix.device)
    return torch.linalg.inv(matrix)


def segment_reduce(values: Any, operation: str, lengths: Any) -> Any:
    """Equivalent contiguous segment reduction for MPS's missing operator."""
    import torch
    if operation not in {"sum", "mean", "prod"}:
        raise ValueError(f"Unsupported segment reduction: {operation}")
    lengths_list = [int(x) for x in lengths.detach().cpu().tolist()]
    if any(x < 0 for x in lengths_list) or sum(lengths_list) != values.shape[0]:
        raise ValueError("Segment lengths must partition the values tensor")
    if not lengths_list:
        return values.new_empty((0, *values.shape[1:]))
    chunks = torch.split(values, lengths_list, dim=0)
    # torch.mean(empty) == NaN, sum(empty) == 0, prod(empty) == 1, matching
    # torch.segment_reduce's defaults. No global Torch operation is patched.
    return torch.stack([getattr(chunk, operation)(dim=0) for chunk in chunks])


def chunked_fp32_attention(query: Any, key: Any, value: Any,
                           *, score_budget_bytes: int = 64 * 1024 * 1024) -> Any:
    """Full attention with bounded query tiles and fp32 accumulation.

    Each call represents a single *unpadded* sequence from the current core's
    sparse attention dispatcher. All keys participate in every query softmax;
    tiling never averages independent softmaxes or changes attention windows.
    """
    import torch
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Attention expects [batch, heads, length, channels]")
    if query.shape[:2] != key.shape[:2] or key.shape[:3] != value.shape[:3]:
        raise ValueError("Attention batch, heads, or key/value lengths differ")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("Query and key channel counts differ")
    if score_budget_bytes <= 0:
        raise ValueError("Attention score budget must be positive")
    if key.shape[-2] == 0:
        return query.new_zeros((*query.shape[:-1], value.shape[-1]))
    row_bytes = max(1, math.prod(query.shape[:2]) * key.shape[-2] * 4)
    # Two score-sized temporaries may coexist during softmax.
    tile = max(1, min(512, score_budget_bytes // (2 * row_bytes)))
    kt = key.float().transpose(-2, -1)
    vf = value.float()
    output = query.new_empty((*query.shape[:-1], value.shape[-1]))
    scale = query.shape[-1] ** -0.5
    for start in range(0, query.shape[-2], tile):
        stop = min(start + tile, query.shape[-2])
        scores = torch.matmul(query[..., start:stop, :].float(), kt) * scale
        weights = scores.softmax(dim=-1)
        output[..., start:stop, :] = torch.matmul(weights, vf).to(query.dtype)
    return output


def sparse_sdpa(query: Any, key: Any, value: Any) -> Any:
    if query.device.type == "mps":
        return chunked_fp32_attention(query, key, value)
    from torch.nn.functional import scaled_dot_product_attention
    return scaled_dot_product_attention(query, key, value)


def install_mps_export_compat() -> None:
    """Keep the complete Metal PBR exporter and normalize its tensor boundary."""
    import torch
    from o_voxel import postprocess
    if (getattr(postprocess, "_BACKEND", None) != "metal"
            or not getattr(postprocess, "_HAS_GPU_DEPS", False)
            or not getattr(postprocess, "_HAS_FLEX_GEMM", False)):
        raise RuntimeError("Metal PBR dependencies are incomplete (mtlmesh, mtldiffrast, "
                           "mtlbvh, mtlgemm). Run extension Repair; PBR cannot be bypassed.")
    if getattr(postprocess.to_glb, "_modly_mps_export", False):
        return
    original_sample = postprocess._grid_sample_3d

    def sample_flat(feats, coords, shape, grid, mode="trilinear"):
        out = original_sample(feats, coords, shape, grid, mode=mode)
        samples, channels = int(grid.shape[1]), int(shape[1])
        if out.ndim == 3 and tuple(out.shape) == (1, samples, channels):
            return out.reshape(samples, channels)
        if out.ndim == 2 and tuple(out.shape) == (channels, samples) and samples != channels:
            return out.T.contiguous()
        if tuple(out.shape) != (samples, channels):
            raise RuntimeError(f"Unexpected Metal PBR sample shape: {tuple(out.shape)}")
        return out

    original_export = postprocess.to_glb
    signature = inspect.signature(original_export)

    @functools.wraps(original_export)
    def export(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for name, value in list(bound.arguments.items()):
            if isinstance(value, torch.Tensor):
                # This is intentional: native Metal kernels use unified CPU
                # buffers while the surrounding inference graph uses MPS.
                bound.arguments[name] = value.detach().cpu().contiguous()
        mesh = original_export(*bound.args, **bound.kwargs)
        # Keep the existing Pixal3D exporter material policy. The Metal donor
        # defaults to BLEND/double-sided for some alpha volumes; that changes
        # visible rendering independently of hardware compatibility.
        material = mesh.visual.material
        material.alphaMode = "OPAQUE"
        material.doubleSided = not bool(bound.arguments.get("remesh", False))
        return mesh

    export._modly_mps_export = True
    postprocess._grid_sample_3d = sample_flat
    postprocess.to_glb = export


def install_mps_compat() -> None:
    """Call before importing Pixal3D/NAF in an MPS worker."""
    verify_mps_core_patches()
    # The audited core routes sparse SDPA through a bounded fp32 implementation
    # on MPS. The dense image-conditioning path retains ordinary Torch SDPA.
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"
    os.environ.setdefault("FLEX_GEMM_AUTOTUNER_VERBOSE", "0")
    install_mps_export_compat()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", action="store_true", required=True)
    parser.add_argument("--core-root", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(apply_mps_core_patches(arguments.core_root), sort_keys=True))
