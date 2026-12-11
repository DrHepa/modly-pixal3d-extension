#!/usr/bin/env python3
"""Exercise the installed MPS/HIP native stack without downloading weights.

This verifies the operations used by both Pixal3D nodes and a real remesh/UV/PBR
export. Passing is an installation smoke test, not model-inference qualification.
Run with the extension venv after setup or Repair.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_probe(backend: str) -> dict:
    import torch
    from pixal3d_extension.backend import prepare_backend

    runtime = prepare_backend(requested=backend)
    device = runtime["device"]
    report = {"backend": backend, "device": device, "python": platform.python_version(),
              "platform": sys.platform, "machine": platform.machine(), "torch": torch.__version__,
              "hip": torch.version.hip, "rocm": getattr(torch.version, "rocm", None), "cuda": torch.version.cuda,
              "hardware_qualification": "NOT_RUN", "checks": {}}
    torch.manual_seed(7)
    with torch.inference_mode():
        # A finite-value check alone would miss silent incorrect HIP matmuls.
        x, y = torch.randn(32, 64), torch.randn(64, 24)
        actual = (x.to(device) @ y.to(device)).cpu()
        torch.testing.assert_close(actual, x @ y, rtol=2e-4, atol=2e-4)
        report["checks"]["matmul"] = "PASS"

        from pixal3d_extension.portable_natten import na2d

        q, k = torch.randn(1, 18, 19, 1, 64), torch.randn(1, 18, 19, 1, 64)
        v = torch.randn(1, 18, 19, 1, 256)
        expected = na2d(q, k, v, kernel_size=9, dilation=2)
        actual = na2d(q.to(device), k.to(device), v.to(device), kernel_size=9,
                      dilation=2, backend="cutlass-fna").cpu()
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
        report["checks"]["naf_qk64_v256_dilation2"] = "PASS"

        # This invokes actual neighbor-map/native and sparse GEMM kernels.
        from pixal3d.modules import sparse as sp
        import torch.nn.functional as functional

        xyz = torch.cartesian_prod(torch.arange(3), torch.arange(3), torch.arange(3)).int()
        coords = torch.cat((torch.zeros((len(xyz), 1), dtype=torch.int32), xyz), dim=1)
        features = torch.randn(len(xyz), 32) / 8
        weight = torch.randn(32, 32, 3, 3, 3) / 32
        dense = features.T.reshape(1, 32, 3, 3, 3)
        expected = functional.conv3d(dense, weight, padding=1).reshape(32, -1).T
        conv = sp.SparseConv3d(32, 32, 3, bias=False).to(device=device, dtype=torch.float16)
        conv.weight.copy_(weight.permute(0, 2, 3, 4, 1).to(device=device, dtype=torch.float16))
        sparse = sp.SparseTensor(feats=features.to(device=device, dtype=torch.float16), coords=coords.to(device))
        actual = conv(sparse).feats.float().cpu()
        torch.testing.assert_close(actual, expected, rtol=8e-3, atol=3e-3)
        report["checks"]["sparse_convolution"] = "PASS"

        # Import BOTH classes; an old single-view Mac fork cannot satisfy this.
        from pixal3d.pipelines import Pixal3DImageTo3DPipeline, Pixal3DMVImageTo3DPipeline
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
            DinoV3ProjFeatureExtractor, DinoV3ProjMultiViewFeatureExtractor,
        )
        del Pixal3DImageTo3DPipeline, Pixal3DMVImageTo3DPipeline
        del DinoV3ProjFeatureExtractor, DinoV3ProjMultiViewFeatureExtractor
        report["checks"]["sv_mv_core"] = "PASS"

        from pixal3d_extension.portable_camera import probe

        probe()
        report["checks"]["da3_camera_import"] = "PASS"

        import trimesh
        from o_voxel import postprocess
        from pixal3d_extension.pbr_validation import inspect_glb_pbr

        mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.3)
        grid = 16
        xyz = torch.cartesian_prod(*(torch.arange(grid) for _ in range(3))).int().to(device)
        attrs = torch.tensor([0.75, 0.2, 0.1, 0.35, 0.65, 1.0], device=device).expand(len(xyz), -1).contiguous()
        result = postprocess.to_glb(
            vertices=torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device),
            faces=torch.as_tensor(mesh.faces, dtype=torch.int32, device=device),
            attr_volume=attrs, coords=xyz,
            attr_layout={"base_color": slice(0, 3), "metallic": slice(3, 4),
                         "roughness": slice(4, 5), "alpha": slice(5, 6)},
            grid_size=grid, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=1000, texture_size=64, remesh=True,
            remesh_band=1, remesh_project=0, use_tqdm=False,
        )
        # Check the numerical bake too: a structurally valid all-black atlas
        # would conceal a broken grid sampler or a swapped PBR channel layout.
        import numpy as np

        color = np.asarray(result.visual.material.baseColorTexture)[..., :3]
        metal_rough = np.asarray(result.visual.material.metallicRoughnessTexture)
        painted = color.max(axis=-1) > 20
        if not painted.any():
            raise RuntimeError("Native PBR probe baked an empty base-color atlas")
        medians = np.concatenate((np.median(color[painted], axis=0), np.median(metal_rough[painted], axis=0)))
        np.testing.assert_allclose(medians, [191, 51, 25, 0, 165, 89], rtol=0, atol=6)
        report["texture_channel_medians"] = medians.tolist()
        if result.visual.material.alphaMode != "OPAQUE" or result.visual.material.doubleSided:
            raise RuntimeError("Native PBR probe changed the original opaque/single-sided remeshed material policy")
        with tempfile.TemporaryDirectory(prefix="pixal3d-pbr-probe-") as temporary:
            path = Path(temporary) / "probe.glb"
            result.export(path, extension_webp=True)
            report["pbr"] = inspect_glb_pbr(path)
        report["checks"]["remesh_uv_pbr_glb"] = "PASS"
    report["status"] = "PASS"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("mps", "rocm"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_probe(args.backend)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(args.output)
    print(text)


if __name__ == "__main__":
    main()
