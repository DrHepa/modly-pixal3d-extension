"""Run the existing DA3 Base camera estimator in the portable primary venv.

This does not provision SAM3 or broaden the Scene Prep/WorldSculpt contract.
Only the MV camera worker uses this path; the CUDA isolated environment remains
unchanged. All image preparation and relative-camera conversion stay upstream.
"""

from __future__ import annotations

import importlib.metadata
import hashlib
import json
import subprocess
import types
from pathlib import Path

from .backend import empty_cache, primary_python, read_portable_state, resolve_backend

DA3_VERSION = "0.0.0+modly.inference.1"
DA3_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"


def probe() -> dict:
    info = resolve_backend()
    if info["backend"] not in {"mps", "rocm"}:
        raise RuntimeError("Portable camera probing requires MPS or ROCm")
    from .da3_official_adapter import load_depth_anything3

    if importlib.metadata.version("depth-anything-3") != DA3_VERSION:
        raise RuntimeError("The pinned DA3 inference wheel is missing or changed; run Repair")
    distribution = importlib.metadata.distribution("depth-anything-3")
    provenance = json.loads(distribution.read_text("provenance.json") or "{}")
    if provenance.get("source", {}).get("commit_id") != DA3_REVISION:
        raise RuntimeError("DA3 source provenance does not match the portable profile; run Repair")
    for item in provenance.get("files", []):
        path = Path(distribution.locate_file(item["wheel_path"]))
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError(f"DA3 runtime source changed ({item['wheel_path']}); run Repair")
    load_depth_anything3()
    return {"status": "ready", "da3_version": DA3_VERSION, **info}


def validate_runtime(root: Path) -> dict:
    state = read_portable_state(root)
    if state is None:
        raise RuntimeError("The portable primary environment is not prepared; run Repair")
    interpreter = primary_python(root)
    if not interpreter.is_file():
        raise RuntimeError("Pixal3D primary Python is missing; run Repair")
    result = subprocess.run(
        [str(interpreter), "-m", "pixal3d_extension.portable_camera"], cwd=root,
        check=True, capture_output=True, text=True, timeout=90,
    )
    # Imports may emit feature/backend messages before the final JSON record.
    return json.loads(result.stdout.strip().splitlines()[-1])


def _mps_forward(self, image, extrinsics=None, intrinsics=None,
                 export_feat_layers=None, infer_gs=False, use_ray_pose=False,
                 ref_view_strategy="saddle_balanced"):
    import torch

    # DA3's public wrapper unconditionally queries CUDA BF16 support. Keep the
    # identical network forward and use FP32 for the small Base camera model.
    # This avoids a CUDA query and an implicit precision policy on Apple GPUs.
    with torch.inference_mode(), torch.autocast(device_type="mps", enabled=False):
        return self.model(image.float(), extrinsics, intrinsics, export_feat_layers,
                          infer_gs, use_ray_pose, ref_view_strategy)


def run_da3(frame_paths: list[Path], da3_root: Path, params: dict):
    import numpy as np
    from .da3_official_adapter import load_depth_anything3
    from .scene_prepare_worker import _as_w2c

    info = probe()
    model = load_depth_anything3().from_pretrained(str(da3_root), local_files_only=True)
    model = model.to(info["device"]).eval()
    if info["backend"] == "mps":
        model.forward = types.MethodType(_mps_forward, model)
    try:
        prediction = model.inference(
            image=[str(path) for path in frame_paths],
            process_res=params["process_resolution"],
            process_res_method="upper_bound_resize",
            ref_view_strategy=params.get("ref_view_strategy", "saddle_balanced"),
            export_format="mini_npz",
        )
        depth = np.asarray(prediction.depth, dtype=np.float64)
        confidence = np.asarray(prediction.conf if prediction.conf is not None else np.ones_like(depth), dtype=np.float64)
        intrinsics = np.asarray(prediction.intrinsics, dtype=np.float64)
        w2c = _as_w2c(prediction.extrinsics)
        if (depth.ndim != 3 or confidence.shape != depth.shape
                or intrinsics.shape != (len(frame_paths), 3, 3) or len(w2c) != len(frame_paths)):
            raise ValueError("DA3 returned inconsistent depth/camera shapes")
        if not np.isfinite(depth).all() or not np.isfinite(intrinsics).all():
            raise ValueError("DA3 produced non-finite depth/camera values")
        return depth, confidence, intrinsics, w2c
    finally:
        model.cpu()
        del model
        empty_cache(info["device"])


if __name__ == "__main__":
    print(json.dumps(probe(), sort_keys=True))
