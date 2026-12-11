"""Backend selection for the original Pixal3D Python model.

ROCm deliberately uses the torch ``cuda`` device API. Installation selects one
native ABI; switching a worker's device cannot convert its installed kernels.
This module stays light enough for Modly's registration/readiness process.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
STATE_NAME = ".portable-runtime.json"
# Set before this module's first lazy Torch import. Setup also installs this
# setting at private-venv startup for hosts that import Torch before generator.
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PORTABLE_RUNTIME_LANES = frozenset({
    f"macos-aarch64-cp{abi}-mps" for abi in (311, 312)
} | {
    f"linux-x64-cp{abi}-rocm" for abi in (311, 312)
})


def read_portable_state(extension_root: Path | None = None) -> dict[str, Any] | None:
    path = (extension_root or ROOT) / STATE_NAME
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Invalid Pixal3D backend state; run extension Repair")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Unreadable Pixal3D backend state; run extension Repair") from exc
    if not isinstance(state, dict) or state.get("backend") not in {"mps", "rocm"}:
        raise RuntimeError("Unknown Pixal3D backend state; run extension Repair")
    if state.get("runtime_lane") not in PORTABLE_RUNTIME_LANES:
        raise RuntimeError("Unknown Pixal3D portable runtime lane; run extension Repair")
    expected_prefix = "macos-aarch64" if state["backend"] == "mps" else "linux-x64"
    expected_lane = f"{expected_prefix}-{state.get('python_tag')}-{state['backend']}"
    if state.get("schema_version") != 1 or state["runtime_lane"] != expected_lane:
        raise RuntimeError("Inconsistent Pixal3D backend/ABI state; run extension Repair")
    return state


def backend_name(extension_root: Path | None = None, *, torch_module: Any = None) -> str:
    state = read_portable_state(extension_root)
    if state is not None:
        return state["backend"]
    if sys.platform == "darwin":
        return "mps"
    torch_module = torch_module or sys.modules.get("torch")
    if torch_module is not None and getattr(getattr(torch_module, "version", None), "hip", None):
        return "rocm"
    return "cuda"


def resolve_backend(extension_root: Path | None = None, *, require_available: bool = True,
                    requested: str | None = None) -> dict[str, Any]:
    import torch

    backend = requested or backend_name(extension_root, torch_module=torch)
    if backend not in {"cuda", "rocm", "mps"}:
        raise ValueError(f"Unsupported Pixal3D backend: {backend!r}")
    device = "mps" if backend == "mps" else "cuda"
    if require_available:
        if backend == "mps":
            available = sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}
            available = available and torch.backends.mps.is_available()
            if not available:
                raise RuntimeError("Pixal3D MPS requires an Apple Silicon Mac with an available PyTorch MPS device")
        elif backend == "rocm":
            if sys.platform != "linux" or not torch.version.hip or not torch.cuda.is_available():
                raise RuntimeError("Pixal3D AMD requires Linux, the prepared HIP PyTorch environment and an available ROCm GPU")
        elif not torch.cuda.is_available() or torch.version.hip:
            raise RuntimeError("Pixal3D CUDA requires the prepared NVIDIA PyTorch environment and an available GPU")
        state = read_portable_state(extension_root)
        if state is not None and backend in {"mps", "rocm"}:
            abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
            if state.get("python_tag", abi) != abi or state.get("torch", torch.__version__) != torch.__version__:
                raise RuntimeError("Pixal3D Python/Torch ABI changed after native compilation; run extension Repair")
    return {"backend": backend, "device": device, "experimental": backend in {"mps", "rocm"}}


def prepare_backend(*, requested: str | None = None, require_available: bool = True) -> dict[str, Any]:
    info = resolve_backend(requested=requested, require_available=require_available)
    if info["backend"] == "mps":
        from .metal_backend import install_mps_compat

        install_mps_compat()
    if info["experimental"]:
        # Install before NAF imports its hardcoded CUTLASS entry point. This
        # implements the same neighborhood operation on the selected device.
        from .portable_natten import install_portable_natten

        install_portable_natten(info["backend"])
        os.environ["ATTN_BACKEND"] = "sdpa"
        os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
        os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"
    return info


def empty_cache(device: str | Any) -> None:
    import torch

    kind = str(device).split(":", 1)[0]
    if kind == "mps":
        torch.mps.empty_cache()
    elif kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def portable_readiness_error(extension_root: Path | None = None) -> dict[str, str] | None:
    try:
        state = read_portable_state(extension_root)
        backend = backend_name(extension_root)
        if backend not in {"mps", "rocm"}:
            return None
        if state is None:
            raise RuntimeError("The portable Pixal3D environment is not prepared; run extension Repair from the test branch")
        if state.get("probe", {}).get("status") != "PASS":
            raise RuntimeError("The portable native/PBR checks have not passed; run extension Repair")
        if not primary_python(extension_root).is_file():
            raise RuntimeError("The prepared Pixal3D private Python is missing; run extension Repair")
        expected = "darwin" if backend == "mps" else "linux"
        if sys.platform != expected:
            raise RuntimeError("Pixal3D backend state belongs to another platform; run extension Repair")
    except RuntimeError as exc:
        return {"code": "portable_runtime_not_ready", "message": str(exc)}
    return None


def primary_python(extension_root: Path | None = None) -> Path:
    return (extension_root or ROOT) / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
