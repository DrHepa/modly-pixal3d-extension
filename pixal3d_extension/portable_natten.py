"""NAF's neighborhood attention on PyTorch MPS and HIP tensors.

This implements the *same neighborhood operation* used by NAF, including
shifted boundary windows and dilation remainder classes. It does not truncate
windows at image borders, pad keys with zeros, resize features, or change NAF
weights. NAF itself resizes K/V to Q's resolution before calling ``na2d``.

The operator contract was checked against SHI-Labs/NATTEN v0.21.0
(``506816a1b6b6bb9557466f0411dc4f0bc256cb3c``), specifically
``src/natten/backends/flex.py:get_na_flex_mask`` and
``csrc/include/natten/cuda/fna/na_utils.cuh``. This is an independent PyTorch
implementation, not a copy of the CUDA kernel. The supported inference subset
is non-causal, stride-one 2D attention with shared Q/K spatial dimensions and
heads; V may have a different head dimension (NAF uses Q/K=64, V=256).

Only temporary neighborhoods are chunked. Inputs and the complete output must
still fit memory. FP16/BF16 scores, softmax, and weighted sums accumulate in
FP32. Different backends need numerical validation, not bit-identical output.
"""

from __future__ import annotations

import importlib.machinery
import math
import os
import sys
import types
from numbers import Integral
from typing import Any


PORTABLE_NATTEN_VERSION = "0.1.0+modly.portable"
DEFAULT_WORKSPACE_MB = 64
WORKSPACE_ENV = "PIXAL3D_NAF_WORKSPACE_MB"


def _pair(value: Any, name: str) -> tuple[int, int]:
    if isinstance(value, Integral) and not isinstance(value, bool):
        pair = (int(value), int(value))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        if any(not isinstance(item, Integral) or isinstance(item, bool) for item in value):
            raise ValueError(f"{name} must contain integers")
        pair = tuple(int(item) for item in value)
    else:
        raise ValueError(f"{name} must be an integer or a pair of integers")
    if any(item <= 0 for item in pair):
        raise ValueError(f"{name} must be positive")
    return pair


def _axis_indices(length: int, kernel: int, dilation: int, *, device: Any) -> Any:
    """Return every full, shifted neighborhood in a single spatial dimension.

    Dilation partitions positions by ``position % dilation``. Each partition
    has its own length (important when length is not divisible by dilation).
    Center the neighborhood within that partition, then shift the whole window
    to keep all ``kernel`` keys inside it. Adjacent partitions must never mix.
    """
    import torch

    positions = torch.arange(length, device=device, dtype=torch.int64)
    residue = positions.remainder(dilation)
    ordinal = positions // dilation
    partition_length = (length - 1 - residue) // dilation + 1
    start = torch.minimum((ordinal - kernel // 2).clamp_min(0), partition_length - kernel)
    offsets = torch.arange(kernel, device=device, dtype=torch.int64)
    return (start[:, None] + offsets[None, :]) * dilation + residue[:, None]


def _query_chunk_size(
    *, batch: int, heads: int, query_dim: int, value_dim: int,
    neighbors: int, positions: int, accumulator_bytes: int, requested: int | None,
) -> int:
    try:
        workspace_mb = int(os.environ.get(WORKSPACE_ENV, str(DEFAULT_WORKSPACE_MB)))
    except ValueError as exc:
        raise ValueError(f"{WORKSPACE_ENV} must be a positive integer in MiB") from exc
    if workspace_mb <= 0:
        raise ValueError(f"{WORKSPACE_ENV} must be a positive integer in MiB")
    # Conservative allowance for gathered input + converted accumulator copies,
    # scores/softmax, batched matmul temporaries and int64 neighborhood indices.
    # Unlike unfold, this never materializes neighborhoods for the whole image.
    per_query = (
        batch * heads * accumulator_bytes
        * (neighbors * (2 * query_dim + 2 * value_dim + 4) + 2 * query_dim + 2 * value_dim)
        + neighbors * 16
    )
    capacity = (workspace_mb * 1024 * 1024) // per_query
    if capacity < 1:
        raise ValueError(
            f"{WORKSPACE_ENV}={workspace_mb} is too small for one attention query; "
            f"at least {(per_query + 1024 * 1024 - 1) // (1024 * 1024)} MiB is needed"
        )
    if requested is not None:
        if not isinstance(requested, Integral) or isinstance(requested, bool) or requested <= 0:
            raise ValueError("chunk_size must be a positive integer")
        capacity = min(capacity, int(requested))
    return min(positions, capacity)


def na2d(
    query: Any,
    key: Any,
    value: Any,
    kernel_size: Any,
    stride: Any = 1,
    dilation: Any = 1,
    is_causal: Any = False,
    scale: float | None = None,
    backend: str | None = None,
    *,
    chunk_size: int | None = None,
) -> Any:
    """Evaluate NAF-compatible NA2D without CUDA-only NATTEN kernels.

    All tensors use ``[batch, height, width, heads, head_dim]``. ``backend``
    accepts NAF's hard-coded ``cutlass-fna`` selector for API compatibility;
    execution here is always the explicitly installed portable PyTorch backend.
    Unsupported attention options fail instead of silently changing semantics.
    ``chunk_size`` is a diagnostic upper limit, additionally bounded by
    ``PIXAL3D_NAF_WORKSPACE_MB`` (default 64 MiB).
    """
    import torch

    if backend not in (None, "cutlass-fna", "modly-torch"):
        raise ValueError(f"Unsupported portable NAF backend request: {backend!r}")
    if _pair(stride, "stride") != (1, 1):
        raise ValueError("Portable NAF implements stride=1 only")
    if is_causal not in (False, (False, False), [False, False]):
        raise ValueError("Portable NAF implements non-causal attention only")
    kernel_h, kernel_w = _pair(kernel_size, "kernel_size")
    dilation_h, dilation_w = _pair(dilation, "dilation")
    if any(not isinstance(tensor, torch.Tensor) or tensor.ndim != 5 for tensor in (query, key, value)):
        raise ValueError("NAF Q/K/V must be tensors shaped [batch, height, width, heads, dim]")
    if query.shape != key.shape or query.shape[:4] != value.shape[:4]:
        raise ValueError("NAF requires identical Q/K shapes and shared Q/K/V batch, spatial and head dimensions")
    if any(dim <= 0 for tensor in (query, value) for dim in tensor.shape):
        raise ValueError("NAF does not accept empty tensor dimensions")
    if query.device != key.device or query.device != value.device:
        raise ValueError("NAF Q/K/V must be on the same device")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("NAF Q/K/V must use the same floating-point dtype")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("NAF Q/K/V must use a supported floating-point dtype")
    batch, height, width, heads, query_dim = query.shape
    value_dim = value.shape[-1]
    if kernel_h * dilation_h > height or kernel_w * dilation_w > width:
        raise ValueError("NATTEN requires kernel_size * dilation <= spatial size on each axis")
    scale = query_dim ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scale):
        raise ValueError("NAF attention scale must be finite")
    accumulator_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    positions = height * width
    block_size = _query_chunk_size(
        batch=batch, heads=heads, query_dim=query_dim, value_dim=value_dim,
        neighbors=kernel_h * kernel_w, positions=positions,
        accumulator_bytes=8 if accumulator_dtype == torch.float64 else 4, requested=chunk_size,
    )
    rows = _axis_indices(height, kernel_h, dilation_h, device=query.device)
    columns = _axis_indices(width, kernel_w, dilation_w, device=query.device)
    q_flat = query.reshape(batch, positions, heads, query_dim)
    k_flat = key.reshape(batch, positions, heads, query_dim)
    v_flat = value.reshape(batch, positions, heads, value_dim)
    result = query.new_empty((batch, positions, heads, value_dim))
    for start in range(0, positions, block_size):
        end = min(start + block_size, positions)
        query_ids = torch.arange(start, end, device=query.device, dtype=torch.int64)
        neighbor_ids = (
            rows[query_ids // width, :, None] * width
            + columns[query_ids % width, None, :]
        ).reshape(end - start, kernel_h * kernel_w)
        q_block = q_flat[:, start:end].to(accumulator_dtype)
        k_block = k_flat[:, neighbor_ids].permute(0, 1, 3, 2, 4).to(accumulator_dtype)
        scores = torch.matmul(q_block.unsqueeze(-2), k_block.transpose(-1, -2)).squeeze(-2)
        scores = scores * scale
        del k_block, q_block
        attention = scores.softmax(dim=-1)
        del scores
        v_block = v_flat[:, neighbor_ids].permute(0, 1, 3, 2, 4).to(accumulator_dtype)
        output = torch.matmul(attention.unsqueeze(-2), v_block).squeeze(-2)
        result[:, start:end] = output.to(query.dtype)
        del v_block, attention, output
    return result.reshape(batch, height, width, heads, value_dim)


def install_portable_natten(backend: str) -> types.ModuleType:
    """Install the NAF-only top-level shim before importing NAF/hubconf.

    Explicitly selected MPS/ROCm workers never import libnatten or CUTLASS.
    The legacy ``natten.functional`` path remains unavailable so NAF chooses
    its modern ``na2d`` call. This is not a general replacement NATTEN package.
    CUDA workers must keep their existing native NATTEN dispatch.
    """
    if backend not in ("mps", "rocm"):
        raise ValueError("Portable NAF must be explicitly selected for mps or rocm")
    existing = sys.modules.get("natten")
    if getattr(existing, "MODLY_PORTABLE_BACKEND", None) == backend:
        return existing
    naf_attention = sys.modules.get("src.layers.attentions")
    if naf_attention is not None and getattr(naf_attention, "na2d", None) is not na2d:
        raise RuntimeError("Portable NAF must be initialized before importing NAF; restart the model worker")
    for module_name in list(sys.modules):
        if module_name == "natten" or module_name.startswith("natten."):
            del sys.modules[module_name]
    module = types.ModuleType("natten", "Modly's NAF-only portable neighborhood attention")
    module.__loader__ = None
    module.__package__ = "natten"
    module.__spec__ = importlib.machinery.ModuleSpec("natten", loader=None, is_package=False)
    module.__version__ = PORTABLE_NATTEN_VERSION
    module.HAS_LIBNATTEN = False
    module.MODLY_PORTABLE_BACKEND = backend
    module.na2d = na2d
    sys.modules["natten"] = module
    return module
