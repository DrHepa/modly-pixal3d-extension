"""Numerical contract tests; these do not qualify MPS or ROCm hardware."""

import importlib
import math
import os
import sys
import tempfile
import types
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from pixal3d_extension.portable_natten import (
    WORKSPACE_ENV, _axis_indices, _query_chunk_size, install_portable_natten, na2d,
)


@contextmanager
def isolated_modules(*prefixes):
    # Do not snapshot the entire import registry: restoring it would discard
    # lazily loaded Torch modules whose native operators stay registered.
    def selected(name):
        return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
    previous = {name: module for name, module in sys.modules.items() if selected(name)}
    for name in previous:
        del sys.modules[name]
    try:
        yield
    finally:
        for name in list(sys.modules):
            if selected(name):
                del sys.modules[name]
        sys.modules.update(previous)


def scalar_oracle(query, key, value, kernel, dilation, scale=None):
    """Independent spatial-loop oracle using explicit dilation partitions.

    Build each congruence class as a Python list, center a complete window and
    move it into that list. No vectorized production index helper is reused.
    """
    def neighborhood(position, length, size, step):
        partition = list(range(position % step, length, step))
        center = partition.index(position)
        first = center - size // 2
        while first < 0:
            first += 1
        while first + size > len(partition):
            first -= 1
        return partition[first:first + size]

    output = torch.empty((*query.shape[:4], value.shape[-1]), dtype=torch.float64)
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    for batch in range(query.shape[0]):
        for row in range(query.shape[1]):
            for col in range(query.shape[2]):
                coordinates = [
                    (y, x)
                    for y in neighborhood(row, query.shape[1], kernel[0], dilation[0])
                    for x in neighborhood(col, query.shape[2], kernel[1], dilation[1])
                ]
                for head in range(query.shape[3]):
                    logits = [
                        sum(float(query[batch, row, col, head, feature]) * float(key[batch, y, x, head, feature])
                            for feature in range(query.shape[-1])) * scale
                        for y, x in coordinates
                    ]
                    weights = [math.exp(logit - max(logits)) for logit in logits]
                    total = sum(weights)
                    for feature in range(value.shape[-1]):
                        output[batch, row, col, head, feature] = sum(
                            weight * float(value[batch, y, x, head, feature])
                            for weight, (y, x) in zip(weights, coordinates)
                        ) / total
    return output.to(query.dtype)


@unittest.skipIf(torch is None, "Numerical NAF validation requires PyTorch")
class PortableNattenNumericalTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {WORKSPACE_ENV: "64"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.generator = torch.Generator().manual_seed(7)

    def random_inputs(self, shape, value_dim=5, dtype=None):
        dtype = dtype or torch.float64
        return (
            torch.randn(shape, generator=self.generator, dtype=dtype),
            torch.randn(shape, generator=self.generator, dtype=dtype),
            torch.randn((*shape[:-1], value_dim), generator=self.generator, dtype=dtype),
        )

    def test_corner_uses_complete_shifted_window(self):
        q = torch.zeros((1, 3, 4, 1, 1), dtype=torch.float64)
        v = torch.arange(12, dtype=torch.float64).reshape(1, 3, 4, 1, 1)
        result = na2d(q, q, v, kernel_size=3, chunk_size=2)
        self.assertAlmostEqual(result[0, 0, 0, 0, 0].item(), 5.0)
        self.assertAlmostEqual(result[0, 2, 3, 0, 0].item(), 6.0)
        # A truncated/zero-padded-and-masked border would incorrectly give 2.5.
        self.assertNotEqual(result[0, 0, 0, 0, 0].item(), 2.5)

    def test_dilation_remainder_classes_with_unequal_lengths(self):
        indices = _axis_indices(7, 3, 2, device="cpu")
        self.assertEqual(indices.tolist(), [
            [0, 2, 4], [1, 3, 5], [0, 2, 4], [1, 3, 5],
            [2, 4, 6], [1, 3, 5], [2, 4, 6],
        ])
        q, k, v = self.random_inputs((1, 7, 10, 2, 3))
        reference = scalar_oracle(q, k, v, (3, 3), (2, 3))
        result = na2d(q, k, v, kernel_size=(3, 3), dilation=(2, 3), chunk_size=4)
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)

    def test_rectangular_window_batch_heads_and_custom_scale(self):
        q, k, v = self.random_inputs((2, 4, 6, 2, 3), value_dim=2)
        reference = scalar_oracle(q, k, v, (3, 5), (1, 1), scale=0.25)
        result = na2d(q, k, v, kernel_size=(3, 5), scale=0.25, chunk_size=7)
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)

    def test_naf_dimensions_64_256_match_dense_full_window(self):
        q, k, v = self.random_inputs((1, 9, 9, 1, 64), value_dim=256, dtype=torch.float32)
        # A 9x9 window on a 9x9 feature grid is full attention for every query.
        reference = ((q.reshape(81, 64) @ k.reshape(81, 64).T) / 8).softmax(-1) @ v.reshape(81, 256)
        for chunk in (1, 13, 81):
            with self.subTest(chunk=chunk):
                result = na2d(q, k, v, kernel_size=9, backend="cutlass-fna", chunk_size=chunk)
                torch.testing.assert_close(result.reshape(81, 256), reference, rtol=2e-5, atol=2e-6)

    def test_bundled_naf_resize_and_cross_attention_without_weights(self):
        # Execute the shipped NAF code, not a local reimplementation of its
        # resize/reshape path. No hubconf call or model weights are needed.
        try:
            import einops  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("Bundled NAF integration also requires einops and numpy")
        wheel = Path(__file__).resolve().parents[1] / "wheels/naf-0.1.0+modly-py3-none-any.whl"
        with tempfile.TemporaryDirectory() as temporary, isolated_modules("src", "natten"), patch.object(sys, "path", list(sys.path)):
            with zipfile.ZipFile(wheel) as package:
                # Only packaged Python layers are needed; never execute setup.
                for name in package.namelist():
                    if name.startswith("src/layers/") and name.endswith(".py"):
                        package.extract(name, temporary)
            sys.path.insert(0, temporary)
            install_portable_natten("rocm")
            attention_module = importlib.import_module("src.layers.attentions")
            self.assertTrue(attention_module.NATTEN_RECENT)
            self.assertIs(attention_module.na2d, na2d)
            layer = attention_module.CrossAttention(dim=64, num_heads=1)
            q = torch.randn((1, 64, 18, 18), generator=self.generator)
            k = torch.randn((1, 64, 9, 9), generator=self.generator)
            v = torch.randn((1, 256, 9, 9), generator=self.generator)
            with torch.no_grad():
                output = layer(q, k, v)
            self.assertEqual(layer.dilation, (2, 2))
            self.assertEqual(tuple(output.shape), (1, 256, 18, 18))
            # nearest-exact doubles each K/V pixel. Every dilation-2 window
            # samples one copy of each original 9x9 feature, so full attention
            # to the ORIGINAL 81 keys is an independent closed-form oracle.
            logits = q.flatten(2).transpose(1, 2) @ k.flatten(2) / 8
            expected = (logits.softmax(-1) @ v.flatten(2).transpose(1, 2)).transpose(1, 2).reshape_as(output)
            torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)

    def test_low_precision_accumulates_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q, k, v = self.random_inputs((1, 3, 4, 1, 4), dtype=dtype)
                # Large values would overflow half-precision QK before softmax.
                q = q * 1000
                k = k * 1000
                reference = na2d(q.float(), k.float(), v.float(), 3).to(dtype)
                result = na2d(q, k, v, 3, chunk_size=2)
                self.assertEqual(result.dtype, dtype)
                self.assertTrue(torch.isfinite(result).all())
                torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_noncontiguous_inputs(self):
        q, k, v = self.random_inputs((1, 6, 5, 2, 3), value_dim=7)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        self.assertFalse(q.is_contiguous())
        result = na2d(q, k, v, 3, chunk_size=3)
        reference = scalar_oracle(q, k, v, (3, 3), (1, 1))
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)

    def test_rejects_semantic_changes_and_invalid_shapes(self):
        q, k, v = self.random_inputs((1, 5, 5, 1, 3))
        for kwargs in ({"stride": 2}, {"is_causal": True}, {"dilation": 2},
                       {"kernel_size": 7}, {"scale": float("nan")},
                       {"backend": "silently-ignored"}, {"kernel_size": 3.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                na2d(q, k, v, **{"kernel_size": 3, **kwargs})
        with self.assertRaisesRegex(ValueError, "identical Q/K"):
            na2d(q, k[:, :-1], v, 3)
        with self.assertRaisesRegex(ValueError, "same floating-point"):
            na2d(q, k.float(), v, 3)

    def test_workspace_limit_bounds_requested_chunk(self):
        with patch.dict(os.environ, {WORKSPACE_ENV: "1"}):
            size = _query_chunk_size(batch=1, heads=1, query_dim=64, value_dim=256,
                                    neighbors=81, positions=1024 * 1024,
                                    accumulator_bytes=4, requested=1000000)
            self.assertGreaterEqual(size, 1)
            self.assertLessEqual(size, 5)
        with patch.dict(os.environ, {WORKSPACE_ENV: "0"}), self.assertRaises(ValueError):
            na2d(*self.random_inputs((1, 3, 3, 1, 2)), kernel_size=3)


class PortableNattenInstallTests(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        for name in list(sys.modules):
            if name == "natten" or name.startswith("natten.") or name == "src.layers.attentions":
                del sys.modules[name]

    def test_explicit_portable_install_clears_legacy_import_path(self):
        sys.modules["natten"] = types.ModuleType("natten")
        sys.modules["natten.functional"] = types.ModuleType("natten.functional")
        module = install_portable_natten("rocm")
        self.assertIs(importlib.import_module("natten").na2d, na2d)
        self.assertFalse(module.HAS_LIBNATTEN)
        self.assertEqual(module.MODLY_PORTABLE_BACKEND, "rocm")
        with self.assertRaises(ImportError):
            importlib.import_module("natten.functional")
        self.assertIs(install_portable_natten("rocm"), module)

    def test_does_not_replace_cuda_dispatch(self):
        original = types.ModuleType("natten")
        sys.modules["natten"] = original
        with self.assertRaises(ValueError):
            install_portable_natten("cuda")
        self.assertIs(sys.modules["natten"], original)

    def test_requires_installation_before_naf_import(self):
        attention = types.ModuleType("src.layers.attentions")
        attention.na2d = lambda *args: None
        sys.modules["src.layers.attentions"] = attention
        with self.assertRaisesRegex(RuntimeError, "before importing NAF"):
            install_portable_natten("mps")


if __name__ == "__main__":
    unittest.main()
