"""CPU references and pinned-core integration; these do not qualify MPS hardware."""
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pixal3d_extension import metal_backend as metal

try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
WHEEL = ROOT / "wheels/mv/pixal3d_core-0.1.0+modly-py3-none-any.whl"


class AuditedCorePatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)
        with ZipFile(WHEEL) as archive:
            archive.extractall(self.site)
        self.core = self.site / "pixal3d"

    def test_patch_preserves_model_and_mv_sources_and_is_idempotent(self):
        unchanged = ["models/__init__.py", "models/structured_latent_flow.py",
                     "pipelines/pixal3d_mv_image_to_3d.py"]
        originals = {name: (self.core / name).read_bytes() for name in unchanged}
        result = metal.apply_mps_core_patches(self.core)
        metal.verify_mps_core_patches(self.core)
        self.assertEqual(result, metal.apply_mps_core_patches(self.core))
        self.assertEqual(originals, {name: (self.core / name).read_bytes() for name in unchanged})
        projection = (self.core / "trainers/flow_matching/mixins/image_conditioned_proj.py").read_text()
        self.assertIn("class DinoV3ProjMultiViewFeatureExtractor", projection)
        self.assertIn("class ProjGridMV", projection)
        pipeline = (self.core / "pipelines/pixal3d_image_to_3d.py").read_text()
        self.assertIn("m.fill_holes()", pipeline)
        self.assertNotIn("torch.cuda.synchronize()", pipeline)
        self.assertNotIn("torch.cuda.empty_cache()", pipeline)

    def test_incompatible_core_fails_before_writing_other_files(self):
        target = self.core / "representations/mesh/base.py"
        target.write_text(target.read_text() + "\n# unreviewed upgrade\n")
        original = (self.core / "models/sc_vaes/fdg_vae.py").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "Unsupported Pixal3D core bytes"):
            metal.apply_mps_core_patches(self.core)
        self.assertEqual(original, (self.core / "models/sc_vaes/fdg_vae.py").read_bytes())
        self.assertFalse((self.core / metal.PATCH_MARKER).exists())

    def test_changed_overlay_requires_repair(self):
        metal.apply_mps_core_patches(self.core)
        target = self.core / "modules/sparse/basic.py"
        target.write_text(target.read_text() + "\n# changed after installation\n")
        with self.assertRaisesRegex(RuntimeError, "MPS core changed after setup"):
            metal.verify_mps_core_patches(self.core)


@unittest.skipIf(torch is None, "PyTorch is required for numerical references")
class MetalAlgorithmTests(unittest.TestCase):
    def test_full_attention_matches_torch_with_asymmetric_values_and_multiple_tiles(self):
        generator = torch.Generator().manual_seed(7)
        q = torch.randn(2, 3, 17, 8, generator=generator)
        k = torch.randn(2, 3, 23, 8, generator=generator)
        v = torch.randn(2, 3, 23, 11, generator=generator)
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        actual = metal.chunked_fp32_attention(q, k, v, score_budget_bytes=2300)
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)

    def test_empty_attention_and_invalid_budget(self):
        q, k, v = torch.randn(1, 2, 3, 8), torch.empty(1, 2, 0, 8), torch.empty(1, 2, 0, 7)
        self.assertEqual(tuple(metal.chunked_fp32_attention(q, k, v).shape), (1, 2, 3, 7))
        self.assertEqual(metal.chunked_fp32_attention(q, k, v).count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            metal.chunked_fp32_attention(q, k, v, score_budget_bytes=0)

    def test_segment_reduction_matches_reference_including_empty_segments(self):
        values = torch.randn(6, 2, 3)
        lengths = torch.tensor([2, 0, 1, 3])
        for operation in ("sum", "mean", "prod"):
            with self.subTest(operation=operation):
                reference = torch.segment_reduce(values, reduce=operation, lengths=lengths)
                actual = metal.segment_reduce(values, operation, lengths)
                torch.testing.assert_close(actual, reference, equal_nan=True)

    def test_fdg_keeps_weighted_diagonal_and_world_coordinates(self):
        from pixal3d_extension.metal_fdg import flexible_dual_grid_to_mesh
        # A single intersected x-edge with all four neighbors present.
        coords = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]], dtype=torch.int32)
        vertices = torch.full((4, 3), 0.5)
        intersections = torch.zeros(4, 3, dtype=torch.bool)
        intersections[0, 0] = True
        weights = torch.tensor([[3.0], [1.0], [3.0], [1.0]])
        actual_vertices, actual_faces = flexible_dual_grid_to_mesh(
            coords, vertices, intersections, weights,
            aabb=[[-0.5] * 3, [0.5] * 3], grid_size=2)
        torch.testing.assert_close(actual_vertices, (coords.float() + vertices) / 2 - 0.5)
        torch.testing.assert_close(actual_faces, torch.tensor([[0, 1, 2], [0, 2, 3]]))
        # Missing a neighbor drops the incomplete quad instead of indexing -1.
        _, missing_faces = flexible_dual_grid_to_mesh(
            coords[:3], vertices[:3], intersections[:3], weights[:3],
            aabb=[[-0.5] * 3, [0.5] * 3], grid_size=2)
        self.assertEqual(tuple(missing_faces.shape), (0, 3))

    def test_export_preserves_pbr_inputs_and_normalizes_batch_samples(self):
        calls = []

        def to_glb(vertices, faces, attr_volume, coords, attr_layout, aabb, remesh=False, **kwargs):
            calls.append((vertices, faces, attr_volume, coords, attr_layout, aabb, {"remesh": remesh, **kwargs}))
            return SimpleNamespace(visual=SimpleNamespace(material=SimpleNamespace(alphaMode="BLEND", doubleSided=True)))

        postprocess = SimpleNamespace(
            _BACKEND="metal", _HAS_GPU_DEPS=True, _HAS_FLEX_GEMM=True,
            _grid_sample_3d=lambda *a, **k: torch.arange(24).reshape(1, 4, 6),
            to_glb=to_glb,
        )
        package = ModuleType("o_voxel")
        package.postprocess = postprocess
        layout = {"base_color": slice(0, 3), "metallic": slice(3, 4),
                  "roughness": slice(4, 5), "alpha": slice(5, 6)}
        attributes = torch.rand(8, 6)
        with patch.dict(sys.modules, {"o_voxel": package}):
            metal.install_mps_export_compat()
            first = postprocess.to_glb
            metal.install_mps_export_compat()
            self.assertIs(postprocess.to_glb, first)
            result = postprocess.to_glb(torch.rand(5, 3), torch.ones(3, 3, dtype=torch.int32),
                attributes, torch.zeros(8, 3), layout, [[-0.5] * 3, [0.5] * 3], texture_size=2048, remesh=True)
            self.assertEqual(result.visual.material.alphaMode, "OPAQUE")
            self.assertFalse(result.visual.material.doubleSided)
            self.assertIs(calls[0][4], layout)
            self.assertEqual(calls[0][6]["texture_size"], 2048)
            samples = postprocess._grid_sample_3d(None, None, (1, 6, 3, 3, 3), torch.zeros(1, 4, 3))
            self.assertEqual(tuple(samples.shape), (4, 6))
            two_sided = postprocess.to_glb(torch.rand(5, 3), torch.ones(3, 3, dtype=torch.int32),
                attributes, torch.zeros(8, 3), layout, [[-0.5] * 3, [0.5] * 3])
            self.assertEqual(two_sided.visual.material.alphaMode, "OPAQUE")
            self.assertTrue(two_sided.visual.material.doubleSided)
        # Torch's comparison helper lazily imports distributed registrations;
        # do not import those while restoring a snapshot of sys.modules.
        torch.testing.assert_close(calls[0][2], attributes)

    def test_missing_native_bake_fails_instead_of_changing_output_kind(self):
        package = ModuleType("o_voxel")
        package.postprocess = SimpleNamespace(_BACKEND="metal", _HAS_GPU_DEPS=False)
        with patch.dict(sys.modules, {"o_voxel": package}):
            with self.assertRaisesRegex(RuntimeError, "PBR cannot be bypassed"):
                metal.install_mps_export_compat()


if __name__ == "__main__":
    unittest.main()
