import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pixal3d_extension import backend
from pixal3d_extension.pbr_validation import inspect_glb_pbr


class BackendSelectionTests(unittest.TestCase):
    def test_rocm_preserves_torch_cuda_device_namespace(self):
        fake = SimpleNamespace(version=SimpleNamespace(hip="10.0", cuda=None),
                               cuda=SimpleNamespace(is_available=lambda: True))
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"torch": fake}), \
                patch.object(backend.sys, "platform", "linux"):
            result = backend.resolve_backend(Path(directory))
        self.assertEqual(result["backend"], "rocm")
        self.assertEqual(result["device"], "cuda")

    def test_mac_requires_an_available_apple_silicon_device(self):
        fake = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"torch": fake}), \
                patch.object(backend.sys, "platform", "darwin"), \
                patch.object(backend.platform, "machine", return_value="arm64"):
            with self.assertRaisesRegex(RuntimeError, "available PyTorch MPS"):
                backend.resolve_backend(Path(directory))

    def test_marked_hip_environment_cannot_silently_run_nvidia(self):
        fake = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="12.4"),
                               cuda=SimpleNamespace(is_available=lambda: True))
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"torch": fake}), \
                patch.object(backend.sys, "platform", "linux"):
            root = Path(directory)
            (root / backend.STATE_NAME).write_text(json.dumps({
                "backend": "rocm", "runtime_lane": "linux-x64-cp312-rocm",
                "schema_version": 1, "python_tag": "cp312",
            }))
            with self.assertRaisesRegex(RuntimeError, "prepared HIP"):
                backend.resolve_backend(root)

    def test_unprepared_mac_does_not_report_ready(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(backend.sys, "platform", "darwin"):
            result = backend.portable_readiness_error(Path(directory))
        self.assertEqual(result["code"], "portable_runtime_not_ready")


class PBRExportContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture.glb"

    def make_glb(self, *, textured=True, metallic_roughness=True):
        import numpy as np
        import trimesh
        from PIL import Image

        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False)
        if textured:
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new("RGBA", (4, 4), (190, 50, 20, 255)),
                metallicRoughnessTexture=Image.new("RGB", (4, 4), (0, 166, 89)) if metallic_roughness else None,
                metallicFactor=1.0, roughnessFactor=1.0,
            )
            mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1]]), material=material)
        mesh.export(self.path, extension_webp=True)

    def test_real_embedded_webp_export_retains_both_pbr_maps(self):
        self.make_glb()
        result = inspect_glb_pbr(self.path)
        self.assertTrue(result["uv"])
        self.assertTrue(result["metallic_roughness_texture"])
        self.assertEqual(result["embedded_images"], 2)

    def test_vertex_color_mesh_is_rejected(self):
        self.make_glb(textured=False)
        with self.assertRaisesRegex(ValueError, "UV coordinates"):
            inspect_glb_pbr(self.path)

    def test_lost_roughness_metallicity_texture_is_rejected(self):
        self.make_glb(metallic_roughness=False)
        with self.assertRaisesRegex(ValueError, "metallicRoughnessTexture"):
            inspect_glb_pbr(self.path)

    def test_truncated_output_is_not_published_as_a_success(self):
        self.make_glb()
        self.path.write_bytes(self.path.read_bytes()[:-16])
        with self.assertRaisesRegex(ValueError, "invalid GLB header"):
            inspect_glb_pbr(self.path)


if __name__ == "__main__":
    unittest.main()
