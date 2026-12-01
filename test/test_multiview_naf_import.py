import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pixal3d_extension import multiview, runtime, vendor


class MultiviewNafImportTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.events = []

        def append(name):
            return lambda *args: self.events.append(name)

        def fail_compile(*args, **kwargs):
            raise ImportError("cannot import name 'AttrsDescriptor' from 'triton.backends.compiler'")

        self.real_compile = fail_compile
        self.torch = SimpleNamespace(compile=fail_compile)
        stack.enter_context(patch.dict(sys.modules, {"torch": self.torch}))
        sys.modules.pop("natten", None)
        stack.enter_context(patch.object(runtime, "os", SimpleNamespace(name="nt")))

        self.own_hubconf = self.root / "installed" / "hubconf.py"
        self.hubconf = SimpleNamespace(__file__=str(self.own_hubconf))
        stack.enter_context(patch.object(multiview.metadata, "distribution", return_value=SimpleNamespace(
            files=[Path("hubconf.py")], locate_file=lambda name: self.own_hubconf,
        )))
        stack.enter_context(patch.object(runtime, "importlib", SimpleNamespace(import_module=self._import_natten)))
        stack.enter_context(patch.object(multiview, "importlib", SimpleNamespace(import_module=self._import_hubconf)))
        for name in ("_prepare_runtime_compat", "_install_windows_native_module_aliases", "_silence_flex_gemm_autotuners"):
            stack.enter_context(patch.object(runtime, name, side_effect=append(name)))
        for name, result in (
            ("resolve_views_dir", self.root),
            ("missing_mv_assets", []),
            ("configure_mv_hf_cache", None),
            ("_verify_naf_checkpoint", None),
            ("prepare_mv_pipeline_config", self.root / "pipeline.local.json"),
            ("_private_local_loader", nullcontext()),
            ("_local_naf_extractors", nullcontext()),
        ):
            stack.enter_context(patch.object(multiview, name, return_value=result))
        self.runtime_available = stack.enter_context(patch.object(multiview, "mv_runtime_available", return_value=True))
        stack.enter_context(patch.object(vendor, "inference_mv", SimpleNamespace(
            IMAGE_COND_CONFIGS={}, run_inference=self._inference,
        ), create=True))

    def _import_natten(self, name):
        self.assertEqual(name, "natten")
        self.events.append("natten")
        fn = lambda: None
        self.assertIs(self.torch.compile(fullgraph=True)(fn), fn)
        sys.modules[name] = SimpleNamespace()
        return sys.modules[name]

    def _import_hubconf(self, name):
        self.assertEqual(name, "hubconf")
        self.events.append("hubconf")
        if "natten" not in sys.modules:
            self.torch.compile(fullgraph=True)
        return self.hubconf

    def _inference(self, **kwargs):
        self.events.append("inference")
        self.assertIs(self.torch.compile, self.real_compile)
        Path(kwargs["output_path"]).write_bytes(b"fixture")

    def _run(self):
        return multiview.run_multiview(
            scene_manifest_path=self.root / "scene.json", workspace_dir=self.root,
            mv_root=self.root, base_root=self.root, naf_path=self.root / "naf.pth",
            output_dir=self.root / "output", params={"num_views": 2, "seed": 42},
        )

    def test_scoped_windows_natten_compatibility_precedes_naf_import(self):
        self.assertEqual(self._run().read_bytes(), b"fixture")
        self.assertEqual(self.events, [
            "_prepare_runtime_compat", "_install_windows_native_module_aliases", "natten",
            "hubconf", "_silence_flex_gemm_autotuners", "inference",
        ])

    def test_missing_mv_wheel_fails_before_initializing_dependencies(self):
        self.runtime_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "MV Python wheel is not installed"):
            self._run()
        self.assertEqual(self.events, [])

    def test_wrong_naf_origin_still_fails_before_inference(self):
        self.hubconf.__file__ = str(self.root / "hubconf.py")
        with self.assertRaisesRegex(RuntimeError, "not imported from the installed NAF"):
            self._run()
        self.assertNotIn("inference", self.events)
        self.assertEqual(list((self.root / "output").iterdir()), [])

    def test_native_import_failure_restores_compile_without_running_naf(self):
        with patch.object(runtime.importlib, "import_module", side_effect=ImportError("native library missing")):
            with self.assertRaisesRegex(ImportError, "native library missing"):
                self._run()
        self.assertIs(self.torch.compile, self.real_compile)
        self.assertNotIn("hubconf", self.events)
        self.assertNotIn("inference", self.events)
