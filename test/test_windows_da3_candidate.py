import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import generator
import setup
from pixal3d_extension import multiview_images, scene_prepare_lane
from pixal3d_extension import windows_scene_runtime as runtime


class WindowsDA3CandidateTests(unittest.TestCase):
    def _directory_alias(self, link, target):
        if os.name == "nt":
            result = subprocess.run(
                [str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe"),
                 "/d", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"symlink unavailable: {exc}")

    def test_opt_in_is_explicit_and_windows_only(self):
        for system, value, expected in [
            ("linux", "1", False), ("win32", "", False),
            ("win32", "true", False), ("win32", "1", True),
        ]:
            with self.subTest(system=system, value=value), \
                 patch.object(runtime.sys, "platform", system), \
                 patch.dict(os.environ, {runtime.DA3_CANDIDATE_OPT_IN: value}):
                self.assertIs(runtime.da3_candidate_enabled(), expected)

    def test_primary_observes_exact_abi_architecture_and_actual_driver(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            python = root / "venv/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            evidence = {
                "python": [3, 11], "torch": "2.6.0+cu124", "cuda": "12.4",
                "prefix": str(root / "venv"),
                "torch_file": str(root / "venv/Lib/site-packages/torch/__init__.py"),
                "sm": [8, 6], "driver_cuda": 12080,
            }
            invalid = [
                ("sm", [12, 0], "SM86 or SM89"), ("sm", [], "SM86 or SM89"),
                ("driver_cuda", 12070, "CUDA 12.8"), ("driver_cuda", "12080", "CUDA 12.8"),
                ("torch", "2.7.1+cu128", "isolated stable"),
                ("torch_file", str(root / "foreign/torch.py"), "isolated stable"),
                ("prefix", str(root / "foreign"), "isolated stable"),
            ]
            with patch.object(runtime, "da3_candidate_enabled", return_value=True), \
                 patch.object(runtime.platform, "machine", return_value="AMD64"), \
                 patch.object(runtime, "_run_candidate") as run:
                for sm in ([8, 6], [8, 9]):
                    run.return_value = SimpleNamespace(stdout=json.dumps({**evidence, "sm": sm}))
                    self.assertEqual(runtime._candidate_primary(root), (tuple(sm), 12080))
                    self.assertIn("cuDriverGetVersion", run.call_args.args[3][1])
                    self.assertEqual(run.call_args.args[0], python)
                for key, value, expected in invalid:
                    with self.subTest(key=key, value=value):
                        run.return_value = SimpleNamespace(stdout=json.dumps({**evidence, key: value}))
                        with self.assertRaisesRegex(RuntimeError, expected):
                            runtime._candidate_primary(root)

    def test_da3_probe_synchronizes_both_dtypes_and_rejects_wrong_device(self):
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.get_device_capability.return_value = (8, 9)
        fake_torch.allclose.return_value = True
        fake_adapter = SimpleNamespace(load_depth_anything3=lambda: type("FakeDA3", (), {}))
        with patch.dict("sys.modules", {
            "torch": fake_torch, "pixal3d_extension.da3_official_adapter": fake_adapter,
        }):
            source = runtime._da3_candidate_probe_code((8, 9), require_gpu=True)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(source, {})
            self.assertEqual(json.loads(output.getvalue())["gpu_kernels"], "SDPA_PASS")
            self.assertEqual(fake_torch.cuda.synchronize.call_count, 2)
            self.assertEqual(fake_torch.nn.functional.scaled_dot_product_attention.call_count, 2)
            fake_torch.cuda.get_device_capability.return_value = (8, 6)
            with self.assertRaisesRegex(RuntimeError, "differs from primary"):
                exec(source, {})
            self.assertEqual(fake_torch.cuda.synchronize.call_count, 2)

    def test_candidate_provision_checks_primary_before_touching_private_runtime(self):
        root = Path(__file__).resolve().parents[1]
        with patch.object(runtime, "_candidate_primary", side_effect=RuntimeError("Wrong GPU")), \
             patch.object(runtime, "ensure_python") as ensure:
            with self.assertRaisesRegex(RuntimeError, "Wrong GPU"):
                runtime.provision_da3_candidate(root)
            ensure.assert_not_called()

    def _minimal_lock(self, root):
        data = {"schema": "modly.scene-prep-windows.v1", "stack": runtime.EXPECTED,
                "python_runtime": {"file": "python.zip", "sha256": "0" * 64},
                "source_wheels": [
                    {"name": "sam3", "file": "sam3.whl", "sha256": hashlib.sha256(b"sam3").hexdigest()},
                    {"name": "depth-anything-3", "file": "source.whl", "sha256": hashlib.sha256(b"genuine").hexdigest()},
                ], "dependencies": []}
        (root / runtime.LOCK_NAME).write_text(json.dumps(data), encoding="utf-8")
        return data

    def test_existing_unowned_and_incomplete_profiles_are_preserved(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            self._minimal_lock(root)
            profile = root / runtime.DA3_CANDIDATE_DIR
            profile.mkdir()
            marker = profile / "unrelated-data"
            marker.write_bytes(b"keep")
            with patch.object(runtime, "_candidate_primary", return_value=((8, 9), 12080)), \
                 patch.object(runtime, "ensure_python") as portable, \
                 patch.object(runtime, "artifact") as artifact, \
                 patch.object(runtime, "_run_candidate") as run:
                with self.assertRaisesRegex(RuntimeError, "not prepared"):
                    runtime.provision_da3_candidate(root)
                portable.assert_not_called()
                artifact.assert_not_called()
                run.assert_not_called()
            self.assertEqual(marker.read_bytes(), b"keep")

    def test_explicit_creation_is_confined_and_marks_ready_after_probe(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            self._minimal_lock(root)
            profile = root / runtime.DA3_CANDIDATE_DIR
            portable = profile / runtime.RUNTIME_NAME / "python.exe"
            venv = profile / "venv-scene-prep"
            python = venv / "Scripts/python.exe"
            existing = root / "venv-scene-prep"
            existing.mkdir()
            (existing / "untouched").write_bytes(b"keep")
            source = root / "wheels/scene-prep"
            source.mkdir(parents=True)
            (source / "sam3.whl").write_bytes(b"sam3")
            (source / "source.whl").write_bytes(b"genuine")

            def command(interpreter, cwd, cache, argv, **kwargs):
                self.assertEqual(cwd, profile)
                self.assertEqual(cache, profile / "cache")
                self.assertTrue(kwargs["pip"])
                self.assertFalse((profile / runtime.DA3_CANDIDATE_READY).exists())
                if "venv" in argv:
                    self.assertEqual(interpreter, portable)
                    self.assertEqual(argv[-1], str(venv))
                    venv.mkdir()
                else:
                    self.assertEqual(interpreter, python)
                    self.assertIn("--isolated", argv)
                    self.assertIn("--no-index", argv)
                    self.assertIn("--no-user", argv)
                    self.assertNotIn("--force-reinstall", argv)
                    self.assertTrue(argv[-1].endswith("source.whl"))
                    self.assertFalse(any(arg.endswith("sam3.whl") for arg in argv))

            with patch.object(runtime, "_candidate_primary", return_value=((8, 9), 12080)), \
                 patch.object(runtime, "ensure_python", return_value=portable) as ensure, \
                 patch.object(runtime, "_candidate_prefix", return_value=(python, venv / "Lib/site-packages")), \
                 patch.object(runtime, "_run_candidate", side_effect=command) as run, \
                 patch.object(runtime, "artifact", side_effect=lambda root, item: root / "wheels/scene-prep" / item["file"]) as artifact, \
                 patch.object(runtime, "_validate_da3_candidate", return_value={"gpu_kernels": "SDPA_PASS"}) as probe, \
                 patch.object(runtime, "provision") as legacy, \
                 patch.object(runtime, "validate") as full:
                result = runtime.provision_da3_candidate(root)
                self.assertTrue(result["candidate_probe_passed"])
                self.assertEqual(result["runtime"]["gpu_kernels"], "SDPA_PASS")
                ensure.assert_called_once_with(profile, create_only=True)
                probe.assert_called_once_with(root, profile, ((8, 9), 12080))
                self.assertEqual(run.call_count, 2)
                artifact.assert_called_once()
                self.assertEqual(artifact.call_args.args[1]["name"], "depth-anything-3")
                legacy.assert_not_called()
                full.assert_not_called()
            self.assertTrue((profile / runtime.DA3_CANDIDATE_READY).is_file())
            self.assertEqual((existing / "untouched").read_bytes(), b"keep")
            self.assertFalse((profile / "wheels/scene-prep/sam3.whl").exists())
            self.assertEqual((profile / "wheels/scene-prep/source.whl").read_bytes(), b"genuine")

    def test_candidate_metadata_requires_da3_only_and_full_requires_both(self):
        evidence = {
            name: {"provenance": {"source": {"repository": repo, "commit_id": revision}}}
            for name, (repo, revision) in scene_prepare_lane.SOURCE_DISTRIBUTIONS.items()
        }
        da3 = {"depth-anything-3": evidence["depth-anything-3"]}
        self.assertEqual(runtime._verify_source_metadata(lambda _code: evidence), evidence)
        self.assertEqual(runtime._verify_source_metadata(lambda _code: da3, da3_only=True), da3)
        with self.assertRaisesRegex(RuntimeError, "distribution set mismatch"):
            runtime._verify_source_metadata(lambda _code: evidence, da3_only=True)
        with self.assertRaisesRegex(RuntimeError, "distribution set mismatch"):
            runtime._verify_source_metadata(lambda _code: da3)

    def test_bad_or_missing_local_wheel_cannot_trigger_fetch(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            profile = root / runtime.DA3_CANDIDATE_DIR
            profile.mkdir()
            data = self._minimal_lock(root)
            item = {"name": "depth-anything-3", "file": "source.whl", "sha256": hashlib.sha256(b"genuine").hexdigest(),
                    "url": "https://example.invalid/source.whl"}
            data["source_wheels"] = [item]
            (root / runtime.LOCK_NAME).write_text(json.dumps(data), encoding="utf-8")
            (profile / runtime.LOCK_NAME).write_bytes((root / runtime.LOCK_NAME).read_bytes())
            wheel = profile / "wheels/scene-prep/source.whl"
            wheel.parent.mkdir(parents=True)
            with patch.object(runtime, "_runtime_valid", return_value=True), \
                 patch.object(runtime, "artifact") as artifact, \
                 patch.object(runtime.urllib.request, "urlopen") as fetch, \
                 patch.object(runtime, "_candidate_prefix") as prefix:
                for contents in (None, b"tampered"):
                    if contents is not None:
                        wheel.write_bytes(contents)
                    with self.assertRaisesRegex(RuntimeError, "local.*missing or modified"):
                        runtime._validate_da3_candidate(root, profile, ((8, 9), 12080))
                    artifact.assert_not_called()
                    fetch.assert_not_called()
                    prefix.assert_not_called()
                wheel.write_bytes(b"genuine")
                self.assertEqual(runtime._local_candidate_artifact(profile, item), wheel)

    def test_candidate_pip_process_ignores_external_destinations_and_configuration(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            python = root / "venv/Scripts/python.exe"
            with patch.dict(os.environ, {"PIP_TARGET": "/bad", "pip_prefix": "/bad",
                                         "PIP_CONFIG_FILE": "/bad/pip.ini", "pYtHonPaTH": "/bad",
                                         "TRITON_PTXAS_PATH": "/bad", "HF_TOKEN": "secret",
                                         "SystemRoot": "Windows"}, clear=True), \
                 patch.object(runtime.subprocess, "run", return_value=SimpleNamespace(
                     returncode=0, stdout="", stderr="",
                 )) as run:
                runtime._run_candidate(python, root, root, ["-m", "pip", "--isolated", "check"], pip=True)
            argv, = run.call_args.args
            env = run.call_args.kwargs["env"]
            self.assertEqual(argv[:3], [str(python), "-I", "-B"])
            self.assertEqual({key: value for key, value in env.items() if key.upper().startswith("PIP_")},
                             {"PIP_CONFIG_FILE": os.devnull})
            # os.environ normalizes keys to uppercase on Windows.
            normalized_env = {key.upper(): value for key, value in env.items()}
            for key in ("PYTHONPATH", "HF_TOKEN", "TRITON_PTXAS_PATH"):
                self.assertNotIn(key, normalized_env)
            self.assertEqual(normalized_env["SYSTEMROOT"], "Windows")
            self.assertEqual(env["TMP"], str(root))
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_candidate_requires_exact_sysconfig_installation_scheme(self):
        with tempfile.TemporaryDirectory() as target:
            profile = Path(target).resolve()
            venv = profile / "venv-scene-prep"
            base = profile / runtime.RUNTIME_NAME
            python = venv / "Scripts/python.exe"
            site = venv / "Lib/site-packages"
            python.parent.mkdir(parents=True)
            python.touch()
            cfg = venv / "pyvenv.cfg"
            cfg.write_text(f"home = {base}\ninclude-system-site-packages = false\n", encoding="utf-8")
            evidence = {
                "python": [3, 12], "prefix": str(venv), "base_prefix": str(base),
                "executable": str(python), "paths": {"purelib": str(site), "platlib": str(site),
                                                     "data": str(venv), "scripts": str(python.parent)},
            }
            with patch.object(runtime, "_candidate_json", return_value=evidence) as probe:
                self.assertEqual(runtime._candidate_prefix(profile), (python, site))
                evidence["paths"]["purelib"] = str(profile / "foreign")
                with self.assertRaisesRegex(RuntimeError, "installation paths escape"):
                    runtime._candidate_prefix(profile)
                cfg.write_text("home = /foreign\ninclude-system-site-packages = true\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "pyvenv.cfg"):
                    runtime._candidate_prefix(profile)
                self.assertEqual(probe.call_count, 2)

    def test_candidate_worker_environment_rejects_wrong_interpreter_before_creating_cache(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            profile = root / runtime.DA3_CANDIDATE_DIR
            python = profile / "venv-scene-prep/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            cache = root / "job-cache"
            with patch.object(runtime, "managed_ptxas_environment",
                              return_value={"TRITON_PTXAS_PATH": "verified"}) as compiler:
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    runtime.da3_candidate_worker_environment(root, root / "venv/Scripts/python.exe", cache)
                self.assertFalse(cache.exists())
                compiler.assert_not_called()
                self.assertEqual(runtime.da3_candidate_worker_environment(root, python, cache),
                                 {"TRITON_PTXAS_PATH": "verified"})
                compiler.assert_called_once()
                self.assertEqual(compiler.call_args.args[0], profile)
                self.assertEqual(compiler.call_args.args[1]["HF_HOME"], str(cache))

    def test_candidate_rejects_junction_or_symlink_destinations_before_use(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            profile = root / runtime.DA3_CANDIDATE_DIR
            profile.mkdir()
            self._directory_alias((profile / "nested-link"), root)
            with self.assertRaisesRegex(RuntimeError, "unsafe entry"):
                runtime._reject_candidate_tree(profile)
            with patch.object(runtime, "provision_da3_candidate") as provision:
                result = setup.run_setup([
                    "--workspace-root", str(profile / "nested-link"), "--repair-da3-candidate",
                ])
                self.assertEqual(result["failure_code"], "da3_candidate_unsafe_root")
                provision.assert_not_called()

    def test_implicit_candidate_rejects_an_aliased_module_before_validating(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            checkout = root / "checkout"
            package = checkout / "pixal3d_extension"
            package.mkdir(parents=True)
            origin = package / "scene_prepare_lane.py"
            origin.touch()
            alias = root / "alias"
            self._directory_alias(alias, checkout)
            aliased_module = alias / "pixal3d_extension/scene_prepare_lane.py"
            with patch.object(scene_prepare_lane.sys, "platform", "win32"), \
                 patch.object(scene_prepare_lane, "__file__", str(aliased_module)), \
                 patch.object(runtime, "da3_candidate_enabled", return_value=True) as enabled, \
                 patch.object(runtime, "validate_da3_candidate") as probe, \
                 patch.object(runtime, "validate", return_value={"profile": "full"}) as full:
                with self.assertRaisesRegex(RuntimeError, "symlinks or reparse"):
                    scene_prepare_lane.validate_da3_runtime()
                probe.assert_not_called()
                enabled.return_value = False
                self.assertEqual(scene_prepare_lane.da3_runtime_module_root(
                    aliased_module, package_module=True), checkout)
                self.assertEqual(scene_prepare_lane.validate_da3_runtime(aliased_module.parent.parent),
                                 {"profile": "full"})
                full.assert_called_once_with(checkout)

    def test_generator_and_auto_worker_do_not_resolve_away_module_aliases(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            checkout = root / "checkout"
            package = checkout / "pixal3d_extension"
            package.mkdir(parents=True)
            (checkout / "generator.py").touch()
            (package / "multiview_images.py").touch()
            alias = root / "alias"
            self._directory_alias(alias, checkout)

            with patch.object(scene_prepare_lane.sys, "platform", "win32"), \
                 patch.object(generator, "__file__", str(alias / "generator.py")), \
                 patch.object(multiview_images, "__file__", str(alias / "pixal3d_extension/multiview_images.py")), \
                 patch.object(runtime, "da3_candidate_enabled", return_value=True), \
                 patch.object(scene_prepare_lane, "da3_capability", return_value={"supported": True}), \
                 patch.object(scene_prepare_lane, "validate_da3_runtime") as probe, \
                 patch("pixal3d_extension.scene_prepare.validate_da3_weights"):
                status, cause = generator.Pixal3DGenerator._mv_calibration_status(
                    SimpleNamespace(_da3_source=lambda: root)
                )
                self.assertEqual(status["machine_code"], "mv_calibration_runtime_unavailable")
                self.assertIn("symlinks or reparse", str(cause))
                probe.assert_not_called()
                with patch.object(multiview_images, "validate_ordered_images", return_value=[]), \
                     patch.object(multiview_images, "_apply_declared_view_roles", return_value=([], None)), \
                     patch.object(multiview_images, "validate_da3_weights"), \
                     patch.object(multiview_images, "validate_da3_runtime") as validate:
                    with self.assertRaisesRegex(RuntimeError, "symlinks or reparse"):
                        multiview_images.run_multiview_from_images(
                            primary_image_bytes=b"", extra_image_paths=[], workspace_dir=root,
                            output_dir=root, da3_root=root, mv_root=root, base_root=root,
                            naf_path=root, params={},
                        )
                    validate.assert_not_called()

    def test_safe_path_bootstrap_loads_only_private_da3_namespace_and_class(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target).resolve()
            source = root / "extension"
            wrapper = source / "pixal3d_extension"
            wrapper.mkdir(parents=True)
            (wrapper / "__init__.py").write_text("", encoding="utf-8")
            (wrapper / "da3_official_adapter.py").write_text(
                "def load_depth_anything3():\n"
                "    from depth_anything_3.api import DepthAnything3\n"
                "    return DepthAnything3\n", encoding="utf-8",
            )
            # Neither the launch CWD nor the appended extension source may
            # supply DA3 if its candidate site package is missing.
            for directory in (root, source):
                (directory / "depth_anything_3.py").write_text(
                    "raise AssertionError('foreign DA3 was imported')\n", encoding="utf-8",
                )
            venv = root / "candidate-venv"
            site = venv / "Lib/site-packages"
            da3_package = site / "depth_anything_3"
            da3_package.mkdir(parents=True)
            api = da3_package / "api.py"
            # Inject the synthetic site, as CP312's normal venv startup does,
            # without loading the real model or invoking pip.
            probe = (
                f"import sys; sys.prefix={str(venv)!r}; sys.path.append({str(site)!r})\n"
                + runtime._DA3_CANDIDATE_BOOTSTRAP
                + "\nprint(DepthAnything3.source)\n"
            )

            def run():
                return subprocess.run(
                    [sys.executable, "-E", "-s", "-B", "-P", "-S", "-c", probe, str(source), str(site)],
                    cwd=root, capture_output=True, text=True, timeout=30,
                )

            api.write_text("class DepthAnything3:\n    source = 'private'\n", encoding="utf-8")
            success = run()
            self.assertEqual(success.returncode, 0, success.stderr)
            self.assertEqual(success.stdout.strip(), "private")
            api.write_text("from pathlib import Path as DepthAnything3\n", encoding="utf-8")
            foreign_class = run()
            self.assertNotEqual(foreign_class.returncode, 0)
            self.assertIn("class does not originate", foreign_class.stderr)
            api.unlink()
            absent = run()
            self.assertNotEqual(absent.returncode, 0)
            self.assertIn("does not resolve inside", absent.stderr)
            self.assertNotIn("foreign DA3 was imported", absent.stderr)

    def test_only_da3_validation_routes_to_candidate(self):
        root = Path(__file__).resolve().parents[1]
        with patch.object(scene_prepare_lane.sys, "platform", "win32"), \
             patch.object(scene_prepare_lane, "_interpreter_custody", return_value=(True, {})), \
             patch.object(runtime, "da3_candidate_enabled", side_effect=[False, True]), \
             patch.object(runtime, "validate", return_value={"profile": "full"}), \
             patch.object(runtime, "validate_da3_candidate", return_value={"profile": "da3"}) as candidate:
            self.assertEqual(scene_prepare_lane.validate_da3_runtime(root), {"profile": "full"})
            candidate.assert_not_called()
            self.assertEqual(scene_prepare_lane.validate_da3_runtime(root), {"profile": "da3"})
            self.assertEqual(scene_prepare_lane.validate_runtime(root), {"profile": "full"})
            candidate.assert_called_once_with(root)

    def test_candidate_worker_uses_the_validated_private_interpreter_and_compiler(self):
        with tempfile.TemporaryDirectory() as target:
            staging = Path(target).resolve()
            da3 = staging / "da3"; da3.mkdir()
            output = staging / "transforms.json"; output.write_text("{}")
            wrapper = staging / "pixal3d_extension"
            wrapper.mkdir()
            for file in ("__init__.py", "da3_official_adapter.py", "multiview_camera_worker.py"):
                (wrapper / file).touch()
            python = staging / runtime.DA3_CANDIDATE_DIR / "venv-scene-prep/Scripts/python.exe"
            env = {"TRITON_PTXAS_PATH": "verified-compiler"}
            with patch.object(multiview_images, "offline_environment", return_value=env) as stable, \
                 patch.object(runtime, "da3_candidate_worker_environment", return_value=env) as candidate, \
                 patch.object(multiview_images, "_run_worker", return_value=output) as worker:
                self.assertEqual(multiview_images._estimate_cameras([], da3, staging, staging), output)
                stable.assert_called_once_with(staging / ".da3-cache", staging)
                candidate.assert_not_called()
                self.assertEqual(worker.call_args.args[0][1], "-m")
                self.assertEqual(multiview_images._estimate_cameras(
                    [], da3, staging, staging, candidate_python=python), output)
                candidate.assert_called_once_with(staging, python, staging / ".da3-cache")
                self.assertEqual(stable.call_count, 1)
                argv = worker.call_args.args[0]
                self.assertEqual(argv[0], str(python))
                flags = runtime.DA3_CANDIDATE_PYTHON_FLAGS
                self.assertEqual(argv[1:1 + len(flags)], list(flags))
                self.assertEqual(argv[1 + len(flags)], "-c")
                self.assertIn("Loaded DA3 class does not originate", argv[2 + len(flags)])
                self.assertIn("from pixal3d_extension.multiview_camera_worker import main",
                              argv[2 + len(flags)])
                self.assertEqual(argv[-3:-1], [str(staging), str(python.parent.parent / "Lib/site-packages")])
                self.assertEqual(worker.call_args.kwargs["env"], env)
                self.assertFalse(Path(argv[-1]).exists())

    def test_cli_candidate_is_not_an_ordinary_setup_or_repair_option(self):
        root = Path(__file__).resolve().parents[1]
        args = ["--workspace-root", str(root)]
        with patch.object(runtime, "provision_da3_candidate") as candidate:
            for command, outcome in [
                ([], "dry_run"), (["--repair-da3-candidate", "--offline"], "skipped"),
                (["--repair-da3-candidate", "--prepare"], "failed"),
                (["--repair-da3-candidate", "--repair-scene-prep"], "failed"),
            ]:
                self.assertEqual(setup.run_setup([*args, *command])["status"], outcome)
            candidate.assert_not_called()
            candidate.return_value = {"candidate_probe_passed": True, "status": "installed"}
            result = setup.run_setup([*args, "--repair-da3-candidate"])
            self.assertEqual(result["status"], "prepared")
            self.assertTrue(result["da3_candidate"]["candidate_probe_passed"])
            self.assertTrue(result["installs_started"])
            self.assertIsNone(result["downloads_started"])
            candidate.assert_called_once_with(root)
            candidate.return_value = {"candidate_probe_passed": True, "status": "already-installed"}
            reused = setup.run_setup([*args, "--repair-da3-candidate"])
            self.assertFalse(reused["installs_started"])
            self.assertFalse(reused["downloads_started"])
