import base64
import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import setup
from modly_wheelhouse import WheelhouseError, detect_runtime_lane
from pixal3d_extension import portable_setup as ps

ROOT = Path(__file__).resolve().parents[1]


class PortableLaneTests(unittest.TestCase):
    def test_mps_uses_accelerator_even_when_modly_supplies_cpu_wheel_flavor(self):
        for abi in ("cp311", "cp312"):
            lane = detect_runtime_lane({"accelerator": "mps", "torch_flavor": "cpu", "cuda_version": 0, "gpu_sm": 0}, system="Darwin", machine="arm64", python_tag=abi)
            self.assertEqual(ps.profile(lane)["runtime_lane"], f"macos-aarch64-{abi}-mps")

    def test_amd_linux_does_not_normalize_zero_sm_as_nvidia(self):
        for abi in ("cp311", "cp312"):
            lane = detect_runtime_lane({"accelerator": "rocm", "gfx_target": "gfx1100", "cuda_version": 0, "gpu_sm": 0}, system="Linux", machine="x86_64", python_tag=abi)
            self.assertEqual(ps.profile(lane)["runtime_lane"], f"linux-x64-{abi}-rocm")
            self.assertEqual(lane["gfx_target"], "gfx1100")

    def test_explicit_cpu_and_unqualified_architectures_do_not_become_mps(self):
        with self.assertRaises(WheelhouseError):
            detect_runtime_lane({"accelerator": "cpu"}, system="Darwin", machine="arm64", python_tag="cp311")
        for system, arch, backend, abi in (("Darwin", "x86_64", "mps", "cp311"), ("Linux", "aarch64", "rocm", "cp311"), ("Windows", "AMD64", "rocm", "cp312"), ("Linux", "x86_64", "rocm", "cp310")):
            with self.subTest(system=system, arch=arch, abi=abi):
                lane = detect_runtime_lane({"accelerator": backend}, system=system, machine=arch, python_tag=abi)
                with self.assertRaises(ps.PortableSetupError):
                    ps.profile(lane)

    def test_modly_json_keeps_accelerator_and_interpreter_fields(self):
        payload = {"python_exe": "/modly/python3.11", "ext_dir": "/extension", "accelerator": "rocm", "torch_flavor": "rocm", "gfx_target": "gfx1100", "torch_index_url": "https://stable.repo.amd.com/rocm/whl-next/", "gpu_sm": 0, "cuda_version": 0}
        self.assertEqual(setup._load_payload(json.dumps(payload)), payload)

    def test_amd_profile_keeps_per_device_extras_for_both_abis(self):
        for abi in ("cp311", "cp312"):
            selected = ps.profile({"os": "linux", "arch": "x64", "python_tag": abi, "accelerator_lane": "rocm"})
            requirements = ps.accelerator_requirements(selected, "gfx1100")
            self.assertIn("torch[device-gfx1100]==2.13.0+rocm10.0.0", requirements)
            self.assertIn("torchvision[device-gfx1100]==0.28.0+rocm10.0.0", requirements)
            self.assertIn("rocm[libraries,device-gfx1100]==10.0.0", requirements)
        with self.assertRaises(ps.PortableSetupError):
            ps.accelerator_requirements(selected, "gfx1100\nother-package")

    def test_portable_dispatch_never_uses_cuda_wheelhouse(self):
        with tempfile.TemporaryDirectory() as temp:
            payload = {"ext_dir": temp, "accelerator": "rocm", "gfx_target": "gfx1030", "gpu_sm": 0, "cuda_version": 0}
            lane = detect_runtime_lane(payload, system="Linux", machine="x86_64", python_tag="cp311")
            with patch.object(setup, "detect_runtime_lane", return_value=lane), patch.object(ps, "prepare", return_value={"status": "failed", "failure_code": "native_probe_failed"}) as portable, patch.object(setup, "_prepare_wheelhouse_for_setup") as cuda, patch.object(setup, "_create_prepare_paths") as paths:
                result = setup.run_setup([json.dumps(payload)])
            self.assertEqual(result["failure_code"], "native_probe_failed")
            self.assertEqual(portable.call_args.args[2], payload)
            cuda.assert_not_called()
            paths.assert_not_called()


class PortableMetadataTests(unittest.TestCase):
    def test_original_wheel_hashes_are_exact(self):
        for relative, expected in ps.PYTHON_WHEELS.items():
            with self.subTest(relative=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_metadata_adaptation_preserves_all_runtime_bytes_and_valid_record(self):
        sources = [ROOT / path for path in ps.PYTHON_WHEELS if any(token in path for token in ("/naf-", "/moge-", "/mv/pixal3d_core-"))]
        with tempfile.TemporaryDirectory() as temp:
            for backend in ("mps", "rocm"):
                for source in sources:
                    with self.subTest(source=source.name, backend=backend), zipfile.ZipFile(source) as original:
                        target = ps.portable_python_wheel(source, Path(temp), backend)
                        with zipfile.ZipFile(target) as adapted:
                            for path in original.namelist():
                                if ".dist-info/" not in path and not path.endswith("/"):
                                    self.assertEqual(original.read(path), adapted.read(path), path)
                            meta = next(n for n in adapted.namelist() if n.endswith("/METADATA"))
                            text = adapted.read(meta).decode()
                            self.assertNotIn("Requires-Dist: natten", text)
                            self.assertNotIn("Requires-Dist: nvdiffrec", text)
                            if "pixal3d_core" in source.name:
                                self.assertIn("Requires-Dist: mtldiffrast" if backend == "mps" else "Requires-Dist: nvdiffrast", text)
                            record = next(n for n in adapted.namelist() if n.endswith("/RECORD"))
                            for name, digest, length in csv.reader(io.StringIO(adapted.read(record).decode())):
                                if name == record:
                                    continue
                                data = adapted.read(name)
                                expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                                self.assertEqual(digest, expected)
                                self.assertEqual(int(length), len(data))

    def test_python311_metadata_is_not_a_binary_retag_or_code_rewrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / "pyproject.toml"
            metadata.write_text('requires-python = ">=3.12"\ndependencies = ["triton>=3.2.0"]\n')
            code = root / "kernel_wrapper.py"
            code.write_text("def operation(value: int | None):\n    return value\n")
            before = code.read_bytes()
            ps.prepare_hip_source(root)
            self.assertIn('requires-python = ">=3.11"', metadata.read_text())
            self.assertIn('"triton>=3.2.0"', metadata.read_text())
            self.assertEqual(code.read_bytes(), before)
            self.assertEqual(list(root.glob("*.whl")), [])
            ps.prepare_hip_source(root)  # Repair is idempotent.

    def test_312_syntax_prevents_311_metadata_relabel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = root / "pyproject.toml"
            metadata.write_text('requires-python = ">=3.12"\n')
            (root / "new_syntax.py").write_text("type Alias = int\n")
            with self.assertRaises(SyntaxError):
                ps.prepare_hip_source(root)
            self.assertIn(">=3.12", metadata.read_text())


class PortableFailureTests(unittest.TestCase):
    def test_rocm_sdk_and_hip_are_different_version_namespaces(self):
        # Observed in AMD's torch-2.13.0+rocm10.0.0 cp311 wheel/version.py.
        selected = {**ps.PROFILES["rocm"], "backend": "rocm"}
        observed = {"torch": selected["torch"], "torchvision": selected["torchvision"],
                    "hip": "7.15.26333", "rocm": "10.0.0", "cuda": None,
                    "mps": False, "gpu": True, "gfx": "gfx1030:xnack-"}
        with patch.object(ps, "_run", side_effect=[json.dumps(observed), "3.8.0"]):
            self.assertEqual(ps._torch_probe(Path("/venv/python"), Path("/extension"), selected, {"GPU_ARCHS": "gfx1030"})["hip"], "7.15.26333")
        with patch.object(ps, "_run", return_value=json.dumps({**observed, "rocm": "10.1.0"})):
            with self.assertRaises(ps.PortableSetupError):
                ps._torch_probe(Path("/venv/python"), Path("/extension"), selected, {"GPU_ARCHS": "gfx1030"})

    def test_external_venv_symlink_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "extension"
            external = Path(temp) / "external"
            root.mkdir()
            external.mkdir()
            (root / "venv").symlink_to(external, target_is_directory=True)
            wanted = {"python_tag": "cp311", "soabi": "cpython-311", "system": "Linux", "machine": "x86_64"}
            with patch.object(ps, "_json_probe", return_value=wanted), patch.object(ps, "_run") as run:
                with self.assertRaisesRegex(ps.PortableSetupError, "not a symlink"):
                    ps.ensure_venv(root, Path("/modly/python"), "cp311", "rocm")
            run.assert_not_called()
            self.assertEqual(list(external.iterdir()), [])

    def test_venv_prefix_escape_is_rejected_before_backend_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "venv").mkdir()
            (root / "venv/pyvenv.cfg").write_text("home = /outside\n")
            wanted = {"python_tag": "cp311", "soabi": "cpython-311", "system": "Linux", "machine": "x86_64"}
            with patch.object(ps, "_json_probe", return_value=wanted), patch.object(ps, "_run", return_value="/outside") as run:
                with self.assertRaisesRegex(ps.PortableSetupError, "outside"):
                    ps.ensure_venv(root, Path("/modly/python"), "cp311", "rocm")
            self.assertEqual(run.call_count, 1)

    def test_dirty_source_is_not_compiled_as_a_pinned_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sha = "a" * 40
            (root / ".portable-build/sources" / ("source-" + sha)).mkdir(parents=True)
            with patch.object(ps, "_run", side_effect=[sha, " M src/kernel.cpp\n"]) as run:
                with self.assertRaisesRegex(ps.PortableSetupError, "modified"):
                    ps._source(root, "source", "https://github.com/example/example.git", sha)
            self.assertEqual(run.call_count, 2)

    def test_failed_preflight_removes_stale_success_and_installs_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            state = root / ps.STATE_FILE
            state.write_text('{"backend":"rocm","runtime_prepared":true}')
            evidence = {"os": "linux", "arch": "x64", "python_tag": "cp311", "accelerator_lane": "rocm", "gfx_target": "gfx1030"}
            with patch.object(ps, "_preflight", side_effect=ps.PortableSetupError("hip_toolchain_missing", "test missing toolkit")), patch.object(ps, "ensure_venv") as venv:
                result = ps.prepare(root, evidence, {})
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["failure_code"], "hip_toolchain_missing")
            self.assertFalse(state.exists())
            self.assertFalse(result["installs_started"])
            venv.assert_not_called()

    def test_only_exact_eigen_submodule_is_initialized(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ps.HIP_EIGEN["path"] / "Eigen").mkdir(parents=True)
            (root / ps.HIP_EIGEN["path"] / "Eigen/Dense").write_text("headers")
            gitlink = f"160000 commit {ps.HIP_EIGEN['revision']}\t{ps.HIP_EIGEN['path']}"
            with patch.object(ps, "_run", side_effect=[gitlink, "", ps.HIP_EIGEN["revision"]]) as run:
                ps.prepare_hip_eigen(root)
            command = run.call_args_list[1].args[0]
            self.assertNotIn("--recursive", command)
            self.assertEqual(command[-1], ps.HIP_EIGEN["path"])

    def test_mismatched_eigen_gitlink_fails_before_download(self):
        with patch.object(ps, "_run", return_value="160000 commit wrong\tpath") as run:
            with self.assertRaises(ps.PortableSetupError):
                ps.prepare_hip_eigen(Path("/unused"))
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
