"""Hosted-runner classification and candidate provenance; no install or GPU use."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "linux_candidate_validation", ROOT / "tools/validation/linux_dependency_install.py")
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


def runtime_probe(**changes):
    return {"torch_version": "2.6.0+cu124", "torchvision_version": "0.21.0+cu124",
            "torch_cuda_version": "12.4", "transformers_version": "4.57.3",
            "torch_cuda_available": False, "returncode": 0,
            "error": validation.TRITON_NO_DRIVER_ERROR, **changes}


class LinuxCandidateValidationTests(unittest.TestCase):
    def test_exact_zero_active_drivers_is_blocked(self):
        self.assertEqual(validation.classify_probe(runtime_probe(), validation.MODULES), "BLOCKED")
        self.assertTrue(validation.is_no_gpu_error(validation.TRITON_NO_DRIVER_ERROR,
                                                   torch_cuda_available=False))

    def test_multiple_drivers_and_other_errors_remain_failures(self):
        errors = ["RuntimeError: 2 active drivers ([cuda, hip]). There should only be one.",
                  "RuntimeError: CUDA error: an illegal memory access was encountered",
                  "ImportError: undefined symbol: wrong_torch_abi",
                  validation.TRITON_NO_DRIVER_ERROR + " Additional failure.",
                  "prefix " + validation.TRITON_NO_DRIVER_ERROR]
        for error in errors:
            with self.subTest(error=error):
                self.assertFalse(validation.is_no_gpu_error(error, torch_cuda_available=False))
                with self.assertRaises(RuntimeError):
                    validation.classify_probe(runtime_probe(error=error), validation.MODULES)

    def test_zero_driver_message_does_not_override_gpu_evidence(self):
        for available in (True, None):
            with self.subTest(available=available):
                self.assertFalse(validation.is_no_gpu_error(validation.TRITON_NO_DRIVER_ERROR,
                                                            torch_cuda_available=available))
                with self.assertRaises(RuntimeError):
                    validation.classify_probe(runtime_probe(torch_cuda_available=available), validation.MODULES)

    def test_no_driver_message_does_not_override_abi_checks(self):
        for change in ({"torch_cuda_version": "12.8"}, {"torch_version": "2.7.1+cu128"},
                       {"torchvision_version": "0.22.1+cu128"}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validation.classify_probe(runtime_probe(**change), validation.MODULES)

    def test_build_and_validation_commits_are_recorded_separately(self):
        checkout_commit, old_build_commit = "a" * 40, "b" * 40
        for build_commit in (None, old_build_commit):
            with self.subTest(build_commit=build_commit), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive, evidence = root / "fixture.zip", root / "evidence"
                archive.write_bytes(b"provenance test only; archive inspection is mocked")
                argv = ["validation", "--archive", str(archive), "--source-commit", checkout_commit,
                        "--evidence", str(evidence)]
                if build_commit is not None:
                    argv.extend(["--build-source-commit", build_commit])
                # Stop before checkout copying, subprocesses or package installs.
                with mock.patch.object(validation.sys, "argv", argv), \
                     mock.patch.object(validation.sys, "platform", "linux"), \
                     mock.patch.object(validation.sys, "version_info", (3, 11)), \
                     mock.patch.object(validation.platform, "machine", return_value="x86_64"), \
                     mock.patch.object(validation, "inspect_archive", return_value={}), \
                     mock.patch.object(validation, "copy_checkout", side_effect=RuntimeError("stop before install")), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     self.assertRaisesRegex(RuntimeError, "stop before install"):
                    validation.main()
                for filename in ("candidate-metadata.json", "summary.json"):
                    recorded = json.loads((evidence / filename).read_text())
                    self.assertEqual(recorded["source_commit"], build_commit or checkout_commit)
                    self.assertEqual(recorded["validation_source_commit"], checkout_commit)
                    self.assertIs(recorded["published"], False)

    def test_both_commit_arguments_require_full_hex_values(self):
        for source, build in (("short", "b" * 40), ("a" * 40, "short"), ("a" * 40, ""),
                              ("a" * 40, "g" * 40)):
            with self.subTest(source=source, build=build), tempfile.TemporaryDirectory() as temporary:
                argv = ["validation", "--archive", str(Path(temporary) / "absent.zip"),
                        "--source-commit", source, "--build-source-commit", build,
                        "--evidence", str(Path(temporary) / "evidence")]
                with mock.patch.object(validation.sys, "argv", argv), \
                     mock.patch.object(validation.sys, "platform", "linux"), \
                     mock.patch.object(validation.sys, "version_info", (3, 11)), \
                     mock.patch.object(validation.platform, "machine", return_value="x86_64"), \
                     mock.patch.object(validation, "inspect_archive") as inspect, \
                     contextlib.redirect_stdout(io.StringIO()), \
                     self.assertRaisesRegex(RuntimeError, "immutable.*source commit required"):
                    validation.main()
                inspect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
