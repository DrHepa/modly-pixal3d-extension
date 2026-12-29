"""CPU-only regression coverage for setup errors hidden by Modly's stderr UI."""
import copy
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import setup


class SetupFailureDiagnosticsTests(unittest.TestCase):
    reported_runtime = {
        "accelerator_lane": "cuda128",
        "arch": "x64",
        "cuda_version": "12.8",
        "gpu_sm": "75",
        "os": "linux",
        "python_tag": "cp311",
    }

    def run_main(self, result, *, failed=True):
        original = copy.deepcopy(result)
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(setup, "run_setup", return_value=result), redirect_stdout(stdout), redirect_stderr(stderr):
            if failed:
                with self.assertRaises(SystemExit) as raised:
                    setup.main()
                self.assertEqual(raised.exception.code, 1)
            else:
                setup.main()
        # Consumers that parse setup's stdout still receive exactly its JSON.
        self.assertEqual(json.loads(stdout.getvalue()), original)
        self.assertEqual(result, original)
        return stderr.getvalue()

    def test_reported_linux_cp311_preflight_is_visible_in_stderr(self):
        result = {
            "runtime_lane_preflight": {
                "failure_code": "unsupported_lane",
                "runtime_evidence": self.reported_runtime,
                "status": "failed",
            },
            "status": "failed",
            "wheelhouse_manifest": {
                "asset_count": 5,
                "release_tag": "wheelhouse-v0.1.0",
                "status": "available",
                "wheelhouse_version": "0.1.0",
            },
        }
        message = self.run_main(result)
        for required in ("unsupported_lane", "OS=linux", "arch=x64", "Python=cp311", "ABI=cuda128", "driver CUDA=12.8", "SM=75", "No published native wheelhouse", "Settings > Logs > App"):
            self.assertIn(required, message)
        self.assertEqual(len(message.splitlines()), 1)
        self.assertLess(len(message), 2000)

    def test_nested_native_failure_keeps_the_native_diagnostic(self):
        message = self.run_main({
            "status": "failed",
            "dependency_install": {
                "status": "failed",
                "code": "dependency_runtime_check_failed",
                "runtime_check": {"ok": False, "error": "ImportError: libcudart.so.12 could not be loaded"},
            },
        })
        self.assertIn("dependency_runtime_check_failed", message)
        self.assertIn("ImportError: libcudart.so.12 could not be loaded", message)

    def test_nested_metadata_failure_keeps_the_package_diagnostic(self):
        message = self.run_main({
            "status": "failed",
            "dependency_install": {
                "status": "failed",
                "code": "dependency_metadata_check_failed",
                "pip_check": {"ok": False, "stdout_tail": "package-a 1.0 requires package-b, which is not installed.\n"},
            },
        })
        self.assertIn("dependency_metadata_check_failed", message)
        self.assertIn("package-a 1.0 requires package-b", message)

    def test_nested_wheelhouse_failure_is_not_replaced_by_generic_exit(self):
        message = self.run_main({
            "status": "failed",
            "wheelhouse_prepare": {"status": "failed", "failure_code": "checksum_mismatch"},
            "dependency_install": None,
        })
        self.assertIn("checksum_mismatch", message)

    def test_subprocess_arguments_are_not_repeated_in_the_ui(self):
        secret_url = "https://user:example-secret@example.invalid/private"
        message = self.run_main({
            "status": "failed", "failure_code": "scene_prep_lane_failed",
            "reason": f"Command ['python', '-m', 'pip', '--index-url', '{secret_url}'] returned non-zero exit status 1.",
        })
        self.assertIn("scene_prep_lane_failed", message)
        self.assertNotIn("example-secret", message)
        self.assertNotIn("--index-url", message)

    def test_dependency_install_summary_does_not_dump_failed_command(self):
        message = self.run_main({
            "status": "failed",
            "dependency_install": {
                "status": "failed", "code": "dependency_install_failed",
                "failed_command": ["python", "-m", "pip", "--index-url", "https://user:example-secret@example.invalid"],
            },
        })
        self.assertIn("dependency_install_failed", message)
        self.assertIn("dependency_install.commands", message)
        self.assertNotIn("example-secret", message)

    def test_runtime_detail_is_short_and_does_not_repeat_url_credentials(self):
        message = self.run_main({
            "status": "failed",
            "dependency_install": {
                "status": "failed", "code": "dependency_runtime_check_failed",
                "runtime_check": {"error": "Cannot access https://user:example-secret@example.invalid/runtime " + "detail " * 1000},
            },
        })
        self.assertIn("<URL>", message)
        self.assertNotIn("example-secret", message)
        self.assertLess(len(message), 2000)

    def test_success_and_dry_run_do_not_emit_failure_summaries(self):
        for status in ("prepared", "dry_run", "skipped"):
            with self.subTest(status=status):
                self.assertEqual(self.run_main({"status": status}, failed=False), "")


if __name__ == "__main__":
    unittest.main()
