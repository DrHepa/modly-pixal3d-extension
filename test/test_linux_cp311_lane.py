"""Regression coverage for the reported Linux/CP311/SM75 installation failure.

These are selector/build-contract tests, not GPU qualification.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import setup
from modly_wheelhouse import WheelhouseError, detect_runtime_lane, load_manifest, select_asset


ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "tools/wheelhouse/build-linux-x64-cp312-cuda124.sh"


class LinuxCp311LaneTests(unittest.TestCase):
    def test_reported_driver_is_not_the_wheel_abi(self):
        evidence = detect_runtime_lane(
            {"cuda_version": 128, "gpu_sm": 75},
            system="Linux", machine="x86_64", python_tag="cp311",
        )
        self.assertEqual(evidence, {
            "os": "linux", "arch": "x64", "python_tag": "cp311",
            "accelerator_lane": "cuda124", "cuda_version": "12.8", "gpu_sm": "75",
        })
        policy = setup._dependency_policy(evidence)
        self.assertEqual(policy["torch"], "2.6.0+cu124")
        self.assertTrue(policy["validate_torch_abi"])

    def test_an_unpublished_cp311_candidate_is_not_implicitly_installed(self):
        manifest = load_manifest(ROOT / "wheelhouse.manifest.json")
        # A future promotion must be a separate reviewed manifest change backed
        # by a real archive/hash; this patch only builds a candidate.
        self.assertFalse(any(a["selectors"]["os"] == "linux"
                             and a["selectors"]["python_tag"] == "cp311"
                             for a in manifest["assets"]))
        for sm in (75, 86, 89):
            evidence = detect_runtime_lane({"cuda_version": 128, "gpu_sm": sm},
                system="Linux", machine="x86_64", python_tag="cp311")
            with self.assertRaises(WheelhouseError) as error:
                select_asset(manifest, evidence)
            self.assertEqual(error.exception.code, "unsupported_lane")

    def test_internal_wheelhouse_probe_keeps_the_native_python_abi(self):
        for tag in ("cp311", "cp312"):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory(prefix="linux-x64-") as temporary:
                wheelhouse = Path(temporary)
                # Routing fixture only; archive integrity is checked separately.
                (wheelhouse / f"cumesh-0.0.1-{tag}-{tag}-linux_x86_64.whl").touch()
                evidence = setup._runtime_evidence_for_wheelhouse(wheelhouse)
                self.assertEqual(evidence["python_tag"], tag)
                if tag == "cp311":
                    self.assertTrue(setup._dependency_policy(evidence)["validate_torch_abi"])

    def test_blackwell_arm64_and_older_driver_do_not_gain_the_mapping(self):
        cases = [("x86_64", 120, 128, "cuda128"),
                 ("aarch64", 75, 128, "cuda128"),
                 ("x86_64", 75, 123, "cuda123")]
        for machine, sm, driver, lane in cases:
            with self.subTest(machine=machine, sm=sm, driver=driver):
                evidence = detect_runtime_lane({"cuda_version": driver, "gpu_sm": sm},
                    system="Linux", machine=machine, python_tag="cp311")
                self.assertEqual(evidence["accelerator_lane"], lane)

    def test_optional_natten_exception_remains_exact_on_cp311(self):
        with tempfile.TemporaryDirectory() as temporary:
            wheels = Path(temporary)
            check = {"returncode": 1, "output_truncated": False, "stderr_tail": "",
                     "stdout_tail": "naf 0.1.0+modly requires natten, which is not installed.\n"}
            self.assertTrue(setup._is_known_linux_x64_missing_natten(check, wheels, "linux-x64-cp311-cuda124"))
            for change in ({"output_truncated": True}, {"stderr_tail": "another failure"},
                           {"stdout_tail": check["stdout_tail"] + "broken 1.0 requires missing.\n"}):
                self.assertFalse(setup._is_known_linux_x64_missing_natten(check | change, wheels, "linux-x64-cp311-cuda124"))

    @unittest.skipUnless(os.name == "posix", "Bash build recipe targets Linux")
    def test_recipe_uses_the_requested_abi_for_every_native_wheel(self):
        shell = 'source "$1"; printf "%s\\n" "$lane" "${wheel_globs[@]}"'
        for abi in ("cp311", "cp312"):
            result = subprocess.run(["bash", "-c", shell, "recipe-test", str(BUILD_SCRIPT)],
                env={**os.environ, "WHEELHOUSE_PYTHON_TAG": abi}, capture_output=True, text=True, check=True)
            lines = result.stdout.splitlines()
            self.assertEqual(lines[0], f"linux-x64-{abi}-cuda124")
            self.assertEqual(len(lines), 7)
            self.assertTrue(all(f"-{abi}-{abi}-linux_x86_64.whl" in glob for glob in lines[1:]))

    @unittest.skipUnless(os.name == "posix", "Bash build recipe targets Linux")
    def test_wrong_interpreter_fails_before_build_or_install(self):
        # Stub only the prerequisite probes; no toolchain or packages are used.
        shell = 'source "$1"; nvcc() { printf "Cuda compilation tools, release 12.4\\n"; }; python3() { cat >/dev/null; printf "cp312\\n"; }; verify_build_prerequisites'
        result = subprocess.run(["bash", "-c", shell, "recipe-test", str(BUILD_SCRIPT)],
            env={**os.environ, "WHEELHOUSE_PYTHON_TAG": "cp311"}, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Python cp311 is required", result.stderr)
        self.assertIn("detected cp312", result.stderr)


if __name__ == "__main__":
    unittest.main()
