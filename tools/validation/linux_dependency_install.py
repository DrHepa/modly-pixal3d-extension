"""Validate a real Linux CP311 candidate and exercise weights-free setup in isolation.

This never publishes or changes the checkout manifest. A successful CI job proves
the package-install path; GPU kernels, SM75 inference and VRAM remain unqualified.
"""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


LANE = "linux-x64-cp311-cuda124"
NATIVE = {"o-voxel": "0.0.1", "cumesh": "0.0.1", "flex-gemm": "1.0.0",
          "nvdiffrast": "0.4.0", "nvdiffrec-render": "0.0.0"}
PURE = {"utils3d": "1.3+modly.headless", "pipeline": "1.0.0+modly",
        "moge": "2.0.0+modly", "naf": "0.1.0+modly", "pixal3d-core": "0.1.0+modly"}
EXPECTED = {**NATIVE, **PURE, "torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124",
            "transformers": "4.57.3", "triton": "3.2.0"}
MODULES = ["cumesh", "flex_gemm", "o_voxel", "nvdiffrast", "nvdiffrec_render"]
MISSING_NATTEN = {"naf 0.1.0+modly requires natten, which is not installed.",
                  "pixal3d-core 0.1.0+modly requires natten, which is not installed."}
NO_GPU_ERRORS = ("Found no NVIDIA driver on your system", "No CUDA GPUs are available",
                 "libcuda.so.1: cannot open shared object file: No such file or directory")
TRITON_NO_DRIVER_ERROR = "RuntimeError: 0 active drivers ([]). There should only be one."


def require(condition, detail):
    if not condition:
        raise RuntimeError(str(detail))


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def inspect_archive(archive):
    """Check real wheel metadata and ELF headers, including internal CPython tags.

    Filename checks alone cannot prove ABI compatibility. The clean install and
    native import probes below remain required; hardware-blocked imports are not
    reported as having validated the complete ABI or GPU kernels.
    """
    wheels = {}
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len(set(names)), "Duplicate archive members")
        for entry in bundle.infolist():
            path = PurePosixPath(entry.filename)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in entry.filename,
                    f"Unsafe archive member: {entry.filename}")
            require((entry.external_attr >> 16) & 0o170000 != 0o120000, "Archive symlinks are not allowed")
            if entry.is_dir():
                continue
            require(len(path.parts) == 2 and path.parts[0] == "wheelhouse" and path.suffix == ".whl",
                    f"Expected wheelhouse/<wheel>.whl: {entry.filename}")
            payload = bundle.read(entry)
            with zipfile.ZipFile(io.BytesIO(payload)) as wheel:
                members = wheel.namelist()
                require(len(members) == len(set(members)), f"Duplicate wheel members: {path.name}")
                metadata_paths = [name for name in members if name.endswith(".dist-info/METADATA")]
                require(len(metadata_paths) == 1, f"Missing or ambiguous METADATA: {path.name}")
                dist_info = metadata_paths[0].rsplit("/", 1)[0]
                parser = email.parser.BytesParser()
                metadata = parser.parsebytes(wheel.read(metadata_paths[0]))
                wheel_metadata = parser.parsebytes(wheel.read(dist_info + "/WHEEL"))
                name, version = normalize(metadata["Name"] or ""), metadata["Version"]
                require(name in {**NATIVE, **PURE, "natten": "0.21.0"}, f"Unexpected wheel: {name}")
                require(name not in wheels, f"Multiple wheels for {name}")
                expected_version = {**NATIVE, **PURE, "natten": "0.21.0"}[name]
                require(version == expected_version, f"Wrong version for {name}: {version}")
                filename_parts = path.name[:-4].rsplit("-", 3)
                require(len(filename_parts) == 4, f"Malformed wheel filename: {path.name}")
                distribution = filename_parts[0].split("-")
                require(len(distribution) == 2 and normalize(distribution[0]) == name and distribution[1] == version,
                        f"Wheel filename and METADATA disagree: {path.name}")
                tags = wheel_metadata.get_all("Tag", [])
                binaries = [member for member in members if re.search(r"\.so(?:\.\d+)*$", member)]
                if name in PURE:
                    require(filename_parts[1:] == ["py3", "none", "any"] and tags == ["py3-none-any"],
                            f"Non-portable pure wheel: {path.name}")
                    require(wheel_metadata["Root-Is-Purelib"] == "true" and not binaries,
                            f"Unexpected native payload in {path.name}")
                else:
                    require(filename_parts[1:] == ["cp311", "cp311", "linux_x86_64"]
                            and tags == ["cp311-cp311-linux_x86_64"],
                            f"Candidate must contain actual Linux x64 CP311 wheels: {path.name}")
                    require(wheel_metadata["Root-Is-Purelib"] == "false" and binaries,
                            f"Native wheel lacks compiled payload: {path.name}")
                    require(any(".cpython-311-x86_64-linux-gnu.so" in item for item in binaries),
                            f"No internal CP311 extension found: {path.name}")
                    for member in binaries:
                        abi = re.search(r"\.cpython-(\d+)-", member)
                        require(not abi or abi.group(1) == "311", f"Relabelled Python ABI: {member}")
                        with wheel.open(member) as binary:
                            header = binary.read(20)
                        require(header[:6] == b"\x7fELF\x02\x01" and header[18:20] == b"\x3e\x00",
                                f"Not a Linux x86_64 ELF shared object: {member}")
                wheels[name] = {"filename": path.name, "version": version, "tags": tags,
                                "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload),
                                "native_objects": binaries}
    require(set(NATIVE) | set(PURE) <= set(wheels), "Required native or pure wheels missing")
    return wheels


def copy_checkout(root, extension, source_commit):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    require(head == source_commit, f"Checkout {head} differs from --source-commit {source_commit}")
    require(subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root).returncode == 0,
            "Tracked source differs from the declared source commit")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    for name in filter(None, tracked):
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts, f"Unsafe tracked path: {name}")
        if path.parts[0] in {".git", "build", "venv", "models", ".cache", "hf-cache", "torch-cache"}:
            continue
        source, target = root / name, extension / name
        require(source.is_file() and not source.is_symlink(), f"Expected tracked regular file: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    require(not (extension / "venv").exists(), "Fixture environment must be new")


def seed_candidate(extension, archive, source_commit, archive_hash):
    spec = importlib.util.spec_from_file_location("candidate_wheelhouse", extension / "modly_wheelhouse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest_path = extension / "wheelhouse.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    require(not any(asset["id"] == LANE for asset in manifest["assets"]), "Candidate lane already published in source")
    asset = {"id": LANE, "filename": archive.name, "compression": "zip",
             "size_bytes": archive.stat().st_size, "sha256": archive_hash,
             "selectors": {"os": "linux", "arch": "x64", "python_tag": "cp311", "accelerator_lane": "cuda124"},
             "channel": "local-validation-only", "url": archive.as_uri(),
             "release": {**manifest["release"], "tag": "local-validation-" + source_commit,
                         "immutable_commit": source_commit},
             "provenance": {"source_commit": source_commit, "published": False,
                            "transport": "preseeded-local-cache", "hardware_qualified": False}}
    # This tag is only a local cache/provenance label; no GitHub release is claimed.
    # The URL points to the actual local archive and setup must use the verified cache.
    manifest["assets"].append(asset)
    module.validate_manifest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    paths = module._cache_paths(manifest, asset, extension)
    paths["root"].mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, paths["archive"])
    require(digest_file(paths["archive"]) == archive_hash, "Preseeded archive checksum mismatch")
    return asset


def pip_check_status(check, has_natten):
    if check.get("ok") is True and check.get("returncode") == 0:
        return "PASS"
    lines = check.get("stdout_tail", "").splitlines()
    require(not has_natten and check.get("returncode") == 1
            and check.get("output_truncated") is False and check.get("stderr_tail") == ""
            and bool(lines) and set(lines) <= MISSING_NATTEN,
            {"unexpected_pip_check_failure": check})
    return "PASS_WITH_KNOWN_OPTIONAL_NATTEN_ABSENT"


def is_no_gpu_error(error, *, torch_cuda_available):
    # Triton 3.2 raises this exact message when none of its GPU backends is
    # active. Other counts or driver/ABI failures must remain failures.
    return (torch_cuda_available is False and isinstance(error, str)
            and (error == TRITON_NO_DRIVER_ERROR or any(reason in error for reason in NO_GPU_ERRORS)))


def classify_probe(probe, modules):
    for key, expected in (("torch_version", EXPECTED["torch"]), ("torchvision_version", EXPECTED["torchvision"]),
                          ("torch_cuda_version", "12.4"), ("transformers_version", EXPECTED["transformers"])):
        require(probe.get(key) == expected, {"unexpected_runtime_version": key, "probe": probe})
    require(probe.get("torch_cuda_available") is False, "This validation requires a runner without a CUDA GPU")
    require(not probe.get("timed_out") and probe.get("returncode", 0) == 0, probe)
    if probe.get("error"):
        require(is_no_gpu_error(probe["error"], torch_cuda_available=probe.get("torch_cuda_available")), probe)
        return "BLOCKED"
    require(set(probe.get("imports", [])) == set(modules), probe)
    require(probe.get("upstream_imports") == [], probe)
    return "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-commit", required=True, help="Commit of the checkout being validated.")
    parser.add_argument("--build-source-commit", help="Commit that built the archive; defaults to --source-commit.")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    build_source_commit = args.source_commit if args.build_source_commit is None else args.build_source_commit
    evidence, archive = args.evidence.resolve(), args.archive.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    summary = {"validation": "NOT_RUN", "package_installation": "NOT_RUN", "dependency_graph": "NOT_RUN",
               "native_imports": "NOT_RUN", "full_setup": "NOT_RUN", "hardware": "NOT_RUN",
               "weights": "NOT_RUN", "inference": "NOT_RUN", "published": False,
               "source_commit": build_source_commit, "validation_source_commit": args.source_commit, "lane": LANE}

    def save(name, value):
        (evidence / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    def run(command, extension, label, env):
        completed = subprocess.run(command, cwd=extension, env=env, text=True, capture_output=True)
        save(label + ".json", {"args": command, "returncode": completed.returncode,
                               "stdout": completed.stdout, "stderr": completed.stderr})
        return completed

    try:
        require(sys.platform == "linux" and platform.machine().lower() in {"x86_64", "amd64"}
                and sys.version_info[:2] == (3, 11), "Real Linux x64 CPython 3.11 required")
        require(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "Full immutable source commit required")
        require(re.fullmatch(r"[0-9a-f]{40}", build_source_commit), "Full immutable build source commit required")
        require(archive.is_file() and archive.suffix == ".zip", "A real built wheelhouse ZIP is required")
        wheels = inspect_archive(archive)
        archive_hash = digest_file(archive)
        save("candidate-metadata.json", {"filename": archive.name, "sha256": archive_hash,
             "size_bytes": archive.stat().st_size, "source_commit": build_source_commit,
             "validation_source_commit": args.source_commit,
             "published": False, "hardware_qualified": False, "wheels": wheels})
        (evidence / (archive.name + ".sha256")).write_text(f"{archive_hash}  {archive.name}\n")
        summary.update(archive_sha256=archive_hash, wheel_metadata="PASS")
        root = Path(__file__).resolve().parents[2]
        original_manifest = (root / "wheelhouse.manifest.json").read_bytes()
        with tempfile.TemporaryDirectory(prefix="pixal3d-linux-candidate-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
            extension = Path(temporary)
            copy_checkout(root, extension, args.source_commit)
            asset = seed_candidate(extension, archive, build_source_commit, archive_hash)
            save("candidate-fixture-asset.json", asset)
            payload = {"python_exe": sys.executable, "ext_dir": str(extension), "cuda_version": 128, "gpu_sm": 75}
            summary["routing_payload_not_hardware_evidence"] = payload
            env = {key: value for key, value in os.environ.items()
                   if key not in {"PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX"}}
            env.update(PIP_LOG=str(evidence / "pip-complete.log"), PIP_CONFIG_FILE=os.devnull,
                       PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUNBUFFERED="1",
                       HF_HOME=str(extension / "hf-cache"), TORCH_HOME=str(extension / "torch-cache"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            completed = run([sys.executable, str(extension / "setup.py"), "--prepare", "--skip-scene-prep",
                             "--json", "--payload-json", json.dumps(payload)], extension, "setup", env)
            result = json.loads(completed.stdout)
            save("setup-result.json", result)
            require(completed.returncode == 1 and result.get("status") == "failed",
                    "Production setup must retain its no-GPU failure")
            prepared = result.get("wheelhouse_prepare") or {}
            require(prepared.get("selected_asset") == LANE and prepared.get("sha256_verified") is True
                    and prepared.get("cache_hit") is True and prepared.get("downloaded") is False
                    and prepared.get("downloads_started") is False, prepared)
            has_natten = "natten" in wheels
            modules = MODULES + (["natten"] if has_natten else [])
            install = result.get("dependency_install") or {}
            commands = install.get("commands", [])
            require(len(commands) == 6 + int(has_natten)
                    and all(command.get("ok") is True and command.get("returncode") == 0 for command in commands), install)
            require(install.get("code") == "dependency_runtime_check_failed", install)
            summary["dependency_graph"] = pip_check_status(install.get("pip_check", {}), has_natten)
            summary["native_imports"] = classify_probe(install.get("runtime_check", {}), modules)
            python = str(extension / "venv/bin/python")
            expected = {**EXPECTED, **({"natten": "0.21.0"} if has_natten else {})}
            versions = run([python, "-c", "import json; from importlib.metadata import version; "
                            f"print(json.dumps({{name: version(name) for name in {list(expected)!r}}}))"],
                           extension, "versions", env)
            require(versions.returncode == 0, versions.stderr)
            installed = json.loads(versions.stdout)
            require(installed == expected, {"installed": installed, "expected": expected})
            summary.update(package_installation="PASS", installed_versions=installed)
            check = run([python, "-m", "pip", "check"], extension, "pip-check", env)
            independent_check = {"ok": check.returncode == 0, "returncode": check.returncode,
                                 "stdout_tail": check.stdout, "stderr_tail": check.stderr, "output_truncated": False}
            require(pip_check_status(independent_check, has_natten) == summary["dependency_graph"],
                    "Independent pip check disagrees with setup")
            # Probe every native package even if the production probe stops at a
            # no-driver error in FlexGEMM. Other import/ABI errors must still fail.
            diagnostic = run([python, "-c", "import importlib, json, torch\n"
                              "results = {}\n"
                              f"for name in {modules!r}:\n"
                              "    try:\n"
                              "        importlib.import_module(name)\n"
                              "        results[name] = {'status': 'PASS'}\n"
                              "    except Exception as exc:\n"
                              "        results[name] = {'status': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'}\n"
                              "print(json.dumps(results, sort_keys=True))\n"], extension, "native-imports", env)
            require(diagnostic.returncode == 0, diagnostic.stderr)
            native_results = json.loads(diagnostic.stdout.strip().splitlines()[-1])
            require(set(native_results) == set(modules), native_results)
            for name, observed in native_results.items():
                if observed["status"] != "PASS":
                    require(is_no_gpu_error(observed.get("error", ""),
                                            torch_cuda_available=install["runtime_check"].get("torch_cuda_available")),
                            {"unexpected_native_import_failure": name, "observation": observed})
                    observed["status"] = "BLOCKED"
            summary["native_import_observations"] = native_results
            summary["native_imports"] = ("BLOCKED" if any(item["status"] == "BLOCKED" for item in native_results.values())
                                         else "PASS")
            model_files = sorted(path.relative_to(extension / "models").as_posix()
                                 for path in (extension / "models").rglob("*") if path.is_file())
            require(model_files == ["pixal3d/readiness.json"], {"unexpected_model_files": model_files})
            require(not any(path.is_file() for cache in ("hf-cache", "torch-cache")
                            for path in (extension / cache).rglob("*")), "Model cache contains unexpected files")
            require((root / "wheelhouse.manifest.json").read_bytes() == original_manifest, "Checkout manifest was modified")
            summary.update(validation="PASS_WEIGHTS_FREE", full_setup="EXPECTED_NO_GPU_FAILURE",
                           hardware="BLOCKED", weights="NOT_DOWNLOADED", inference="NOT_RUN",
                           sm75_qualified=False, vram_measured=False)
    except Exception as exc:
        summary.update(validation="FAIL", unexpected_failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save("summary.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
