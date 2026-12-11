"""Pinned, source-built MPS and Linux HIP environments for the test branch.

No model weights are fetched here. Native compilation and the small device/PBR
probe are mandatory; a successful pip command alone never writes readiness.
"""
from __future__ import annotations

import ast
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

STATE_FILE = ".portable-runtime.json"
PROFILE_VERSION = 1
MAC_SOURCE = ("https://github.com/pawel-mazurkiewicz/Pixal3D-mac.git", "0be9e69a729432323dfb60a418801e5e9e7a1437")
HIP_SOURCES = {
    "cumesh": ("https://github.com/dmonkman/CuMesh-ROCm.git", "e28fe419201ce134deeccf0947bb97b8228f2e82", "."),
    "flex_gemm": ("https://github.com/dmonkman/FlexGEMM-ROCm.git", "8c742a68c97850fbb9c13ae4dc98f304dec707bc", "."),
    "nvdiffrast": ("https://github.com/dmonkman/nvdiffrast-ROCm.git", "dd6f84d115d6c4c2a31d5cbcb7b225d5f7a46c5a", "."),
    "o_voxel": ("https://github.com/dmonkman/TRELLIS.2-ROCm.git", "1ba291786f6f9025bed409a97253875885a51891", "o-voxel"),
}
HIP_EIGEN = {"path": "o-voxel/third_party/eigen", "revision": "21e4582d1739107337a03460c81412981130373e", "url": "https://gitlab.com/libeigen/eigen.git"}
PROFILES = {
    "mps": {"torch": "2.12.0", "torchvision": "0.27.0", "index": "https://pypi.org/simple"},
    "rocm": {"torch": "2.13.0+rocm10.0.0", "torchvision": "0.28.0+rocm10.0.0", "rocm": "10.0.0", "hip": "7.15.26333", "triton": "3.8.0+git4cff872c.rocm10.0.0",
             "index": "https://stable.repo.amd.com/rocm/whl-next/"},
}
PYTHON_WHEELS = {
    "wheels/utils3d-1.3+modly.headless-py3-none-any.whl": "8a5e39b0c8bc0163c1cfe66c03d12215acafc78c10dbbeaccf5921d09699a9b2",
    "wheels/pipeline-1.0.0+modly-py3-none-any.whl": "ed17a6e7ff975eb79ce54d5dd66f838d3f8376c1c90f3e40d34fe00194384743",
    "wheels/moge-2.0.0+modly-py3-none-any.whl": "d940829b7c4a4b75987aedb37fdedcdde8f1b96e4b35423a142fd42c2a935888",
    "wheels/naf-0.1.0+modly-py3-none-any.whl": "843789db29075a9dd7fcd37564d0bdf39ac43f0df5a5ab2c5de0d952bc24b892",
    "wheels/mv/pixal3d_core-0.1.0+modly-py3-none-any.whl": "49d61a5f83c57b0d6670d1446a47a0cd7a2a8baf40b3d207fee60e90ee683cd0",
    "wheels/scene-prep/depth_anything_3-0.0.0+modly.inference.1-py3-none-any.whl": "bfe60485baca40bd08bb9bb1d925cb12a9a65b14f6afd0183864d1062456a6c2",
    "wheels/scene-prep/antlr4_python3_runtime-4.9.3-py3-none-any.whl": "5df6fbdaa920890e87801e7fb3191f44b350e96a8a1da86a9ad488892d6af9b5",
}


class PortableSetupError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def is_portable(evidence: dict[str, Any]) -> bool:
    return evidence.get("accelerator_lane") in PROFILES


def profile(evidence: dict[str, Any]) -> dict[str, Any]:
    backend = evidence.get("accelerator_lane")
    os_name, arch, abi = (evidence.get(k) for k in ("os", "arch", "python_tag"))
    if abi not in {"cp311", "cp312"} or (backend, os_name, arch) not in {
        ("mps", "macos", "aarch64"), ("rocm", "linux", "x64"),
    }:
        raise PortableSetupError("unsupported_portable_lane", "Portable profiles require Apple Silicon macOS/MPS or Linux x64/ROCm with Python 3.11 or 3.12.")
    return {**PROFILES[backend], "backend": backend, "python_tag": abi,
            "runtime_lane": f"{os_name}-{arch}-{abi}-{backend}"}


def accelerator_requirements(selected: dict[str, Any], gfx: str = "") -> list[str]:
    if selected["backend"] == "rocm":
        if not re.fullmatch(r"gfx[0-9a-f]{3,5}", gfx):
            raise PortableSetupError("gfx_target_missing", "An exact AMD gfx target is required for the Torch device extras.")
        return [f"torch[device-{gfx}]=={selected['torch']}",
                f"torchvision[device-{gfx}]=={selected['torchvision']}",
                f"rocm[libraries,device-{gfx}]=={selected['rocm']}"]
    return [f"torch=={selected['torch']}", f"torchvision=={selected['torchvision']}"]


def _run(args: list[str], cwd: Path, *, env: dict[str, str] | None = None, label: str = "", timeout: int | None = None) -> str:
    if label:
        print(f"[Pixal3D portable setup] {label}", flush=True)
    result = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise PortableSetupError("portable_command_failed", f"{label or args[0]} failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}")
    return result.stdout.strip()


def _json_probe(python: Path, root: Path) -> dict[str, Any]:
    script = "import json,sys,sysconfig,platform;print(json.dumps(dict(python_tag=f'cp{sys.version_info.major}{sys.version_info.minor}',soabi=sysconfig.get_config_var('SOABI'),system=platform.system(),machine=platform.machine())))"
    return json.loads(_run([str(python), "-c", script], root, timeout=30))


def ensure_venv(root: Path, python: Path, expected_abi: str, backend: str | None = None) -> Path:
    """Rebuild only extension-owned, ABI-incompatible environments; retain a backup."""
    wanted = _json_probe(python, root)
    if wanted["python_tag"] != expected_abi:
        raise PortableSetupError("python_abi_mismatch", f"Modly supplied {wanted['python_tag']}, but the selected profile is {expected_abi}.")
    venv = root / "venv"
    vpy = venv / "bin/python"
    if venv.is_symlink():
        raise PortableSetupError("venv_path_conflict", "The portable installer requires extension/venv to be an owned directory, not a symlink.")
    if venv.exists() and not venv.is_dir():
        raise PortableSetupError("venv_path_conflict", f"Expected a directory: {venv}")
    if venv.exists():
        if not (venv / "pyvenv.cfg").is_file() or (venv / "pyvenv.cfg").is_symlink():
            raise PortableSetupError("venv_path_conflict", f"{venv} is not a regular Python virtual environment; move it aside and Repair.")
        try:
            actual = _json_probe(vpy, root)
        except (OSError, ValueError, PortableSetupError):
            actual = {}
        previous_backend = None
        if actual:
            prefix = Path(_run([str(vpy), "-c", "import sys; print(sys.prefix)"], root, timeout=30)).resolve()
            if prefix != venv.resolve():
                raise PortableSetupError("venv_prefix_escape", f"The extension interpreter reports a prefix outside its venv: {prefix}")
        if actual and backend:
            try:
                previous_backend = _run([str(vpy), "-c", "import importlib.util; s=importlib.util.find_spec('torch'); exec(\"import torch; print('rocm' if torch.version.hip else 'cuda' if torch.version.cuda else 'mps' if __import__('sys').platform=='darwin' else 'cpu')\") if s else print('empty')"], root, timeout=60)
            except (OSError, PortableSetupError, subprocess.SubprocessError):
                previous_backend = "broken"
        if actual != wanted or (previous_backend not in {None, "empty", backend}):
            backup = root / f"venv.before-portable-{time.time_ns()}"
            venv.rename(backup)
            print(f"[Pixal3D portable setup] Saved incompatible extension venv at {backup.name}", flush=True)
    if not vpy.exists():
        _run([str(python), "-m", "venv", str(venv)], root, label="Creating the extension environment")
    return vpy


def retire_portable_environment(root: Path) -> None:
    """Keep the old portable environment for rollback when returning to CUDA."""
    state = root / STATE_FILE
    if not state.exists():
        return
    try:
        previous = json.loads(state.read_text())
    except (OSError, ValueError):
        previous = {}
    if previous.get("backend") not in PROFILES:
        return
    venv = root / "venv"
    if venv.is_dir():
        venv.rename(root / f"venv.before-cuda-{time.time_ns()}")
    state.unlink(missing_ok=True)


def _source(root: Path, name: str, url: str, revision: str) -> Path:
    """Cache exact commits, never branches, with ordinary git custody checks."""
    cache = root / ".portable-build" / "sources"
    if (root / ".portable-build").is_symlink() or cache.is_symlink():
        raise PortableSetupError("source_cache_escape", "Portable build caches must be ordinary extension-owned directories.")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{name}-{revision}"
    if target.exists():
        if target.is_symlink():
            raise PortableSetupError("source_cache_escape", f"Refusing a symlinked source checkout: {target}")
        if _run(["git", "rev-parse", "HEAD"], target) != revision:
            raise PortableSetupError("source_revision_mismatch", f"Unexpected source revision in {target}; remove that build cache and Repair.")
        if _run(["git", "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"], target):
            raise PortableSetupError("source_cache_modified", f"Pinned runtime source was modified in {target}; move that source cache aside and Repair. Compilation never silently reuses changed source.")
        return target
    temp = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=cache))
    try:
        _run(["git", "init", str(temp)], root)
        _run(["git", "-C", str(temp), "remote", "add", "origin", url], root)
        _run(["git", "-C", str(temp), "fetch", "--depth", "1", "origin", revision], root, label=f"Fetching pinned {name} runtime source")
        _run(["git", "-C", str(temp), "checkout", "--detach", "FETCH_HEAD"], root)
        if _run(["git", "-C", str(temp), "rev-parse", "HEAD"], root) != revision:
            raise PortableSetupError("source_revision_mismatch", name)
        temp.rename(target)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return target


def build_copy(root: Path, source: Path, lane: str, name: str) -> Path:
    """Compile from disposable copies; immutable source caches stay auditable."""
    destination = root / ".portable-build" / "build" / lane / name
    for ancestor in (destination, *destination.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise PortableSetupError("build_path_escape", f"Refusing a symlinked build path: {ancestor}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    return destination


def prepare_mps_source(path: Path) -> None:
    """Keep the optional CPU exporter lazy; the required exporter remains Metal."""
    init = path / "o_voxel/__init__.py"
    original = init.read_bytes()
    if hashlib.sha256(original).hexdigest() != "d8b2fb009ed484b551917d13d57a9f3a1868a15badb5ef1e1dfa4bb410adcf75":
        raise PortableSetupError("o_voxel_init_changed", "The pinned Metal O-Voxel initializer differs from the reviewed source.")
    init.write_bytes(original.replace(b"    postprocess_cpu,\n", b"", 1))


def prepare_hip_source(path: Path) -> None:
    """Qualify syntax for the 3.11 source-build lane and adjust only packaging.

    Upstream publishes >=3.12 metadata, although its Python sources parse on
    3.11. This permits compilation against the actual 3.11 ABI; it does not
    declare hardware qualification. No binary wheel is retagged.
    """
    for source in path.rglob("*.py"):
        relative = source.relative_to(path)
        if ".git" not in relative.parts and "build" not in relative.parts:
            ast.parse(source.read_text(encoding="utf-8"), filename=str(source), feature_version=(3, 11))
    metadata = path / "pyproject.toml"
    text = metadata.read_text(encoding="utf-8")
    if 'requires-python = ">=3.12"' in text:
        text = text.replace('requires-python = ">=3.12"', 'requires-python = ">=3.11"', 1)
    elif 'requires-python = ">=3.11"' not in text:
        raise PortableSetupError("source_metadata_changed", f"Unexpected Python requirement in {metadata}")
    metadata.write_text(text, encoding="utf-8")


def prepare_hip_eigen(source_root: Path) -> None:
    """Fetch only the O-Voxel submodule required for its CPU Eigen operators."""
    entry = _run(["git", "ls-tree", "HEAD", "--", HIP_EIGEN["path"]], source_root)
    if not entry.startswith("160000 commit " + HIP_EIGEN["revision"] + "\t"):
        raise PortableSetupError("eigen_gitlink_changed", "O-Voxel's pinned Eigen gitlink does not match the reviewed source manifest.")
    _run(["git", "-c", f"submodule.{HIP_EIGEN['path']}.url={HIP_EIGEN['url']}", "submodule", "update", "--init", "--depth", "1", "--", HIP_EIGEN["path"]], source_root, label="Fetching O-Voxel's pinned Eigen headers")
    eigen = source_root / HIP_EIGEN["path"]
    if _run(["git", "rev-parse", "HEAD"], eigen) != HIP_EIGEN["revision"] or not (eigen / "Eigen/Dense").is_file():
        raise PortableSetupError("eigen_checkout_invalid", "The required Eigen revision/headers are missing; clear that source cache and Repair.")


def portable_python_wheel(source: Path, destination: Path, backend: str) -> Path:
    """Change dependency metadata only; preserve every packaged runtime byte."""
    with zipfile.ZipFile(source) as archive:
        files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    metadata_name = next(name for name in files if name.endswith(".dist-info/METADATA"))
    text = files[metadata_name].decode("utf-8")
    name = re.search(r"^Name: (.+)$", text, re.M).group(1)
    if name not in {"pixal3d-core", "naf", "moge"}:
        return source
    old_version = re.search(r"^Version: (.+)$", text, re.M).group(1)
    version = old_version + f".portable.{backend}"
    text = text.replace(f"Version: {old_version}\n", f"Version: {version}\n", 1)
    lines = text.splitlines(keepends=True)
    if name == "naf":
        lines = [line for line in lines if not re.match(r"Requires-Dist: natten(?:\s|[<>=;]|$)", line)]
    elif name == "moge":
        lines = [line.replace("Requires-Dist: opencv-python\n", "Requires-Dist: opencv-python-headless\n") for line in lines]
    else:
        lines = [line for line in lines if not line.startswith("Requires-Dist:")]
        requirements = [f"moge==2.0.0+modly.portable.{backend}", f"naf==0.1.0+modly.portable.{backend}"]
        if backend == "mps":
            requirements += ["cumesh==0.1.0", "flex-gemm==1.0.0", "o-voxel==0.0.1", "mtlbvh==0.1.0", "mtldiffrast==0.1.0"]
        else:
            requirements += ["cumesh==1.0+rocm10.0", "flex-gemm==1.0.0+rocm10.0", "o-voxel==0.0.1+rocm.10.0", "nvdiffrast==0.4.0+rocm10.0"]
        index = next((i for i, line in enumerate(lines) if line == "\n"), len(lines))
        lines[index:index] = [f"Requires-Dist: {requirement}\n" for requirement in requirements]
    old_info = metadata_name.rsplit("/", 1)[0]
    new_info = old_info.replace(old_version, version)
    files = {name.replace(old_info + "/", new_info + "/", 1): data for name, data in files.items() if not name.endswith(".dist-info/RECORD")}
    files[new_info + "/METADATA"] = "".join(lines).encode()
    files[new_info + "/PORTABLE-METADATA.json"] = json.dumps({"backend": backend, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "runtime_files": "unchanged", "changes": "Native dependency names; NATTEN supplied by exact-operation Modly adapter; preview-only nvdiffrec omitted; cv2 headless."}, sort_keys=True).encode()
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for path, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        writer.writerow([path, "sha256=" + digest, len(data)])
    writer.writerow([new_info + "/RECORD", "", ""])
    files[new_info + "/RECORD"] = record.getvalue().encode()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / source.name.replace(old_version, version, 1)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return output


def _preflight(root: Path, selected: dict[str, Any], evidence: dict[str, Any]) -> dict[str, str]:
    if not shutil.which("git"):
        raise PortableSetupError("git_missing", "Install git, then run extension Repair to build the pinned native dependencies.")
    env = dict(os.environ)
    # Torch headers can otherwise spawn one compiler per host core and exhaust
    # ordinary 32 GB test machines. Honour an explicit user build parallelism.
    env.setdefault("MAX_JOBS", "2")
    if selected["backend"] == "mps":
        if not shutil.which("xcrun"):
            raise PortableSetupError("metal_toolchain_missing", "Install Xcode and its Metal compiler toolchain (Metal 4.0 language support), then Repair.")
        with tempfile.TemporaryDirectory(prefix="pixal3d-metal-") as temp:
            path = Path(temp)
            (path / "probe.metal").write_text("#include <metal_stdlib>\nusing namespace metal; kernel void probe(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i]=1; }\n")
            _run(["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-c", str(path / "probe.metal"), "-o", str(path / "probe.air")], root, label="Checking the Metal 4.0 compiler", timeout=60)
        env["BUILD_TARGET"] = "metal"
    else:
        if platform.libc_ver()[0] == "glibc" and tuple(map(int, platform.libc_ver()[1].split(".")[:2])) < (2, 39):
            raise PortableSetupError("rocm_host_unsupported", "The ROCm 10 test profile targets Ubuntu 24.04 / glibc >=2.39. Older Linux userspaces are not a validated dependency target.")
        hipcc = shutil.which("hipcc")
        rocm = env.get("ROCM_PATH") or env.get("ROCM_HOME")
        if not rocm and hipcc:
            rocm = str(Path(hipcc).resolve().parent.parent)
        if not rocm or not (Path(rocm) / "bin/hipcc").exists():
            raise PortableSetupError("hip_toolchain_missing", "Install the ROCm 10.0 development toolkit, set ROCM_PATH to its root, and run Repair. Runtime-only ROCm wheels cannot compile CuMesh/FlexGEMM/O-Voxel.")
        version = _run([str(Path(rocm) / "bin/hipcc"), "--version"], root, timeout=30)
        # ROCm 10.0 packages contain HIP 7.15: the SDK and HIP versions are
        # separate version namespaces, as recorded in AMD's torch/version.py.
        if not re.search(r"(?:HIP version|HIP_VERSION)\s*[:=]?\s*7\.15(?:\.|\b)", version, re.I):
            raise PortableSetupError("hip_toolkit_mismatch", "This profile requires the ROCm 10.0 SDK with HIP 7.15, matching its pinned Torch wheels; hipcc reports:\n" + version[-1500:])
        gfx = str(evidence.get("gfx_target", "")).split(":", 1)[0]
        if not re.fullmatch(r"gfx[0-9a-f]{3,5}", gfx):
            raise PortableSetupError("gfx_target_missing", "Modly must report the AMD gfx target (for example gfx1030). Set gfx_target in the setup payload; no gfx1030 build default is assumed.")
        env.update(BUILD_TARGET="rocm", ROCM_PATH=rocm, ROCM_HOME=rocm, HIP_PATH=rocm, GPU_ARCHS=gfx, PYTORCH_ROCM_ARCH=gfx)
        env.pop("TORCH_CUDA_ARCH_LIST", None)
    return env


def _torch_probe(python: Path, root: Path, selected: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    script = "import torch,torchvision,json;print(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,hip=torch.version.hip,rocm=getattr(torch.version,'rocm',None),cuda=torch.version.cuda,mps=torch.backends.mps.is_available(),gpu=torch.cuda.is_available(),gfx=getattr(torch.cuda.get_device_properties(0),'gcnArchName','') if torch.version.hip and torch.cuda.is_available() else '')))"
    result = json.loads(_run([str(python), "-c", script], root, env=env, label="Verifying the installed Torch ABI", timeout=90))
    if result["torch"] != selected["torch"] or result["torchvision"] != selected["torchvision"]:
        raise PortableSetupError("torch_abi_rewritten", "Modly or pip selected a different Torch ABI. The portable constraints must remain active; inspect the host ROCm launcher override. " + json.dumps(result))
    if selected["backend"] == "mps" and (not result["mps"] or result["hip"] or result["cuda"]):
        raise PortableSetupError("mps_unavailable", "The selected interpreter must expose native Apple Silicon MPS: " + json.dumps(result))
    if selected["backend"] == "rocm":
        if not result["gpu"] or result["hip"] != selected["hip"] or result["rocm"] != selected["rocm"] or result["cuda"]:
            raise PortableSetupError("hip_unavailable", "The ROCm 10.0 / HIP 7.15 PyTorch build must see the AMD GPU: " + json.dumps(result))
        if result["gfx"].split(":", 1)[0] != env["GPU_ARCHS"]:
            raise PortableSetupError("gfx_target_mismatch", "Modly's gfx target does not match the GPU selected by Torch. " + json.dumps(result))
        _run([str(python), "-c", "import triton; print(triton.__version__)"], root, env=env, label="Checking the Torch ROCm Triton provider", timeout=60)
    return result


def prepare(root: Path, evidence: dict[str, Any], payload: dict[str, Any], *, skip_install: bool = False) -> dict[str, Any]:
    """Prepare SV/MV only. Return an explicit unqualified hardware status."""
    selected = profile(evidence)
    base = {"runtime_evidence": evidence, "portable_profile": selected, "channel": "experimental", "scope": ["generate", "generate-mv"], "inference_validated": False, "hardware": "NOT_QUALIFIED", "downloads_started": False, "installs_started": False}
    if skip_install:
        return {**base, "status": "skipped", "reason": "Installation disabled by --skip-install; no portable readiness written."}
    state = root / STATE_FILE
    # Even a failed preflight invalidates an older success marker: Repair must
    # never leave stale native-capability claims attached to this profile.
    try:
        state.unlink(missing_ok=True)
        build = root / ".portable-build"
        if build.is_symlink():
            raise PortableSetupError("build_path_escape", "Portable build caches must remain inside this extension, not a symlink.")
        env = _preflight(root, selected, evidence)
        for relative, digest in PYTHON_WHEELS.items():
            path = root / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise PortableSetupError("portable_wheel_integrity", f"Restore the pinned Python wheel: {relative}")
        python = ensure_venv(root, Path(payload.get("python_exe") or sys.executable), selected["python_tag"], selected["backend"])
        # MPS fallback is read when torch first imports. Modly may import torch
        # before generator.load(), so configure only this extension's venv.
        site = Path(_run([str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], root, timeout=30))
        if not site.resolve().is_relative_to((root / "venv").resolve()):
            raise PortableSetupError("venv_site_escape", "The extension's site-packages directory resolves outside its venv; move that venv aside and Repair.")
        startup = site / "pixal3d_mps_startup.pth"
        if selected["backend"] == "mps":
            startup.write_text("import os,sys; os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1') if sys.platform == 'darwin' else None\n")
            env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        else:
            startup.unlink(missing_ok=True)
        base["installs_started"] = True
        build.mkdir(exist_ok=True)
        constraints = build / f"constraints-{selected['backend']}.txt"
        constraints.write_text(f"torch=={selected['torch']}\ntorchvision=={selected['torchvision']}\n" + (f"rocm=={selected['rocm']}\ntriton=={selected['triton']}\nrocm-bootstrap==0.3.0\nrocm-sdk-core==10.0.0\nrocm-sdk-libraries==10.0.0\n" if selected["backend"] == "rocm" else "") + (root / "requirements/portable-common.txt").read_text())
        pip = [str(python), "-m", "pip", "install", "--constraint", str(constraints)]
        _run([str(python), "-m", "pip", "install", "pip==25.3"], root, env=env, label="Preparing pip")
        accelerator_file = build / "accelerator-requirements.txt"
        accelerator_file.write_text("\n".join(accelerator_requirements(selected, env.get("GPU_ARCHS", ""))) + "\n")
        index = ["--extra-index-url", selected["index"]] if selected["backend"] == "rocm" else []
        # Modly converts CUDA command-line Torch specs to generic HIP specs.
        # This already-native profile needs the exact AMD device extras, so use
        # an ordinary requirements file instead of rewriting host/global policy.
        # Constraints additionally prevent any transitive ABI replacement.
        _run(pip + index + ["--requirement", str(accelerator_file)], root, env=env, label="Installing the pinned accelerator stack")
        abi = _torch_probe(python, root, selected, env)
        _run(pip + index + ["--find-links", str(root / "wheels/scene-prep"), "-r", str(root / "requirements/portable-common.txt")], root, env=env, label="Installing the shared Python 3.11/3.12 dependencies")
        if selected["backend"] == "mps":
            source = _source(root, "pixal3d-mac", *MAC_SOURCE)
            packages = [(name, build_copy(root, source / "extern" / name, selected["runtime_lane"], name)) for name in ("mtlmesh", "mtlgemm", "mtlbvh", "mtldiffrast", "o_voxel")]
            prepare_mps_source(next(path for name, path in packages if name == "o_voxel"))
            provenance = {"metal_kernels": {"url": MAC_SOURCE[0], "revision": MAC_SOURCE[1], "patch": "O-Voxel optional CPU exporter import made lazy; Metal exporter unchanged"}}
        else:
            packages = [(name, _source(root, name, url, sha) / subdir) for name, (url, sha, subdir) in HIP_SOURCES.items()]
            prepare_hip_eigen(next(path.parent for name, path in packages if name == "o_voxel"))
            packages = [(name, build_copy(root, source, selected["runtime_lane"], name)) for name, source in packages]
            for _, source in packages:
                prepare_hip_source(source)
            provenance = {name: {"url": url, "revision": sha, "subdirectory": subdir, "patch": "Python>=3.11 source compilation"} for name, (url, sha, subdir) in HIP_SOURCES.items()}
            provenance["eigen"] = HIP_EIGEN
        base["downloads_started"] = True
        for name, source in packages:
            package_env = {**env, **({"BUILD_TARGET": "cpu"} if selected["backend"] == "mps" and name == "o_voxel" else {})}
            _run(pip + ["--no-build-isolation", "--no-deps", "--force-reinstall", str(source)], root, env=package_env, label=f"Building {name} for {selected['python_tag']} / {selected['backend']}")
        wheels = [portable_python_wheel(root / relative, build / "python-wheels", selected["backend"]) for relative in PYTHON_WHEELS]
        _run(pip + ["--no-deps", "--force-reinstall", *map(str, wheels)], root, env=env, label="Installing the original SV/MV core, NAF and DA3")
        if selected["backend"] == "mps":
            _run([str(python), "-m", "pixal3d_extension.metal_backend", "--patch"], root, env=env, label="Applying the version-checked Metal core adapters")
        _run([str(python), "-m", "pip", "check"], root, env=env, label="Checking dependency consistency")
        probe_path = build / "portable-probe.json"
        probe_path.unlink(missing_ok=True)
        _run([str(python), str(root / "tools/validation/portable_runtime_probe.py"), "--backend", selected["backend"], "--output", str(probe_path)], root, env=env, label="Running native operations and PBR capability checks")
        probe = json.loads(probe_path.read_text())
        if probe.get("status") != "PASS":
            raise PortableSetupError("portable_probe_failed", "Native operations and PBR probe did not report PASS; no runtime readiness was recorded.")
        # Save the fully resolved environment to make future diagnostics/rebuilds reproducible.
        resolved = _run([str(python), "-m", "pip", "freeze", "--all"], root, env=env)
        (build / "resolved-environment.txt").write_text(resolved + "\n")
        marker = {"schema_version": PROFILE_VERSION, **selected, **abi, "gfx_target": env.get("GPU_ARCHS", ""), "sources": provenance, "hardware": "NOT_QUALIFIED", "inference_validated": False, "runtime_prepared": True, "scope": ["generate", "generate-mv"], "mps_operator_cpu_fallback": selected["backend"] == "mps", "probe": probe, "python_wheels": PYTHON_WHEELS}
        temporary = state.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
        temporary.replace(state)
        return {**base, "status": "prepared", "runtime_prepared": True, "dependency_install": {"status": "installed", "profile": selected, "runtime_check": marker["probe"]}, "worldsculpt_lane": {"status": "unsupported-platform"}, "scene_prep_lane": {"status": "unsupported-platform"}, "next_steps": ["Download the existing base/MV/DA3 weights in Modly Models", "Validate SV and MV PBR generation on the target hardware; retain the generated report"]}
    except (OSError, ValueError, SyntaxError, subprocess.SubprocessError, PortableSetupError) as exc:
        if base["installs_started"]:
            state.unlink(missing_ok=True)
        return {**base, "status": "failed", "failure_code": getattr(exc, "code", "portable_setup_failed"), "message": str(exc), "next_steps": ["Fix the reported toolchain, ABI or capability error, then run extension Repair"]}
