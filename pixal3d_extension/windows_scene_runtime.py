"""Checksum-pinned Windows CPython 3.12 runtime for experimental SAM3/DA3.

Provisioning is weights-free. Installation evidence is deliberately separate from
GPU readiness; the production repair path always requires the native GPU probe.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
import uuid
import warnings
from pathlib import Path, PurePosixPath

LOCK_NAME = "scene-prep-windows.lock.json"
RUNTIME_NAME = "python-scene-prep312"
EXPECTED = {"python": [3, 12], "torch": "2.7.1+cu128", "torchvision": "0.22.1+cu128", "cuda": "12.8", "triton-windows": "3.3.1.post21"}
PTXAS_MEMBER = "triton/backends/nvidia/bin/ptxas.exe"
DA3_CANDIDATE_OPT_IN = "MODLY_PIXAL3D_WINDOWS_DA3_CANDIDATE"
DA3_CANDIDATE_CAPABILITIES = ((8, 6), (8, 9))
DA3_CANDIDATE_DIR = ".da3-candidate"
DA3_CANDIDATE_READY = ".ready.json"
DA3_CANDIDATE_PYTHON_FLAGS = ("-E", "-s", "-B", "-P", "-X", "utf8")


def da3_candidate_enabled() -> bool:
    return sys.platform == "win32" and os.environ.get(DA3_CANDIDATE_OPT_IN) == "1"


def _candidate_primary(root: Path) -> tuple[tuple[int, int], int]:
    """Observe the real primary ABI, CUDA device and driver, not host hints."""
    if not da3_candidate_enabled() or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError(f"The Windows x64 DA3 candidate requires {DA3_CANDIDATE_OPT_IN}=1")
    primary = _candidate_regular(root / "venv/Scripts/python.exe")
    code = """import ctypes,json,sys,torch
driver=ctypes.WinDLL('nvcuda.dll',winmode=0x800)
version=ctypes.c_int()
if driver.cuInit(0)!=0 or driver.cuDriverGetVersion(ctypes.byref(version))!=0:
 raise RuntimeError('Cannot query NVIDIA driver CUDA capability')
print(json.dumps({'python':list(sys.version_info[:2]),'prefix':sys.prefix,
 'torch':torch.__version__,'torch_file':torch.__file__,'cuda':torch.version.cuda,
 'sm':list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
 'driver_cuda':version.value}))
"""
    evidence = _candidate_json(primary, root, None, code, timeout=90)
    site = (root / "venv/Lib/site-packages").resolve()
    if (evidence.get("python") not in ([3, 11], [3, 12]) or
            Path(evidence.get("prefix", "")).resolve() != (root / "venv").resolve() or
            not Path(evidence.get("torch_file", "")).resolve().is_relative_to(site) or
            evidence.get("torch") != "2.6.0+cu124" or evidence.get("cuda") != "12.4"):
        raise RuntimeError("The DA3 candidate requires the isolated stable Windows primary CP311/CP312 torch 2.6.0+cu124")
    sm = tuple(evidence.get("sm", ()))
    if sm not in DA3_CANDIDATE_CAPABILITIES:
        raise RuntimeError("The DA3 candidate requires an observed SM86 or SM89 CUDA device")
    driver_cuda = evidence.get("driver_cuda")
    if type(driver_cuda) is not int or driver_cuda < 12080:
        raise RuntimeError("The DA3 candidate requires a driver reporting CUDA 12.8 capability or newer")
    return sm, driver_cuda


# The pinned DA3 wheel is a namespace package (there is no top-level
# __init__.py). Bind its checked private package path before adding our source
# root so an unrelated file in either cwd or the checkout cannot shadow it.
_DA3_CANDIDATE_BOOTSTRAP = '''
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

source_root, site = (Path(arg).resolve(strict=True) for arg in sys.argv[1:3])
if (not sys.flags.safe_path or site != (Path(sys.prefix) / 'Lib/site-packages').resolve(strict=True)
        or site not in {Path(value).resolve() for value in sys.path if value}):
 raise RuntimeError('DA3 candidate import path is not private')
package_name = 'depth_anything_3'
api_name = package_name + '.api'
package_dir = site / package_name
api_path = package_dir / 'api.py'
if any(name in sys.modules for name in (package_name, api_name, 'pixal3d_extension')):
 raise RuntimeError('DA3 candidate modules were already loaded before provenance verification')
namespace = importlib.util.find_spec(package_name)
api_spec = importlib.machinery.PathFinder.find_spec(api_name, [str(package_dir)])
if (namespace is None or namespace.origin is not None
        or list(namespace.submodule_search_locations or ()) != [str(package_dir)]
        or api_spec is None or api_spec.origin is None
        or Path(api_spec.origin).resolve(strict=True) != api_path):
 raise RuntimeError('Pinned DA3 API does not resolve inside the private candidate site')
module = importlib.util.module_from_spec(namespace)
module.__path__ = [str(package_dir)]
namespace.submodule_search_locations = module.__path__
sys.modules[package_name] = module

wrapper = source_root / 'pixal3d_extension/__init__.py'
wrapper_spec = importlib.util.spec_from_file_location(
 'pixal3d_extension', wrapper, submodule_search_locations=[str(wrapper.parent)],
)
if wrapper_spec is None or wrapper_spec.loader is None:
 raise RuntimeError('Cannot load the checked Pixal3D wrapper from the extension source')
sys.path.append(str(source_root))
wrapper_module = importlib.util.module_from_spec(wrapper_spec)
sys.modules['pixal3d_extension'] = wrapper_module
wrapper_spec.loader.exec_module(wrapper_module)
from pixal3d_extension.da3_official_adapter import load_depth_anything3

DepthAnything3 = load_depth_anything3()
if (getattr(DepthAnything3, '__module__', None) != api_name
        or Path(getattr(sys.modules.get(api_name), '__file__', '')).resolve(strict=True) != api_path):
 raise RuntimeError('Loaded DA3 class does not originate from the pinned candidate API')
'''
_DA3_CANDIDATE_WORKER = _DA3_CANDIDATE_BOOTSTRAP + '''
from pixal3d_extension.multiview_camera_worker import main
sys.argv = ['pixal3d_extension.multiview_camera_worker', sys.argv[3]]
main()
'''


def _da3_candidate_probe_code(sm: tuple[int, int], *, require_gpu: bool) -> str:
    code = """import json,torch
from pixal3d_extension.da3_official_adapter import load_depth_anything3
if not callable(load_depth_anything3()):
 raise RuntimeError('DA3 inference class is not callable')
info={'da3_import':'PASS','gpu_kernels':'NOT_RUN'}
"""
    if require_gpu:
        code += f"""device=torch.device('cuda:0')
if not torch.cuda.is_available() or torch.cuda.get_device_capability(device)!={sm!r}:
 raise RuntimeError('DA3 candidate private device differs from primary GPU')
for dtype in (torch.float16,torch.bfloat16):
 q=torch.ones((1,2,32,64),device=device,dtype=dtype)
 out=torch.nn.functional.scaled_dot_product_attention(q,q,q)
 torch.cuda.synchronize(device)
 if not torch.allclose(out,q):
  raise RuntimeError('DA3 candidate SDPA probe returned an invalid result')
info.update(gpu_kernels='SDPA_PASS',gpu_sm={list(sm)!r})
"""
    return code + "print(json.dumps(info,sort_keys=True))\n"


def _reject_alias(path: Path) -> None:
    for candidate in (path, *path.parents):
        try:
            metadata = candidate.lstat()
        except FileNotFoundError:
            continue
        attributes = getattr(metadata, "st_file_attributes", 0)
        if candidate.is_symlink() or attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024):
            raise RuntimeError(f"Runtime path cannot use symlinks or reparse points: {candidate}")


def load_lock(root: Path) -> dict:
    data = json.loads((root / LOCK_NAME).read_text(encoding="utf-8"))
    if data.get("schema") != "modly.scene-prep-windows.v1" or data.get("stack") != EXPECTED:
        raise RuntimeError("Windows Scene Prep immutable lock mismatch")
    return data


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(root: Path, item: dict) -> Path:
    """Use only a genuine local wheel or HTTPS artifact with a pinned hash."""
    name, digest = item["file"], item["sha256"]
    if not isinstance(name, str) or Path(name).name != name or len(digest) != 64:
        raise RuntimeError("Invalid runtime artifact identity")
    vendor = root / "wheels/scene-prep" / name
    cache = root / ".runtime-cache/scene-prep" / name
    _reject_alias(vendor); _reject_alias(cache)
    for path in (vendor, cache):
        if path.is_file() and _sha(path) == digest:
            return path
    url = item.get("url") or ""
    if not url.startswith("https://"):
        raise RuntimeError(f"Pinned runtime artifact missing or tampered: {name}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".download-", dir=cache.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, temporary, length=1024 * 1024)
            temporary.flush(); os.fsync(temporary.fileno())
            if _sha(pending) != digest:
                raise RuntimeError(f"Runtime artifact checksum mismatch: {name}")
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    pending.replace(cache)
    return cache


def _runtime_valid(root: Path, item: dict) -> bool:
    target = root / RUNTIME_NAME
    _reject_alias(target)
    if not target.is_dir():
        return False
    for member, expected in item["installed_files"].items():
        path = target / member
        _reject_alias(path)
        if not path.is_file() or _sha(path) != expected:
            return False
    return True


RUNTIME_OWNER_MARKER = ".modly-python-runtime.json"


def _runtime_owner(item: dict) -> dict:
    return {"schema": "modly.owned-python-runtime.v1", "runtime": RUNTIME_NAME,
            "archive_sha256": item.get("sha256"), "version": item["version"]}


def _owned_runtime(path: Path, root: Path, item: dict, *, legacy: bool = False) -> None:
    """Prove reserved runtime custody before any rename or recursive removal."""
    if path.parent != root or not path.is_dir():
        raise RuntimeError("Portable runtime ownership/path conflict")
    _reject_alias(path)
    for directory, directories, files in os.walk(path, followlinks=False):
        for name in (*directories, *files):
            _reject_alias(Path(directory) / name)
    marker = path / RUNTIME_OWNER_MARKER
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != _runtime_owner(item):
            raise RuntimeError("Portable runtime ownership marker mismatch")
    elif not (legacy and (path.name == RUNTIME_NAME or path.name.startswith(f".{RUNTIME_NAME}-backup-")) and
              (path / "python.exe").is_file() and
              _sha(path / "python.exe") == item["installed_files"].get("python.exe")):
        raise RuntimeError("Existing portable runtime is not extension-owned; preserved without mutation")


def _probe_python(root: Path, item: dict) -> Path:
    target = root / RUNTIME_NAME
    python = target / "python.exe"
    probe = subprocess.run([str(python), "-I", "-c", "import json,platform,sys; print(json.dumps({'version':list(sys.version_info[:3]),'machine':platform.machine(),'prefix':sys.prefix}))"], capture_output=True, text=True, check=True, timeout=30)
    info = json.loads(probe.stdout)
    if info.get("version") != item["version"] or str(info.get("machine", "")).lower() not in {"amd64", "x86_64"} or Path(info["prefix"]).resolve() != target:
        raise RuntimeError("Portable Scene Prep CPython version/architecture/prefix mismatch")
    return python


def _promote_python(staging: Path, root: Path, item: dict, *, create_only: bool = False) -> Path:
    target = root / RUNTIME_NAME
    _owned_runtime(staging, root, item)
    if create_only:
        _reject_alias(target)
        if target.exists():
            raise RuntimeError("Candidate portable Python path already exists; preserved without mutation")
        # This path is Windows-only: rename, unlike replace, cannot overwrite
        # an existing target. Neither existing bytes nor a backup are removed.
        staging.rename(target)
        return _probe_python(root, item)
    backup = None
    if target.exists():
        _owned_runtime(target, root, item, legacy=True)
        backup = root / f".{RUNTIME_NAME}-backup-{uuid.uuid4().hex}"
        _reject_alias(backup)
        if backup.exists():
            raise RuntimeError("Portable runtime backup path conflict")
        # On Windows a locked executable may prevent this rename. In that case
        # the previous runtime is untouched; never delete it as a workaround.
        target.replace(backup)
    try:
        staging.replace(target)
        python = _probe_python(root, item)
    except BaseException as exc:
        if backup is not None:
            try:
                _owned_runtime(backup, root, item, legacy=True)
                if target.exists():
                    _owned_runtime(target, root, item)
                    target.replace(staging)
                backup.replace(target)
            except (OSError, RuntimeError) as rollback:
                raise RuntimeError(f"Portable runtime promotion failed; previous runtime retained at {backup}; rollback blocked: {rollback}") from exc
        raise
    if backup is not None:
        _owned_runtime(backup, root, item, legacy=True)
        try:
            shutil.rmtree(backup)
        except OSError:
            warnings.warn(f"Previous owned Python runtime backup is locked and was retained: {backup}", RuntimeWarning)
    return python


def ensure_python(root: Path, *, create_only: bool = False) -> Path:
    root = root.resolve(strict=True)
    item = load_lock(root)["python_runtime"]
    target = root / RUNTIME_NAME
    _reject_alias(target)
    if create_only and target.exists():
        raise RuntimeError("Candidate portable Python path already exists; preserved without mutation")
    if not _runtime_valid(root, item):
        archive = artifact(root, item)
        with tempfile.TemporaryDirectory(prefix=".python-scene-prep-", dir=root) as temporary:
            staging = Path(temporary)
            with zipfile.ZipFile(archive) as package:
                for info in package.infolist():
                    member = PurePosixPath(info.filename)
                    mode = info.external_attr >> 16
                    if (member.is_absolute() or ".." in member.parts or "\\" in info.filename or
                            stat.S_ISLNK(mode)):
                        raise RuntimeError("Unsafe member in pinned CPython runtime archive")
                    prefix = item["archive_prefix"].rstrip("/") + "/"
                    if not info.filename.startswith(prefix) or info.is_dir():
                        continue
                    relative = PurePosixPath(info.filename[len(prefix):])
                    destination = staging.joinpath(*relative.parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with package.open(info) as source, destination.open("wb") as output:
                        shutil.copyfileobj(source, output)
            for member, expected in item["installed_files"].items():
                path = staging / member
                if not path.is_file() or _sha(path) != expected:
                    raise RuntimeError(f"Official CPython runtime member checksum mismatch: {member}")
            (staging / RUNTIME_OWNER_MARKER).write_text(json.dumps(_runtime_owner(item), sort_keys=True) + "\n", encoding="utf-8")
            if create_only:
                return _promote_python(staging, root, item, create_only=True)
            return _promote_python(staging, root, item)
    return _probe_python(root, item)


def managed_ptxas_environment(root: Path, environment: dict[str, str]) -> dict[str, str]:
    """Pin owned Windows children to the verified compiler from the locked wheel.

    Never fall back to an inherited override or system CUDA toolkit. Bootstrap
    venv/pip commands deliberately do not use this post-install policy.
    """
    repair = "use Modly extension Repair to reinstall the locked private triton-windows wheel"
    try:
        _reject_alias(root)
        root = root.resolve(strict=True)
        item = load_lock(root)["ptxas"]
        if item["member"] != PTXAS_MEMBER:
            raise RuntimeError("locked member is not the canonical bundled compiler")
        site = root / "venv-scene-prep/Lib/site-packages"
        compiler = site / PTXAS_MEMBER
        _reject_alias(compiler)
        metadata = compiler.lstat()
        if not stat.S_ISREG(metadata.st_mode) or not compiler.resolve(strict=True).is_relative_to(site.resolve(strict=True)):
            raise RuntimeError("compiler is not a confined regular file")
        if metadata.st_size != item["size"] or _sha(compiler) != item["sha256"]:
            raise RuntimeError("bundled compiler size/checksum mismatch")
        env = {key: value for key, value in environment.items() if key.upper() != "TRITON_PTXAS_PATH"}
        env["TRITON_PTXAS_PATH"] = str(compiler)
        result = subprocess.run([str(compiler), "--version"], cwd=root, env=env, capture_output=True,
                                text=True, check=True, timeout=30)
        version = re.search(r"\brelease\s+(\d+\.\d+),\s+V(\d+\.\d+\.\d+)\b", result.stdout + result.stderr)
        if result.returncode or version is None or version.groups() != (item["release"], item["version"]):
            raise RuntimeError("bundled compiler release/version mismatch")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Windows Scene Prep bundled PTXAS invalid: {exc}; {repair}") from exc
    identity = {"path": str(compiler), "sha256": item["sha256"], "size": metadata.st_size,
                "release": version.group(1), "version": version.group(2)}
    print("Windows Scene Prep managed PTXAS: " + json.dumps(identity, sort_keys=True), file=sys.stderr, flush=True)
    return env


def _run(command: list[str], root: Path, *, timeout: int = 900, managed_compiler: bool = False) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None); env.pop("PYTHONHOME", None); env.pop("PYTHONOPTIMIZE", None)
    if managed_compiler:
        env = managed_ptxas_environment(root, env)
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError("Windows Scene Prep provisioning failed: " + result.stdout[-2000:] + result.stderr[-2000:])
    return result


def source_wheels(root: Path) -> list[Path]:
    return [artifact(root, item) for item in load_lock(root)["source_wheels"]]


def source_metadata(root: Path) -> dict:
    """Verify installed source bytes against immutable wheels, not invented VCS URLs."""
    wheels = source_wheels(root)
    python = root / "venv-scene-prep/Scripts/python.exe"

    def probe(code):
        return json.loads(_run([str(python), "-c", code, *map(str, wheels)], root, managed_compiler=True).stdout)

    return _verify_source_metadata(probe)


def _verify_source_metadata(probe, *, da3_only: bool = False) -> dict:
    code = '''import hashlib,importlib.metadata as md,json,sys,zipfile
from pathlib import Path
site=Path(sys.prefix)/'Lib/site-packages'
result={}
for path in sys.argv[1:]:
 with zipfile.ZipFile(path) as wheel:
  metadata=next(n for n in wheel.namelist() if n.endswith('.dist-info/METADATA'))
  fields=dict(line.split(': ',1) for line in wheel.read(metadata).decode().splitlines() if line.startswith(('Name: ','Version: ')))
  dist=md.distribution(fields['Name'])
  if dist.version!=fields['Version'] or Path(dist.locate_file('')).resolve()!=site.resolve():
   raise RuntimeError('Foreign source wheel installation: '+fields['Name'])
  for name in wheel.namelist():
   if name.endswith('/') or name.endswith('.dist-info/RECORD'): continue
   installed=site/name
   if not installed.is_file() or installed.is_symlink() or hashlib.sha256(installed.read_bytes()).digest()!=hashlib.sha256(wheel.read(name)).digest():
    raise RuntimeError('Installed source wheel hash mismatch: '+name)
  provenance=json.loads(dist.read_text('provenance.json'))
  result[fields['Name']]={'release_wheel':True,'wheel_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'provenance':provenance}
print(json.dumps(result,sort_keys=True))
'''
    metadata = probe(code)
    from .scene_prepare_lane import SOURCE_DISTRIBUTIONS, _normalize_repository_url
    expected = ({"depth-anything-3": SOURCE_DISTRIBUTIONS["depth-anything-3"]}
                if da3_only else SOURCE_DISTRIBUTIONS)
    if set(metadata) != set(expected):
        raise RuntimeError("Scene Prep source wheel distribution set mismatch")
    for name, (repository, revision) in expected.items():
        source = metadata[name].get("provenance", {}).get("source", {})
        if source.get("commit_id") != revision or _normalize_repository_url(source.get("repository")) != _normalize_repository_url(repository):
            raise RuntimeError("Scene Prep release-wheel upstream provenance mismatch: " + name)
    return metadata


SOURCE_IMPORT_CHECKS = ("sam3_builder", "sam3_tracker", "sam3_video_inference", "da3_adapter")


def source_import_probe_code() -> str:
    """Import the selected genuine inference boundaries; never construct models."""
    return '''import json
receipt={"schema":"modly.scene-source-imports.v1","cuda_available":None,"checks":{name:{"status":"NOT_RUN"} for name in ("sam3_builder","sam3_tracker","sam3_video_inference","da3_adapter")}}
def emit():
 print(json.dumps(receipt,sort_keys=True),flush=True)
def sam3_builder():
 from sam3.model_builder import build_sam3_video_predictor
 if not callable(build_sam3_video_predictor): raise RuntimeError("SAM3 video builder is not callable")
def sam3_tracker():
 from sam3.model.sam3_tracking_predictor import Sam3TrackerPredictor
 if not callable(Sam3TrackerPredictor): raise RuntimeError("SAM3 tracker is not callable")
def sam3_video_inference():
 from sam3.model.sam3_video_inference import Sam3VideoInferenceWithInstanceInteractivity
 if not callable(Sam3VideoInferenceWithInstanceInteractivity): raise RuntimeError("SAM3 video inference class is not callable")
def da3_adapter():
 from pixal3d_extension.da3_official_adapter import load_depth_anything3
 if not callable(load_depth_anything3()): raise RuntimeError("DA3 inference class is not callable")
emit()
try:
 import torch
 receipt["cuda_available"]=bool(torch.cuda.is_available())
except Exception as exc:
 receipt["error"]=str(exc)
 receipt["error_type"]=type(exc).__name__
else:
 for name,function in (("sam3_builder",sam3_builder),("sam3_tracker",sam3_tracker),("sam3_video_inference",sam3_video_inference),("da3_adapter",da3_adapter)):
  receipt["checks"][name]={"status":"RUNNING"}
  emit()
  try:
   function()
  except Exception as exc:
   receipt["checks"][name]={"status":"FAIL","error_type":type(exc).__name__,"error":str(exc)}
  else:
   receipt["checks"][name]={"status":"PASS"}
  emit()
emit()
'''


def validate_source_imports(root: Path, *, allow_no_driver: bool = False) -> dict:
    """Missing dependencies/DLLs fail; only an exact no-driver error may be blocked."""
    python = root / "venv-scene-prep/Scripts/python.exe"
    try:
        completed = _run([str(python), "-c", source_import_probe_code()], root, timeout=180, managed_compiler=True)
        output = completed.stdout
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        raise RuntimeError("Scene Prep source import timeout; reached/unreached checks: " + output[-4000:]) from exc
    receipt = None
    for line in reversed(output.strip().splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate.get("schema") == "modly.scene-source-imports.v1":
            receipt = candidate
            break
    checks = receipt.get("checks") if isinstance(receipt, dict) else None
    if not isinstance(checks, dict) or set(checks) != set(SOURCE_IMPORT_CHECKS) or receipt.get("error"):
        raise RuntimeError("Scene Prep source import evidence is invalid: " + json.dumps(receipt))
    checks = {name: dict(value) for name, value in checks.items()}
    blocked = False
    for check in checks.values():
        if check.get("status") == "PASS":
            continue
        no_driver = (receipt.get("cuda_available") is False and check.get("status") == "FAIL" and
                     check.get("error_type") == "RuntimeError" and
                     str(check.get("error", "")).startswith("Found no NVIDIA driver on your system."))
        if no_driver:
            check["status"] = "BLOCKED"
            blocked = True
        else:
            raise RuntimeError("Scene Prep source imports FAIL: " + json.dumps({**receipt, "checks": checks}, sort_keys=True))
    result = {**receipt, "checks": checks, "status": "BLOCKED" if blocked else "PASS",
              "runtime_prepared": False, "gpu_kernels": "NOT_RUN", "inference": "NOT_RUN", "weights": "NOT_DOWNLOADED"}
    if blocked and not allow_no_driver:
        raise RuntimeError("Scene Prep source imports BLOCKED: " + json.dumps(result, sort_keys=True))
    return result


def probe_code(*, require_gpu: bool = True) -> str:
    code = """import importlib.metadata as md,json,sys,torch,torchvision,triton,cv2,numpy,psutil,pycocotools.mask,imageio,win32api
info={'python':list(sys.version_info[:2]),'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'triton-windows':md.version('triton-windows'),'torch_file':torch.__file__}
"""
    if require_gpu:
        code += """if not torch.cuda.is_available():
 raise RuntimeError('Windows Scene Prep native GPU probe BLOCKED: CUDA device unavailable')
if torch.cuda.get_device_capability(0)!=(12,0):
 raise RuntimeError('Scene Prep experimental Windows lane requires SM120')
# Pinned SAM3 EDT/connected-components APIs are exercised below; no model weights.
from pixal3d_extension.windows_sam3_probe import run_native_probe
info['native']=run_native_probe()
"""
    return code + "print(json.dumps(info,sort_keys=True))\n"


def _candidate_lexical_path(path: str | Path) -> Path:
    raw = Path(path).expanduser()
    if ".." in raw.parts or (raw.anchor and not raw.is_absolute()):
        raise RuntimeError("Candidate path must not use traversal or a drive-relative path")
    return raw if raw.is_absolute() else Path.cwd() / raw


def da3_candidate_extension_root(path: str | Path) -> Path:
    """Check lexical custody before resolving an explicit candidate root."""
    raw = _candidate_lexical_path(path)
    _reject_alias(raw)
    root = raw.resolve(strict=True)
    if not root.is_dir():
        raise RuntimeError("Candidate extension root is not a directory")
    return root


def da3_candidate_module_root(source_file: str | Path, *, package_module: bool) -> Path:
    """Reject aliases in the module and its ancestors before deriving a root."""
    source = _candidate_regular(_candidate_lexical_path(source_file))
    root = source.parent.parent if package_module else source.parent
    return da3_candidate_extension_root(root)


def _candidate_environment(cache: Path | None, *, pip: bool = False) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("PIP_", "PYTHON", "TRITON_", "HF_"))
        and key.upper() not in {"HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "VIRTUAL_ENV"}
    }
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    if cache is not None:
        _reject_alias(cache)
        if not cache.is_dir():
            raise RuntimeError("DA3 candidate cache is missing or unsafe")
        env.update(HF_HOME=str(cache), HUGGINGFACE_HUB_CACHE=str(cache / "hub"),
                   HF_HUB_CACHE=str(cache / "hub"), TORCH_HOME=str(cache / "torch"),
                   TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"),
                   TORCH_EXTENSIONS_DIR=str(cache / "torch-extensions"),
                   TORCHINDUCTOR_CACHE_DIR=str(cache / "torch-inductor"), XDG_CACHE_HOME=str(cache),
                   TEMP=str(cache), TMP=str(cache), TMPDIR=str(cache))
    if pip:
        env["PIP_CONFIG_FILE"] = os.devnull
    return env


def _run_candidate(
    python: Path, root: Path, cache: Path | None, args: list[str], *,
    pip: bool = False, compiler_env: dict[str, str] | None = None, timeout: int = 180,
) -> subprocess.CompletedProcess:
    env = _candidate_environment(cache, pip=pip) if compiler_env is None else compiler_env
    flags = ["-I", "-B", "-X", "utf8"] if pip else DA3_CANDIDATE_PYTHON_FLAGS
    result = subprocess.run([str(python), *flags, *args], cwd=root, env=env,
                            capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError("Windows DA3 candidate probe or provisioning failed: " +
                           result.stdout[-2000:] + result.stderr[-2000:])
    return result


def _candidate_json(python: Path, root: Path, cache: Path | None, code: str, *args: str, **kwargs) -> dict:
    result = _run_candidate(python, root, cache, ["-c", code, *args], **kwargs)
    payload = json.loads(result.stdout.strip().rsplit("\n", 1)[-1])
    if not isinstance(payload, dict):
        raise RuntimeError("Invalid Windows DA3 candidate probe response")
    return payload


def _candidate_profile(root: Path) -> Path:
    profile = root / DA3_CANDIDATE_DIR
    _reject_alias(profile)
    return profile


def _candidate_regular(path: Path) -> Path:
    _reject_alias(path)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise RuntimeError(f"DA3 candidate path must be a regular file: {path.name}")
    return path


def _reject_candidate_tree(root: Path) -> None:
    _reject_alias(root)
    if not root.is_dir():
        raise RuntimeError("DA3 candidate profile path is missing or unsafe")

    def fail(error: OSError) -> None:
        raise error

    for directory, directories, files in os.walk(root, followlinks=False, onerror=fail):
        for name in (*directories, *files):
            entry = Path(directory) / name
            metadata = entry.lstat()
            reparse = getattr(metadata, "st_file_attributes", 0) & getattr(
                stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024
            )
            if reparse or not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
                raise RuntimeError(f"DA3 candidate profile contains an unsafe entry: {entry.name}")


def _local_candidate_artifact(profile: Path, item: dict) -> Path:
    name, digest = item["file"], item["sha256"]
    if re.fullmatch(r"[A-Za-z0-9._+-]+", name) is None or name in {".", ".."}:
        raise RuntimeError("Invalid DA3 candidate artifact name")
    for folder in ("wheels/scene-prep", ".runtime-cache/scene-prep"):
        path = profile / folder / name
        try:
            if _sha(_candidate_regular(path)) == digest:
                return path
        except FileNotFoundError:
            continue
    raise RuntimeError(f"Pinned local DA3 candidate artifact missing or modified: {name}; "
                       "Auto does not download candidate dependencies")


def _candidate_prefix(profile: Path) -> tuple[Path, Path]:
    """Accept only the new profile's CP312 venv and its one installation scheme."""
    venv = profile / "venv-scene-prep"
    base = profile / RUNTIME_NAME
    python = _candidate_regular(venv / "Scripts/python.exe")
    site = venv / "Lib/site-packages"
    for path in (venv, base, site, venv / "Scripts", venv / "Include"):
        _reject_alias(path)
    cfg = _candidate_regular(venv / "pyvenv.cfg")
    fields = dict(tuple(part.strip() for part in line.split("=", 1)) for line in
                  cfg.read_text(encoding="utf-8").splitlines() if "=" in line)
    if fields.get("include-system-site-packages", "").lower() != "false" or Path(fields.get("home", "")) != base:
        raise RuntimeError("DA3 candidate pyvenv.cfg points outside the isolated profile")

    code = """import json,sys,sysconfig
paths=sysconfig.get_paths()
print(json.dumps({'python':list(sys.version_info[:2]),'executable':sys.executable,
 'prefix':sys.prefix,'base_prefix':sys.base_prefix,
 'paths':{key:paths[key] for key in ('purelib','platlib','scripts','data')}}))"""
    info = _candidate_json(python, profile, profile / "cache", code, pip=True, timeout=45)
    expected = {"purelib": site, "platlib": site, "scripts": venv / "Scripts", "data": venv}
    paths = info.get("paths")
    if (info.get("python") != [3, 12] or Path(info.get("executable", "")) != python
            or Path(info.get("prefix", "")) != venv or Path(info.get("base_prefix", "")) != base
            or not isinstance(paths, dict) or set(paths) != set(expected)
            or any(Path(paths[key]) != path for key, path in expected.items())):
        raise RuntimeError("DA3 candidate pip installation paths escape the isolated profile")
    return python, site


def _candidate_ready_marker(root: Path) -> dict:
    lock = _candidate_regular(root / LOCK_NAME)
    return {"schema": "modly.windows-da3-candidate.v1", "lock_sha256": _sha(lock)}


def _candidate_source_items(lock: dict) -> list[dict]:
    """Use only the pinned DA3 source wheel from the shared dependency lock."""
    items = [item for item in lock["source_wheels"] if item["name"] == "depth-anything-3"]
    if len(items) != 1:
        raise RuntimeError("DA3 candidate requires exactly one locked DA3 source wheel")
    return items


def _validate_da3_candidate(root: Path, profile: Path, primary: tuple[tuple[int, int], int]) -> dict:
    sm, driver_cuda = primary
    _reject_candidate_tree(profile)
    lock = load_lock(root)
    if not _runtime_valid(profile, lock["python_runtime"]):
        raise RuntimeError("DA3 candidate portable CPython is missing or modified")
    if _sha(_candidate_regular(profile / LOCK_NAME)) != _sha(_candidate_regular(root / LOCK_NAME)):
        raise RuntimeError("DA3 candidate lock differs from the extension lock")
    wheels = [_local_candidate_artifact(profile, item) for item in _candidate_source_items(lock)]
    python, site = _candidate_prefix(profile)
    cache = profile / "cache"
    env = managed_ptxas_environment(profile, _candidate_environment(cache))
    sources = _verify_source_metadata(lambda code: _candidate_json(
        python, root, cache, code, *map(str, wheels), compiler_env=env,
    ), da3_only=True)
    stack_code = """import importlib.metadata as md,json,sys,torch,torchvision,triton
print(json.dumps({'python':list(sys.version_info[:2]),'torch':torch.__version__,
 'torchvision':torchvision.__version__,'cuda':torch.version.cuda,
 'triton-windows':md.version('triton-windows'),'torch_file':torch.__file__}))"""
    observed = _candidate_json(python, root, cache, stack_code, compiler_env=env)
    torch_file = _candidate_regular(Path(observed.get("torch_file", "")))
    if not torch_file.resolve(strict=True).is_relative_to(site) or any(
        observed.get(name) != value for name, value in EXPECTED.items()
    ):
        raise RuntimeError("DA3 candidate locked Python/torch/CUDA/Triton stack drift")
    pins = {item["name"]: item["version"] for item in lock["dependencies"]}
    versions_code = "import importlib.metadata as md,json; print(json.dumps({name:md.version(name) for name in " + repr(list(pins)) + "}))"
    if _candidate_json(python, root, cache, versions_code, compiler_env=env) != pins:
        raise RuntimeError("DA3 candidate locked dependency versions drifted")
    _run_candidate(python, profile, cache, ["-m", "pip", "--isolated", "--disable-pip-version-check", "check"], pip=True)
    for wrapper in ("__init__.py", "da3_official_adapter.py"):
        _candidate_regular(root / "pixal3d_extension" / wrapper)
    evidence = _candidate_json(
        python, root, cache, _DA3_CANDIDATE_BOOTSTRAP + _da3_candidate_probe_code(sm, require_gpu=True),
        str(root), str(site), compiler_env=env,
    )
    if evidence != {"da3_import": "PASS", "gpu_kernels": "SDPA_PASS", "gpu_sm": list(sm)}:
        raise RuntimeError("DA3 candidate probe receipt is invalid")
    return {"status": "experimental-da3-probe-passed", "candidate_python": str(python),
            "driver_cuda": driver_cuda, "sources": sources, **observed, **evidence, "inference": "NOT_RUN"}


def validate_da3_candidate(root: Path) -> dict:
    root = da3_candidate_extension_root(root)
    profile = _candidate_profile(root)
    try:
        marker = _candidate_regular(profile / DA3_CANDIDATE_READY)
    except FileNotFoundError as exc:
        raise RuntimeError("DA3 candidate is not prepared; no shared Scene Prep fallback") from exc
    if json.loads(marker.read_text(encoding="utf-8")) != _candidate_ready_marker(root):
        raise RuntimeError("DA3 candidate provenance marker does not match the current lock")
    return _validate_da3_candidate(root, profile, _candidate_primary(root))


def da3_candidate_worker_environment(root: Path, python: Path, cache: Path) -> dict[str, str]:
    root = da3_candidate_extension_root(root)
    profile = _candidate_profile(root)
    expected = _candidate_regular(profile / "venv-scene-prep/Scripts/python.exe")
    if python != expected:
        raise RuntimeError("DA3 worker interpreter does not match the validated candidate")
    _reject_alias(cache)
    cache.mkdir(mode=0o700)
    return managed_ptxas_environment(profile, _candidate_environment(cache))


def da3_candidate_worker_command(root: Path, python: Path, job: Path) -> list[str]:
    root = da3_candidate_extension_root(root)
    for wrapper in ("__init__.py", "da3_official_adapter.py", "multiview_camera_worker.py"):
        _candidate_regular(root / "pixal3d_extension" / wrapper)
    site = python.parent.parent / "Lib/site-packages"
    _reject_alias(site)
    return [str(python), *DA3_CANDIDATE_PYTHON_FLAGS, "-c", _DA3_CANDIDATE_WORKER,
            str(root), str(site), str(job)]


def validate(root: Path, *, require_gpu: bool = True) -> dict:
    lock = load_lock(root)
    from .scene_prepare_lane import _interpreter_custody
    owned, custody = _interpreter_custody(root)
    if not owned or not _runtime_valid(root, lock["python_runtime"]):
        raise RuntimeError("Windows Scene Prep runtime/interpreter custody mismatch; run Repair: " + json.dumps(custody))
    python = root / "venv-scene-prep/Scripts/python.exe"
    sources = source_metadata(root)
    observed = json.loads(_run([str(python), "-c", probe_code(require_gpu=False)], root, timeout=180, managed_compiler=True).stdout.strip().splitlines()[-1])
    torch_file = Path(observed.get("torch_file", "")).resolve()
    site = root / "venv-scene-prep/Lib/site-packages"
    if not torch_file.is_relative_to(site.resolve()):
        raise RuntimeError("Windows Scene Prep torch import escapes the isolated environment")
    if any(observed.get(name) != value for name, value in EXPECTED.items()):
        raise RuntimeError("Windows Scene Prep Python/torch/CUDA/Triton stack drift")
    pins = {item["name"]: item["version"] for item in lock["dependencies"]}
    versions_code = "import importlib.metadata as md,json; print(json.dumps({name:md.version(name) for name in " + repr(list(pins)) + "}))"
    installed = json.loads(_run([str(python), "-c", versions_code], root, managed_compiler=True).stdout)
    if installed != pins:
        raise RuntimeError("Windows Scene Prep locked dependency versions drifted")
    _run([str(python), "-m", "pip", "check"], root, managed_compiler=True)
    imports = validate_source_imports(root, allow_no_driver=not require_gpu)
    if require_gpu:
        observed = json.loads(_run([str(python), "-c", probe_code(require_gpu=True)], root, timeout=180, managed_compiler=True).stdout.strip().splitlines()[-1])
    return {"status": "ready" if require_gpu else "installed-not-gpu-qualified", "sources": sources,
            "source_imports": imports, **observed}


def provision(root: Path) -> dict:
    """Actual dependency provisioning; this does NOT mark runtime GPU-ready."""
    root = root.resolve(strict=True)
    lock = load_lock(root)
    primary = root / "venv/Scripts/python.exe"
    _reject_alias(primary)
    code = "import json,sys,torch; print(json.dumps([list(sys.version_info[:2]),torch.__version__,torch.version.cuda]))"
    if json.loads(_run([str(primary), "-c", code], root).stdout) != [[3, 11], "2.7.1+cu128", "12.8"]:
        raise RuntimeError("Windows Scene Prep requires the exact experimental primary Blackwell stack")
    python = ensure_python(root)
    target = root / "venv-scene-prep"
    _reject_alias(target)
    from .scene_prepare_lane import _interpreter_custody, _remove_invalid_lane
    if target.exists() and not _interpreter_custody(root)[0]:
        _remove_invalid_lane(root, target)
    if not target.exists():
        _run([str(python), "-m", "venv", "--copies", str(target)], root)
    owned, custody = _interpreter_custody(root)
    if not owned or Path(custody["base_prefix"]).resolve() != python.parent.resolve():
        raise RuntimeError("Windows Scene Prep interpreter does not belong to the extension-owned CPython 3.12 runtime")
    interpreter = target / "Scripts/python.exe"
    try:
        ready = validate(root, require_gpu=False)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        ready = None
    was_installed = ready is not None
    if ready is None:
        # Repair may replace missing/corrupt private bytes, never write through
        # a compiler-directory alias into an unrelated CUDA installation.
        _reject_alias(target / "Lib/site-packages" / PTXAS_MEMBER)
        # Each wheel is obtained and checked before pip sees it; dependency resolution
        # cannot silently replace either primary stack or the locked private stack.
        wheels = [artifact(root, item) for item in lock["dependencies"]] + source_wheels(root)
        _run([str(interpreter), "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", *map(str, wheels)], root, timeout=1800)
        ready = validate(root, require_gpu=False)
    return {"status": "already-installed" if was_installed else "installed", "venv": str(target), "runtime": ready, "runtime_prepared": False, "weights": "NOT_DOWNLOADED", "inference": "NOT_RUN"}


def provision_da3_candidate(root: Path) -> dict:
    """Explicit, weights-free creation; never repair or delete an existing profile."""
    root = da3_candidate_extension_root(root)
    primary = _candidate_primary(root)
    provenance = _candidate_ready_marker(root)
    lock = load_lock(root)
    sources = _candidate_source_items(lock)
    profile = _candidate_profile(root)
    try:
        profile.mkdir(mode=0o700)
    except FileExistsError:
        # Even a failed validation must leave existing files intact.
        runtime = validate_da3_candidate(root)
        return {"status": "already-installed", "runtime": runtime,
                "candidate_probe_passed": True, "weights": "NOT_DOWNLOADED"}

    vendored = profile / "wheels/scene-prep"
    vendored.mkdir(parents=True)
    # Copy only verified bundled artifacts. Existing shared caches and all
    # primary/SAM3 environments remain untouched.
    items = [lock["python_runtime"], *lock["dependencies"], *sources]
    for item in items:
        name = item["file"]
        if re.fullmatch(r"[A-Za-z0-9._+-]+", name) is None or name in {".", ".."}:
            raise RuntimeError("Invalid DA3 candidate artifact name")
        try:
            source = _candidate_regular(root / "wheels/scene-prep" / name)
        except FileNotFoundError:
            continue
        if _sha(source) != item["sha256"]:
            raise RuntimeError(f"Bundled DA3 candidate artifact checksum mismatch: {name}")
        with source.open("rb") as src, (vendored / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)

    with (profile / LOCK_NAME).open("xb") as output:
        output.write(_candidate_regular(root / LOCK_NAME).read_bytes())
    if _sha(profile / LOCK_NAME) != provenance["lock_sha256"]:
        raise RuntimeError("DA3 candidate lock changed during preparation")
    portable = ensure_python(profile, create_only=True)
    venv = profile / "venv-scene-prep"
    cache = profile / "cache"
    _reject_alias(cache)
    cache.mkdir(mode=0o700)
    _reject_alias(venv)
    if venv.exists():
        raise RuntimeError("Candidate venv path already exists; preserved without mutation")
    _run_candidate(portable, profile, cache, ["-m", "venv", "--copies", str(venv)], pip=True)
    _reject_candidate_tree(venv)
    interpreter, _ = _candidate_prefix(profile)
    wheels = [artifact(profile, item) for item in lock["dependencies"] + sources]
    _run_candidate(interpreter, profile, cache, [
        "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
        "--no-index", "--no-deps", "--no-cache-dir", "--no-user", *map(str, wheels),
    ], pip=True, timeout=1800)
    runtime = _validate_da3_candidate(root, profile, primary)
    with (profile / DA3_CANDIDATE_READY).open("x", encoding="utf-8") as marker:
        json.dump(provenance, marker, sort_keys=True)
    return {"status": "installed", "runtime": runtime, "candidate_probe_passed": True,
            "weights": "NOT_DOWNLOADED"}
