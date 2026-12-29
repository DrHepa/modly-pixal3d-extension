# Pixal3D wheelhouse release recipe

This directory documents the maintainer workflow for publishing release-backed wheelhouse assets. End users should run `python3 setup.py --prepare --json`; they should not build wheels locally during normal setup.

## Pixal3D multi-view candidate provenance

`build-pixal3d-mv-python-wheel.py` creates the bundled **pure-Python candidate overlay**, not a published native wheelhouse asset. It requires a local TencentARC/Pixal3D checkout at immutable commit `f7cf38429b0bd264f1995f0f8743a88b1c728b94` and the existing base `pixal3d-core` wheel with SHA256 `c46502c5ed195351efd150a229856095119435d356511f9343f71b8974a872f2`. It verifies the four patched Python source hashes, regenerates wheel RECORD hashes, and uses fixed ZIP timestamps for reproducibility. The resulting candidate SHA256 is `49d61a5f83c57b0d6670d1446a47a0cd7a2a8baf40b3d207fee60e90ee683cd0` with those inputs. `setup.py` verifies this hash and reinstalls `wheels/mv/pixal3d_core-0.1.0+modly-py3-none-any.whl` after the release-backed wheelhouse's base wheel; this preserves the original single-view modules while adding the MV pipeline class.

```bash
python3 tools/wheelhouse/build-pixal3d-mv-python-wheel.py \
  --source /absolute/path/to/Pixal3D-at-f7cf384 \
  --base-wheel wheels/pixal3d_core-0.1.0+modly-py3-none-any.whl \
  --output /tmp/pixal3d_core-mv-candidate.whl
```

The vendored `pixal3d_extension/vendor/inference_mv.py`, LICENSE and NOTICE are copied from the same immutable source; the inference file SHA256 is `875144f73fdf083e92717dcee260035c7391de09fe48f02316ce3ad3bf7aedf9`. The MV weight revision is separately pinned in `manifest.json` to Hugging Face commit `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f`.

The candidate is deliberately outside `wheelhouse.manifest.json`: it is pure Python and installed from the extension's own hash-verified artifact, while existing native lanes stay unchanged. This is **not** a claim that MV inference works on any GPU or on Blackwell. The native release archive must still be rebuilt and live-tested for each future exact platform/Python/CUDA lane before any MV support claim. Modly's host multi-source/shared-weight changes and a real posed-view UI→GPU→GLB test remain required.

The overlay uses `platform_system` markers for the four native distribution differences: Windows requires `o-voxel-vb-ap==0.0.1`, `cumesh-vb==1.0`, `flex-gemm-ap==1.0.0`, and `nvdiffrec-render==0.0.1`; non-Windows retains the original names and pins. Every other requirement, including unconditional `natten==0.21.0`, is unchanged. Only METADATA and its RECORD entry differ from the previous overlay; the 103 other archive payloads are unchanged.

## Clean Windows dependency-install evidence

`.github/workflows/windows-dependency-install.yml` runs on relevant pull requests and manual dispatch. It creates an isolated, weights-free copy under `RUNNER_TEMP`, invokes ordinary `setup.py` with one Modly JSON payload (`cuda_version=128`, `gpu_sm=86`), downloads and verifies the stable cp311 release archive, and runs the real venv/pip dependency/native/overlay installations. These routing values are not detected hardware evidence. It checks every install command, actual `pip check`, installed versions, and the unchanged native import probe; full pip logs and JSON evidence upload even on failure.

Hosted Windows has no NVIDIA GPU: full setup must remain **FAIL**, hardware **NOT_QUALIFIED**, and inference **NOT_RUN**. A native import blocked specifically by the absent NVIDIA driver is **BLOCKED**, never PASS; dependency installation is then **NOT_QUALIFIED**, although the installed dependency graph may PASS. Unexpected installation, metadata, ABI, or import errors fail the job. CI execution is not established by committing this workflow; inspect an actual run's evidence before making any platform claim.

The cp311 metadata fix does **not** qualify cp312. Its stable archive excludes NATTEN, and setup installs NATTEN only when a curated wheel is present. Because the overlay still requires `natten==0.21.0` and no verified Windows cp312 alternative exists, that dependency graph remains **NOT_QUALIFIED**. Do not remove the requirement or weaken `pip check` to make it green.

## Local build recipe

### Linux x64 Python 3.11 candidate

Modly's packaged Python is 3.11, but the currently published Linux x64 archive
contains CP312 wheels. A Linux x64 CP311 installation therefore stops at
`runtime_lane_preflight` with `unsupported_lane`, before model loading. Driver
capability 12.8 is separate from the wheel's CUDA 12.4 ABI: pre-Blackwell CP311
now normalizes the driver evidence to cu124, but selection still requires an
actual matching archive in `wheelhouse.manifest.json`.

The existing Linux builder retains CP312 as its default and accepts
`WHEELHOUSE_PYTHON_TAG=cp311` with a real CPython 3.11 interpreter. Both ABIs use
the same immutable source refs. It builds native wheels for the selected ABI;
renaming CP312 files is not a supported conversion.

```bash
WHEELHOUSE_PYTHON_TAG=cp311 \
WHEELHOUSE_NATIVE_SOURCES_ENV="$PWD/tools/wheelhouse/native-sources.linux-x64-cp312-cuda124.env.example" \
TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0' \
bash tools/wheelhouse/build-linux-x64-cp312-cuda124.sh
```

`.github/workflows/linux-cp311-candidate.yml` builds the real candidate on Linux
x64, Python 3.11.9, CUDA 12.4 and Torch 2.6. It includes SM75 in the compiler
targets. Successful compilation alone does not qualify Turing inference,
Triton kernels or an 8 GB memory budget.

`tools/validation/linux_dependency_install.py` then inspects wheel metadata and
ELF payloads, computes hashes, and exercises ordinary `setup.py` in a clean
copy of the exact source commit. Only that temporary copy receives the local
candidate asset and its verified cache. The test checks the actual pip commands,
installed versions and native imports, and downloads no model weights.
The only allowed metadata exception is the same exact missing optional NATTEN
messages already allowed on the CP312 Linux lane.

On the hosted runner, complete setup must still fail because there is no NVIDIA
GPU. Evidence separates package installation, native imports, GPU execution and
inference; a missing-driver import is recorded as **BLOCKED**. The workflow
uploads the ZIP and validation evidence as Actions artifacts. It does not publish
a release or alter the production manifest. The lane remains unavailable to
normal installation until a real validated archive is published and pinned with
its actual size and SHA256. Hardware validation is required for GPU support
claims, independently of dependency installation.

The first CP311 build produced a real archive in Actions run `52426906759`,
artifact `18107501748`, from source commit
`1549dac8127ce027d1f85ff2fbd4bd06a42cbae8`. Its wheelhouse ZIP SHA256 is
`685b3790b7659b09efd552823362a75bd65060584b8a7ad78a509914a546becf`.
The initial installation validator stopped at Triton 3.2's exact
`RuntimeError: 0 active drivers ([]). There should only be one.` message on the
GPU-less runner, after all package installs and the permitted metadata check.
The validator now records that exact result as **BLOCKED** only with an absent
CUDA GPU and the expected Torch/CUDA ABI. Other driver counts and errors fail.

`.github/workflows/linux-cp311-candidate-revalidate.yml` checks the same immutable
archive, with both the actual build commit and the current validation commit
recorded separately. It checks the ZIP checksum and requires native build inputs
and bundled wheels to be unchanged before reuse. This avoids rebuilding identical
binaries solely to rerun validation. It remains a candidate-only workflow, subject
to the Actions artifact's retention period; it does not publish a release or
replace hardware tests.

### Linux ARM64 recipe

1. Build wheels in a clean Linux `aarch64`, Python `cp312`, CUDA `12.4` environment.
2. Collect only the packages declared in `wheelhouse.manifest.json`.
3. Place wheels under a top-level `wheelhouse/` directory inside the archive.
4. Create a `.zip` archive so setup can extract it with Python standard-library tooling.

## Asset naming

Use the manifest lane in the filename:

```text
pixal3d-wheelhouse-v<version>-<os>-<arch>-<python-tag>-<runtime>.zip
```

Published lanes:

```text
pixal3d-wheelhouse-v0.1.0-linux-aarch64-cp312-cuda124.zip
pixal3d-wheelhouse-v0.1.0-linux-x64-cp312-cuda124.zip
pixal3d-wheelhouse-v0.1.0-windows-x64-cp311-cuda124.zip
pixal3d-wheelhouse-v0.1.0-windows-x64-cp312-cuda124.zip
```

Windows x64 lane:

```text
windows-x64-cp312-cuda124
```

The Windows lane is declared as supported only after the exact-stack candidate archive was uploaded to the pinned release and checksum-pinned in `wheelhouse.manifest.json`. Use `.github/workflows/wheelhouse-windows-x64-cp312-cuda124.yml` and `build-windows-x64-cp312-cuda124.ps1` to rebuild or audit exact-stack Windows wheels. Candidate artifacts include a `WINDOWS-CANDIDATE.json` metadata file recording downloaded wheel URLs, checksums, exact-stack tags, and optional exclusions.

Use the GitHub Actions recipe in `.github/workflows/wheelhouse-linux-x64-cp312-cuda124.yml` to validate Linux x64 rebuilds on hosted Linux. The workflow uses `ubuntu-22.04`, installs CUDA 12.4 `nvcc`/runtime headers via the CUDA toolkit action, then installs cuRAND/cuSPARSE/cuBLAS/cuSOLVER/NVRTC development headers and link libraries with apt (`libcurand-dev-12-4`, `libcusparse-dev-12-4`, `libcublas-dev-12-4`, `libcusolver-dev-12-4`, `cuda-nvrtc-dev-12-4`) before running the build recipe. It also exports `LIBRARY_PATH` and `LD_LIBRARY_PATH` with `${CUDA_HOME}/lib64` plus `${CUDA_HOME}/lib64/stubs` so native extensions can link against `libnvrtc.so` and the hosted-runner `libcuda.so` stub. It must fail clearly when the CUDA 12.4 toolchain or native build prerequisites are unavailable, and it must not publish placeholder archives.

Native source refs for the linux-x64 probe are documented in `native-sources.linux-x64-cp312-cuda124.env.example`. The file uses immutable SHAs and includes confidence notes for each package. The workflow loads this file explicitly; source fetching still requires `WHEELHOUSE_ALLOW_SOURCE_FETCH=1` from the env file, so local runs remain opt-in. `O_VOXEL_SOURCE_SUBDIR=o-voxel` is required because `o_voxel` lives inside the TRELLIS.2 repository rather than in its own top-level repo.

The candidate recipe in `build-linux-x64-cp312-cuda124.sh` is staged deliberately:

1. Create isolated `work/`, `wheelhouse/`, and `dist/wheelhouse/` directories.
2. Install Python build tooling and PyTorch from the CUDA 12.4 wheel index.
3. Copy the existing pure Python wheels from `wheels/`: `pixal3d_core`, `pipeline`, `moge`, `naf`, and `utils3d`.
4. Build base native wheels only from explicit source directories or explicit source URLs/refs. The script fails with `missing native source directories` instead of creating fake wheels.

The Linux x64 base wheelhouse deliberately does **not** block on NATTEN/libnatten. NATTEN is only needed for strict NAF; setup probes `natten.HAS_LIBNATTEN` and must keep/fall back to non-strict NAF unless that value is `True`. Maintainers can opt into a strict NATTEN attempt with `WHEELHOUSE_BUILD_STRICT_NATTEN=1`, but a failed optional NATTEN build does not invalidate the base Pixal3D wheelhouse. Hosted Linux x64 builds intentionally narrow NATTEN's optional default arch list to `WHEELHOUSE_NATTEN_CUDA_ARCH=8.9` and wrap each native package build with `WHEELHOUSE_NATIVE_BUILD_TIMEOUT=60m`. NATTEN can otherwise spend the full GitHub Actions job timeout compiling kernels for every CUDA architecture before the remaining native packages are attempted.

Windows wheelhouses must follow the exact-stack policy used by Pixal3D-ComfyUI references: Python ABI, PyTorch minor, CUDA minor, platform tag, and GPU architecture/SM coverage must all match. Modly's packaged app currently embeds python-build-standalone `3.11.9`, so `windows-x64-cp311-cuda124` is the primary GitHub-install lane; `windows-x64-cp312-cuda124` remains available for development environments running Python 3.12. The base lanes use exact-stack Pozzetti wheels for `flex_gemm_ap`, `cumesh_vb`, `o_voxel_vb_ap`, `drtk`, `flash_attn`, `nvdiffrast`, and `nvdiffrec_render`. Do not publish or auto-install generic Windows NATTEN wheels; use curated exact-stack artifacts only, and keep fallback NAF first-class when `HAS_LIBNATTEN` is unavailable.

RTX 50-series / Blackwell support is tracked separately in `BLACKWELL-SM120.md`. The published CUDA 12.4 Windows wheelhouses are not Blackwell lanes; do not mark RTX 5090 supported until an exact-stack Blackwell wheelhouse is rebuilt, checksum-pinned, and validated on real RTX 50-series hardware.

The experimental Blackwell candidate workflow is `.github/workflows/wheelhouse-windows-x64-cp311-cuda128-blackwell-candidate.yml`. It targets `windows-x64-cp311-cuda128-blackwell`, builds NATTEN against `torch==2.7.1+cu128` with `TORCH_CUDA_ARCH_LIST=12.0`, and packages exact-stack `cu128torch2.7` Windows native wheels. The immutable r3 archive is now selected automatically as an **experimental** asset; its bytes remain unchanged. A separately versioned `+modly.blackwell.mv` Python overlay selects NATTEN 0.21.6 without changing stable metadata. See [advanced Windows installation](BLACKWELL-ADVANCED.md); real advanced-node RTX 50-series qualification remains unverified.

Setup normalizes the Modly payload before selection: `cuda_version` 12.8 and
`gpu_sm` 120 on Windows x64 CPython 3.11 selects the r3 experimental base-only
asset. Other Blackwell ABIs/devices fail closed rather than falling back to cu124.
The candidate core/NAF retain natten 0.21.6; the older MV overlay is not installed.
The setup probe exercises the same `cutlass-fna` backend used by candidate NAF.
Hardware setup success is not a full-inference or production-support claim.

## Windows NATTEN candidate workflow

`.github/workflows/natten-windows-x64-cp311-cuda124-candidate.yml` is a manual GitHub Actions probe for building a native Windows `win_amd64` NATTEN wheel from `SHI-Labs/NATTEN` tag `v0.21.0` against Python `3.11`, torch `2.6.0+cu124`, torchvision `0.21.0+cu124`, and CUDA `12.4.1`. This candidate is the closest Windows port to upstream `requirements_th26_cu124.txt`.

This workflow is candidate-only:

- It uploads a GitHub Actions artifact, not a release asset.
- It must not update `wheelhouse.manifest.json`.
- It accepts `workflow_dispatch` input `cuda_arch_list` with default `7.5;8.6;8.9` so maintainers can narrow or expand SM coverage deliberately.
- It provisions the Windows CUDA toolkit as a full toolkit install and sets up the x64 MSVC developer environment before building; do not switch back to the minimal `nvcc`/`cudart-dev` subpackage install unless it has been revalidated on `windows-latest`.
- It applies a post-clone Windows build patch that removes MSVC-incompatible GCC warning flags such as `-Wconversion` and `-fno-strict-aliasing`; upstream `v0.21.0` otherwise passes those flags through `nvcc -Xcompiler` to `cl.exe` and fails before producing a wheel.
- It patches vendored CUTLASS C++17 detection to consider `_MSVC_LANG`, because MSVC may leave `__cplusplus` below `201703L` while compiling as C++17, hiding `cutlass::platform::is_unsigned_v` from CUDA translation units.
- It patches NATTEN `helpers.h` to replace the C++ alternative token `not` with `!` in the `CHECK_CONTIGUOUS(x)` sparse-tensor check, because the CUDA/MSVC compile path rejects the alternative token after macro expansion in generated `.cu` objects.
- It writes `NATTEN-0.21.0-CANDIDATE.json` and `verification.json` alongside the built wheel.
- If import succeeds, `verification.json` records both `natten.__version__` and `natten.HAS_LIBNATTEN`.
- It must verify `natten.HAS_LIBNATTEN == True` before any future wheelhouse integration or setup-policy change.
- GitHub-hosted Windows runners do not expose an NVIDIA driver/GPU; if importing NATTEN is blocked by `Found no NVIDIA driver`, the workflow records `"verification_blocked": "no_nvidia_driver"` in `verification.json` and still uploads the wheel for verification on a real Windows NVIDIA machine.

Treat a successful build with `HAS_LIBNATTEN=False` as a failed integration candidate. The artifact may still be useful for compiler-log inspection, but it is NOT publishable and must not be wired into release-backed wheelhouse lanes.

Native source directories can be supplied with:

```bash
NATTEN_SOURCE_DIR=/path/to/natten \
O_VOXEL_SOURCE_DIR=/path/to/o_voxel \
CUMESH_SOURCE_DIR=/path/to/cumesh \
FLEX_GEMM_SOURCE_DIR=/path/to/flex_gemm \
NVDIFFRAST_SOURCE_DIR=/path/to/nvdiffrast \
NVDIFFREC_RENDER_SOURCE_DIR=/path/to/nvdiffrec_render \
tools/wheelhouse/build-linux-x64-cp312-cuda124.sh
```

If a maintainer chooses source fetching in CI, they must set both `*_SOURCE_URL` and immutable `*_SOURCE_REF` for each package plus `WHEELHOUSE_ALLOW_SOURCE_FETCH=1`. The script does not invent or fetch sources silently. Fetched repositories are cloned with `--recurse-submodules`, then checked out to the immutable ref and followed by `git submodule update --init --recursive`; this is required for packages such as CuMesh that vendor CUDA sources under submodules like `third_party/cubvh`.

## SHA256SUMS

Generate checksums after the archive is final:

```bash
sha256sum pixal3d-wheelhouse-v0.1.0-linux-aarch64-cp312-cuda124.zip > SHA256SUMS
```

Copy the archive hash and size into `wheelhouse.manifest.json`. Do not use `latest` tags or unchecked assets.

## Release checklist

- Publish assets under the pinned release tag declared in `wheelhouse.manifest.json`.
- Keep lane additions additive; do not replace an existing asset under the same tag without an explicit reissue and manifest checksum update.
- Verify setup with a preseeded cache, a mocked release download, checksum failure, unsupported lane, and vendored fallback.
- Do not commit generated wheelhouse archives or new binary wheels as part of the release recipe.

## Test policy

The wheelhouse contract is tested through `node --test` spawning small Python snippets against `modly_wheelhouse.py` and `setup.py`. This keeps the extension aligned with the repository's active strict-TDD runner while still exercising the Python helper behavior directly. Separate `pytest` parity tests are deferred unless the helper grows beyond what these contract tests can cover clearly.

## GitHub rate limits and auth failures

Setup derives direct release asset URLs from `wheelhouse.manifest.json`; it does not list releases or enumerate assets during normal setup. This intentionally reduces GitHub API rate-limit exposure for large wheelhouse downloads. HTTP 401/403 responses are treated as `auth_required`/retryable release-access failures so setup can use the verified vendored fallback during migration, but checksum or structural failures still fail closed.

