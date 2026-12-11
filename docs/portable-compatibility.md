# Testing Pixal3D on Apple Silicon and Linux AMD

Branch: `test/mps-rocm-sv-mv`. Extension version: `0.7.7`.

This branch adapts execution of the **existing Python Pixal3D model**, original
`.safetensors`, NAF weights and current multiview core. The public node IDs and
shared weight groups are unchanged. The new profiles support the single-image
and multiview paths, including their original remesh, UV and PBR output stages.
They are experimental source-build targets, not a declaration of successful
full model generation on every Mac or Radeon.

## Runtime profiles

| Target | Python | Torch / TorchVision | Native implementation |
| --- | --- | --- | --- |
| Apple Silicon macOS | 3.11 | 2.12.0 / 0.27.0 | Metal/MPS |
| Apple Silicon macOS | 3.12 | 2.12.0 / 0.27.0 | Metal/MPS |
| Linux x64 AMD | 3.11 | 2.13.0+rocm10.0.0 / 0.28.0+rocm10.0.0 | ROCm 10.0 / HIP |
| Linux x64 AMD | 3.12 | 2.13.0+rocm10.0.0 / 0.28.0+rocm10.0.0 | ROCm 10.0 / HIP |

Existing Windows, Linux x64 and Linux ARM64 CUDA wheelhouse policies are retained.
These additions do not broaden their existing Python/GPU qualification claims.
Intel Macs, AMD on macOS, Windows AMD and Linux ARM64 AMD are outside the new
profiles. WorldSculpt and SAM3 scene preparation retain their existing CUDA
environments. DA3 **camera estimation for the MV node** is independently enabled
in the portable primary venv; it does not require the SAM3 environment.

## Installing the branch

The audited Modly GitHub installer extracts repository `HEAD`; it does not
select a branch from a pasted `/tree/...` URL. Use a separate local checkout of
this branch and Modly's **Install from local folder**, then **Repair**:

```bash
git clone --branch test/mps-rocm-sv-mv --single-branch https://github.com/DrHepa/modly-pixal3d-extension.git modly-pixal3d-portable
```

Select the cloned directory in Modly. It keeps extension ID `pixal3d`, so use a
test Modly installation/workspace when retaining a separately installed stable
Pixal3D extension. Do not copy model directories or venvs between the checkouts.
Local folder registration alone does not provision dependencies; run Repair.
Avoid the normal extension **Update** action while testing, because the stored
repository source still points to the main release repository.

Modly's setup payload selects `accelerator=mps` or `accelerator=rocm`; Python's
actual ABI selects `cp311` or `cp312`. MPS's `torch_flavor=cpu` is the normal
PyPI wheel family and is not interpreted as CPU generation. ROCm's `gfx_target`
must match the GPU visible to Torch. ROCm continues to use `torch.device('cuda')`
as required by PyTorch's HIP API. Selecting a different device inside a workflow
cannot change the native libraries installed in its venv.

For standalone setup diagnostics, supply the same JSON that Modly sends. Example
for a Mac (replace absolute paths with the actual Modly interpreter and checkout):

```bash
python3 setup.py --payload-json '{"python_exe":"/absolute/path/to/modly/python3","ext_dir":"/absolute/path/to/modly-pixal3d-portable","accelerator":"mps","torch_flavor":"cpu","platform":"darwin","arch":"arm64","gpu_sm":0,"cuda_version":0}' --json
```

On Linux AMD use `accelerator=rocm`, `torch_flavor=rocm`, `platform=linux`,
`arch=x64` and the real `gfx_target`. Both Python versions compile their own
native modules; the installer does not relabel a Python 3.12 binary as 3.11.

### Toolchain requirements

**Mac:** native Apple Silicon Python, Git, Xcode C++ tools and a Metal compiler
that accepts `-std=metal4.0`. Setup compiles a tiny Metal source before downloading
the native sources and fails with the compiler diagnostic if the toolchain is
incomplete. The exact minimum system depends on that compiler and the pinned
Torch wheel. This branch does not claim that a particular 16/32 GB Mac can run
the full cascade: mesh extraction and texture export also consume system memory.

**Linux AMD:** the initial profile targets Ubuntu 24.04 / glibc >= 2.39, a working
ROCm 10.0 development toolkit (HIP compiler/runtime 7.15), a host C++ compiler,
Git, and an AMD GPU visible
to ROCm. Set `ROCM_PATH` to the toolkit root when `hipcc` is not on PATH. The
compiler, Torch/HIP ABI and actual `gfx_target` must agree. ROCm's SDK and HIP
version numbers differ; setup checks both instead of expecting HIP 10. Driver/runtime-only
packages are insufficient for compiling the native dependencies. Source builds
may take substantially longer than installing the current CUDA wheelhouse.

Setup uses exact Torch/TorchVision constraints. Modly can rewrite Torch install
arguments for ROCm; the accelerator requirements file preserves AMD's per-GPU
extras, while constraints and the post-install ABI check prevent a silent change
to another stack. A conflict fails explicitly and must be corrected in the host
configuration. The extension does not alter Modly's global ROCm policy.

## What stays equivalent

**NAF:** `portable_natten.py` implements the same neighborhood operation on
Torch tensors, retaining the full shifted windows at borders, dilation remainder
classes, attention scale, softmax and weighted values. Q/K=64 and V=256 remain
valid. FP16/BF16 inputs accumulate in FP32. Work is divided into bounded chunks
instead of allocating a complete high-resolution `unfold`. The default workspace
budget is 64 MiB (`PIXAL3D_NAF_WORKSPACE_MB`); the inputs, output and model weights
are additional memory. NAF's own nearest-exact feature alignment stays in place.
NAF is not replaced by ordinary image interpolation or disabled when CUDA
libnatten is absent.

**Metal core:** only audited call sites are patched in the current MV wheel.
The adapters cover device movement, sparse attention, segment reductions,
FDG extraction and mesh operations. See [Metal provenance](metal-source-notice.md).
The private MPS venv enables PyTorch's unsupported-operator CPU fallback before
Torch imports. Native Metal sparse/mesh/rasterizer/PBR components remain mandatory.
The Metal exporter intentionally receives CPU tensors in unified memory.

**PBR:** both new runtime paths export through O-Voxel with remeshing, UV
unwrapping and texture baking. An output check rejects a missing UV set,
base-color texture or metallic/roughness texture. The test branch accepts a
self-contained GLB with embedded images; a vertex-color-only mesh is an error.
No material saturation/metallic override from the Mac donor CLI is applied.

**MV cameras:** declared roles retain their current convention (0° Front,
90° Right, 180° Back, 270° Left; default FOV 20°). Auto uses the same pinned DA3
Base model and relative-camera conversion. On MPS the camera network runs in
FP32, avoiding the wrapper's CUDA BF16 capability query. Calibration remains
an estimate and existing collapsed-camera checks remain active.

Different kernels, precision and operation ordering can produce numerical
differences. Identical seeds do not establish bit-for-bit parity across GPUs.

## Native sources and environment consistency

All native sources are fetched at immutable revisions:

| Component | Source revision |
| --- | --- |
| Metal sparse convolution, mesh/BVH, rasterization, O-Voxel | [Pixal3D-mac `0be9e69`](https://github.com/pawel-mazurkiewicz/Pixal3D-mac/tree/0be9e69a729432323dfb60a418801e5e9e7a1437), only `extern/` packages |
| HIP CuMesh | [CuMesh-ROCm `e28fe41`](https://github.com/dmonkman/CuMesh-ROCm/tree/e28fe419201ce134deeccf0947bb97b8228f2e82) |
| HIP FlexGEMM | [FlexGEMM-ROCm `8c742a6`](https://github.com/dmonkman/FlexGEMM-ROCm/tree/8c742a68c97850fbb9c13ae4dc98f304dec707bc) |
| HIP rasterizer | [nvdiffrast-ROCm `dd6f84d`](https://github.com/dmonkman/nvdiffrast-ROCm/tree/dd6f84d115d6c4c2a31d5cbcb7b225d5f7a46c5a) |
| HIP O-Voxel | [TRELLIS.2-ROCm `1ba2917`](https://github.com/dmonkman/TRELLIS.2-ROCm/tree/1ba291786f6f9025bed409a97253875885a51891), only `o-voxel` dependency |

Borrowing O-Voxel from the TRELLIS repository does not load or substitute the
TRELLIS model. Native package names and the source build's Python floor are
recorded explicitly. The HIP donors declare Python >=3.12; this branch verifies
their Python source parses with the 3.11 grammar and adjusts that packaging floor
for an actual Python 3.11 native compilation. A successful build, native probe
and model run on 3.11 are still required before that lane can be qualified.

The portable overlays for the bundled Pixal3D/NAF/MoGe wheels change dependency
metadata, preserving their runtime source bytes. Mac's additional core patch
has input/output file hashes. `nvdiffrec_render` is a preview-lighting dependency
and is not installed as a requirement for SV/MV GLB export. HIP still requires
`nvdiffrast` for baking; Mac requires its Metal rasterizer. Original third-party
licenses remain applicable, including NVIDIA's license for nvdiffrast.

`requirements/portable-common.txt` and its transitive constraints pin the Python
stack for both ABIs. Native builds use the installed Torch without build
isolation. `pip check`, exact Torch/vision/HIP checks, GPU target checks and the
native probe must all pass. Setup writes `.portable-runtime.json` only after
those checks and records sources, ABI, GPU and capability results. Repair
invalidates an old success marker before attempting a new installation. A
changed Python ABI/backend receives a fresh venv with the previous one retained
as an extension-local backup; model directories are preserved.

## Validation and first model runs

See [validation evidence](portable-validation.md) for the completed CPU tests,
dependency-resolution results and the outstanding native-hardware checks.

Normal setup runs this **weight-free** probe automatically. It can be repeated:

```bash
venv/bin/python tools/validation/portable_runtime_probe.py --backend mps --output portable-probe.json
# On Linux AMD, use --backend rocm.
```

It compares GPU matmul against CPU, executes asymmetric/dilated NAF, compares
native sparse convolution against dense CPU convolution, imports both SV/MV
classes and DA3, and runs an actual small remesh/UV/PBR GLB export. A pass records
installation readiness. It deliberately leaves full model qualification as
`NOT_RUN`.

Then use Modly Models to download/reuse Base, MV and DA3 through their existing
shared groups. The existing verified NAF first-use/bootstrap contract is retained.
Run these checks on **each backend and Python ABI**:

1. Single image: 1024 resolution, Low VRAM, 1024 texture, fixed seed, Auto MoGe
   FOV. Open the GLB and inspect geometry, UV seams, base color and roughness.
2. MV with two correctly labeled views, then four: use Declared roles and a
   camera FOV matching the inputs. Confirm PBR output and orientation.
3. MV Auto with overlapping images: confirm DA3 calibration and the same full
   generation/export path. Record camera rejections separately from GPU failures.
4. Repeat a run; cancel a run; unload/reload; Repair; restart Modly. Keep outputs
   and logs for any failure. A larger 1536/2048 run comes after the baseline fits.
5. Compare the same images, seed and parameters with an existing CUDA lane.
   Record runtime, peak GPU/system memory, failures and visible output changes.

Keep `.portable-runtime.json`, `.portable-build/resolved-environment.txt`, the
probe report, setup log and model run log with the hardware/Python details.
Do not label a profile supported merely because its wheels installed or its
CPU tests passed. Repository CI verifies CPU algorithms, metadata and contracts;
it does not emulate Apple or AMD native hardware.

## Host contract reference

Audited Modly host: [main `2adc5fc`](https://github.com/lightningpixel/modly/tree/2adc5fce1be39d7b06dac5e606df5d43ea8334eb).
The [installer](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/ipc-handlers.ts)
uses `tarball/HEAD`; the
[setup launcher](https://github.com/lightningpixel/modly/blob/2adc5fce1be39d7b06dac5e606df5d43ea8334eb/electron/main/setup-launcher.ts)
can rewrite ROCm Torch arguments. Its accelerator/gfx payload and shared-weight
contract are used here without changes to the host repository.
