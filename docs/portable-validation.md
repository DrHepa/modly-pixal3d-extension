# Portable branch validation evidence

Branch: `test/mps-rocm-sv-mv`, extension version `0.7.7`.
Base extension commit: `2e2d8e899366063ee19b1b62fdd78dcc6f8a3051`.

## Completed local checks

The following tests ran in separate processes with real CPython interpreters.
The Python 3.11 environment used Torch `2.12.0+cpu`; Python 3.12 used Torch
`2.15.0+cpu`. These are numerical/reference and installer-contract tests, not
emulated MPS or ROCm GPU runs. The branch CI pins Torch `2.12.0+cpu` for both
Python versions.

| Test file | Python 3.11 | Python 3.12 | Evidence covered |
| --- | --- | --- | --- |
| `test_portable_natten.py` | 12 passed | 12 passed | Shifted border windows, dilation, asymmetric Q/K/V widths, bounded chunks and the actual packaged NAF CrossAttention |
| `test_metal_backend.py` | 9 passed | 9 passed | Guarded current-core patches, sparse attention/segment operations, FDG and export adaptation including material policy |
| `test_portable_runtime.py` | 8 passed | 8 passed | Backend selection/readiness and real embedded PBR GLB validation |
| `test_portable_setup.py` | 17 passed | 17 passed | Four profiles, source custody, ABI isolation, wheel metadata preservation, ROCm/HIP identities and per-device extras |
| **Total** | **46 passed** | **46 passed** | **92 test executions** |

Targeted existing regression checks also passed on Python 3.12:

| Test file | Result |
| --- | --- |
| `test_windows_cuda_lane.py` | 14 passed |
| `test_multiview_naf_import.py` | 4 passed |
| `test_single_view_naf.py` | 5 passed |
| `test_mv_calibration_diagnostics.py` | 13 passed |
| `test_multiview_images.py` | 16 passed |
| `test_blackwell_review_regressions.py` | 6 passed |
| `test_texture_override_concurrency.py` | 2 passed (pytest) |
| **Total** | **60 passed** |

Python 3.11/3.12 compile checks and `git diff --check` passed. A comparison with
the base manifest found changes only in `version` and `platforms`: node IDs,
parameters and shared weight groups are unchanged. This record covers the
targeted tests above, not a successful run of every legacy/environment-dependent
test in the repository.

Reproduce the portable tests with the selected interpreter:

```bash
python -m unittest discover -s test -p 'test_portable_natten.py' -v
python -m unittest discover -s test -p 'test_metal_backend.py' -v
python -m unittest discover -s test -p 'test_portable_runtime.py' -v
python -m unittest discover -s test -p 'test_portable_setup.py' -v
```

Separate processes avoid interference from legacy tests that substitute Torch
in `sys.modules`. The CI workflow contains the numerical test dependencies.

## Dependency resolution

The 93 shared Python requirements were resolved for each of these targets:

| Target | Resolution | Accelerator wheels |
| --- | --- | --- |
| macOS arm64, CPython 3.11 | Passed | Torch 2.12.0 / TorchVision 0.27.0 |
| macOS arm64, CPython 3.12 | Passed | Torch 2.12.0 / TorchVision 0.27.0 |
| Linux x64, CPython 3.11, gfx1030 | Passed | Torch 2.13.0+rocm10.0.0 / TorchVision 0.28.0+rocm10.0.0 |
| Linux x64, CPython 3.12, gfx1030 | Passed | Torch 2.13.0+rocm10.0.0 / TorchVision 0.28.0+rocm10.0.0 |

The AMD wheel contents were inspected to distinguish ROCm SDK `10.0.0` from
HIP `7.15.26333`. The Triton distribution is
`3.8.0+git4cff872c.rocm10.0.0`; its public Python `__version__` is `3.8.0`.
The Linux resolution used glibc 2.39. gfx1030 is the resolution example, not a
default architecture or a claim that every gfx target is supported by AMD.
The installer selects the user's actual target and fails if it cannot resolve
or execute that stack.

Dependency resolution verifies availability and metadata consistency. It does
not verify native compilation, driver compatibility or model execution.

## Outstanding hardware qualification

No Apple Silicon or AMD GPU was available in this workspace. The following
checks remain **NOT RUN** on every new backend/Python combination:

- Compilation and import of all native Metal/HIP dependencies.
- The installer's real GPU NAF/sparse-convolution/PBR capability probe.
- Full single-image generation and multiview generation with declared cameras.
- Full multiview generation with DA3 automatic cameras.
- Memory use, elapsed time, cancellation/unload behavior and CUDA output comparison.

Setup will not write a ready marker until its native probe passes on the target
machine. That probe includes a real remesh/UV/baked PBR export, validates its
embedded maps, checks their numerical values against the constant synthetic
input, and preserves the original opaque-material policy. A passing setup probe
still records full-model qualification as `NOT_RUN`.

Use the [installation and hardware test guide](portable-compatibility.md) to
complete these checks. Preserve the setup/probe/model logs, GPU identity,
resolved environment and generated GLBs with each hardware result.
