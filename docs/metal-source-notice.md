# Metal compatibility sources and limits

This experimental adapter runs the extension's existing Pixal3D Python model
and original safetensors. It retains the September upstream multiview classes,
projection/fusion algorithm, weight groups, and the complete UV/PBR export.
No GGUF, MLX, new model, quantization, or material recoloring is introduced.

## Audited sources

- Current extension MV wheel: `wheels/mv/pixal3d_core-0.1.0+modly-py3-none-any.whl`.
  The MV overlay derives from
  [TencentARC/Pixal3D f7cf384](https://github.com/TencentARC/Pixal3D/tree/f7cf38429b0bd264f1995f0f8743a88b1c728b94).
- Native Metal dependencies and compatibility reference:
  [pawel-mazurkiewicz/Pixal3D-mac 0be9e69](https://github.com/pawel-mazurkiewicz/Pixal3D-mac/tree/0be9e69a729432323dfb60a418801e5e9e7a1437).
  Setup builds its exact `extern/mtlmesh`, `extern/mtlgemm`, `extern/mtlbvh`,
  `extern/mtldiffrast`, and `extern/o_voxel` sources. Those sources include
  fixes absent from some independently published upstream packages.
- `pixal3d_extension/metal_fdg.py` is the donor's
  `pixal3d/utils/mesh_extract.py`, copied with its algorithm intact and an
  attribution header. This is the original FDG quad selection/triangulation
  algorithm, with CUDA coordinate-hash lookups expressed as a Python map.
  Source lineage: Pixal3D (Tencent), TRELLIS.2 (Microsoft), and the Apple Silicon
  adaptation by Pawel Mazurkiewicz / Pedro Augusto.

The seven current-core files patched by `metal_backend.py` have pinned input
SHA-256 hashes. Setup refuses a different source tree before writing changes.
The patch changes device handling, FDG lookup dispatch, segment reductions,
and the sparse attention kernel implementation. It does not import the older
single-view-only Mac core over the multiview core. Installed output hashes are
checked again before inference. Native package licenses remain in their pinned
source/build directories; the wrapper does not change those licenses.

## Operation choices

Sparse attention processes each real sequence separately, with fp32
matrix multiplication/softmax and bounded query tiles. Every query attends to
all of that sequence's keys. This avoids padding interactions and retains
the operation while controlling the score tensor's peak size. Image-encoder
dense attention keeps PyTorch SDPA. NAF uses the shared portable neighborhood
attention adapter; NAF is not removed or replaced by an image resizer.

Mesh cleaning, hole filling, remeshing, UV unwrapping, BVH projection and texture
baking remain enabled. Metal-native O-Voxel export intentionally uses CPU
buffers accessible through Apple Silicon unified memory. Its output retains
base color, metallic, roughness and alpha. Missing Metal rasterizer/mesh/BVH/
sparse-sampling dependencies fail with a Repair diagnostic; they do not select
the donor's optional CPU fallback or geometry-only export. Cosmetic saturation
and metallic overrides from the donor's diagnostic CLI are not included.
The wrapper also restores the original exporter's `OPAQUE` alpha mode and
`doubleSided = not remesh` policy; the donor's automatic BLEND/double-sided
material behavior is not used.

CPU numerical checks cover attention, segment reductions, FDG placement and
diagonal selection. Pinned-core patch tests cover both SV and MV classes.
These are not a claim that macOS inference has been run: native compilation,
MPS execution, model output parity, memory use, and PBR viewer inspection need
qualification on an Apple Silicon Mac for each Python ABI. No Intel Mac or AMD
Mac support is declared. FDG CPU coordinate maps and PBR export can still need
substantial system memory on large meshes.

## Included MIT notices

MIT License

Copyright (c) 2026 Tencent.

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
