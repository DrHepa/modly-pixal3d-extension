# Windows DA3 Auto preview — opt-in test only

This branch is for volunteers testing **Multi-Image to 3D → Auto** on Windows
x64 with an NVIDIA **SM86 (Ampere)** or **SM89 (Ada)** GPU. It is not a supported
release. The published 0.7.6 behavior, ordinary Install/Repair, Declared Roles,
SAM3 Scene Prep and WorldSculpt are unchanged. The full Scene Prep SM120 gate
remains unchanged. The preview does not install or import the SAM3 source wheel.

## 1. Prepare a separate test installation

- Use the official Windows Modly **0.5.0** build with its bundled **CPython
  3.11.9** in an isolated test profile (for example, a separate Windows user
  account or a Windows test VM with GPU access). Point its initial data-directory
  setup to a **new** storage root, not your working Modly storage. Verify
  **Settings → Storage**: extensions, models, workspace
  and dependencies must belong to this test profile. Do not copy, move or link
  working venvs or point the test profile at your working extension directory.
  If you cannot isolate the test from your normal install, stop here.
- Close the test instance. Check out the `feat/windows-da3-ampere-ada-preview`
  branch into a **real** `pixal3d` folder directly under the test profile's
  Extensions directory. For an empty destination, adapt this example:

  ```powershell
  $testExtensions = 'C:\Modly-DA3-Test\extensions' # use your test Extensions path
  git clone --single-branch --branch feat/windows-da3-ampere-ada-preview https://github.com/DrHepa/modly-pixal3d-extension.git (Join-Path $testExtensions 'pixal3d')
  ```

  Without Git, download the **branch's** ZIP and extract its contents so that
  `pixal3d\manifest.json` and `pixal3d\setup.py` are directly in that folder.
  The GitHub URL installer fetches the default branch, and Modly's local-folder
  installer creates a junction. Neither is suitable for this preview. Do not
  replace any existing Pixal3D folder or bypass path checks.
- Start the **test** Modly profile normally, without the preview flag, and use
  its Pixal3D **Repair** action once to create the stable primary venv **in the
  test checkout**. Do not use Update/Install from GitHub on this checkout. Only
  proceed after this preparation succeeds. The volunteer test uses the stock
  primary **CPython 3.11.9** and Torch `2.6.0+cu124`; do not swap the primary
  interpreter for Python 3.12. The preview provisions its own **CPython 3.12**
  separately. Use only the test profile's existing managed model files, or let
  its **Models** UI obtain the required groups if you choose to. The preview
  does not download, move or duplicate weights. If setting up a test profile or
  obtaining the models is impractical, let us know instead of modifying your
  working install.

## 2. Provision and run the preview

From the test `pixal3d` folder in PowerShell, with the test instance stopped:

```powershell
$env:MODLY_PIXAL3D_WINDOWS_DA3_CANDIDATE = '1'
.\venv\Scripts\python.exe .\setup.py --repair-da3-candidate --json
```

This explicit command prepares `.da3-candidate`; it does not change the primary
venv or the regular `venv-scene-prep`. Its CUDA probe requires actual **device 0**
with SM86/SM89 and driver-reported CUDA capability **12.8 or newer**. The private
pinned CP312/cu128 dependencies can be a large download. A second request only
validates an existing candidate profile. If it is incomplete or invalid, stop
and share the first error; the candidate does not repair or delete it in place.

A successful command reports `candidate_probe_passed: true`,
`status: experimental-da3-probe-passed` in the runtime receipt, and
`gpu_kernels: SDPA_PASS`. This establishes DA3 imports and synchronized CUDA
attention, **not** DA3 inference. Start the test Modly application from the same
PowerShell session (as the same isolated Windows user) so the worker inherits
its process-local flag. For example, replace the path with the executable of
your test installation:

```powershell
& 'C:\path\to\test\Modly.exe'
```

In **Multi-Image to 3D**, try two distinct, overlapping views of the same static
object at matching dimensions, **Auto**, **1024**, and **Low VRAM**. Confirm that
actual DA3 camera calibration completes and that the resulting GLB is non-empty
and visually usable. Three/four views have additional coverage gates: estimated
azimuth at least 90° from primary for one view and at least 8° between each pair.
An 8 GB GPU's full MV inference fit is not established.

DA3 validation and camera estimation use local packages and weights. The
ordinary MV NAF checkpoint handling remains unchanged and may fetch its
checkpoint if missing. For an offline test, verify the local NAF checkpoint
and the test profile's managed models are already present.

## 3. Report and roll back

Report your GPU, Windows and Modly versions, NVIDIA driver, branch commit
(`git rev-parse --short HEAD` if using Git), provisioning result, whether Auto
estimated cameras, and whether a usable GLB was produced. On failure, include
the first error and which step stopped; with the first CPU checks passing, we
still need real Windows GPU results for **both SM86 and SM89**. Redact personal
paths and credentials from logs. A probe pass alone is not a generation pass.

To disable the preview, close the test instance, run
`Remove-Item Env:MODLY_PIXAL3D_WINDOWS_DA3_CANDIDATE`, and restart it normally.
This only clears the flag from the current PowerShell session. The separate
candidate folder can remain in place. Do not change your normal Modly profile
or touch the stable extension to roll back.
