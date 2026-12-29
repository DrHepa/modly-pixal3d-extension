#!/usr/bin/env bash
set -euo pipefail

python_tag="${WHEELHOUSE_PYTHON_TAG:-cp312}"
case "${python_tag}" in
  cp311|cp312) ;;
  *) echo "Unsupported build Python ABI: ${python_tag}; expected cp311 or cp312." >&2; exit 1 ;;
esac
lane="linux-x64-${python_tag}-cuda124"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
build_root="${WHEELHOUSE_BUILD_ROOT:-${repo_root}/build/wheelhouse/${lane}}"
work_dir="${build_root}/work"
wheelhouse_dir="${build_root}/wheelhouse"
dist_dir="${build_root}/dist/wheelhouse"
archive_path="${dist_dir}/pixal3d-wheelhouse-v0.1.0-${lane}.zip"
# CP311 and CP312 build from the same immutable native source revisions.
source_env_file="${WHEELHOUSE_NATIVE_SOURCES_ENV:-${repo_root}/tools/wheelhouse/native-sources.linux-x64-cp312-cuda124.env}"

pure_wheels=(
  "pixal3d_core-0.1.0+modly-py3-none-any.whl"
  "pipeline-1.0.0+modly-py3-none-any.whl"
  "moge-2.0.0+modly-py3-none-any.whl"
  "naf-0.1.0+modly-py3-none-any.whl"
  "utils3d-1.3+modly.headless-py3-none-any.whl"
)

native_packages=(
  "o_voxel"
  "cumesh"
  "flex_gemm"
  "nvdiffrast"
  "nvdiffrec_render"
)

optional_native_packages=(
  "natten"
)

declare -A source_dir_vars=(
  ["natten"]="NATTEN_SOURCE_DIR"
  ["o_voxel"]="O_VOXEL_SOURCE_DIR"
  ["cumesh"]="CUMESH_SOURCE_DIR"
  ["flex_gemm"]="FLEX_GEMM_SOURCE_DIR"
  ["nvdiffrast"]="NVDIFFRAST_SOURCE_DIR"
  ["nvdiffrec_render"]="NVDIFFREC_RENDER_SOURCE_DIR"
)

declare -A default_source_dirs=(
  ["natten"]="${repo_root}/sources/natten"
  ["o_voxel"]="${repo_root}/sources/o_voxel"
  ["cumesh"]="${repo_root}/sources/cumesh"
  ["flex_gemm"]="${repo_root}/sources/flex_gemm"
  ["nvdiffrast"]="${repo_root}/sources/nvdiffrast"
  ["nvdiffrec_render"]="${repo_root}/sources/nvdiffrec_render"
)

declare -A source_ref_vars=(
  ["natten"]="NATTEN_SOURCE_REF"
  ["o_voxel"]="O_VOXEL_SOURCE_REF"
  ["cumesh"]="CUMESH_SOURCE_REF"
  ["flex_gemm"]="FLEX_GEMM_SOURCE_REF"
  ["nvdiffrast"]="NVDIFFRAST_SOURCE_REF"
  ["nvdiffrec_render"]="NVDIFFREC_RENDER_SOURCE_REF"
)

declare -A source_url_vars=(
  ["natten"]="NATTEN_SOURCE_URL"
  ["o_voxel"]="O_VOXEL_SOURCE_URL"
  ["cumesh"]="CUMESH_SOURCE_URL"
  ["flex_gemm"]="FLEX_GEMM_SOURCE_URL"
  ["nvdiffrast"]="NVDIFFRAST_SOURCE_URL"
  ["nvdiffrec_render"]="NVDIFFREC_RENDER_SOURCE_URL"
)

declare -A source_subdir_vars=(
  ["natten"]="NATTEN_SOURCE_SUBDIR"
  ["o_voxel"]="O_VOXEL_SOURCE_SUBDIR"
  ["cumesh"]="CUMESH_SOURCE_SUBDIR"
  ["flex_gemm"]="FLEX_GEMM_SOURCE_SUBDIR"
  ["nvdiffrast"]="NVDIFFRAST_SOURCE_SUBDIR"
  ["nvdiffrec_render"]="NVDIFFREC_RENDER_SOURCE_SUBDIR"
)

declare -A wheel_globs=(
  ["natten"]="natten-*-${python_tag}-${python_tag}-linux_x86_64.whl"
  ["o_voxel"]="o_voxel-*-${python_tag}-${python_tag}-linux_x86_64.whl"
  ["cumesh"]="cumesh-*-${python_tag}-${python_tag}-linux_x86_64.whl"
  ["flex_gemm"]="flex_gemm-*-${python_tag}-${python_tag}-linux_x86_64.whl"
  ["nvdiffrast"]="nvdiffrast-*-${python_tag}-${python_tag}-linux_x86_64.whl"
  ["nvdiffrec_render"]="nvdiffrec_render-*-${python_tag}-${python_tag}-linux_x86_64.whl"
)

fail_no_placeholder() {
  echo "$1" >&2
  echo "No placeholder wheelhouse archive will be created." >&2
  exit 1
}

load_native_sources_env() {
  if [[ -f "${source_env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${source_env_file}"
    set +a
  fi
}

setup_directories() {
  rm -rf "${work_dir}" "${wheelhouse_dir}" "${dist_dir}"
  mkdir -p "${work_dir}" "${wheelhouse_dir}" "${dist_dir}"
}

verify_build_prerequisites() {
  if ! command -v nvcc >/dev/null 2>&1; then
    fail_no_placeholder "CUDA 12.4 toolchain is unavailable; cannot build ${lane}."
  fi

  if ! nvcc --version | grep -Eq 'release 12\.4|V12\.4'; then
    fail_no_placeholder "CUDA 12.4 toolchain is required for ${lane}; detected nvcc is not 12.4."
  fi

  local detected_python_tag
  detected_python_tag="$(python3 - <<'PY'
import sys
print(f'cp{sys.version_info.major}{sys.version_info.minor}')
PY
)"
  if [[ "${detected_python_tag}" != "${python_tag}" ]]; then
    fail_no_placeholder "Python ${python_tag} is required for ${lane}; detected ${detected_python_tag}."
  fi
}

configure_cuda_build_archs() {
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0}"
  # NATTEN uses its own semicolon-separated arch variable and builds a
  # py3-none-any wheel on GPU-less CI runners unless this is set. Keep its
  # CI default narrow: building NATTEN for every runtime arch can consume the
  # full hosted-runner timeout before any other native package is attempted.
  export NATTEN_CUDA_ARCH="${NATTEN_CUDA_ARCH:-${WHEELHOUSE_NATTEN_CUDA_ARCH:-8.9}}"
  export WHEELHOUSE_NATIVE_BUILD_TIMEOUT="${WHEELHOUSE_NATIVE_BUILD_TIMEOUT:-60m}"
  echo "Using TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}" >&2
  echo "Using NATTEN_CUDA_ARCH=${NATTEN_CUDA_ARCH}" >&2
  echo "Using WHEELHOUSE_NATIVE_BUILD_TIMEOUT=${WHEELHOUSE_NATIVE_BUILD_TIMEOUT}" >&2
}

install_build_prerequisites() {
  if [[ "${WHEELHOUSE_SKIP_PREREQ_INSTALL:-0}" == "1" ]]; then
    echo "Skipping Python build prerequisite installation because WHEELHOUSE_SKIP_PREREQ_INSTALL=1." >&2
    return 0
  fi

  python3 -m pip install --upgrade pip setuptools wheel build ninja cmake packaging
  python3 -m pip install --index-url https://download.pytorch.org/whl/cu124 "${WHEELHOUSE_TORCH_SPEC:-torch==2.6.0+cu124}"
}

copy_pure_wheels() {
  local wheel
  for wheel in "${pure_wheels[@]}"; do
    local source="${repo_root}/wheels/${wheel}"
    if [[ ! -f "${source}" ]]; then
      fail_no_placeholder "Required pure wheel is missing: wheels/${wheel}"
    fi
    cp "${source}" "${wheelhouse_dir}/${wheel}"
  done
}

env_value() {
  local name="$1"
  printf '%s' "${!name:-}"
}

source_dir_for_package() {
  local package="$1"
  local var_name="${source_dir_vars[${package}]}"
  local configured
  configured="$(env_value "${var_name}")"
  if [[ -n "${configured}" ]]; then
    printf '%s' "${configured}"
  else
    printf '%s' "${default_source_dirs[${package}]}"
  fi
}

maybe_fetch_source_ref() {
  local package="$1"
  local source_dir="$2"
  local ref_var="${source_ref_vars[${package}]}"
  local url_var="${source_url_vars[${package}]}"
  local source_ref source_url
  source_ref="$(env_value "${ref_var}")"
  source_url="$(env_value "${url_var}")"

  if [[ -d "${source_dir}" ]]; then
    return 0
  fi

  if [[ -n "${source_ref}" || -n "${source_url}" ]]; then
    if [[ "${WHEELHOUSE_ALLOW_SOURCE_FETCH:-0}" != "1" ]]; then
      echo "${package}: source ref/url was provided but ${source_dir} is absent; set WHEELHOUSE_ALLOW_SOURCE_FETCH=1 to fetch explicitly." >&2
      return 1
    fi
    if [[ -z "${source_url}" || -z "${source_ref}" ]]; then
      echo "${package}: both ${url_var} and ${ref_var} are required for explicit source fetching." >&2
      return 1
    fi
    git clone --recurse-submodules "${source_url}" "${source_dir}" >&2
    git -C "${source_dir}" checkout "${source_ref}" >&2
    git -C "${source_dir}" submodule update --init --recursive >&2
    return 0
  fi

  return 1
}

build_dir_for_package() {
  local package="$1"
  local source_dir="$2"
  local subdir_var="${source_subdir_vars[${package}]}"
  local source_subdir
  source_subdir="$(env_value "${subdir_var}")"
  if [[ -n "${source_subdir}" ]]; then
    printf '%s' "${source_dir}/${source_subdir}"
  else
    printf '%s' "${source_dir}"
  fi
}

build_native_wheel() {
  local package="$1"
  local source_dir
  source_dir="$(source_dir_for_package "${package}")"

  if ! maybe_fetch_source_ref "${package}" "${source_dir}"; then
    printf 'missing_source\n'
    return 0
  fi

  local build_dir
  build_dir="$(build_dir_for_package "${package}" "${source_dir}")"

  if [[ ! -f "${build_dir}/pyproject.toml" && ! -f "${build_dir}/setup.py" ]]; then
    echo "${package}: ${build_dir} does not contain pyproject.toml or setup.py." >&2
    printf 'invalid_source\n'
    return 0
  fi

  echo "Building ${package} from ${build_dir} with timeout ${WHEELHOUSE_NATIVE_BUILD_TIMEOUT}" >&2
  if timeout "${WHEELHOUSE_NATIVE_BUILD_TIMEOUT}" python3 -m pip wheel "${build_dir}" --no-deps --no-build-isolation --wheel-dir "${wheelhouse_dir}" >&2; then
    :
  else
    local exit_code=$?
    if [[ "${exit_code}" == "124" ]]; then
      echo "${package}: native wheel build exceeded ${WHEELHOUSE_NATIVE_BUILD_TIMEOUT}." >&2
    fi
    printf 'build_failed\n'
    return 0
  fi

  local glob="${wheel_globs[${package}]}"
  shopt -s nullglob
  local matches=("${wheelhouse_dir}"/${glob})
  shopt -u nullglob
  if (( ${#matches[@]} == 0 )); then
    echo "${package}: build completed but no expected ${python_tag} linux_x86_64 wheel matched ${glob}." >&2
    printf 'build_failed\n'
    return 0
  fi
  printf 'built\n'
}

build_native_wheels() {
  local missing=()
  local invalid=()
  local failed=()
  local package
  for package in "${native_packages[@]}"; do
    local status
    status="$(build_native_wheel "${package}")"
    case "${status}" in
      built)
        ;;
      missing_source)
        missing+=("${package}=$(source_dir_for_package "${package}")")
        ;;
      invalid_source)
        invalid+=("${package}=$(build_dir_for_package "${package}" "$(source_dir_for_package "${package}")")")
        ;;
      build_failed)
        failed+=("${package}=$(build_dir_for_package "${package}" "$(source_dir_for_package "${package}")")")
        ;;
      *)
        failed+=("${package}=unexpected status ${status}")
        ;;
    esac
  done

  if (( ${#missing[@]} > 0 || ${#invalid[@]} > 0 || ${#failed[@]} > 0 )); then
    if (( ${#missing[@]} > 0 )); then
      echo "Missing native source directories for ${lane}:" >&2
      printf '  - %s\n' "${missing[@]}" >&2
    fi
    if (( ${#invalid[@]} > 0 )); then
      echo "Invalid native source directories for ${lane}:" >&2
      printf '  - %s\n' "${invalid[@]}" >&2
    fi
    if (( ${#failed[@]} > 0 )); then
      echo "Failed native wheel builds for ${lane}:" >&2
      printf '  - %s\n' "${failed[@]}" >&2
    fi
    echo "Provide package source directories via *_SOURCE_DIR or explicit *_SOURCE_URL + *_SOURCE_REF with WHEELHOUSE_ALLOW_SOURCE_FETCH=1." >&2
    echo "Base Pixal3D native wheels are required for: ${native_packages[*]}." >&2
    echo "NATTEN/libnatten is not required for the base wheelhouse; strict NAF must be enabled only when natten.HAS_LIBNATTEN is True." >&2
    echo "Pure wheels were copied from wheels/: ${pure_wheels[*]}." >&2
    echo "No placeholder wheelhouse archive will be created." >&2
    exit 1
  fi
}

build_optional_native_wheels() {
  if [[ "${WHEELHOUSE_BUILD_STRICT_NATTEN:-0}" != "1" ]]; then
    echo "Skipping optional NATTEN/libnatten build for ${lane}; base wheelhouse will use NAF fallback unless natten.HAS_LIBNATTEN is provided separately." >&2
    return 0
  fi

  local package status
  for package in "${optional_native_packages[@]}"; do
    status="$(build_native_wheel "${package}")"
    if [[ "${status}" != "built" ]]; then
      echo "Optional ${package} wheel was not built (${status}); continuing with base wheelhouse fallback policy." >&2
    fi
  done
}

finalize_wheelhouse_archive() {
  local package
  for package in "${native_packages[@]}"; do
    shopt -s nullglob
    local matches=("${wheelhouse_dir}"/${wheel_globs[${package}]})
    shopt -u nullglob
    if (( ${#matches[@]} == 0 )); then
      fail_no_placeholder "Cannot finalize ${lane}; missing native wheel for ${package}."
    fi
  done

  (cd "${build_root}" && python3 - <<PY
from pathlib import Path
import zipfile
archive = Path(${archive_path@Q})
wheelhouse = Path(${wheelhouse_dir@Q})
archive.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for wheel in sorted(wheelhouse.glob('*.whl')):
        zf.write(wheel, Path('wheelhouse') / wheel.name)
PY
  )
  sha256sum "${archive_path}" > "${archive_path}.sha256"
}

main() {
  load_native_sources_env
  setup_directories
  verify_build_prerequisites
  configure_cuda_build_archs
  install_build_prerequisites
  copy_pure_wheels
  build_optional_native_wheels
  build_native_wheels
  finalize_wheelhouse_archive
  echo "Built ${archive_path}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi

