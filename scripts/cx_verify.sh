#!/usr/bin/env bash
# scripts/cx_verify.sh — One-command build + CTest verification gate for CUDAXceed and forks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/cx_verify.sh [OPTIONS] [BUILD_DIR] [ARCH_PACK] [CUDA_ARCH] [DFLASH2]

Options:
  --host-only        Configure and test CPU-only host build (-DVX_CUDA=OFF).
  --werror           Treat compiler warnings as errors (-DVX_WERROR=ON).
  -h, --help         Show this help message and exit.

Environment variables:
  CX_VERIFY_CUDA         ON | OFF | auto (default: auto; ON if nvcc is found else OFF)
  CX_VERIFY_WERROR       ON | OFF (default: OFF)
  CX_VERIFY_CTEST_JOBS   Optional parallel job count passed to ctest -j
EOF
}

CUDA_MODE="${CX_VERIFY_CUDA:-auto}"
WERROR_MODE="${CX_VERIFY_WERROR:-OFF}"
CTEST_JOBS="${CX_VERIFY_CTEST_JOBS:-}"

POSITIONAL=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --host-only)
      CUDA_MODE="OFF"
      shift
      ;;
    --werror)
      WERROR_MODE="ON"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [ "$#" -gt 0 ]; do
        POSITIONAL+=("$1")
        shift
      done
      ;;
    -*)
      echo "[cx_verify] ERROR: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

BUILD_DIR="build-verify"
ARCH_PACK=""
CUDA_ARCH="native"
DFLASH2="ON"
if [ "${#POSITIONAL[@]}" -ge 1 ] && [ -n "${POSITIONAL[0]}" ]; then
  BUILD_DIR="${POSITIONAL[0]}"
fi
if [ "${#POSITIONAL[@]}" -ge 2 ]; then
  ARCH_PACK="${POSITIONAL[1]}"
fi
if [ "${#POSITIONAL[@]}" -ge 3 ] && [ -n "${POSITIONAL[2]}" ]; then
  CUDA_ARCH="${POSITIONAL[2]}"
fi
if [ "${#POSITIONAL[@]}" -ge 4 ] && [ -n "${POSITIONAL[3]}" ]; then
  DFLASH2="${POSITIONAL[3]}"
fi

if [ "${CUDA_MODE}" != "OFF" ] && [ "${CUDA_MODE}" != "off" ] && [ "${CUDA_MODE}" != "0" ] && [ "${CUDA_MODE}" != "false" ] && [ "${CUDA_MODE}" != "FALSE" ]; then
  if ! command -v nvcc >/dev/null 2>&1; then
    for d in "${CUDA_HOME:+${CUDA_HOME}/bin}" "${CUDA_PATH:+${CUDA_PATH}/bin}" "${CUDAToolkit_ROOT:+${CUDAToolkit_ROOT}/bin}" /usr/local/cuda/bin; do
      [ -n "$d" ] && [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
    done
  fi
fi

case "${CUDA_MODE}" in
  ON|on|1|true|TRUE)
    VX_CUDA_VAL="ON"
    ;;
  OFF|off|0|false|FALSE)
    VX_CUDA_VAL="OFF"
    ;;
  auto|AUTO)
    if command -v nvcc >/dev/null 2>&1; then
      VX_CUDA_VAL="ON"
    else
      VX_CUDA_VAL="OFF"
    fi
    ;;
  *)
    echo "[cx_verify] ERROR: invalid CX_VERIFY_CUDA='${CUDA_MODE}' (expected ON, OFF, or auto)" >&2
    exit 1
    ;;
esac

case "${WERROR_MODE}" in
  ON|on|1|true|TRUE)
    VX_WERROR_VAL="ON"
    ;;
  OFF|off|0|false|FALSE)
    VX_WERROR_VAL="OFF"
    ;;
  *)
    echo "[cx_verify] ERROR: invalid CX_VERIFY_WERROR='${WERROR_MODE}' (expected ON or OFF)" >&2
    exit 1
    ;;
esac

if [[ -n "${CTEST_JOBS}" && ! "${CTEST_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[cx_verify] ERROR: invalid CX_VERIFY_CTEST_JOBS='${CTEST_JOBS}' (expected a positive integer)" >&2
  exit 1
fi

CMAKE_ARGS=(
  -S "${REPO_ROOT}"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DVX_CUDA="${VX_CUDA_VAL}"
  -DVX_WERROR="${VX_WERROR_VAL}"
  -DCX_ENABLE_DFLASH2="${DFLASH2}"
)
if [ "${VX_CUDA_VAL}" = "ON" ]; then
  CMAKE_ARGS+=(-DCX_CUDA_ARCH="${CUDA_ARCH}")
fi
if [ -n "${ARCH_PACK}" ]; then
  CMAKE_ARGS+=(-DCX_ARCH_PACK="${ARCH_PACK}")
fi
if [ ! -f "${BUILD_DIR}/CMakeCache.txt" ] && command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G "Ninja")
fi

echo "[cx_verify] Configuring build=${BUILD_DIR} cuda=${VX_CUDA_VAL} werror=${VX_WERROR_VAL} pack=${ARCH_PACK:-<fork-default>} arch=${CUDA_ARCH} dflash2=${DFLASH2}"
t0=$SECONDS
cmake "${CMAKE_ARGS[@]}"
echo "[cx_verify] Configure completed in $((SECONDS - t0))s"

echo "[cx_verify] Building..."
JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
t0=$SECONDS
cmake --build "${BUILD_DIR}" -j "${JOBS}"
echo "[cx_verify] Build completed in $((SECONDS - t0))s"

echo "[cx_verify] Running CTest suite..."
while IFS= read -r k; do
  [ -n "$k" ] && unset "$k"
done < <(compgen -v VX_ || true)

CTEST_ARGS=(--test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error)
if [ -n "${CTEST_JOBS}" ]; then
  CTEST_ARGS+=(-j "${CTEST_JOBS}")
fi
t0=$SECONDS
ctest "${CTEST_ARGS[@]}"
echo "[cx_verify] CTest completed in $((SECONDS - t0))s"

echo "[cx_verify] PASS (${BUILD_DIR})"
