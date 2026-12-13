#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODELS="${BASALAMA_MODELS:-qwen4exp}"
CUDA_ARCH="${BASALAMA_CUDA_ARCH:-120}"
JOBS="${BASALAMA_JOBS:-$(nproc 2>/dev/null || echo 8)}"
BUILD_DIR="build/${MODELS}-release"

if [[ "${1:-}" == "all" ]]; then
  MODELS="all"
  BUILD_DIR="build/all-release"
fi

cmake -S . -B "${BUILD_DIR}" -G Ninja \
  -DBASALT_MODELS="${MODELS}" \
  -DBUILD_TESTING=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"

cmake --build "${BUILD_DIR}" --target basalt basalt-probe basalt-bench basalt-vision -j "${JOBS}"
echo "[OK] Build complete. Binaries are in bin/"
ls -la bin/
