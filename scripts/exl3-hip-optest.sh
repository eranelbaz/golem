#!/usr/bin/env bash
# Builds test-backend-ops for HIP and runs every MUL_MAT_HAD case on the GPU.
# The tool leaves unsupported cases out of its totals, so the count is checked here.
set -euo pipefail
cd "$(dirname "$0")/.."
EXPECTED=594
TARGET="${GOLEM_LLAMA_SYS_AMDGPU_TARGET:-gfx1100}"
BUILD="target/exl3-hip-optest"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake -S vendor/llama.cpp -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF -DGGML_CPU_REPACK=OFF \
  -DGGML_HIP=ON -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DAMDGPU_TARGETS="$TARGET" -DCMAKE_HIP_ARCHITECTURES="$TARGET"
cmake --build "$BUILD" -j "$(nproc)" --target test-backend-ops test-exl3-golden
LOG="$BUILD/mul-mat-had.log"
timeout 900 "$BUILD/bin/test-backend-ops" test -b ROCm0 -o MUL_MAT_HAD >"$LOG" 2>&1 || true
plain=$(sed 's/\x1b\[[0-9;]*m//g' "$LOG")
ok=$(rg -c '^\s*MUL_MAT_HAD\(.*: OK' <<<"$plain" || true)
if [[ "${ok:-0}" != "$EXPECTED" ]] || rg -q 'not supported|SKIPPED|FAIL' <<<"$plain"; then
  rg 'FAIL|ERR' <<<"$plain" | head -20 >&2 || true
  echo "exl3-hip-optest: ok=${ok:-0} expected=$EXPECTED, log: $LOG" >&2
  exit 1
fi
echo "exl3-hip-optest: ok=$ok"
timeout 300 "$BUILD/bin/test-exl3-golden" vendor/llama.cpp/tests/exl3-golden
