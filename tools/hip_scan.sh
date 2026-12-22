#!/usr/bin/env bash
# tools/hip_scan.sh [out-dir] - which kernels of the Qwen4 engine compile for gfx906 (device code down to the assembler, no GPU used).
# Prints the counts, then one line per file; the compiler's messages are kept in out-dir.
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT=${1:-build-hip-scan} HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
mkdir -p "$OUT"
one() {
  local log="$OUT/${1//\//_}.log"
  if timeout 120 "$HIPCC" -x hip --offload-arch=gfx906 -std=c++20 -O1 -c -o /dev/null --cuda-device-only -ferror-limit=0 -w \
      -DOCML_BASIC_ROUNDED_OPERATIONS -Iinclude/basalt/hip_compat -include cuda_runtime.h -Iinclude -Isrc -I. "$1" > "$log" 2>&1
  then echo "ok $1"; else echo "no $1 $(grep -m1 -o 'error: .*' "$log" || echo 'timeout')"; fi
}
export -f one
find src/models/qwen4exp src/kernels/cuda src/prefill src/core -name '*.cu' |
  xargs -P "${JOBS:-$(nproc)}" -I{} bash -c 'one {}' | sort > "$OUT/summary.txt"
echo "compile: $(grep -c '^ok' "$OUT/summary.txt") of $(wc -l < "$OUT/summary.txt")"
cat "$OUT/summary.txt"
