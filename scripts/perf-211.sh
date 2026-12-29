#!/usr/bin/env bash
# #211 evidence: (1) HIP gate through engine-registered
# hooks, failing on any SKIPPED line; (2) warm pop-cost bench; (3) decode and
# prefill A/B, origin/main vs this tree, cold and warm, ABBA (perf-205.sh legs
# base/new-d2 and base/new-pf). Output under $PERF_OUT (default .ab-work/perf-211).
# usage: scripts/perf-211.sh   (env: PERF_REPS, GOLEM_AB_TOKENS, SKIP_HIP=1, SKIP_AB=1)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${PERF_OUT:-$PWD/.ab-work/perf-211}"
mkdir -p "$OUT"
eval "$(scripts/golem-toml-model.py)"

if [[ ${SKIP_HIP:-0} != 1 ]]; then
  echo "== HIP gate"
  scripts/build-substrate.sh
  rc=0
  cargo nextest run -p golem-engine --features hip-tests --no-fail-fast 2>&1 | tee "$OUT/hip.log" || rc=1
  if rg -q SKIPPED "$OUT/hip.log"; then echo "FATAL: SKIPPED lines in HIP logs"; exit 1; fi
  (( rc == 0 )) || { echo "FATAL: HIP gate failed"; exit 1; }
fi

echo "== pop-cost bench (warm, 3 runs)"
for i in 1 2 3; do
  cargo test -p golem-store --release --lib \
    pop_cost_with_one_replica_degraded -- --nocapture 2>&1 | rg "ns/pop|test result"
done | tee "$OUT/pop-bench.log"

if [[ ${SKIP_AB:-0} != 1 ]]; then
  echo "== decode/prefill A/B"
  # A second process on the model skews the numbers, and the pool needs the RAM.
  if fuser "${GOLEM_MODEL%-00001-of-*}"*.gguf 2>/dev/null; then
    echo "FATAL: another process maps the model (stop golem serve/run first)"; exit 2
  fi
  PERF_OUT="$OUT/ab" PERF_LEGS='^(base|new)-(d2|pf)$' scripts/perf-205.sh
  ! rg -q 'failed legs' "$OUT/ab/summary.md" || { echo "FATAL: A/B legs failed, see $OUT/ab/summary.md"; exit 1; }
fi
echo "== done: $OUT"
