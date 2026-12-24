#!/usr/bin/env bash
# Community benchmark: one cold leg + one warm leg via scripts/ab-bench.sh,
# then a RESULTS.md-ready row (GPU | VRAM | RAM | SSD | Quant | Model | Ctx | TTFT | tok/s).
# Usage: GOLEM_MODEL=<shard1> benchmarks/bench.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
AB="$REPO/scripts/ab-bench.sh"
WORK="${GOLEM_AB_WORK:-$REPO/.ab-work}"

[[ -x $AB ]] || { echo "FATAL: $AB missing or not executable" >&2; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 && echo "note: golem v1 targets AMD GPUs" >&2 || true
# The AMD card with the most VRAM, so an iGPU is never reported.
card() {
  local d best='' max=0 b
  for d in /sys/class/drm/card[0-9]*/device; do
    [[ -r $d/mem_info_vram_total && $(<"$d/vendor") == *1002 ]] || continue
    b=$(<"$d/mem_info_vram_total")
    (( b > max )) && { max=$b; best=$d; }
  done
  echo "$best"
}
gpu() {
  local d slot
  d=$(card)
  [[ -n $d ]] || { echo amd-gpu; return; }
  slot=$(basename "$(readlink -f "$d")")
  if command -v lspci >/dev/null 2>&1; then
    lspci -s "$slot" -m | awk -F'"' '{print $6}'
  else
    echo amdgpu
  fi
}
vram() {
  local d
  d=$(card)
  [[ -n $d ]] || { echo '?'; return; }
  awk '{ printf "%.0f GiB", $1/1073741824 }' "$d/mem_info_vram_total"
}

export GOLEM_AB_CTX="${GOLEM_AB_CTX:-32768}"
export GOLEM_MODEL="${GOLEM_MODEL:-$HOME/models/glm-5.3-flash-ud-q4k-xl/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf}"
[[ -f $GOLEM_MODEL ]] || { echo "FATAL: GOLEM_MODEL not a shard: $GOLEM_MODEL" >&2; exit 1; }
GOLEM_AB_WORK="$WORK" "$AB" cold cold
GOLEM_AB_WORK="$WORK" "$AB" warm warm

# Prefill: time to first token of one long prompt (~4k tokens, the same
# shape `golem optimize` measures).
words=(the lighthouse keeper counts waves)
long="Summarize:"
for ((i = 0; i < 3000; i++)); do long+=" ${words[i % 5]}"; done
for t in cold warm; do
  GOLEM_AB_WORK="$WORK" GOLEM_AB_PROMPT="$long" GOLEM_AB_TOKENS=1 "$AB" "prefill-$t" "$t"
done
ttft() {
  awk -F'ttft_ms=' '/golem: ttft_ms=/ {printf "%.1f s", $2/1000; f=1} END {if (!f) exit 1}' "$WORK/$1/stderr.txt" \
    || { echo "FATAL: no ttft_ms in $WORK/$1/stderr.txt (rebuild golem)" >&2; return 1; }
}
cold_ttft=$(ttft prefill-cold)
warm_ttft=$(ttft prefill-warm)
model=$(basename "$GOLEM_MODEL" .gguf)
model=${model%-00001-of-*}

# Decode tok/s from a leg's timing.csv: tok/s = tokens ÷ Σwall_ms × 1000.
# Data rows only (skip the # header/trailer lines). Cold and warm printed
# in the BENCHMARKS.md cold/warm order.
toks() { awk -F, '!/^#/ && NR>2 && $2!="" {t+=$2; w+=$3} END {if (w>0) printf "%.2f", t/(w/1000)}' "$1/timing.csv"; }
echo
echo "Row for BENCHMARKS.md:"
echo "| $(gpu) | $(vram) | $(awk '/MemTotal/{printf "%.0f GiB", $2/1048576}' /proc/meminfo) | ${GOLEM_SSD:-<ssd>} | $model | $GOLEM_AB_CTX | $cold_ttft / $warm_ttft | $(toks "$WORK/cold") / $(toks "$WORK/warm") |"
echo "Leg output: $WORK/{cold,warm,prefill-cold,prefill-warm} (stdout/stderr/timing.csv)"
