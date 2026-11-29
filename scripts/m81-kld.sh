#!/usr/bin/env bash
# #227 evidence: quality (KLD, top-1) and decode tok/s of the weak-gate miss
# policies on GLM-5.3-Flash UD-IQ3_XXS over a fixed prompt set.
# Quality legs teacher-force the baseline's tokens and dump logits; timing
# legs force the same tokens without dumping and read decode time from the
# --timing-csv rows, forward then reverse order, after one discarded warmup.
# usage: scripts/m81-kld.sh   (env: M81_OUT (new dir), M81_THRESH="0.05 0.1 0.15",
#   M81_NPRED=256, M81_MODEL=<shard-1.gguf>, SKIP_BUILD=1)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${M81_OUT:-/tmp/m81/set}
THRESH=${M81_THRESH:-"0.05 0.1 0.15"}
NPRED=${M81_NPRED:-256}
M=${M81_MODEL:-$HOME/models/glm-5.3-flash-ud-iq3-xxs/UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf}
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && { echo "$OUT must be new or empty" >&2; exit 2; }
mkdir -p "$OUT"
[ "${SKIP_BUILD:-0}" = 1 ] || cargo build --release -p golem-cli -p xtask 2>&1 | tail -1
G=target/release/golem
X=target/release/xtask
PROMPTS=(
  "Explain how a B-tree differs from an LSM tree, with a short example of each."
  "Write a Python function that merges overlapping intervals, then explain its complexity."
  "A train leaves at 3pm going 60 km/h and another leaves at 4pm going 80 km/h on the same track. When does the second catch up? Show your reasoning step by step."
  "Write a short story about a lighthouse keeper who finds a message in a bottle."
)
COMMON=(--ctx 4096 --n-predict "$NPRED" --ignore-eos --ram-experts-gib 52 --device-cache-experts 8)
ARMS=(base)
for p in drop substitute; do for t in $THRESH; do ARMS+=("$p:$t"); done; done

leg() { # leg <dir> <prompt> <extra flags...>
  local d=$1 pr=$2; shift 2
  "$G" run "$M" "${COMMON[@]}" "$@" --prompt "$pr" >"$d.out" 2>"$d.err"
}
flags() { # flags <arm>
  case $1 in base) ;; *) echo --miss-policy "${1%%:*}" --miss-threshold "${1##*:}";; esac
}

echo "warmup (discarded)" >&2
leg "$OUT/warmup" "${PROMPTS[0]}" --timing-csv "$OUT/warmup.csv"

for i in "${!PROMPTS[@]}"; do
  pr=${PROMPTS[$i]}; mkdir -p "$OUT/p$i"
  echo "p$i quality" >&2
  leg "$OUT/p$i/base" "$pr" --kld-dump "$OUT/p$i/base.gkld"
  for a in "${ARMS[@]:1}"; do
    n=${a/:/-}
    # shellcheck disable=SC2046
    leg "$OUT/p$i/$n" "$pr" $(flags "$a") --kld-force "$OUT/p$i/base.gkld" --kld-dump "$OUT/p$i/$n.gkld"
    "$X" kld "$OUT/p$i/base.gkld" "$OUT/p$i/$n.gkld" >"$OUT/p$i/$n.kld" 2>&1 || true
  done
done

rev=("${ARMS[@]}"); mapfile -t rev < <(printf '%s\n' "${ARMS[@]}" | tac)
for pass in fwd rev; do
  order=("${ARMS[@]}"); [ $pass = rev ] && order=("${rev[@]}")
  for i in "${!PROMPTS[@]}"; do
    for a in "${order[@]}"; do
      n=${a/:/-}; echo "p$i time $pass $n" >&2
      force=(); [ "$a" = base ] || force=(--kld-force "$OUT/p$i/base.gkld")
      # shellcheck disable=SC2046
      leg "$OUT/p$i/t-$pass-$n" "${PROMPTS[$i]}" $(flags "$a") "${force[@]}" --timing-csv "$OUT/p$i/t-$pass-$n.csv"
    done
  done
done

python3 - "$OUT" "${#PROMPTS[@]}" "${ARMS[@]}" <<'PY' | tee "$OUT/summary.md"
import sys,re,statistics as st
out,n,arms=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
def tps(path):
    rows=[l.split(',') for l in open(path) if not l.startswith('#')][1:]
    rows=[r for r in rows if r[1].strip()=='1']
    rows=[r for r in rows if r[1].strip()=='1']
    ms=sum(float(r[2]) for r in rows); return len(rows)/ms*1000 if ms else float('nan')
def kld(path):
    m=re.search(r'mean KLD ([\d.]+) \| p99 KLD ([\d.]+) \| top-1 agreement ([\d.]+)%',open(path).read())
    return tuple(map(float,m.groups())) if m else None
def miss(path):
    m=re.search(r'miss_policy layers=\d+ replaced=(\d+)',open(path).read()); return int(m.group(1)) if m else 0
print("| arm | decode tok/s (fwd, rev; mean over prompts) | vs base | mean KLD | p99 KLD (max over prompts) | top-1 % | experts replaced (all prompts) |\n|---|---|---|---|---|---|---|")
base=None
for a in arms:
    nm=a.replace(':','-')
    t=[tps(f"{out}/p{i}/t-{p}-{nm}.csv") for i in range(n) for p in ("fwd","rev")]
    mt=st.mean(t); base=base or mt
    if a=="base": q=("-","-","-"); r="-"
    else:
        ks=[kld(f"{out}/p{i}/{nm}.kld") for i in range(n)]
        if None in ks: q=("n/a","n/a","n/a")
        else: q=(f"{st.mean(k[0] for k in ks):.4f}",f"{max(k[1] for k in ks):.3f}",f"{st.mean(k[2] for k in ks):.1f}")
        r=sum(miss(f"{out}/p{i}/{nm}.err") for i in range(n))
    print(f"| {a} | {mt:.2f} | {100*(mt/base-1):+.1f}% | {q[0]} | {q[1]} | {q[2]} | {r} |")
PY
