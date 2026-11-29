#!/usr/bin/env bash
# Real-model evidence run for Qwen3.6-35B-A3B (qwen35moe) through golem serve.
# Usage: scripts/check-qwen35moe.sh [model.gguf]   (env: PORT, CTX, RAM_GIB)
# Stop any other golem instance first (`golem ps` / `golem stop <id>`).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:-$HOME/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
PORT=${PORT:-8091}
CTX=${CTX:-16384}
RAM_GIB=${RAM_GIB:-20}
BIN=target/release/golem
URL=http://127.0.0.1:$PORT
LOG=$(mktemp /tmp/qwen35moe-serve.XXXX.log)
CFG=$(mktemp -d /tmp/qwen35moe-cfg.XXXX)
fail=0

for t in curl jq; do command -v "$t" >/dev/null || { echo "need $t"; exit 1; }; done
[[ -f $MODEL ]] || { echo "model not found: $MODEL"; exit 1; }
cargo build --release -p golem-cli

ok() { echo "PASS  $*"; }
bad() { echo "FAIL  $*"; fail=1; }

echo "== plan"
env -u GOLEM_HOST GOLEM_CONFIG_DIR="$CFG" "$BIN" plan --ctx "$CTX" "$MODEL" | tee /tmp/qwen35moe-plan.txt

echo "== serve (log: $LOG)"
env -u GOLEM_HOST GOLEM_CONFIG_DIR="$CFG" XDG_CONFIG_HOME="$CFG" RUST_LOG=info,llama=info \
    "$BIN" serve "$MODEL" --host 127.0.0.1 --port "$PORT" --ctx "$CTX" --n-predict 2048 \
    --ram-experts-gib "$RAM_GIB" --prefetch protect --model-name qwen3.6 >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null; rm -rf "$CFG"' EXIT
timeout 600 bash -c "until curl -sf $URL/health >/dev/null; do kill -0 $PID 2>/dev/null || exit 1; sleep 2; done" \
    || { echo "server did not come up:"; tail -30 "$LOG"; exit 1; }
rg -n "RS buffer|KV buffer|recurrent|n_expert|arch" "$LOG" | head -20 || true

chat() { curl -sf "$URL/v1/chat/completions" -H 'content-type: application/json' -d "$1"; }
timed() { local s e; s=$(date +%s.%N); R=$(chat "$1"); e=$(date +%s.%N)
    local n; n=$(jq -r '.usage.completion_tokens // 0' <<<"$R")
    awk -v n="$n" -v d="$(awk -v a="$s" -v b="$e" 'BEGIN{print b-a}')" \
        'BEGIN{printf "      %d tokens in %.2fs = %.1f tok/s\n", n, d, n/d}'; }

echo "== 1. thinking chat (cold)"
Q='{"model":"qwen3.6","max_tokens":512,"messages":[{"role":"user","content":"What is 17*23? Answer briefly."}]}'
timed "$Q"
A1=$(jq -r '.choices[0].message.content // ""' <<<"$R")
[[ -n $(jq -r '.choices[0].message.reasoning_content // ""' <<<"$R") ]] && ok "reasoning_content present" || bad "no reasoning_content"
[[ $A1 == *391* ]] && ok "answer contains 391" || bad "answer: $A1"

echo "== 1b. same prompt (warm)"
timed "$Q"

echo "== 2. second turn"
R=$(chat "$(jq -n --arg a "$A1" '{model:"qwen3.6",max_tokens:512,messages:[
    {role:"user",content:"What is 17*23? Answer briefly."},{role:"assistant",content:$a},
    {role:"user",content:"Now add 9 to that."}]}')")
[[ $(jq -r '.choices[0].message.content' <<<"$R") == *400* ]] && ok "turn 2 = 400" || bad "turn 2: $(jq -c .choices[0].message <<<"$R")"

echo "== 3. OpenAI reasoning_effort=none"
R=$(chat '{"model":"qwen3.6","max_tokens":128,"reasoning_effort":"none","messages":[{"role":"user","content":"Say hi."}]}')
[[ -z $(jq -r '.choices[0].message.reasoning_content // ""' <<<"$R") && -n $(jq -r '.choices[0].message.content // ""' <<<"$R") ]] \
    && ok "no-think: content, no reasoning" || bad "no-think: $(jq -c .choices[0].message <<<"$R")"

echo "== 4. Anthropic thinking disabled"
R=$(curl -sf "$URL/v1/messages" -H 'content-type: application/json' -H 'anthropic-version: 2023-06-01' \
    -d '{"model":"qwen3.6","max_tokens":128,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Say hi."}]}')
[[ $(jq '[.content[] | select(.type=="thinking")] | length' <<<"$R") == 0 && \
   $(jq '[.content[] | select(.type=="text")] | length' <<<"$R") -ge 1 ]] \
    && ok "anthropic: text, no thinking block" || bad "anthropic: $R"

echo "== 5. named tool call"
R=$(chat '{"model":"qwen3.6","max_tokens":2048,"messages":[{"role":"user","content":"Weather in Paris?"}],
  "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
  "properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "tool_choice":{"type":"function","function":{"name":"get_weather"}}}')
[[ $(jq -r '.choices[0].message.tool_calls[0].function.name // ""' <<<"$R") == get_weather ]] \
    && ok "tool call: $(jq -r '.choices[0].message.tool_calls[0].function.arguments' <<<"$R")" \
    || bad "tool call (finish_reason=$(jq -r .choices[0].finish_reason <<<"$R")): $(jq -c .choices[0].message <<<"$R")"

echo "== 6. metrics"
M=$(curl -sf "$URL/metrics")
rg '^golem_(expert_mul_mat_id_off_gpu_total|prefetch_|snapshot|cpu_expert_math_experts_total)' <<<"$M" || true
off=$(rg -o '^golem_expert_mul_mat_id_off_gpu_total \S+' <<<"$M" | awk '{print $2}')
[[ ${off:-missing} == 0 ]] && ok "off-GPU expert MUL_MAT_ID = 0" || bad "off-GPU expert MUL_MAT_ID = ${off:-missing}"
kill $PID 2>/dev/null || true; wait $PID 2>/dev/null || true

# /metrics has no prediction recall; `golem run` prints it at exit.
echo "== 7. lookahead prediction (golem run --prefetch protect)"
S=$(env -u GOLEM_HOST GOLEM_CONFIG_DIR="$CFG" "$BIN" run --new --prefetch protect --ram-experts-gib "$RAM_GIB" \
    --ctx 4096 --n-predict 128 --prompt "Explain what a mixture of experts model is." "$MODEL" 2>&1 >/dev/null \
    | rg -o 'prediction_recall=.*' || true)
echo "      $S"
routed=$(rg -o 'prediction_recall=\S+ \(\d+/(\d+)\)' -r '$1' <<<"$S" || echo 0)
# 3 planes × top-8 × 127 decode steps.
((routed >= 3 * 8 * 127)) && ok "prediction nodes fired ($routed routed ids)" || bad "prediction nodes: ${S:-no stats line}"

echo
((fail)) && { echo "SOME CHECKS FAILED (server log: $LOG)"; exit 1; }
echo "ALL CHECKS PASSED (server log: $LOG)"
