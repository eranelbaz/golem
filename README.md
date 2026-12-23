# GoLeM — גולם

**Dormant experts, awakened on demand.**

GoLeM is a server for running Mixture-of-Experts LLMs whose expert weights stay
dormant on disk and are promoted to system RAM and then VRAM only as they are
used — with the hard guarantee that **every selected expert's matrix
multiplication executes on the GPU**, including cold experts fetched from disk
on demand. v1 target model: [GLM-5.3-Flash](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) (hence the name).

Supported models:

| Model | `general.architecture` | Status |
|---|---|---|
| [GLM-5.3-Flash](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | `glm5next` / `glm5-next` | target, measured |
| [DeepSeek-V4.1-Flash](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | `deepseek41` | experimental (serves UD-IQ2_XXS; no baseline yet) |
| [GLM-4.7-Flash](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) | `deepseek2` | experimental (lazy expert planes + lookahead patched; exercised only on a synthetic fixture so far; no baseline yet) |
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | `qwen35moe` | experimental (lazy expert planes + lookahead patched; hybrid gated-delta-net plan arithmetic; follow-up turns re-prefill — the template drops prior think blocks; `reasoning_effort` levels other than `none` are ignored by the template; MTP expert planes, if a quant ships them and MTP loading is enabled, are not lazy; UD-Q4_K_XL, ctx 16384, 20 GiB RAM pool, end-to-end incl. prefill: 22 / 59 tok/s cold / warm with prefetch off, 26 / 52 with `--prefetch protect`; lookahead prediction recall 92.8% over 128 tokens; `scripts/check-qwen35moe.sh`) |
| [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `qwen4exp` | experimental (lazy expert planes + lookahead patched; hybrid gated-delta-net plus pooled-indexer plan arithmetic; merged hc/qkv/beta-alpha tensors loaded; compact `<think>` template; UD-Q4_K_XL, ctx 16384, 24 GiB RAM pool (4,097 slots needed; the 20 GiB default is too small): KV 400 MiB + RS 63.09 MiB = planner, 15.28 GiB device expert cache; single-run short-chat 17-19 / 30 tok/s cold / warm incl. prefill with `--prefetch protect` (no A/B yet); lookahead prediction recall 87.3% (39,624 routed ids); `RAM_GIB=24 scripts/check-qwen35moe.sh`) |

## Target hardware

Road-tested on one machine; smaller configs work, larger ones just add headroom:

| Component | Spec |
|---|---|
| GPU | AMD RX 7900 XTX, 24 GiB VRAM (ROCm/HIP) |
| RAM | 93 GiB DDR5 |
| Storage | Samsung 990 PRO 4TB NVMe SSD (expert streaming is SSD-bound) |

Any OpenAI-compatible client talks to `http://127.0.0.1:8080/v1`.

Anthropic clients (Claude Code, the SDKs) use the same port via `POST /v1/messages`.

## Benchmarks

Measured on an RX 7900 XTX with a 64 GiB expert pool, greedy, release HIP
build:

| GPU | RAM | Storage | Model / quant | Context | Prefill (cold/warm) | token/s (cold/warm) |
|---|---|---|---|---|---|---|
| AMD RX 7900 XTX | 93 GiB DDR5 | Samsung 990 PRO 4TB + 9100 PRO 4TB | GLM-5.3-Flash UD-IQ3_XXS | 32768 | 17.5 s / 17.4 s | 8.25 / 8.16 |
| AMD RX 7900 XTX | 93 GiB DDR5 | Samsung 990 PRO 4TB + 9100 PRO 4TB | DeepSeek-V4.1-Flash-1017 UD-IQ3_XXS | 32768 | 17.9 s / 17.8 s | 7.61 / 7.79 |

Run [`benchmarks/bench.sh`](benchmarks/bench.sh) on your machine and add a
row to [`BENCHMARKS.md`](BENCHMARKS.md).

Community results from other machines live in
[`BENCHMARKS.md`](BENCHMARKS.md).

## Requirements

| | |
|---|---|
| OS | Linux only (`golem-llama-sys` refuses to build elsewhere) |
| GPU | AMD with ROCm/HIP, ROCm ≥ 7.2.4 (advisory pin in `engine/llama-cpp.lock`) |
| Toolchain | Rust ≥ 1.99 (`rust-toolchain.toml` pins 1.99.1 under rustup), cmake, a C++ compiler, OpenMP (libgomp), libclang (bindgen) |
| Tools | [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) CLI for pulling models; `cargo-nextest` for the tests |
| VRAM / RAM | Tested at 24 GiB VRAM / 93 GiB RAM; experts that fit neither stream from SSD |
| Disk | Fast NVMe; GLM-5.3-Flash UD-IQ4_XS is 100+ GiB, DeepSeek-V4.1-Flash UD-IQ2_XXS ≈ 280 GiB |

Sizing against the target (reference quant UD-Q4_K_XL, MB = 10⁶ bytes):
GLM-5.3-Flash experts are 42 layers × 288 experts × (4.7 + 4.7 + 5.8) MB
≈ 184 GB ≈ 171 GiB, more than 24 GiB VRAM + 93 GiB RAM = 117 GiB, so the cold
set is read from SSD.
After downloading, `golem plan` reports whether a given context fits.

**Not supported yet:** NVIDIA/CUDA, macOS, Windows. Linux only for now: the
substrate link table, `O_DIRECT`/`posix_fadvise` expert streaming and the ROCm
probe have no macOS/Windows equivalents yet.

### Environment variables

| Variable | When | Default | Effect |
|---|---|---|---|
| `GOLEM_LLAMA_SYS_BACKEND` | build | `auto` | `auto` picks HIP when `$ROCM_PATH` has `bin/hipcc`, `llvm/bin/clang++` and `lib/libamdhip64.so`, else builds a CPU-only substrate with a `cargo:warning`; `hip` requires ROCm; `cpu` forces CPU |
| `ROCM_PATH` | build | `/opt/rocm` | ROCm install root |
| `GOLEM_LLAMA_SYS_AMDGPU_TARGET` | build | `gfx1100` | GPU arch; set it for any card other than RDNA3 Navi 31 |
| `GOLEM_LLAMA_SYS_SKIP_PIN_GATE` | build | unset | `1` skips the vendor pin check (warns) |
| `GOLEM_ALLOW_PARALLEL` | run | unset | `1` allows `serve --parallel > 1` |

Example for an RX 6800 XT (gfx1030) with ROCm outside `/opt/rocm`:

```sh
ROCM_PATH=/opt/rocm-7.2.4 GOLEM_LLAMA_SYS_BACKEND=hip \
GOLEM_LLAMA_SYS_AMDGPU_TARGET=gfx1030 cargo build --release
```

## Quick start

```sh
cargo build --release                        # release build → target/release/golem

# 1. Pull the model from Hugging Face (example: unsloth dynamic UD-IQ4_XS)
hf download unsloth/GLM-5.3-Flash-GGUF \
  --include "UD-IQ4_XS/*" --local-dir ~/models/glm-5.3-flash-ud-iq4-xs

# 2. Plan memory (exit 2 = does not fit; run from the repo root)
target/release/golem plan ~/models/glm-5.3-flash-ud-iq4-xs/UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf --ctx 32768

# 3. Serve
target/release/golem serve ~/models/glm-5.3-flash-ud-iq4-xs/UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf \
  --port 8080 --ctx 32768 --n-predict 4096 --prefill-stream
```

`golem plan` prints the memory plan; `golem optimize` sweeps scheduling knobs on your
machine and saves a winner that `serve`/`run` apply automatically; `--detach`
runs in the background (`golem list`, `golem stop <id>`). Golem reads the GGUF
shards in place; there is no import step.

DeepSeek-V4.1-Flash: pull a quant the same way (UD-IQ2_XXS ≈ 280 GiB) and
serve its first shard. Until the hybrid snapshot restore is fixed, serve with
`--snapshot-ram-gib 0`; on CPUs with an integrated GPU, set
`HIP_VISIBLE_DEVICES=0` so only the discrete GPU is used.

### Several models, one endpoint

`[models.<name>]` tables in `golem.toml` add served models. Each lists in
`/v1/models`; a request's `model` picks one. At most one is loaded: a
request naming another waits while the loaded one is dropped and the other
loads (warm-start scores are kept per model). Sampling stays with the
client.

```toml
model = "~/models/glm/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf"
model_name = "glm-5.3-flash"
idle_unload_min = 30   # unload after 30 min without a request; 0/unset keeps it

[models."deepseek-v4.1-flash"]
path = "~/models/ds/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf"
snapshot_ram_gib = 0   # any engine key here overrides golem.toml for this model
```

There is no default model: every request must name a served one, and a
missing or unknown `model` is refused with the served names, loading nothing.
`model_name` only names the top-level `model` path. `/health` reports the
loaded model, or `null` when none is. With `idle_unload_min` set, or without
a top-level `model`, `serve` starts with nothing loaded (`/health` → `idle`)
and the first request loads its model (`/health` reports `null` while it
loads); with `idle_unload_min` the model is unloaded again after that many
idle minutes (only with every slot free and nothing queued, so any `parallel`
works). The state-snapshot arena (§7.1) stays in RAM while idle (mlocked,
reported in `golem_locked_ram_bytes`; ≈ 4 GiB at GLM-5.3-Flash 100k ctx) and the
next load of the same model reuses it, so a returning chat restores its prefix
instead of re-prefilling. That RAM is held until the next load, shutdown, or
`snapshot_idle_release_min` (`golem.toml` key or `--snapshot-idle-release-min`)
minutes after the unload, whichever comes first; 0/unset never releases on a
timer, and `snapshot_ram_gib = 0` keeps nothing. The cache is dropped instead of
reused when another model loads, when any shard's size, inode, mtime or ctime
changed, or when the arena size, `n_ctx`, KV cache types or `parallel` differ.
Caveat: a replacement GGUF of the same shape that keeps every stamp field
(same inode, size, mtime and ctime) is not detected. Peak RAM during the reload
(GLM-5.3-Flash UD-IQ3_XXS, 100k ctx): parked arena ≈ 4.0 GiB + `ram_experts_gib`
pool 50 GiB + KV ≈ 2.0 GiB (19,712 B × 100k + 145.56 MiB) ≈ 56 GiB of 93 GiB RAM;
the parked arena is host-only, so the 24 GiB VRAM is unaffected.
Snapshot counters restart at zero with each load.
With `coresident = true` (top level) the models stay loaded together and a switch costs no load; it is refused with `ram_experts_gib`/`cpu_moe_layers` (one pooled session per process), and a failed load drops the others and retries once. Each model gets its own `golem optimize` profile. `parallel` applies to every model; a request for another
model waits (strict arrival order) until the running turns finish, then the
model swaps; several models, idle unload or no top-level `model` need no
`timing_csv`/`routing_trace`, and all models must agree on setting `ram_experts_gib`/`cpu_moe_layers`. Engine
flags and `GOLEM_*` env apply to every model and beat per-model keys.

Anthropic clients:

```sh
M_NAME=<--model-name>
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=<--api-key or any> \
ANTHROPIC_MODEL=$M_NAME ANTHROPIC_SMALL_FAST_MODEL=$M_NAME \
ANTHROPIC_DEFAULT_HAIKU_MODEL=$M_NAME ANTHROPIC_DEFAULT_SONNET_MODEL=$M_NAME \
ANTHROPIC_DEFAULT_OPUS_MODEL=$M_NAME claude
```

Claude Code's background calls (titles, summaries) use the small/fast and
per-tier models; unset, they name a `claude-*` model and get
`golem_model_mismatch`. Claude Code's first request carries ≈ 53 KB of system
prompt and tool schemas, so `--ctx` must exceed that plus the conversation.

## Reasoning control

Reasoning (thinking) output can be turned off per request:

- OpenAI protocol (`/v1/chat/completions`): `"reasoning_effort": "none"`.
- Anthropic protocol (`/v1/messages`): `"thinking": {"type": "disabled"}`.

The GLM-5.3-Flash template has no `enable_thinking` switch, so no-think is
rendered as the template's own empty-think prefill (`<think></think>`): the
model emits content directly, with no reasoning tokens.

Honoured `reasoning_effort` values are exactly `low`, `high` and `none`
(case-sensitive); `thinking.type` accepts `enabled`, `adaptive` and
`disabled`. Unknown values of any type are rejected with a 400, never
silently mapped to the maximum effort. Omitting the field keeps the
template default (`max`). Combining `thinking: disabled` with
`output_config.effort` is a 400 conflict; `output_config.effort: "max"`
maps to the template default.

## Research: gate weights and weak-gate misses

Opt-in, off by default (design: `docs/tech-design.md`, "Weak-gate miss policy").

- `golem run --routing-trace FILE` records each routed expert's normalized gate weight and tier (`id:weight:tier`); `cargo xtask gate-miss --model <shard-1.gguf> [--base-tps N] FILE...` reports weight by rank and the miss bytes saved per threshold.
- `--miss-policy drop|substitute --miss-threshold W` (needs `--ram-experts-gib`) skips decode misses whose gate weight is below `W`: `drop` renormalizes the kept weights, `substitute` uses the resident expert with the highest router probability.
- `--kld-dump FILE` / `--kld-force FILE` (with `--ignore-eos`) dump logits and teacher-force a baseline's tokens; `cargo xtask kld base.gkld policy.gkld` prints mean/p99 KLD and top-1 agreement. `scripts/m81-kld.sh` runs a prompt set end to end.

GLM-5.3-Flash UD-IQ3_XXS, 4 prompts x 256 tokens, decode tok/s vs 6.29 baseline: substitute at `W` = 0.10 gives +50% with mean KLD 0.089 and 92% top-1 agreement; drop at 0.10 gives +49.5% at KLD 0.156 (90%). Quality falls off quickly above 0.15.

## Repository layout

```
engine/        llama-cpp.lock — pinned fork commit + validated flags
vendor/        vendored llama.cpp fork (squashed import + Golem hook patches)
crates/        Rust workspace (golem-cli, -server, -engine, -llama-sys, -gguf,
               -placement, -store, -plan, -api, -registry) + xtask
scripts/       substrate build + hardware test scripts
benchmarks/    community benchmark runner (bench.sh)
docs/          tech-design.md (design doc, referenced across the codebase), procedures/
BENCHMARKS.md  community benchmark table + methodology
```

## Provenance

This repository is vibe-coded: built by Claude Opus 5/5.5 and GLM-5.3-Flash
(running both hosted and locally via GoLeM itself), with human review. See
[`AGENTS.md`](AGENTS.md) for the engineering rules the agents work under.

## License

See [`LICENSE`](LICENSE).
