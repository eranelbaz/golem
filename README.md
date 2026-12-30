# GoLeM — גולם

**Dormant experts, awakened on demand.**

GoLeM is a server for running Mixture-of-Experts LLMs whose expert weights stay
dormant on disk and are promoted to system RAM and then VRAM only as they are
used — with the hard guarantee that **every selected expert's matrix
multiplication executes on the GPU**, including cold experts fetched from disk
on demand. v1 target model: [GLM-5.3-Flash](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) (hence the name).

Supported models:

| Model | GGUF `general.architecture` | GGUF | EXL3 |
|---|---|---|---|
| GLM-5.3-Flash | `glm5next` / `glm5-next` | [UD-IQ3_XXS](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | [2.5bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw) |
| DeepSeek-V4.1-Flash | `deepseek41` | [1017 UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | [v3 2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) |
| Qwen4-35B-A3B | `qwen4exp` | [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [v3 24GB (4.0bpw)](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB) |
| GLM-4.7-Flash | `deepseek2` | [experimental](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) | not tested |
| Qwen3.6-35B-A3B | `qwen35moe` | [experimental](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | not tested |

The quants listed are the ones that were run; other GGUF quants of these models should work too. How to run EXL3: [EXL3 models](#exl3-models).

## My hardware

Road-tested on one machine; smaller configs work, larger ones just add headroom:

| Component | Spec |
|---|---|
| GPU | AMD RX 7900 XTX, 24 GiB VRAM (ROCm/HIP) |
| RAM | 96 GB DDR5 |
| Storage | 2 × 4TB NVMe SSD: Samsung 990 PRO + 9100 PRO (expert streaming is SSD-bound) |

Any OpenAI-compatible client talks to `http://127.0.0.1:8080/v1`.

Anthropic clients (Claude Code, the SDKs) use the same port via `POST /v1/messages`.

## Benchmarks

Measured results and the method are in [`BENCHMARKS.md`](BENCHMARKS.md). Run
[`benchmarks/bench.sh`](benchmarks/bench.sh) on your machine and add a row.

## Requirements

| Component | Requirement |
|---|---|
| OS | Linux only (`golem-llama-sys` refuses to build elsewhere) |
| GPU | AMD with ROCm/HIP, ROCm ≥ 7.2.4 (advisory pin in `engine/llama-cpp.lock`) |
| Toolchain | Rust ≥ 1.99 (`rust-toolchain.toml` pins 1.99.1 under rustup), cmake, a C++ compiler, OpenMP (libgomp), libclang (bindgen) |
| Tools | [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) CLI for pulling models; for the tests, `cargo-nextest`, `libpython3.14.so.1.0` and [`uv`](https://docs.astral.sh/uv/) (network access on its first run) |

No minimum VRAM or RAM is required: experts that do not fit in VRAM or RAM
are streamed from disk. After downloading, `golem plan` reports how a given
context is laid out on your machine.

### More hardware and models

Support for more GPUs, platforms and models is welcome. Open a PR: for a new
GPU, set `GOLEM_LLAMA_SYS_AMDGPU_TARGET` and add a benchmark row to
[`BENCHMARKS.md`](BENCHMARKS.md); for a new model, add it to the model table
with its status.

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
  --include "UD-IQ4_XS/*" --local-dir <model-dir>

# 2. Plan memory (exit 2 = does not fit; run from the repo root)
target/release/golem plan <model-dir>/UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf --ctx 32768

# 3. Serve
target/release/golem serve <model-dir>/UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf \
  --port 8080 --ctx 32768 --n-predict 4096 --prefill-stream
```

`golem plan` prints the memory plan; `golem optimize` sweeps scheduling knobs on your
machine and saves a winner that `serve`/`run` apply automatically; `--detach`
runs in the background (`golem list`, `golem stop <id>`). Golem reads the GGUF
shards in place; there is no import step.

DeepSeek-V4.1-Flash: pull a quant the same way (UD-IQ3_XXS ≈ 368 GiB) and
serve its first shard. Until the hybrid snapshot restore is fixed, serve with
`--snapshot-ram-gib 0`; on CPUs with an integrated GPU, set
`HIP_VISIBLE_DEVICES=0` so only the discrete GPU is used.

### Several models, one endpoint

Add `[models.<name>]` tables to `golem.toml`. Each one is listed in `/v1/models`, and the request's `model` field picks which one runs.

Only one model is loaded at a time. A request for a different model waits, the loaded model is unloaded, and the requested one loads.

```toml
idle_unload_min = 30   # unload after 30 idle minutes; 0/unset keeps it loaded

[models."glm-5.3-flash"]
path = "<path-to>/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf"

[models."deepseek-v4.1-flash"]
path = "<path-to>/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00001-of-00007.gguf"
snapshot_ram_gib = 0   # any engine key here overrides golem.toml for this model
```

**Loading**

- A request must name a served model. A missing or unknown name is refused with the list of served names, and nothing loads.
- `/health` shows the loaded model, or `null` when none is loaded.
- With `idle_unload_min` set, or with no top-level `model`, `serve` starts empty and the first request loads its model.
- Idle unload only happens when all slots are free and nothing is queued.

**Snapshots** (the state-snapshot arena, §7.1)

- The arena stays in RAM after unload, so the next load of the same model restores a returning chat's prefix.
- It is freed after `snapshot_idle_release_min` minutes, at shutdown, or at the next load. `snapshot_ram_gib = 0` keeps nothing.
- It is discarded when another model loads, when a shard's size, inode, mtime or ctime changes, or when the arena size, `n_ctx`, KV cache types or `parallel` change.
- Caveat: a replacement GGUF that keeps all four stamps is not detected.

**Other**

- `coresident = true` (top level) keeps models loaded together, so switching costs nothing. It is refused with `ram_experts_gib`, `read_paths` or `cpu_moe_layers`.
- `parallel` applies to all models. Engine flags and `GOLEM_*` env vars apply to all models and override per-model keys.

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

### Reading from several disks

Golem can split expert reads across copies of a model on several disks, by a ratio you set.

**Copying.** Copy the model folder to each further disk yourself. Golem never copies or syncs.

```sh
mkdir -p /mnt/ssd1/golem/<model> && cp -a ~/models/<model>/. /mnt/ssd1/golem/<model>/
```

**Finding a disk.** `at` names the disk by its mount point or by a full `/dev/disk/by-id/` path.

```sh
findmnt -T <folder> -o TARGET,SOURCE   # the mount point
ls -l /dev/disk/by-id/                 # the id
```

**Configuring**, here 2:1. `path` says what to load: the first `.gguf` shard, or the EXL3 folder. With one disk it is the full path. With `read_paths`, each disk names a root folder, `path` is relative to it, and every root holds the model at that same `path`.

One disk:

```toml
[models."glm-5.3-flash"]
path = "~/models/glm-5.3-flash-ud-iq3-xxs/UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf"
```

Several disks, GGUF:

```toml
[disks]
ssd1 = { at = "/", ratio = 2 }           # 9100 PRO
ssd2 = { at = "/mnt/ssd1", ratio = 1 }   # 990 PRO
# `at` also takes a full /dev/disk/by-id/ path

[models."glm-5.3-flash"]
path = "glm-5.3-flash-ud-iq3-xxs/UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf"
read_paths.ssd1 = "~/models"
read_paths.ssd2 = "/mnt/ssd1/golem"
```

Several disks, EXL3, with the same `[disks]`:

```toml
mode = "exl3"

[models."glm-5.3-flash-exl3"]
path = "glm-5.3-flash-exl3-2.5bpw"
read_paths.ssd1 = "~/models"
read_paths.ssd2 = "/mnt/ssd1/golem"
```

**Choosing a ratio.** Run this once per disk, then use the speeds as whole numbers (about 13 and 7.5 give 2:1):

```sh
scripts/disk-bandwidth.py --file <a large shard on that disk, not the first> --pattern seq --threads 2
```

**Checking.** At start, `serve` logs one line per copy:

```
golem: model <name>: disk <alias> at <at> reads 2/3 of expert bytes from <dir>
```

While serving, the bytes read from each disk are in the metrics:

```sh
curl -s <endpoint>/metrics | rg golem_expert_read_bytes_total
```

**Rules in short**

- The primary copy is the one on the disk with the highest ratio (on a tie, the alias that sorts first). Everything but expert reads comes from it.
- `read_paths` is the complete list of copies, and works in `[models.*]` tables only.
- Every copy must hold the same shard files, with the same sizes and sampled hashes, on the disk its alias names.
- It needs the RAM expert pool. Golem sizes the pool when `ram_experts_gib` is unset or 0, and refuses the load if none fits. An EXL3 model that fits wholly in VRAM has no pool, so it is refused with `read_paths`.
- It cannot be used with `coresident = true`.
- In GGUF mode, served models must all have a pool or all have none. If they disagree, set `ram_experts_gib`.
- Disks are assumed to be healthy.

### EXL3 models

Golem runs EXL3 folders from Hugging Face as they are, with a fork of [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`vendor/exllamav3`). It needs a gfx1100 GPU (RX 7900 XTX), Python 3.14 with its shared library (`libpython3.14.so.1.0`), and the checkout Golem was built in.

```sh
scripts/setup-exl3.sh   # once: PyTorch and ROCm, several GB, into golem's data folder
```

```toml
mode = "exl3"           # default "gguf"

[models.glm]
path = "<path-to>/GLM-5.3-Flash-EXL3-2.5bpw"

[models.qwen4]
path = "<path-to>/Qwen4-35B-A3B-EXL3"

[models.deepseek]
path = "<path-to>/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
engram_dir = "<path-to>/deepseek-v4.1-flash-1214-engram"
```

DeepSeek-V4.1-Flash EXL3 folders leave out the Engram tables. Download `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` (203 GB) from `deepseek-ai/DeepSeek-V4.1-Flash-1214` into a folder of their own and name it `engram_dir`. The key is read only with `mode = "exl3"`; GGUF models ignore it.

To read experts from two disks, copy the model folder to the second disk and list both in a `manifest.json` inside the folder `path` names:

```sh
scripts/manifest-builder.py <folder> <name> <repo> <revision> <quant> --replica <copy>
```

A free disk takes the next read, though a step that needs 16 experts or fewer can split them almost evenly whatever the disks' speeds, so a much slower second disk can make Golem slower than one copy would. If one copy fails, reads go on from the others, Golem logs it, and tries it again a minute later. Only experts are read from the copies. Every listed copy must be there when the model loads, and the manifest must list the folder `path` names, or the model does not load. A `manifest.json` in the model folder is used unless `manifest =` in the model's table names another. `read_paths` ([Reading from several disks](#reading-from-several-disks)) replaces the manifest's copy list in both modes, and the manifest's other checks then apply to every copy. Without `read_paths`, manifest copies are checked by size only, so a corrupt copy of the right size gives wrong output, and every load warns that the manifest has no `sampled_sha256`.

- One mode runs at a time: `gguf` runs llama.cpp, `exl3` runs ExLlamaV3. It decides the engine for `serve`, `run`, `plan` and `optimize`. A model of the other kind given on the command line is an error; for `plan`, also one named by `GOLEM_MODEL`, `--model-name` or `GOLEM_MODEL_NAME`. `serve` and `plan` skip those listed in `golem.toml` with a warning; `run` and `optimize` use one model, so they refuse a `model` of the other kind there too. To change mode, edit the line and restart.
- The settings are the same as for GGUF, and so are the rules for several models. Settings that are specific to llama.cpp, such as `threads` or `cpu_expert_math`, have no equivalent and are refused by name; [#274](https://github.com/eranelbaz/golem/issues/274) tracks the open ones. `parallel` above 1 needs `GOLEM_ALLOW_PARALLEL=1`. While a long prompt loads, a running answer slows down; `prefill_ubatch` sets how many prompt tokens are processed between its tokens.
- `golem run` works as with GGUF: one `--prompt`, or a chat. Only `--nll-tokens` is not available yet ([#274](https://github.com/eranelbaz/golem/issues/274)). A `--parity-dump` identifies the model by all its `.safetensors` files, in name order.
- The main differences: a model without a name is served under its folder's name. Without `ram_experts_gib`, Golem locks up to 75% of free RAM for experts. Saved conversations are lost when a model unloads. The cache types are `f16` for both, or any two of `q8_0`, `q5_0` and `q4_0`. Models that store K and V as one, such as DeepSeek-V4.1-Flash, need the same type for both.
- `golem plan` asks the EXL3 engine, so it needs the GPU, also with `--vram-gib`; it loads no weights.
- `golem optimize` sweeps `vram_experts_frac` (only without `device_cache_experts`) and `prefill_ubatch`, the prompt chunk, which applies with and without `prefill_stream`. Greedy output must match as for GGUF, here including a 32-token reply to a long prompt.
- Golem fits as many experts per layer into VRAM as each model allows. `vram_reserve_gib` sets how much VRAM stays free, `device_cache_experts` asks for a number, which is adjusted with a warning to what fits and to the engine's minimum.
- A stop can take up to two minutes. If a systemd unit runs Golem, set `TimeoutStopSec=180`: the default of 90 s can cut a stop short. Add `SuccessExitStatus=130 143`, the exit codes of a stop while the start model (`model`) loads. A stop while a request's model loads waits for the load, and exits with 3 if that takes too long.
- Tested with GLM-5.3-Flash 2.5bpw, Qwen4-35B-A3B and DeepSeek-V4.1-Flash 2.9bpw. At least one layer of experts must fit in VRAM. Other models need a `chat_template.jinja` that does not use `bos_token` or `eos_token`.
- Known limits with DeepSeek-V4.1-Flash: `tool_choice: "required"` is not enforced, and a disk error while reading an Engram table can crash Golem (SIGBUS).

## Reasoning control

Turn reasoning (thinking) off per request:

| Protocol | Endpoint | Setting |
|---|---|---|
| OpenAI | `/v1/chat/completions` | `"reasoning_effort": "none"` |
| Anthropic | `/v1/messages` | `"thinking": {"type": "disabled"}` |

Accepted values are case-sensitive:

- `reasoning_effort`: `low`, `high`, `none`
- `thinking.type`: `enabled`, `adaptive`, `disabled`

Any other value is rejected with a 400. It is never silently mapped to the maximum effort. Leaving the field out uses the template default, `max`.

- Don't combine `thinking: disabled` with `output_config.effort`. That is a 400 conflict.
- `output_config.effort: "max"` is the template default.

GLM-5.3-Flash's template has no `enable_thinking` switch. Turning thinking off renders the template's empty-think prefill (`<think></think>`), so the model answers with no reasoning tokens.

## Repository layout

```
engine/        llama-cpp.lock — pinned fork commit + validated flags
vendor/        vendored llama.cpp fork (squashed import + Golem hook patches)
crates/        Rust workspace (golem-cli, -server, -engine, -llama-sys, -gguf,
               -model, -placement, -store, -plan, -api, -registry) + xtask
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

See [`LICENSE`](LICENSE). The projects in `vendor/` keep their own. The EXL3 decoder in `vendor/llama.cpp` comes from [ranma.cpp](https://github.com/saturnsky/ranma.cpp) by Saturnsky and follows [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp, both MIT.
