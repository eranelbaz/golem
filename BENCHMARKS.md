# Benchmarks

Community benchmark table for GoLeM. Add your machine, send a PR.

## How to add a benchmark

1. Build the release binary: `cargo build --release` (ROCm/HIP required).
2. Check `ulimit -l` is `unlimited` (the expert pool is mlocked).
3. Run the two legs with [`benchmarks/bench.sh`](benchmarks/bench.sh):

   ```sh
   GOLEM_MODEL=<shard-1.gguf> GOLEM_QUANT=<quant> GOLEM_SSD="<ssd model>" benchmarks/bench.sh
   ```

   It runs a **cold** leg (page cache dropped via `drop_caches`; needs a
   passwordless sudoers entry) and a **warm** leg (immediate re-run), and
   prints a ready-to-paste row.
4. Append the row to the table below and note anything unusual about machine
   state (desktop idleness, GPU sharing).

**Method** (what makes numbers comparable):

- Greedy decoding, release HIP build, one prompt, `--n-predict 128`, fixed
  ctx — report the ctx you used.
- Cold = page cache evicted before the run; warm = immediate re-run.
- Decode tok/s = tokens ÷ Σ wall_ms from the `--timing-csv` rows of the leg
  (`benchmarks/bench.sh` does this for you).
- Prefill = time to first token of a 3000-word prompt, measured by
  `benchmarks/bench.sh` in its own cold and warm legs.
- Any A/B claim runs in both orders (A→B and B→A) so run position doesn't
  masquerade as a win.
- Cite the commit you measured (`bench.sh` records it in the leg's
  `meta.txt`).

## Results

`Prefill` is TTFT cold/warm; `token/s` is decode cold/warm.

| GPU | RAM | Storage | Model / quant | Context | Prefill (cold/warm) | token/s (cold/warm) |
|---|---|---|---|---|---|---|
| AMD RX 7900 XTX | 96 GB DDR5 | Samsung 990 PRO 4TB + 9100 PRO 4TB | GLM-5.3-Flash UD-IQ3_XXS | 32768 | 17.5 s / 17.4 s | 8.25 / 8.16 |
| AMD RX 7900 XTX | 96 GB DDR5 | Samsung 990 PRO 4TB + 9100 PRO 4TB | DeepSeek-V4.1-Flash-1017 UD-IQ3_XXS | 32768 | 17.9 s / 17.8 s | 7.61 / 7.79 |
| AMD RX 7900 XTX | 96 GB DDR5 | Samsung 990 PRO 4TB + 9100 PRO 4TB | Qwen4-35B-A3B UD-Q4_K_XL | 32768 | 3.1 s / 3.0 s | 38.35 / 38.91 |

The RX 7900 XTX IQ3_XXS rows: 64 GiB expert pool, engine at `4d2e6d2` plus the
`ttft_ms` log line. `golem optimize` kept the default knobs for both models.

The Qwen4 row uses a 24 GiB expert pool and was measured at `533b490`;
`golem optimize` kept the default knobs.
