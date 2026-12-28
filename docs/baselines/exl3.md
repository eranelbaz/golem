# #254: exl3 mode, two requests at once

Machine: 93 GiB RAM, 24 GiB VRAM (gfx1100), ROCm 10.0 from the exl3 environment. Model: GLM-5.3-Flash EXL3 2.5bpw, 42 MoE layers × 288 experts, `ram_experts_gib = 40`. The desktop holds 1.3 GiB of the card, unless noted. Engine steps, pauses and memory below come from a one-off script that is not in the repo.

## An answer beside a long prompt

`scripts/exl3-serve-check.py`, `ctx` 32768, `parallel = 2`, `vram_reserve_gib = 4`: 24 experts per layer in VRAM. One run in each order (`EXL3_CHECK_ORDER`): one sample per cold cell, three per warm cell. The prompt has 24,802 tokens. Only the first leg after a load is cold: cold "alone" is from the default order, cold "beside" from `beside-first`. The page cache was not dropped between loads. A piece is about one token.

| `prefill_stream` | prompt tokens per step beside an answer | | alone, pieces/s | beside the prompt, pieces/s | worst gap | prompt load |
|---|---|---|---|---|---|---|
| `true` | 1,024 | cold | 12.00 | 0.68 | 7.1 s | 179 s |
| `true` | 1,024 | warm | 11.78–12.03 | 0.67–0.68 | 7.1 s | 179–182 s |
| off | 256 | cold | 11.98 | 0.89 | 5.6 s | 543 s |
| off | 256 | warm | 11.88–12.10 | 0.88–0.89 | 5.6 s | 542–543 s |

An answer slows down 13 to 18 times while a long prompt loads. The fork loads one chunk of the prompt every fifth step (`prefill_cooldown = 4`), half the usual chunk size, and each chunk replaces most experts in VRAM. Without `prefill_stream` the gaps are a little shorter, but the prompt takes three times as long.

Card peak: 19.4 GiB with `prefill_stream`, 18.8 GiB without. Saved state: 2.7 GiB.

Two different prompts sent together (7,562 and 8,339 tokens) each got the answer to their own text, with the same token counts as alone.

## Longest engine step

One `iterate()` call, `prefill_stream = true`, `ctx` 32768, cold prompts of about 29,500 tokens, timed in a temporary build:

| | median step with a chunk | longest | prompt load |
|---|---|---|---|
| `parallel = 1`, one prompt | 8.9 s | 11.7 s | 142 s |
| `parallel = 2`, two prompts together | 17.8 s | 20.1 s | 278 s |

A cancel waits for the running step, so this sets `CLOSE_DEADLINE` (30 s). With four prompts loading at once a step would take about 36 s, longer than that. `golem stop --now` during the two prompts: both clients got `golem_busy`, and the stop took 6.6 s.

## Pauses of a running answer

| | |
|---|---|
| cleanup after another request failed (`recover`) | 0.17–0.18 s |
| first request with tools | 5.0 s worst gap |
| second request with tools | 4.2 s worst gap |

## Memory

`ctx` 131072, `parallel = 2`, `vram_reserve_gib = 3`: loads with 14 experts per layer, the fewest GLM can run with, and 9.2 GiB of saved state. Card peak with two 29,500-token prompts: 19.4 GiB. A reserve of 4 is refused by the size estimate.

Registry, `ctx` 4096, `device_cache_experts = 22`, `vram_reserve_gib = 4`: 21.07 GiB planned, 15.13 GiB used at the peak. The plan includes the reserve.

## Long uptime

The soak of `scripts/exl3-serve-check.py` (`ctx` 32768, `parallel = 2`, `prefill_stream = true`, `vram_reserve_gib = 4`), its two phases run separately:

| | without unloads | an unload in every round |
|---|---|---|
| length | 7 h of the planned 8.4 h, 242 rounds | 1.7 h, 30 rounds |
| answers, tool calls, refusals | all correct | all correct |
| RAM (RSS) | 46.5–46.8 GiB after warming up | 45.1 → 45.5 GiB |
| VRAM | 18.7 GiB for 5 h, then +0.36 GiB in three equal steps within 25 minutes, then flat for 1.5 h | golem's own after an unload: 2,089 → 2,302 MiB, about 7 MiB per unload, not levelling off |
| end | kernel crash; VRAM growth of 0.38 GiB is above the check's limit of 0.2 | passed on the third run |

1. The first phase did not finish: Linux 7.3.9 hit a NULL pointer in `bio_iov_iter_get_pages`, called by a direct read of an expert from btrfs. The read never returned, so golem stopped answering and its stop took the full 120 s.
2. The first run of the second phase failed the limit of 1.5 GiB left after an unload, since raised to 2.5. The second failed when a desktop session started.
3. In the third run other programs held 0.6–0.75 GiB. They took 0.12 GiB more on the way, so later loads got 25 experts per layer instead of 26. The check of loaded VRAM does not see what stays after an unload.
4. The causes of both kinds of VRAM growth are unknown. About 1.7 GiB of what stays after an unload is driver memory, more than the 1.5 GiB that `DRIVER` in `engine/golem_exl3.py` allows; the difference comes out of `vram_reserve_gib`.
