# DeepSeek V4.1 Flash 1214: two-host experiments

December 15-19, 2026. Two Strix Halo gfx1151 hosts, tensor parallelism
across two USB4 IP links, MTU 1500 on both, HIP and the
[Mia 1214 EXL3 pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw).
The fork starts at [Shoestring-dev/StrixFold 89dd6b71](https://github.com/Shoestring-dev/StrixFold/commit/89dd6b71).
The [branch guide](../README.md#branch-guide) separates serving code from
experimental branches. The [JSONL archive](benchmarks/1214/) contains synthetic
measurements, not client traffic. No DGX was measured in this series.

**Main finding:** reducing repeated input work and yielding to streams that
are already decoding had a larger effect on client waiting times than on
aggregate decode throughput. In particular, the best setting for maximum
tokens per second was not always the best for the longest pause.

## Reading the numbers

- **Prefill tok/s** counts fresh input, not cached tokens. For a group of
  requests, divide total fresh tokens by total server prefill time.
- **TTFT** is time to first token. Prefill sweeps use server timing. Agent
  tests time the first streamed text or reasoning delta at the client.
  Last TTFT is the slowest client's first delta, not the last output token.
- **Wall tok/s** divides all output tokens by the interval from first send
  to last streamed output, including admission, prefill and drain.
  **Aggregate decode tok/s** excludes each first token and runs from the
  earliest first delta to the latest last delta. Neither is per-user speed.
- **Gap** is the interval between streamed chunks, not individual tokens.
  A maximum is a single worst observation; p95 is reported separately.
- These are small, sequential experiments. Prompt distributions, thinking,
  sampling, build and slot budgets vary between sections. Compare columns
  within a row, not peaks across tables. Matching digests establish parity on
  the sampled inputs, not accuracy or isolation in general.

## Production throughput

On December 19, build `2ee31bb2` delivered **107,631 new output tokens
in 1,660.13 seconds (64.83 aggregate tok/s)** between 06:22:05 and
06:49:45 EST. The sum of finished and live counters rose from 1,194,409
to 1,302,040. A 22.6-second sample at the beginning reached 78.3 tok/s
with six requests running. The longer window includes prefill and pauses.
These are live observations, not a controlled speedup over another build.
The 116 completed requests in that window reported 201,176 fresh prompt
tokens at 605 tok/s of prefill time and 99.41% prompt token reuse.

In the earlier December 18 deployment window (20:47-22:40 EST), all
20 canonical saves had a subsequent in-place resume at the same extent
and position. Nine advanced by 512 tokens while another session decoded;
13 involved images. The 21,504 total rows advanced were computed earlier,
not eliminated. At high concurrency this mode backs off, so do not
attribute the six-stream rate to replay. Of 3,755 image references, 3,618
were covered by KV reuse, 100 used cached embeddings and 37 required
encoding. The local launcher retained the same image identity across
reviewed builds with identical vision assets and kernel kit. Do not reuse
that identity across changes to preprocessing, weights or tower math.

### Collect on the serving host

The optional Python 3 user service polls only the local server's
`/metrics` endpoint every 10 seconds. Install from the repository root:

```bash
install -Dm644 tools/throughput.py ~/.local/lib/strixfold/throughput.py
install -Dm644 tools/strixfold-throughput.service ~/.config/systemd/user/strixfold-throughput.service
systemctl --user daemon-reload
systemctl --user enable --now strixfold-throughput.service
python3 tools/throughput.py --minutes 5 10 20
```

For unattended boot, the user manager needs lingering enabled. The service
retains 30 days of numeric counters in
`$XDG_STATE_HOME/strixfold/throughput.db` (default under `~/.local/state`).
Output is the change in finished plus live generated tokens divided by
observed wall seconds, including idle samples. Prefill divides completed
fresh prompt tokens by reported prefill seconds. No completions can mean
no prefill measurement even during a long prefill. Never count an entire
long generation in the interval where its request finished.

The report skips gaps over 15 seconds and visible cumulative counter
resets. Check coverage and last sample age. Cancellations, a restart
between polls or non-atomic transfers from live to finished counts can
distort short windows. No prompts, responses or request labels are stored.

## Idle canonical replay and grouped decode

December 18, build `5312a854` on both hosts. Both switches default off.
The control used the **same binary** with both off, including the duplicate
round-accounting fix. Each trial started a new server and empty cache with
10 slots, 526336 context, pool 5263360, graphs, drafting, packed admission,
adaptive prefill 12, replay floor, shared overlap and HIPBLASLt 1251.

### Background canonical prefill

`TF_DS_CANONICAL_PREFILL=1` on the head replays the latest eligible finished
turn only when idle. It uses prompt kernels, not decode KV. A foreground
arrival stops further work at a chunk boundary, not mid-kernel. A chunk
already running can delay admission. Work is capped at 8192 fresh rows;
the target must be a full 2048 boundary past the prompt, outside the replay
window. Requires `TF_DS_REPLAY_FLOOR=1`, deterministic prefill (no atomic
MoE), a live in-place checkpoint covering all images, and spare cache budget.
No speculative disk checkpoint or new image encoding. Look for
`canonical prefill: saved` in the head log. The next request must reuse
the exact token prefix, image digests and variant for a hit.

The test generated 192 tokens, waited four seconds, then appended the exact
returned IDs and 12 more prompt tokens for a 48-token continuation. One
sample per cell. All eight full prompt-logit SHA-256 values and generated
token digests matched, including the four continuations.

| Variant | Follow-up rows | Cached off / on | TTFT off / on (s) |
|---|---:|---:|---:|
| Standard | 4268 | 2048 / 4096 | 1.673 / 0.532 |
| Standard | 10412 | 9728 / 10240 | 0.945 / 0.534 |
| Edited | 4268 | 2048 / 4096 | 1.697 / 0.541 |
| Edited | 10412 | 9728 / 10240 | 0.969 / 0.541 |

This shifts work into an idle gap. It does not reduce total computation or
predict the hit rate for re-rendered chat histories, images, immediate
follow-ups or a continuously busy server. Arrival cancellation and image
seal isolation have a host test; the GPU parity cases above are text.

### Replay between decode rounds

After the idle-only trial, `2ee31bb2` adds `TF_DS_CANONICAL_ACTIVE=1`
on top of `TF_DS_CANONICAL_PREFILL=1` on the head. It allows one normal
512-row hop from a fine checkpoint to a full boundary after at least 32
decode rounds, with one or two active streams, a free lane and no queued
work, cancellation or suspended prompt. Larger hops or a live overlap wait
for idle unless replaced by another completed turn. The same cache and
image guards apply. This is time sharing, not asynchronous GPU execution:
a request arriving mid-chunk may wait for that chunk. Check for
`decoding=1` or `decoding=2` on the save line. The idle measurements above
do not measure this mode.

### Fused grouped MoE

These measurements predate upstream [#119](https://github.com/Shoestring-dev/StrixFold/pull/119).
For the newer launcher use `TF_DS_EXPERTS_FUSED=0` for the control and
`TF_DS_EXPERTS_FUSED=1` for fusion (now the default). The launch grid
differs from the one measured below.

On the tested build, `TF_DS_GROUPED_MOE=1` on **both**
HIP ranks dispatches the kit's persistent fused gate/up and down tasks
after decode preparation. Leave `TF_DS_ORDERED_EXPERTS=0`: the fused path
requires per-expert publication. 2D and missing specializations use
separate launches. Rebuild the HIP kit together with the binaries.

Median of three sampled 128-token bursts per level after one 32-token
warmup per level. Small independent prompts, fixed seeds, 54/54 generated
token digests matched. Each column pair is separate launches / fused.

| Agents | Aggregate decode tok/s | Wall tok/s | Median p95 gap (ms) |
|---:|---:|---:|---:|
| 1 | 46.83 / 47.79 | 42.69 / 43.44 | 74 / 72 |
| 7 | 72.64 / 72.54 | 71.54 / 71.47 | 302 / 217 |
| 10 | 77.11 / 78.71 | 76.41 / 78.00 | 417 / 415 |

At seven agents the median decode difference was -0.15%; at one and ten
it was about +2%. The first measured burst often ran slower than the next
two. These sequential runs do not establish a general speedup. Keep fusion
opt-in pending longer, interleaved tests. Neither experiment measured the
two switches together.

### Reproduction

On fresh isolated servers, set `TF_DS_LOGITS_SHA=1` on the head. Run the
following for the control, repeat the agent commands with only fusion on
(changing the output filenames), and repeat the canonical command with
only replay on (adding `--warm` and changing the output filename).

```bash
python3 tools/bench_agents.py --levels 1 7 10 --tokens 32 --modes sampled --reps 1 --out prime.jsonl
python3 tools/bench_agents.py --levels 1 7 10 --tokens 128 --modes sampled --reps 3 --out control.jsonl
python3 tools/check_canonical.py --edited deepseek-v4.1-flash-1214-uncensored --out control.json
```

Archived [control](benchmarks/1214/agents-grouped-control.jsonl) and
[fused](benchmarks/1214/agents-grouped-fused.jsonl) measurements include
the token digests. Verify the archived replay results offline:

```bash
d=docs/benchmarks/1214
python3 tools/check_canonical.py --compare "$d"/canonical-{control.json,control-logits.jsonl,idle.json,idle-logits.jsonl}
```

## Expert kernels and cold prefill

The K2=5 kernel branch (`b3a4d769`) adds a tiled path for the 1214 expert
width. The microbenchmark used rank 0, layer 18, all 384 routed experts
plus the shared expert, fixed synthetic inputs and random routing. These
are median host launch plus synchronization times over ten alternating
pairs after two warmups, not whole-model speedups.

| Rows | Grouped ms | Tiled ms | Ratio | Normalized RMS error |
|---:|---:|---:|---:|---:|
| 256 | 25.70 | 12.61 | 2.04x | 7.13e-6 |
| 1,024 | 39.42 | 17.22 | 2.29x | 6.74e-6 |
| 2,048 | 59.72 | 24.86 | 2.40x | 6.69e-6 |

The early end-to-end comparison went from 1,393 to 1,430 prefill tok/s
at 6,121 tokens (median of three) and 1,372 to 1,512 at 16,021 tokens
(one run). That build also incorporated upstream changes. The layer and
early end-to-end figures are from run notes, not the JSONL below.

The instrumented baseline spent **501.5 ms per chunk on gathers**, 324.7
on MoE, 216.7 on Engram and 158.1 on attention. Profiling disables graphs
and split overlap, so these are diagnostic phase times. Direct AIO reduced
hash plus read time per decode round from 1.023 to 0.691 ms but did not
help prefill. We kept buffered prompt reads alongside direct decode AIO.

The next sweep compares [11482688](benchmarks/1214/mtu1500.jsonl) with
[dbeef5df](benchmarks/1214/fresh.jsonl), including one-time dense Engram
weight exchange (`bc111bc0`). One cold run each, different seeds to avoid
persistent hits, greedy, no thinking, 128 generated tokens. Both used the
same MTU. There was no jumbo-frame comparison.

| Prompt tokens | Prefill tok/s before / after | TTFT s before / after | TCP sent GB before / after |
|---:|---:|---:|---:|
| 8,192 | 1,498 / 1,559 | 5.47 / 5.26 | 8.47 / 7.76 |
| 32,768 | 1,542 / 1,605 | 21.27 / 20.43 | 32.40 / 29.38 |
| 131,072 | 1,425 / 1,532 | 92.12 / 85.64 | 128.48 / 116.23 |
| 409,600 | 1,241 / 1,367 | 330.74 / 299.75 | 406.10 / 362.13 |

At 400K, a cold read alone could consume almost a 300 s client deadline.
Other traffic affected some append and replay rows. Do not interpret the
outlying cold decode sample as a multi-fold decoder gain.

## Incremental prefill and tokenizer

With bounded TCP sends (`d8b4a98d`), we tested smaller DMA stages and
overlapping the next layer's full-width Engram projection with attention
and feed-forward communication (`634afa97`). This keeps the original chunk
boundaries. It does not enable experimental split reshaping.

| Cached prefix | Suffixes | Prefill time ms before / after | Reduction |
|---:|---|---:|---:|
| 8,192 | 6 short, 256-511 | 4,285 / 3,865 | 9.8% |
| 8,192 | All 19 | 27,218 / 26,146 | 3.9% |
| 32,768 | 11 short, 128-511 | 7,199 / 6,582 | 8.6% |
| 32,768 | All 18 | 21,482 / 20,656 | 3.8% |

All 39 prompt-logit and generated-token digests matched, including two
cold requests. The 37 follow-ups resumed at their intended offsets.
Use `pf-base` vs. `pf-full` and `pf-base32` vs. `pf-full32`. The unnumbered
`pf-pipelined` is a rejected half-width experiment, not the final path.

| Rejected 8K trial | Cached time saved | Output / logits mismatches |
|---|---:|---:|
| DMA helper at 5 MiB (`pf-async`) | -3.2% | 0 / 0 |
| 25 MiB proxy slots (`pf-proxy`) | -0.3% | 0 / 0 |
| Adaptive bits 1+2 (`pf-adaptive`) | 3.2% | 6 / 8 |
| Half-width Engram (`pf-engram`) | 3.3% | 3 / 7 |
| Half-width plus smaller stages (`pf-pipelined`) | 3.6% | 3 / 7 |

Longer sweeps added reuse of exact BPE piece outputs within a single
changed segment (`de371fb0`). Each sweep had a cold prefix plus 512 tokens,
then 15 cached requests with 128-8,192 fresh tokens. Greedy, no thinking,
drafts on, 64 generated tokens. Columns are **baseline / full-width
overlap / overlap plus BPE piece reuse**.

| Prefix | Cold prefill tok/s | Mean short TTFT ms | Mean cached TTFT ms | Cached decode tok/s |
|---:|---:|---:|---:|---:|
| 128K | 1,573 / 1,596 / 1,594 | 817 / 748 / 719 | 1,537 / 1,527 / 1,475 | 48.2 / 48.1 / 48.3 |
| 400K | 1,421 / 1,428 / 1,432 | 1,078 / 1,010 / 921 | 1,970 / 1,932 / 1,853 | 48.0 / 48.3 / 48.4 |

All 32 unique prompt and output digests matched across the three builds.
The CPU-only 400K synthetic encoding fell from 625.1 to 348.1 ms, while
low-reuse random identifiers rose from 189.5 to 195.7 ms. Synthetic
repetition favors the cache. There was no material decode gain.

## Decode and long histories

We ported selected work from [PR #96](https://github.com/Shoestring-dev/StrixFold/pull/96)
and integrated it with the 1214 layout. Build `6c865728` uses partial
head results for supported sampling, reuses earlier graph stages and
overlaps attention and shared-expert work. Unsupported modes keep the
full-logit path. The sampled rows average two 112-token bursts; the
others use one 160-token burst. See `agents-{control,overlap}` and
`agents-long-{control,three}`.

| Workload | Original wall tok/s | New wall tok/s |
|---|---:|---:|
| 7 sampled | 69.99 | 72.47 |
| 10 sampled | 74.53 | 77.38 |
| 7 mixed greedy and sampled | 55.90 | 58.61 |
| 7 greedy | 62.27 | 73.15 |
| 7 sampled plus one competing 32K prefill | 27.80 | 29.19 |

The last row counts only the seven active clients. They received 342
chunks during prefill instead of 119, but the competing prompt's TTFT
rose from 25.53 to 30.23 s. A separate six-client draft bypass trial
showed no clear throughput gain; the list-only cold control was itself
unstable across restarts. We did not adopt a fixed bypass threshold.

For long cached histories, `e492780d` sizes decode index searches by
the deepest live position. Fine tails (`7740ab66`) add one 512-aligned
text checkpoint in RAM after the last complete 2,048-token block.
The first attempt changed 9 of 17 seeded replies. Tracing found the
first difference in layer 1 BF16 Engram values, even on first use.
The fix (`69e63d84`) preserves the split projection and replay calls
and avoids leaving exactly 128 encoder rows. It matched 17/17 outputs
and 53 boundary-sweep logit digests.

One burst each, primed histories of 67,893-131,788 tokens, 320 generated
tokens per client, thinking on, fixed seeds. Compare `agents-context-control`
with `agents-context-fixed`. The `kv`, `batch` and `both` files are earlier
ablations; do not use the fastest uncorrected run as a parity result.

| Agents | Fresh tokens before / fixed | Last TTFT s before / fixed | Wall tok/s before / fixed |
|---:|---:|---:|---:|
| 7 | 8,281 / 3,673 | 9.24 / 5.77 | 52.58 / 52.60 |
| 10 | 11,175 / 5,031 | 11.98 / 8.40 | 58.94 / 63.91 |

The main gain was less reprocessing. These were not simultaneous cold
500K prompts, and the 512-token RAM tails are distinct from the later
32K resumable states.

## Fair admission and short packing

The control is `28adf62e`, after initializing shared-expert events and
streams to fix a teardown crash. Fair admission (`37eeca12`) yields a
decode round after a 250 ms budget of completed admissions. It cannot
preempt a kernel. Short packing (`3ba97df8`) combines routed MoE work for
two compatible 64-511-row text passes, without sharing attention, KV or
output heads. It never waits for a partner.

[SparkDash collector](https://github.com/MiaAI-Lab/sparkDash/blob/1a728d0fecb86f996f4bb61d726fa2bde6fa6b0e/server/collectors/DecodeBench.js):
32-token warmup, two ascending sweeps, prose, thinking on, temperature
0.7, top-k 20, 400 output tokens per client, no forced seed. Cells give
**aggregate decode tok/s / mean TTFT ms**. The C1 variation shows why we
do not attribute every difference to packing.

| Agents | Control | Fair | Pack | Both |
|---:|---:|---:|---:|---:|
| 1 | 32.5 / 405 | 32.2 / 396 | 37.1 / 398 | 33.6 / 399 |
| 2 | 46.2 / 647 | 45.8 / 673 | 51.6 / 635 | 49.3 / 679 |
| 4 | 59.6 / 1058 | 59.6 / 1173 | 61.7 / 978 | 62.3 / 1060 |
| 7 | 75.2 / 1672 | 74.2 / 1971 | 76.2 / 1449 | 75.8 / 1579 |
| 10 | 82.8 / 2293 | 82.7 / 2848 | 85.9 / 1910 | 83.8 / 2173 |

Cached agents, independent seeded histories of 10,549-18,098 tokens,
320 output tokens each, one burst per level. Cells give **wall tok/s /
last TTFT s / maximum gap s**. All 24 output hashes, prompt lengths and
cache offsets matched the control in each configuration.

| Agents | Control | Fair | Pack | Both |
|---:|---:|---:|---:|---:|
| 1 | 30.0 / 0.73 / 0.13 | 33.4 / 0.76 / 0.14 | 34.3 / 0.75 / 0.17 | 30.3 / 0.75 / 0.13 |
| 2 | 37.4 / 1.93 / 1.15 | 41.1 / 2.01 / 1.19 | 44.4 / 1.92 / 1.15 | 37.4 / 1.99 / 1.17 |
| 4 | 50.2 / 3.29 / 2.54 | 55.0 / 3.60 / 1.03 | 56.6 / 3.33 / 2.59 | 50.1 / 3.60 / 1.02 |
| 7 | 52.9 / 6.63 / 5.63 | 59.4 / 7.32 / 1.26 | 61.0 / 6.42 / 5.51 | 54.6 / 7.21 / 1.61 |
| 10 | 59.1 / 8.75 / 8.17 | 66.0 / 9.94 / 1.28 | 67.1 / 8.68 / 8.04 | 62.6 / 9.60 / 1.54 |

At ten clients, both settings reduced the maximum pause by 81% but
added 0.85 s to last TTFT. Fair alone gave the shortest maximum pauses
at seven and ten. We kept both for mixed workloads. The native control
profile used 14.65 and 15.29 rows per verification round at seven and
ten clients out of 16 available. MoE was the largest measured decode
phase (59.6 and 60.7 ms per round). Phase profiling disables graphs and
does not exercise the HTTP admission policy.

## Experiments left off

These are different builds from the serving branch. The results below
explain why we kept them separate.

### Ordered experts, adaptive drafts and wider pairs

On `local-1214`, `edc52e1f` omits redundant expert publication on the same
stream; `23483de6` bounds draft offers under pressure. The second of two
128-token sampled bursts gave the following wall tok/s. All 34 outputs
per run matched. Neither change consistently beat same-build variation.

| Agents | Serving control | Ordered | Adaptive | Same build, both off |
|---:|---:|---:|---:|---:|
| 7 | 64.02 | 63.92 | 63.14 | 65.21 |
| 10 | 68.86 | 69.50 | 69.59 | 69.37 |

The first wider packing trial (`f8a10c17`, up to 1,024 rows per prompt)
took 12-17% longer than ordinary split prefill on three eight-client
bursts. Overlapping gathers between partners (`42b26c7c`) improved the
synchronous wide implementation, but versus production maximum gaps grew
71-84%. Wall throughput changed by -2.5% to +8.1% across cold and cached
seven- and ten-client cases (two-run means, `overlap-1214-*`).

Next, `e4b620d1` yielded one decode round between encoder and suffix when
another stream was generating. The table shows **production / continuous
wide / yielding wide**, two bursts per case, 320 tokens per client. Cold
prompts had 512-1,024 fresh rows; cached had 512-640 after 8,192 reused.

| Case | Agents | Max gap s | Mean TTFT s | Wall tok/s |
|---|---:|---:|---:|---:|
| Cold | 7 | 1.28 / 2.67 / 1.44 | 4.10 / 4.51 / 4.74 | 62.19 / 66.37 / 66.48 |
| Cold | 10 | 1.25 / 2.49 / 1.45 | 5.66 / 6.03 / 6.38 | 73.65 / 73.29 / 73.25 |
| Cached | 7 | 1.00 / 1.71 / 1.17 | 3.43 / 3.55 / 3.77 | 63.07 / 69.56 / 69.35 |
| Cached | 10 | 0.97 / 1.76 / 1.22 | 4.76 / 4.79 / 5.03 | 72.89 / 74.78 / 74.06 |

All 28 pairs yielded in the interruptible build. Both wide builds matched
the 68 output hashes, lengths, offsets and logit signatures. Yielding cut
pauses by 31-46% versus continuous wide but did not beat production gaps.
The later 32K long-prompt rotation is a different mechanism.

### TCP striping and USB4STREAM

On TCP, alternating sends in 256 KiB units rather than draining one socket
first reached 20.84 and 21.02 Gbit/s per direction on 4 MiB exchanges,
versus 16.38-16.71 unbounded in the first series. In the corresponding
single-pass inference sweep, 32K cold prefill rose from 1,587 to 1,643
tok/s. Retransmits rose from 6.89 to 10.07 MB. The receive errors did
not disappear. See `wire-{base,128,256}`.

The isolated `serve-1214-hybrid` branch (`7ced66a6`) sends small decode
and draft gathers over two checksummed USB4STREAM devices. The cutoff is
per rank before striping. Control, large transfers and prefill use TCP.
A bad payload or timeout aborts the pair; there is no mid-gather fallback.
Earlier large stream-only transfers had timed out.

Median of three 192-token bursts at each level, synthetic short prompts.
One link negotiated 20 and the other 40 Gbit/s. The gap column is the
median of the bursts' p95 chunk gaps. See `agents-1214-usb4-*`.

| Routing | 7 decode tok/s | 10 decode tok/s | 7 gap ms | 10 gap ms |
|---|---:|---:|---:|---:|
| TCP | 80.92 | 89.34 | 163 | 218 |
| Hybrid 128 KiB | 80.49 | 88.06 | 150 | 160 |
| Hybrid 256 KiB | 78.06 | 85.49 | 160 | 217 |
| Hybrid 32 KiB | 83.27 | 84.94 | 153 | 218 |
| TCP repeat | 81.77 | 85.47 | 195 | 205 |

All 51 output digests per trial matched the TCP reference. The 128 KiB
case is worth a longer latency trial. No setting improved throughput at
both loads consistently, so the serving branch stays on TCP.

## Dual model routes

One distributed model serves both the standard and edited routes.
The latter applies a rank-2 edit at 62 projections. Cache keys and graph
selection distinguish variants; mixed decode splits into homogeneous
groups. The two routes share the ten slots. No donor or weights are here.

[Build 441f0282](benchmarks/1214/variants-441f0282.jsonl): two 64-token
waves per cell, thinking enabled, temperature 0.7, top-k 40, top-p 0.95,
seed 1214 plus task index. Each cell is mean wall tok/s.

| Agents | Standard | Edited | Mixed |
|---:|---:|---:|---:|
| 1 | 38.1 | 39.7 | 37.7 |
| 7 | 62.5 | 63.8 | 57.6 |
| 10 | 68.8 | 70.4 | 63.0 |

Mixed at one alternated variants; seven used 4:3 then 3:4; ten used 5:5.
All 108 requests matched the corresponding variant's reference digest.
Both routes also restored 8,192 tokens from distinct disk keys after a
restart on 8,724-token test prompts. This checks routing, not model quality.

## Latest serving changes

The runtime at `b62d1fca` includes the above serving changes, incremental
tool-call streaming and two newer patches:

- `756506a7`: save the window rings along with completed KV blocks every
  32,768 tokens before replay. A retry can resume at the longest available
  matching state. The cache is bounded and asynchronous, so the newest
  checkpoint is not guaranteed to survive.
- `b62d1fca`: rotate two long prefills at safe boundaries if both fit.
  Keep both live extents and rebind the image rows on each turn. The
  slot count stays ten. See [HIP adapter notes](../tools/dsv41-hip/ADAPTER.md#long-prompt-prefill-and-retry).

The native HIP build passed. Host tests exercised cancellation, restoring
the 65,536-token checkpoint after reopening both tiers, and a switch
mid-image over a socket pair. **No GPU parity or performance result yet
for these two patches.** Do not attribute earlier results to them.

## Reproduce the comparisons

From the serving branch root, these commands only read the archive and
do not contact a server. Python 3.11+ is sufficient.

```bash
d=docs/benchmarks/1214
python3 tools/report_sparkdash.py "$d"
python3 tools/report_packed.py "$d" --repeat
python3 tools/report_packed.py "$d" --interrupt
python3 tools/dsv41-hip/compare_suffixes.py --groups "$d/pf-base.jsonl" "$d/pf-full.jsonl"
python3 tools/dsv41-hip/compare_suffixes.py --groups "$d/pf-base32.jsonl" "$d/pf-full32.jsonl"
for k in 128 400; do
  python3 tools/dsv41-hip/compare_suffixes.py --groups \
    "$d/pf-base$k.jsonl" "$d/pf-pipelined$k.jsonl" "$d/pf-pieces$k.jsonl"
done
```

For **new GPU trials**, reserve an isolated pair with matching binaries,
kernel kits and settings, a separate cache, and no competing requests.
The [HIP guide](../tools/dsv41-hip/BUILD_AND_RUN.md) covers the underlying
build, not conversion of this specific pack. Historical settings included
`TF_DS_ADAPTIVE_PREFILL=12` (bits 4 and 8), `TF_DS_CONTEXT_BATCH=1`,
`TF_DS_PACK=1`, `TF_FILL_ADMIT_MS=250`, `TF_FILL_SLICE_MS=1000`,
`TF_FILL_ROUNDS=3`, `TF_FILL_CUT_IN=1024` and `TF_DS_FILL_IMAGES=1`.
These describe the later serving setup, not every control. The historical
runs predate the [replay-floor default change](https://github.com/Shoestring-dev/StrixFold/issues/85).
Use the floor on both ranks and regenerate matched controls when comparing builds.

The following examples **send requests**. The agent harness expects
`dsv41` on loopback port 18080. The variant harness needs both advertised
model IDs. For SparkDash use the pinned collector above, Node 22, undici 7
and Linux interfaces named thunderbolt0 and thunderbolt1. Use distinct
output files and rerun the same workloads on a control first.

```bash
out=$(mktemp -d)
python3 tools/dsv41-hip/profile_cluster.py --url http://127.0.0.1:18080/v1/chat/completions \
  --model dsv41 --sizes 8192 32768 131072 409600 --out "$out/prefill.jsonl"
python3 tools/bench_agents.py --levels 7 10 --tokens 320 --modes sampled --reps 1 \
  --long-prefix 65536 --out "$out/long.jsonl"
python3 tools/bench_variants.py --out "$out/variants.jsonl"
node tools/sparkdash.mjs "$SPARKDASH_DIR" "$out/dash.jsonl" 2
```

Use `--reference` with the agent harness for matched comparisons.
The wider-pair generator `tools/check_packed.py` lives on `local-1214`,
not this serving branch. The rejected builds and historical wire formats
are for isolated tests only. Never mix revisions across ranks.
