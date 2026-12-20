# StrixFold: DeepSeek V4.1 Flash 1214 on two Strix Halo hosts

This is a downstream fork of [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold)
originally based on `89dd6b71`. **`main`** integrates upstream through
`01422f13` with the serving patches and experimental branches. The deployed
runtime is **`2ee31bb2`**, included in main. It targets the
[Mia 1214 EXL3 2.9 bpw pack](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
on two gfx1151 hosts connected by two USB4 networking links. Weights, edit tensors,
site-specific launchers and compiled binaries are not included.

**[Experiment report and reproduction commands](docs/EXPERIMENTS-1214.md)**
| [Benchmark records](docs/benchmarks/1214/)
| [Upstream build guide](tools/dsv41-hip/BUILD_AND_RUN.md)

## Serve standard and uncensored DeepSeek simultaneously

**One loaded checkpoint, two OpenAI-compatible model IDs.** Different
clients can use both variants concurrently on the same pair of Strix Halo
hosts. Select the variant with the request's `model` field. Switching routes
does not unload the model or require a second copy of the full checkpoint.

| Model ID in our deployment | Variant |
|---|---|
| `deepseek-v4.1-flash-1214` | Standard, unmodified base |
| `deepseek-v4.1-flash-1214-uncensored` | Base with the uncensored rank-2 edit applied at 62 projections |

Both routes share **10 concurrent chat slots** and one KV memory pool.
Cache keys are separate per variant. The scheduler groups decode work by
variant, so concurrent chats do not mix weights within a batch.

To enable both routes on HIP, register the standard ID with `--alias` on
the server. On **both ranks**, set `TF_DS_EDIT` to the matching edit file,
`TF_DS_EDIT_SHA256` to its SHA-256 digest and `TF_DS_EDIT_MODEL` to the
uncensored ID. The edit file is not bundled.

In the [dual-route benchmark](docs/EXPERIMENTS-1214.md#dual-model-routes)
on build `441f0282`, five standard and five uncensored chats together
achieved **63.0 aggregate tokens/s**, versus 68.8 for ten standard chats.

## What changed for 1214

| Area | Applied changes | Selected commits |
|---|---|---|
| Model and HIP | Mia checkpoint layout, tiled K2=5 prompt experts, llama-swap timings | `b3a4d769`, `11482688` |
| Prefill | Exchange dense Engram weight halves once, overlap full-width projections with communication, reuse exact BPE pieces within a segment | `bc111bc0`, `634afa97`, `de371fb0` |
| Communication and decode | Bound striped TCP writes; exchange argmax or top-k candidates when supported; overlap attention and shared-expert work | `d8b4a98d`, `210e9917`, `4f22d494`, `3881e02c` |
| Concurrent agents | Context-aware decode widths, 512-token RAM tails with corrected replay, a soft admission budget and short text pairs sharing routed MoE work | `e492780d`, `69e63d84`, `37eeca12`, `3ba97df8` |
| API | SSE keepalives, incremental DSML tool arguments including after reasoning, standard and edited model IDs sharing one distributed model | `dd5f3bc8`, `4afa9481`, `441f0282` |
| Long prompts | Resumable KV states every 32,768 tokens; rotate two unfinished text or image prefills while preserving each slot | `756506a7`, `b62d1fca` |
| Follow-up turns | Replay committed replies through prompt kernels when idle or between light decode rounds; preserve variant and image keys | `5312a854`, `2ee31bb2` |
| HIP runtime | Mixed Mia compressor dispatch, single scheduler accounting per round, optional persistent fused grouped experts | `c710a54f`, `54027604`, `e87f8a0b` |

Our serving configuration allows **10 simultaneous chats**, up to 1,003,502
usable positions per chat including output, sharing a pool of 5,263,360 positions.
This does not reserve ten 1M windows. Both ranks must use a matching build and kit.
See the [scheduler and retry notes](tools/dsv41-hip/ADAPTER.md#long-prompt-prefill-and-retry).

> **Before serving multiple users:** follow the
> [upstream replay-floor change](https://github.com/Shoestring-dev/StrixFold/commit/ddfca19c98fb4ccb6e5048528613f5dd6c9b0b5c).
> Set `REPLAY_FLOOR=1` in the HIP launcher config or `TF_DS_REPLAY_FLOOR=1`
> on both ranks when launching directly. With it off, a short final chunk
> can read attention keys from a previous request ([#85](https://github.com/Shoestring-dev/StrixFold/issues/85)).

### December 19 upstream integration

- [#118](https://github.com/Shoestring-dev/StrixFold/pull/118) overlaps
  expert reads and uploads, loads the tokenizer alongside the engine and
  reports startup timings. Use `LOAD_RING=0` for the older loader.
- [#119](https://github.com/Shoestring-dev/StrixFold/pull/119) brings fused
  experts, Engram reads, attention overlap, combined collective kernels
  and asynchronous readback. Several paths already existed here. The
  upstream fused launcher is now the default. Use `EXPERTS_FUSED=0` on
  both ranks for separate launches. For direct starts, the old
  `TF_DS_GROUPED_MOE` is a fallback for `TF_DS_EXPERTS_FUSED`.
- [#120](https://github.com/Shoestring-dev/StrixFold/pull/120) shares
  temporary storage across split halves. Packed agents still need separate
  inputs, routing, draft taps and logits. `PREFILL_CHUNK_ROWS=2048` remains
  the default; optional 4096-row passes stop at checkpoint boundaries.
- [#117](https://github.com/Shoestring-dev/StrixFold/pull/117) can reuse
  decode states every 128 tokens. **Leave `REPLY_STATES=0` for reproducible
  replay.** Using decoded states can change subsequent output. Background
  canonical prefill runs only with reply states off and 2048-row passes.

Rebuild both ranks and the matching HIP kit together. The results below
predate this integration; they do not measure its incremental effects.

## Results from this fork

| Workload | Comparison | Result |
|---|---|---|
| 409,600-token cold prompt | Original vs. dense Engram exchange + buffered prefill | 1,241 to 1,367 fresh tokens/s |
| 10 cached agents, 68K to 132K histories | Original vs. context batching + corrected fine tails | 11,175 to 5,031 fresh tokens; slowest first token 11.98 to 8.40 s |
| 10 cached agents, shorter histories | Control vs. short packing + fair admission | Longest stream gap 8.17 to 1.54 s; slowest first token 8.75 to 9.60 s |
| 10 SparkDash prose streams | Same admission comparison | 82.8 to 83.8 aggregate decode tokens/s |

### What improves with concurrent sessions?

With **seven cached agents**, batching by context and retaining finer KV
checkpoints reduced the slowest first token from 9.24 to 5.77 seconds
(-38%) while wall throughput stayed near 52.6 tok/s. At **ten agents**,
the same change cut fresh input by 55% and raised wall throughput from
58.94 to 63.91 tok/s (+8.4%). Less repeated prompt work freed time for
generation. In a separate shorter-history test, packing compatible prompts
and limiting admission time let already-running agents resume sooner:
the longest ten-agent streaming pause fell 81%, but the last agent waited
0.85 seconds longer for its first token. These gains are not additive.

On the newer grouped decode control, one, seven and ten agents generated
**46.8, 72.6 and 77.1 aggregate tok/s**, respectively. More sessions
share model work, but also compete for GPU time: these are totals, not
per-user rates. Optional fusion added about 2% at ten and nothing at
seven, so it stayed off on that build. Wider packing, adaptive draft offers and hybrid
USB4STREAM also remain experimental.

See [live measurements and collection](docs/EXPERIMENTS-1214.md#production-throughput)
for the active replay results and the 10-second throughput recorder.

## Branch guide

| Branch | Purpose |
|---|---|
| `serve-1214-variants` | Earlier two-route serving snapshot with long-prompt recovery |
| `serve-1214-streaming` | Single-model streaming baseline |
| `serve-1214-hybrid` | Isolated USB4STREAM/TCP transport trial |
| `local-1214` | Experimental integration, including wider packing, overlap and yielding |
| `hip-k2-5` | Standalone expert-kernel patch for review |
| `main` | Integrated upstream and downstream patches, including cached follow-up admission and persistent vision embeddings |

Selected decode changes come from [StrixFold PR #96](https://github.com/Shoestring-dev/StrixFold/pull/96).
The rank-k edit support builds on [dryob's work](https://github.com/dryob/StrixFold/commit/4dfe8ff50f756012ab2531ddee4ad56c270ec443).
See the [experiment report](docs/EXPERIMENTS-1214.md) for what we kept, rejected and why.

---

## Upstream StrixFold overview

The following overview, plots, performance comparisons and installation notes
are from Shoestring-dev and contributors, across 1017 and 1214 packs.
They are not measurements of this fork. The badges link to the upstream community.

[![Discord](https://img.shields.io/badge/Discord-StrixFold-5865F2?logo=discord&logoColor=white)](https://discord.gg/D4FgAJnKd9)
[![X](https://img.shields.io/badge/X-@Shoestring__Dev-000000?logo=x&logoColor=white)](https://x.com/Shoestring_Dev)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

**Run DeepSeek-V4.1-Flash on two AMD Strix Halo mini PCs.** StrixFold splits the model across both boxes over plain
USB4 networking or RDMA, with an AMD HIP backend and kernels written for Strix Halo (gfx1151).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/today-dark.svg">
    <img src="docs/img/today-light.svg" width="860" alt="DeepSeek-V4.1-Flash on two AMD Strix Halo boxes, December 2026: one chat 77.1 tokens per second writing code, prompt reading 1,524 tokens per second on a 64K-token prompt, eight chats at once 104 tokens per second in total">
  </picture>
</p>

<p align="center">
  <a href="docs/GETTING-STARTED.md"><b>Get started</b></a> ·
  <a href="docs/HARDWARE.md">Hardware</a> ·
  <a href="docs/RESULTS.md">Results</a> ·
  <a href="docs/COMMUNITY-RESULTS.md">Owners' numbers</a> ·
  <a href="https://discord.gg/D4FgAJnKd9">Discord</a>
</p>

## What it does

- **DeepSeek-V4.1-Flash, 1214 and 1017,** from the published EXL3 packs: [docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md).
- **Up to 1M tokens of context.** Prompt states are kept in memory, on disk if you turn it on, and as an opt-in inside
  replies, so long conversations and agents pick up where they left off instead of reading everything again.
- **Drafting that never changes the text.** Drafts on or off, the reply is the same token for token; on is faster.
- **Images,** read on the GPU with `MODALITIES=text_image`.
- **OpenAI and Anthropic APIs** with tool calls and structured output, and a guard against thinking loops for agent
  harnesses: [docs/AGENTS.md](docs/AGENTS.md).
- **Two ways to link the boxes:** plain USB4 networking over both cables, or RDMA through network cards or over the
  USB4 cables themselves: [docs/TUNING.md](docs/TUNING.md).
- **Checked builds.** An engine change merges only after a two-box run gives the same logits and replies as main.

## Upstream speed results

| | Tokens per second |
|---|---:|
| One chat, writing code* | **77.1** |
| Prompt reading, a 64K-token prompt, cold* | **1,524** |
| Eight chats at once, in total | **104** |

*Measured by our contributor twotwenty.

- Drafting is on, as shipped (`DRAFTS=1` in `serve.conf`).
- The same weights give the published two-DGX-Spark build's quality: MMLU-Pro 84.8%, HumanEval+ 92%.
- How each number was measured, and the history since the first run in October: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from owners' boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours with the
  **Results from your hardware** issue form.

## Built with the community

Most of what has made StrixFold steadier and more capable since November came from its contributors: 74 pull
requests from people other than us so far.

- **A pair that fails cleanly instead of hanging.** A lost or failed box now ends the pair rather than leaving the other
  one waiting: rank 0 watches the control links while idle ([derekwheel](https://github.com/derekwheel)), keepalive probes on the control link
  ([TheBeaninator](https://github.com/TheBeaninator)), a follower whose GPU failed stops at once and a late peer is waited for
  ([dturini12](https://github.com/dturini12)), and clean exits on a stop or a failed pair ([TheBeaninator](https://github.com/TheBeaninator), [jabata](https://github.com/jabata)).
- **A server that holds up under load.** A cap on queued requests that answers 429 with Retry-After, idle connections
  that give their memory back ([TheBeaninator](https://github.com/TheBeaninator)), and a failed round that ends every job it holds, plus the
  robustness fixes ported from upstream TensorFold ([dturini12](https://github.com/dturini12)).
- **Safer inputs.** Pictures checked and size-bounded before they are decoded, and a refused Engram row that no longer
  leaks its buffers ([dturini12](https://github.com/dturini12)).
- **More to run.** 1214 support, images on the GPU, prompt states on disk and inside replies, and a longer-reaching
  thinking-loop guard ([dturini12](https://github.com/dturini12)); RDMA ([TheBeaninator](https://github.com/TheBeaninator)), with Intel E810 cards and both cables at once
  ([tibcsi0407](https://github.com/tibcsi0407)).
- **Faster and leaner.** Faster decode, a faster start-up and about a quarter less GPU memory for prompt reading
  ([derekwheel](https://github.com/derekwheel)), plus prompt and decode trims ([dturini12](https://github.com/dturini12), [jabata](https://github.com/jabata), [StormstoutLau](https://github.com/StormstoutLau)) and
  idle proxy threads that stop burning CPU ([cc-bjojac](https://github.com/cc-bjojac), [dturini12](https://github.com/dturini12)).
- **More places to run it.** Fedora in rootless Podman ([derekwheel](https://github.com/derekwheel)), Framework Desktops on Ubuntu
  ([dineshr93](https://github.com/dineshr93)), Void Linux and the Acemagic F9A ([enncoded](https://github.com/enncoded)), and the cache and timing counters that help
  debug a pair ([jabata](https://github.com/jabata), [TheBeaninator](https://github.com/TheBeaninator)).

Thanks also to everyone who sent results, bug reports and test runs, on GitHub and in the
[Discord](https://discord.gg/D4FgAJnKd9).

## Runs on

Seven kinds of Strix Halo box so far: AMD Ryzen AI Halo, Bosgame M5, Framework Desktop, Minisforum MS-S1 Max, GMKtec
EVO-X2, Beelink GTR9 Pro and Acemagic F9A, on Debian, Ubuntu, Fedora and Void Linux. [docs/HARDWARE.md](docs/HARDWARE.md)
lists each and what to watch for.

## Get started

1. **New boxes:** [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step to a first answer and a
   benchmark. On Bosgame M5s, start with [docs/BOSGAME-M5.md](docs/BOSGAME-M5.md).
2. **With an AI coding tool:** read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first. It says what changes on your
   boxes and has the lines to give the tool.
3. **Check your downloads** with `tools/strixfold/doctor.py`.

StrixFold is built for systemd distributions. Void Linux with runit works too, as a worked example rather than a
supported platform: [docs/VOID-RUNIT.md](docs/VOID-RUNIT.md).

## Upstream test hardware

| | |
|---|---|
| Boxes | 2 × Bosgame M5: AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each, in their stock power mode |
| Link | two USB4 cables (thunderbolt_net) at 20 Gb/s per lane, MTU 1500 on both |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1214 or 1017 as an EXL3 2.9 bpw pack (about 211 GB), plus its Engram shards (203 GB). Not included: download them yourself ([docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md)). |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What StrixFold adds to TensorFold

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066));
  five are merged so far.
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables. RDMA too, over the USB4 cables or through network cards.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
- Kept prompt states, in memory and on disk, so a returning conversation skips re-reading what it already sent.
- Both DeepSeek-V4.1-Flash releases (1017 and 1214) and image input.
- Output checks (logits hashes and decode receipts) and the benchmark tools, so you can verify your own build.

The full list, file by file, is in [CHANGES.md](CHANGES.md).

## Build and run

The commands this port runs, in order (build, prepare the inputs, serve, check, benchmark), are in
[tools/dsv41-hip/BUILD_AND_RUN.md](tools/dsv41-hip/BUILD_AND_RUN.md). From new boxes, start with
[docs/GETTING-STARTED.md](docs/GETTING-STARTED.md): it puts the setup guides and these commands in order.

On a Bosgame M5 (same chip, ships with Windows), first follow [docs/BOSGAME-M5.md](docs/BOSGAME-M5.md): BIOS, Debian
13, the 7.2.7 kernel with Secure Boot on, ROCm 10.0, and the fans for long loads.

Driving it from an agent harness (tool calls, and keeping agents out of repeat loops):
[docs/AGENTS.md](docs/AGENTS.md).

Images: natively with `MODALITIES=text_image` (tools/dsv41-hip/ADAPTER.md 8.1), or for a text-only server through a
small local vision model that describes them and answers follow-up questions:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## Tuning the two boxes

What made the link between the boxes fast and steady (MTU, which traffic goes on which cable, TCP retransmit floors,
power settings) is in [docs/TUNING.md](docs/TUNING.md). Most of it applies to any two-box Strix Halo setup.

## Known limits

- Our numbers come from this exact setup. Other Strix Halo boxes, ROCm versions and cables may behave differently;
  what owners have found so far is in [docs/HARDWARE.md](docs/HARDWARE.md).
- Images are off unless `MODALITIES=text_image` is set. A request then takes at most 32 images (`MAX_IMAGES`),
  134,217,728 decoded pixels and 4,096 image tokens in all (`MAX_IMAGE_TOKENS` raises the last, up to 65,536); past
  any of them it is refused with a 400.
- Provided as-is. Issues are welcome; support is best effort.

## Community

Setup help, benchmarks, model recipes and two-box tuning are on the [StrixFold Discord](https://discord.gg/D4FgAJnKd9).
Bug reports are welcome there or as GitHub issues. Measured StrixFold on your own boxes? Send the numbers with the
**Results from your hardware** issue form and they go on [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md).
News and releases are also posted on X as [@Shoestring_Dev](https://x.com/Shoestring_Dev).

## Credits and licence

Apache-2.0, as upstream. TensorFold is by Ash Hart and the TensorFold contributors. The DeepSeek-V4.1 family this
builds on is by Bertholomus AI (Albert Lee). The EXL3 weight format follows ExLlamaV3 (MIT), credited in the kernel
files. Upstream's LICENSE and notices are unchanged; this fork's changes are listed in [CHANGES.md](CHANGES.md) and
the NOTICE file. Upstream's own README is kept at [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).
