# StrixFold: DeepSeek V4.1 Flash 1214 on two Strix Halo hosts

This is a downstream fork of [Shoestring-dev/StrixFold](https://github.com/Shoestring-dev/StrixFold)
originally based on `89dd6b71`. **`main`** integrates upstream through
`cb56a79a` with the serving patches and experimental branches. The deployed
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
seven, so it remains off. Wider packing, adaptive draft offers and hybrid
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
are from Shoestring-dev's **1017** baseline. They are not measurements of the
1214 fork. The badges link to the upstream community.

[![Discord](https://img.shields.io/badge/Discord-StrixFold-5865F2?logo=discord&logoColor=white)](https://discord.gg/D4FgAJnKd9)
[![X](https://img.shields.io/badge/X-@Shoestring__Dev-000000?logo=x&logoColor=white)](https://x.com/Shoestring_Dev)

TensorFold for AMD Strix Halo: DeepSeek-V4.1-Flash on two Strix Halo boxes, split across both over plain USB4
networking.

This is a fork of [TensorFold](https://github.com/ashhart/TensorFold) by way of
[Bertholomus AI's DeepSeek fork](https://github.com/bertholomus/TensorFold). It adds an AMD HIP backend, kernels
written for Strix Halo (gfx1151), and tensor parallel across two boxes over their USB4 ports. On two Ryzen AI Max+ 395
machines it runs DeepSeek-V4.1-Flash at about 72% of the speed of two NVIDIA DGX Sparks, with the same output quality.

![One chat: 52.8 tokens per second, against 13.3 for the previous engine and about 73 for two DGX Sparks](docs/img/one-chat.svg)

![Prompt reading: 1,543 tokens per second, against about 270 for the previous engine and 2,180 for two DGX Sparks](docs/img/prompt-reading.svg)

![Several chats at once: from 52.8 tokens per second for one chat to 108 for eight](docs/img/several-chats.svg)

## Upstream results (1017)

| | One chat | Prompt reading | Eight chats at once |
|---|---:|---:|---:|
| DwarfStar, the previous two-box engine (18 Oct 2026) | 13.3 tok/s | ~270 tok/s | |
| This port, first run (19 Oct) | 20.6 tok/s | 829 tok/s | |
| This port now | **52.8 tok/s** | **1,543 tok/s** | **108 tok/s** |
| 2 × DGX Spark, same weights (reference) | ≈73 tok/s | 2,180 tok/s | |

- One chat is 72.3% of two DGX Sparks; prompt reading is 70.8%.
- Writing speeds are with drafting on, the shipped default (`DRAFTS=1` in `serve.conf`). With it off, one chat writes
  about 32 tok/s. Drafting gives exactly the same text either way.
- Writing speed holds at long context: from an empty prompt to 48K tokens of context it drops about 4%
  ([Speed at long context](docs/RESULTS.md#speed-at-long-context)).
- Quality matches the Spark build: MMLU-Pro 84.8%, HumanEval+ 92%.
- Context windows from 16K up to 1M tokens.
- How each number was measured, with the raw tables: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from other people's boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours.

Setting up with an AI coding tool? Read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first: it says what changes on your boxes and
has the lines to give the tool. **New (November 2026):** tested on made-up boxes and on our own pair of Bosgame M5s, not yet on a
fresh pair. Tell us where it gets stuck.

New boxes? [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step from two AMD Ryzen AI Halo boxes
or two Bosgame M5s to a first answer and a benchmark. Owners also run it on Framework Desktops, Minisforum MS-S1 Maxes,
GMKtec EVO-X2s, Beelink GTR9 Pros, and Acemagic F9As paired with Bosgame M5s: [docs/HARDWARE.md](docs/HARDWARE.md) lists each and what to watch for.

StrixFold is built for systemd distributions. If you would rather not run systemd, it also works on Void Linux with
runit: [docs/VOID-RUNIT.md](docs/VOID-RUNIT.md) is the container route. That route is not maintained upstream, so treat
it as a worked example rather than a supported platform.

## Upstream test hardware

| | |
|---|---|
| Boxes | 2 × AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each |
| Link | two USB4 cables (thunderbolt_net), MTU 1500 on both |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1017 as an EXL3 2.9 bpw pack (211 GB), plus its Engram shards (203 GB). Not included: download them yourself. 1214 runs too: [docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md). |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What StrixFold adds to TensorFold

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066)).
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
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
