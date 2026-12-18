# DeepSeek-V4.1-Flash (1214 / 1017) TP4 on SM120

A compatibility fork of [ormandj/sglang-deepseek-v41-flash-sm120](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120) (`v0.5.0`), carrying migrated correctness fixes from the [0731 project](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000), surgical `DeepSeek-V4.1-Flash-1214` DSML/RoPE backports, V4.1 literal-`<think>` tool-argument protection, and a validated four-GPU RTX PRO 6000 Blackwell (SM120) serving profile. [中文说明](README.zh-CN.md) · [Run guide](RUN.md) · [Test comparisons](TESTING.md) · [Validation record](compat/validation.json).

## Documentation by task

This project adapts the inference framework and operating profile for pinned model weights; it does not retrain or fine-tune the model.

| Reader / task | Start here |
| --- | --- |
| First deployment | [Quick start](#quick-start), then [run guide](RUN.md) |
| Operations and maintenance | [Engineering handbook](docs/ENGINEERING.md): sources, builds, resource planning, caches, migration, upgrade and rollback |
| Understand the changes | [Engineering retrospective](docs/RETROSPECTIVE.md): problems, evidence, fixes and tradeoffs |
| Evaluate measured behavior | [Test comparisons](TESTING.md): `v0.5.1-rc.1` (1214) validation, 1214 vs. 1017 comparison, and historical `v0.4.4-rc.4` records |
| Improve request quality | [Quality policies](docs/QUALITY.md): thinking activation, task profiles, held-out evaluation and speed limits |
| Build or publish a new artifact | [Build and publication rules](BUILDING.md), [changelog](CHANGELOG.md) |

The handbook and retrospective also have complete [Chinese](docs/ENGINEERING.zh-CN.md) [versions](docs/RETROSPECTIVE.zh-CN.md). Tests and machine-readable records remain the source for measurements; the documents link to those records rather than defining separate results.

## Acknowledgments and provenance

This work builds on two upstream open-source projects. We thank their maintainers and contributors for sharing the implementations, deployment recipes and validation work that made this fork possible:

- **[ormandj/sglang-deepseek-v41-flash-sm120](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120)** provides the primary V4.1 SM120 baseline (`v0.5.0`): pinned SGLang (`974831643f`), FlashInfer 0.7.2 + `fi-01`, DeepGEMM `v0.2.3.post2`, Triton 3.8.x + `tr-01`, the 30-patch SM120/DSPARK series, `--engram-config` CPU placement, and the TP4/EP2 serving recipe.
- **[Ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)** provides the 0731 four-GPU deployment experience and correctness patches migrated here. All 33 patches at commit [`79bbc00`](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000/commit/79bbc001db042fc85dc2b15e4175210eaec3e78e) are accounted for in the [migration record](compat/migration.json) (7 ported, 22 already equivalent, 4 not applicable).

This fork's contributions are the `v0.5.0` rebase for `DeepSeek-V4.1-Flash-1214`, 1214 DSML/RoPE backports (`#53065`, `#57242`, `#53094`), V4.1 literal-reasoning tool-argument protection (patch 42), CPU regression tests, restricted-network build fixes, configurable TP4 launcher, `scripts/verify-1214-acceptance.py`, and four-GPU Blackwell validation. Patch authorship and upstream pull-request links are retained below and in the [original 0731 patches](compat/upstream-0731/patches/). See [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE) for attribution and license details.

## Published scope

This repository currently publishes source, patches, launcher scripts, acceptance tooling and validation summaries for `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`. This repository does not currently publish a downloadable container image for `v0.5.1-rc.1`; build it locally on Linux amd64 following [BUILDING.md](BUILDING.md). The previous `1017` candidate remains tagged at `v0.4.4-rc.4`. The upstream stable image `ghcr.io/ormandj/sglang-deepseek-v41-flash-sm120:v0.5.0` does not include patches 31-42.

| Item | Profile |
| --- | --- |
| Target model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision `main` (drop-in compatible with `1017` weights) |
| Hardware | Four 96 GB RTX PRO 6000 Blackwell GPUs (SM120), working PCIe P2P, Linux amd64 |
| Parallelism | TP4 / attention DP1 / EP2; `--moe-a2a-backend none` |
| Speculation | DSPARK block 5, automatic SPS profiling (`auto`), compact ragged verification |
| Context / concurrency | 1,048,576 tokens per request / at most 16 running requests |
| KV / static memory fraction | FP8 E4M3 / `0.85` |
| Host memory | Engram tables use about 189 GiB (`--engram-config '{"placement": "cpu", "replication": "none"}'`); reserve >=260 GiB RAM or set `MAX_JOBS=2` on first cold JIT compile (`fused_moe_120`), qualified host has 503 GiB RAM |
| Storage | About 480 GiB for the checkpoint, additional image/build space, and a persistent compilation cache |
| API | OpenAI chat completions; default served model `deepseek-v4.1-flash-1214`, host port `18001` |

For shared-host deployments, set `HOST_PROFILE=shared` and an explicit `NUMA_MEMORY_NODE` matching the selected GPUs (uses HiCache ratio `0.1`, process-local THP disable, 16 CPU quota). See [shared-host instructions](RUN.md#shared-host-profile).

## Quick start

Use a Linux amd64 Docker host meeting the hardware requirements above. Build `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` following [BUILDING.md](BUILDING.md), download `deepseek-ai/DeepSeek-V4.1-Flash-1214`, and start the validated TP4 launcher:

```bash
git clone https://github.com/loon-hejw/sglang-deepseek-v41-flash-sm120-compat.git
cd sglang-deepseek-v41-flash-sm120-compat
bash scripts/build-compat.sh

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /srv/models/DeepSeek-V4.1-Flash-1214

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export CACHE_DIR=/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4
export GPU_DEVICES=0,1,2,3
# Set API_KEY in your environment to require bearer authentication.
# On memory-constrained hosts during first cold JIT compile, set MAX_JOBS=2.
bash examples/serve-compat-tp4.sh --dry-run
bash examples/serve-compat-tp4.sh
```

Once `/health` returns `200`, run the 12-case 1214 acceptance verifier:

```bash
python3 scripts/verify-1214-acceptance.py \
  --base-url http://127.0.0.1:18001 \
  --model deepseek-v4.1-flash-1214
```

The launcher selects only the four requested devices, mounts the model read-only and persists caches. It starts a detached container with restart policy `no` and retains it after exit. See [RUN.md](RUN.md) for lifecycle commands, shared-host limits and request presets.

## Validation summary (`v0.5.1-rc.1` on 4x RTX PRO 6000)

Tested on 2026-12-18 on four 96 GB NVIDIA RTX PRO 6000 Blackwell GPUs (SM120, PCIe P2P, no NVLink, dual Intel Xeon Platinum 8480+, 503 GiB RAM) serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` with `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` (`effective_tree`: `0bde2a4c690b6e6098b63775f50e26c826eafb43`):

- **Installed-image build & CPU gates**: `1,297 passed, 2 skipped (CUDA-only), 1,720 subtests passed`; source identity and dependency gates passed (`torch 2.14.1+cu130`, `triton 3.8.0`, `flashinfer 0.7.2`, `sgl-deep-gemm 0.2.3.post2`).
- **DSPARK SPS autotune**: 56/56 `(batch size, tier)` cells measured with `failed_cells: []`, `fit rms 0.120 ms`, `max residual 0.370 ms` (`bs=1, tier=6`: `11.55 ms/step`; `bs=16, tier=96`: `36.57 ms/step`).
- **1214 acceptance suite (`scripts/verify-1214-acceptance.py`)**: **12/12 passed**, covering parallel 3-tool streaming/non-streaming calls, DSML 4-space indentation preservation (`#53065`), literal closing-tag argument safety (`#57242`), literal `<｜deepseek_image｜>` safety, multi-image vision (`0.185 s`), 28.8K prefix caching (`1.798 s -> 0.162 s`, `99.5%` hit), and concurrency 1/4/16.
- **Patch 42 literal `<think>` in tool arguments**: passed both streaming and non-streaming with zero reasoning leak (`reasoning_content` length 0, exact argument string preserved).
- **Sustained thinking decode (512 tokens/req)**: `c=1` `200.63 tok/s` per request (TTFT `0.132 s`), `c=4` `538.66 tok/s` aggregate (`149.68 tok/s`/req, TTFT `0.221 s`), `c=16` `1,308.70 tok/s` aggregate (`89.40 tok/s`/req, TTFT `0.273 s`).
- **Deep context cold prefill (`185,626` prompt tokens)**: cold TTFT `8.819 s` (`21,048.4 tok/s`), warm prefix cache hit `185,600 / 185,626` (`99.99%`) with warm TTFT `0.414 s` (`21.3x` speedup).
- **30-minute continuous stability observation**: `61/61` health samples `200 OK`, 0 container restarts, 0 CUDA/NCCL/OOM log errors.

These measurements are **not a throughput benchmark or proof of complete sampling equivalence** across arbitrary workloads; deterministic inference is disabled and results reflect the documented four-GPU hardware and configuration. Full details and historical `v0.4.4-rc.4` (`1017`) comparisons are in [TESTING.md](TESTING.md) and [compat/validation.json](compat/validation.json).

## Source and patches

The image is built from four upstream commits recorded in [`stack.lock.json`](stack.lock.json) with their trees and every patch's SHA-256: SGLang `main` (`974831643f`), FlashInfer `main` (`453a7e2450`, 0.7.2), sgl-project DeepGEMM `v0.2.3.post2` (`b7f3816c7c`) and Triton `release/3.8.x` (`c01b6774b1`), on the `lmsysorg/sglang` CUDA 13.0.3 nightly (`20261029`), which supplies CUDA, PyTorch and vendor runtime libraries only. SGLang, FlashInfer, DeepGEMM and Triton are rebuilt from source. [`scripts/verify-patches.sh`](scripts/verify-patches.sh) fetches the official commits, applies the series and verifies every resulting tree.

SGLang series (42 patches), applied in order to the pinned SGLang commit:

| # | Patch | Origin | Change |
|---|---|---|---|
| 01 | `01-instanttensor-host-resident.patch` | [sgl-project/sglang#42919](https://github.com/sgl-project/sglang/pull/42919) | Host-resident weights (Engram tables) stay off the InstantTensor GPU stream |
| 02 | `02-engram-positioned-reads.patch` | [sgl-project/sglang#42920](https://github.com/sgl-project/sglang/pull/42920), on 01 | Parallel positioned reads fill each rank's host Engram shard |
| 03 | `03-sm12x-candidate-indexer.patch` | [sgl-project/sglang#42371](https://github.com/sgl-project/sglang/pull/42371) | V4.1 candidate indexer on SM12x through the paged decode path |
| 04 | `04-dsv41-ragged-verify-engram.patch` | [sgl-project/sglang#42718](https://github.com/sgl-project/sglang/pull/42718) | Packed compact-verify tokens mapped to their requests (replaces #40567) |
| 05 | `05-dspark-forced-budget-verify-all.patch` | [sgl-project/sglang#42711](https://github.com/sgl-project/sglang/pull/42711) | Correct SPS cost tables when profiling without a table |
| 06 | `06-flash-mla-sm120-split-buffers.patch` | [sgl-project/sglang#42714](https://github.com/sgl-project/sglang/pull/42714) | SM120 FlashMLA page-split buffers allocated once per size (captured graphs never write freed memory) |
| 07 | `07-dspark-confidence-relay-sync.patch` | [sgl-project/sglang#42717](https://github.com/sgl-project/sglang/pull/42717) | Every TP rank resolves the same relayed DSpark confidence |
| 08 | `08-forced-uniform-capture-token-key.patch` | [sgl-project/sglang#42713](https://github.com/sgl-project/sglang/pull/42713) | Forced-uniform compact captures keyed by token count, with a full-width layout |
| 09 | `09-dspark-sts-accept-labels.patch` | [sgl-project/sglang#42712](https://github.com/sgl-project/sglang/pull/42712) | STS calibration labels from the actual acceptance, unverified positions masked |
| 10 | `10-dsv4-fp4-indexer-exp2-free.patch` | [sgl-project/sglang#42861](https://github.com/sgl-project/sglang/pull/42861) | FP4 index keys decoded without `exp2` (bit-identical) |
| 11 | `11-sm120-mxfp8-skinny.patch` | [sgl-project/sglang#42865](https://github.com/sgl-project/sglang/pull/42865) | Split-K MXFP8 GEMM for tuned decode shapes at up to 16 rows |
| 12 | `12-mhc-mix-vec-reduce.patch` | [sgl-project/sglang#42864](https://github.com/sgl-project/sglang/pull/42864), ported | Vectorized mHC reduce; 160 K slices at SM120 decode |
| 13 | `13-mhc-prefill-stats-overlap.patch` | [sgl-project/sglang#42985](https://github.com/sgl-project/sglang/pull/42985), ported | Wide prefill overlaps the mHC mix stats with the TP all-reduce again |
| 14 | `14-pcie-ipc-gather.patch` | [sgl-project/sglang#42863](https://github.com/sgl-project/sglang/pull/42863) | TP4 logits and DSpark vocab gathers on FlashInfer PCIe-IPC |
| 15 | `15-bf16-skinny-lm-head.patch` | [sgl-project/sglang#42867](https://github.com/sgl-project/sglang/pull/42867) | Opt-in weight-streaming BF16 LM head GEMM at <= 16 rows (`SGLANG_ENABLE_BF16_SKINNY_LM_HEAD`) |
| 16 | `16-serving-coverage-warmup.patch` | [sgl-project/sglang#37541](https://github.com/sgl-project/sglang/pull/37541) | `--warmups serving_coverage`: real requests through every serving path, including power-of-two decode batches and image warmup |
| 17 | `17-dspark-sps-autotune.patch` | not yet upstream | `--speculative-dspark-sps-autotune off\|auto\|force`: fit the DSpark SPS cost table at startup from real decode steps, cached per configuration |
| 18 | `18-ragged-sub-width-tiers.patch` | [sgl-project/sglang#43011](https://github.com/sgl-project/sglang/pull/43011), rebased (closed upstream) | Opt-in ragged-verify tiers below one request's width (`SGLANG_RAGGED_VERIFY_SUB_WIDTH_TIERS`) |
| 19 | `19-dspark-verify-pad-last-row.patch` | [sgl-project/sglang#43374](https://github.com/sgl-project/sglang/pull/43374) | No top-p renormalization on compact-verify padding rows |
| 20 | `20-compact-verify-committed-seq-lens.patch` | [sgl-project/sglang#43225](https://github.com/sgl-project/sglang/pull/43225) | Compact verify passes committed CPU lengths to self-adding backends |
| 21 | `21-dsv41-candidate-scorer.patch` | [sgl-project/sglang#43401](https://github.com/sgl-project/sglang/pull/43401) | Paged decode consumer layers score only their candidate blocks |
| 22 | `22-dsv41-wo-a-fp8-weight.patch` | [sgl-project/sglang#43008](https://github.com/sgl-project/sglang/pull/43008) | SM120 decode/verify WO-A reads an exact FP8 weight copy (`SGLANG_DSV41_WO_A_FP8_COPY`) |
| 23 | `23-encoder-swa-replay-multimodal.patch` | [sgl-project/sglang#43241](https://github.com/sgl-project/sglang/pull/43241) | Warm up the image path on CUDA under encoder SWA bounded replay |
| 24 | `24-dsv41-indexer-prefill-tile-budget.patch` | [sgl-project/sglang#43376](https://github.com/sgl-project/sglang/pull/43376) | Prefill indexer score tiles sized from free memory, scratch counted, no padded copy (OOM fix) |
| 25 | `25-dspark-smoothed-budget-sizing.patch` | not yet upstream | Host verify-budget sizing from a per-request running average of lagged survival (opt-in) |
| 26 | `26-dspark-read-accept-no-alias.patch` | [sgl-project/sglang#42812](https://github.com/sgl-project/sglang/pull/42812), amended for #43790 | Copy DSpark folded accept results before next verify replay so TP ranks commit identical tokens under overlap scheduling with HiCache |
| 27 | `27-openai-error-envelope.patch` | [sgl-project/sglang#45130](https://github.com/sgl-project/sglang/pull/45130) | OpenAI routes return errors in OpenAI's error format |
| 28 | `28-openai-abort-finish-reason.patch` | [sgl-project/sglang#45132](https://github.com/sgl-project/sglang/pull/45132) | Aborted requests report as error or stop, never `finish_reason: "abort"` |
| 29 | `29-openai-stream-exception-frame.patch` | [sgl-project/sglang#45133](https://github.com/sgl-project/sglang/pull/45133) | Failed chat and completion streams end with an error frame and `[DONE]` |
| 30 | `30-flashinfer-cutlass-moe-workspace.patch` | upstream `v0.5.0` | FlashInfer CUTLASS MoE workspace sizing fix for SM120 high-concurrency batches |
| 31 | `31-compat-verify-penalties.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Restore additive and repetition penalties across DFLASH/DSPARK verify and skip gates |
| 32 | `32-compat-committed-penalty-state.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Track all committed speculative output tokens exactly once across batch reuse/filter/merge |
| 33 | `33-compat-tool-final-flush.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Flush all completed tool arguments once, including complete final name chunks |
| 34 | `34-compat-reasoning-prefix.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Hold trailing partial reasoning and tool markers in normal text |
| 35 | `35-compat-request-routing-key.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Preserve request routing keys when slicing batched generation requests |
| 36 | `36-compat-deepgemm-warmup-budget.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Skip DeepGEMM warmup when no supported shape fits available memory |
| 37 | `37-compat-draft-sentinel.patch` | [Ombori 0731](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) port; see [migration audit](compat/migration.json) | Keep degenerate Markov greedy draft rows within vocabulary bounds |
| 38 | `38-1214-dsml-keep-whitespace.patch` | [sgl-project/sglang#53065](https://github.com/sgl-project/sglang/pull/53065), backported | Preserve leading and trailing whitespace/indentation in DSML tool string arguments |
| 39 | `39-1214-dsml-closing-tag-in-arg.patch` | [sgl-project/sglang#57242](https://github.com/sgl-project/sglang/pull/57242), backported | Prevent premature truncation when DSML tool arguments contain literal closing tags |
| 40 | `40-1214-dspark-rope-lookahead.patch` | [sgl-project/sglang#53094](https://github.com/sgl-project/sglang/pull/53094), backported | Fix DSpark RoPE lookahead step alignment |
| 41 | `41-compat-cpu-regressions.patch` | Local regression tests; see [migration audit](compat/migration.json) | CPU regression coverage for migrated behavior and retained V4.1 DSML parsing |
| 42 | `42-v41-tool-literal-reasoning.patch` | Local V4.1 parser regression fix | Preserve literal think markers inside tool parameters across streaming/non-streaming boundaries (`tool_start_at_line_start = True` on `v0.5.0`) |

FlashInfer series, applied to the pinned FlashInfer commit:

| # | Patch | Origin | Change |
|---|---|---|---|
| fi-01 | `fi-01-sm120-mxfp8-default-tactic.patch` | [flashinfer-ai/flashinfer#6162](https://github.com/flashinfer-ai/flashinfer/pull/6162) | SM120 MXFP8 GEMM calls without a tuned tactic use the swap-AB 128x32 tile |

Triton series, applied to the pinned Triton commit:

| # | Patch | Origin | Change |
|---|---|---|---|
| tr-01 | `tr-01-release-3.8-dot-operand-remat.patch` | [triton-lang/triton#11940](https://github.com/triton-lang/triton/pull/11940), backported to `release/3.8.x` | Restore dot-operand rematerialization reuse on SM120 |

## License

The repository's own files are licensed under the [Apache License 2.0](LICENSE). Dependencies and derived patches retain their applicable upstream licenses and notices; the DeepSeek-V4.1-Flash weights are distributed by DeepSeek under the MIT License. See [NOTICE.md](NOTICE.md).
