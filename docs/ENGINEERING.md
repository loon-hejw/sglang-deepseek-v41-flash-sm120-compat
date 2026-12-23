# DeepSeek-V4.1-Flash (1214 / 1017) / SGLang engineering handbook

[中文](ENGINEERING.zh-CN.md) · [Overview](../README.md) · [Engineering retrospective](RETROSPECTIVE.md) · [Test record](../TESTING.md)

Compiled on 2026-12-18 for operators and maintainers. This handbook covers inference-framework adaptation, container engineering and operating profiles for DeepSeek-V4.1-Flash-1214 (drop-in compatible with DeepSeek-V4.1-Flash-1017) on four SM120 GPUs under SGLang `v0.5.1-rc.1`. Model weights were neither trained nor modified. Experiment dates, samples and limits belong to the test records; this is not a live service-status page.

## 1. Deliverables and provenance

| Item | Current evidence (`v0.5.1-rc.1`) |
| --- | --- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`main`; shares identical `config.json` and tokenizer with `DeepSeek-V4.1-Flash-1017`) |
| Candidate target | `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` (source-first release; no public GHCR image published yet) |
| Upstream baseline | `ormandj/sglang-deepseek-v41-flash-sm120` `v0.5.0` (CUDA 13.0.3 base `nightly-dev-cu13-20261029-c10e0e17`) |
| Locked SGLang tree | Commit `974831643fd5a4944b506439d4404ae64fe69539` + 42 patches -> `effective_tree` `0bde2a4c690b6e6098b63775f50e26c826eafb43` |
| Locked kernel stack | FlashInfer `0.7.2` (`453a7e2450`) + `fi-01`, DeepGEMM `v0.2.3.post2` (`b7f3816c7c`), Triton `release/3.8.x` (`c01b6774b1`) + `tr-01` |
| Qualification | Candidate validated on 4x RTX PRO 6000 Blackwell (SM120); previous `1017` release remains tagged at `v0.4.4-rc.4` |
| Records | [Source lock](../stack.lock.json), [migration decisions](../compat/migration.json), [validation](../compat/validation.json) |

This fork builds on [ormandj's V4.1 SM120 project](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120) (`v0.5.0`), carries forward applicable compatibility ports from [Ombori's 0731 project](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) and adds DeepSeek-V4.1-Flash-1214 upstream DSML/RoPE backports. Frameworks, algorithms, kernels and original patches remain credited to their authors in [NOTICE](../NOTICE.md) and the [patch table](../README.md#source-and-patches).

```mermaid
flowchart LR
  U[Upstream v0.5.0 and pinned sources] --> P[42 verified SGLang patches + kernel patches]
  P --> S[SGLang service]
  P --> K[FlashInfer / DeepGEMM / Triton]
  B[Base image CUDA 13.0.3 / PyTorch / runtime libs] --> I[Compatibility image v0.5.1-rc.1]
  S --> I
  K --> I
  W[Separately downloaded 1214 or 1017 weights] --> R[TP4 / EP2 serving instance]
  I --> R
  C[Persistent /root/.cache and host resources] --> R
  R --> A[OpenAI-compatible API]
```

The vendor base supplies runtime dependencies, not source provenance for rebuilt components. The lock records source commits, patch hashes and effective trees. The 42 SGLang patches consist of 30 inherited `v0.5.0` patches (`01-30`), 7 carried compatibility ports (`31-37`), 3 `1214` DSML/RoPE upstream backports (`38-40`), 1 CPU regression suite (`41`) and 1 V4.1 parser-boundary fix (`42`).

## 2. Changes and source entry points

| Behavior | Implementation | Validation focus |
| --- | --- | --- |
| Upstream `v0.5.0` base & CUTLASS MoE workspace | Inherited `01-30`, including [persistent CUTLASS MoE workspace](../patches/30-flashinfer-cutlass-moe-workspace.patch) and `--engram-config '{"placement": "cpu", "replication": "none"}'` | Eliminates ~1 GiB per-chunk MoE workspace alloc/free thrashing; replaces legacy `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE*` env vars |
| Speculative penalties | [Penalty application](../patches/31-compat-verify-penalties.patch) and [committed-token state](../patches/32-compat-committed-penalty-state.patch); count committed output and apply repetition scaling using actual logits signs | Additive/scaling combinations, zero crossings, reuse, filter and merge |
| Tool completion | [Final argument flush](../patches/33-compat-tool-final-flush.patch) for all calls and final name chunks, without duplicate emission | Parallel multi-tool calls (critical for 1214), final chunks and repeated finalization |
| Markers split in normal text | [Prefix holdback](../patches/34-compat-reasoning-prefix.patch) extends ordinary-text handling | No fragment leakage or lost content across SSE chunks |
| Batched routing | [Preserve routing_key](../patches/35-compat-request-routing-key.patch) | Sliced requests retain the routing key |
| Warmup and sampling limits | [DeepGEMM budget](../patches/36-compat-deepgemm-warmup-budget.patch), [draft sentinel](../patches/37-compat-draft-sentinel.patch) | Skip unsupported memory demand; keep degenerate draft token ids in vocabulary range |
| 1214 DSML whitespace fidelity | [Preserve DSML whitespace](../patches/38-1214-dsml-keep-whitespace.patch) (upstream `#53065`) | Keep leading/trailing indentation and newlines in DSML string tool arguments |
| 1214 DSML literal closing tag | [Keep calls with literal closing tags](../patches/39-1214-dsml-closing-tag-in-arg.patch) (upstream `#57242`) | Preserve non-streaming DSML tool calls when arguments contain literal closing block tags |
| 1214 DSpark RoPE lookahead | [Reserve RoPE lookahead rows](../patches/40-1214-dspark-rope-lookahead.patch) (upstream `#53094`) | Prevent out-of-range RoPE indexing during overlapped DSpark verify near context limit |
| Literals inside V4.1 tools | [Parser-state boundaries](../patches/42-v41-tool-literal-reasoning.patch); `DeepSeekV41ReasoningDetector` subclass on `v0.5.0` `DeepSeekV4Detector` with `tool_start_at_line_start = True` | Chunk-invariant separation of literal `<think>` / DSML markers inside tool arguments from structural transitions; distinguish parser fidelity from model generation |
| Regressions & acceptance | [CPU coverage](../patches/41-compat-cpu-regressions.patch), [migration checker](../scripts/check-migration.py), [1214 acceptance suite](../scripts/verify-1214-acceptance.py) | Check locked code, CPU gates and 12 live end-to-end 1214 API scenarios |
| Build and operations | [Builder](../scripts/build-compat.sh), [monitored builder](../scripts/run-build-monitored.py), [launcher](../examples/serve-compat-tp4.sh) | Traceable sources, visible failures, explicit profiles and API-key redaction in dry runs |

The 33 legacy `0731` patch decisions remain 7 ported, 22 already equivalent and 4 not applicable, documented in [compat/migration.json](../compat/migration.json). The fork does not restore old C4 layouts or make the 0731 DP4 / 256-request / block-7 recipe the default.

## 3. Hardware and resource preparation

Measured instances used four 96 GB RTX PRO 6000 Blackwell GPUs with PCIe P2P and no NVLink. The host had two Xeon Platinum 8480+ CPUs, 503 GiB RAM, driver 610.43.02 and 600 W GPU power limits. These describe measured conditions, not performance promises for other hosts.

Weights occupy about 480 GiB of disk; budget additional space for images, builds and caches. Engram host tables (`--engram-config '{"placement": "cpu", "replication": "none"}'`) require about 189 GiB of host RAM, plus HiCache, runtime and OS allocations. Two instances on the same host duplicate host tables.

**First cold-start JIT memory requirement:** When starting with an empty `/root/.cache`, FlashInfer JIT-compiles SM120 kernels including `fused_moe_120`. At `MAX_JOBS=4`, four concurrent `cicc` compiler processes peak around 22 GiB of additional RAM on top of the ~189 GiB Engram host tables and Python/PyTorch baseline, which can exceed a 224 GiB (`241 GB`) container cgroup limit and trigger OOMKill (`ExitCode 137`). On the first cold start with a tight container memory cap, set `MAX_JOBS=2` (or allocate `>=260 GiB` / `280 GB` RAM during cold compilation). Once compiled `.so` artifacts persist in `/root/.cache`, subsequent restarts reuse them without repeating that compilation spike.

On a Linux amd64 Docker host with GPU support, inspect devices, P2P/topology, NUMA, memory and disk. Choose GPU indices and the memory node from that host's results:

```bash
nvidia-smi
nvidia-smi topo -m
numactl --hardware
free -h
df -h /srv
docker info --format '{{.OSType}}/{{.Architecture}}'
```

Exclusive ownership of selected GPUs is arranged by the scheduler or operator. The public launcher neither reserves Kubernetes GPUs nor monitors host headroom continuously.

## 4. Building and checking the supply chain

```mermaid
flowchart TD
  L[Pinned v0.5.0 commits / 42 patches / base image] --> V[Verify hashes and effective trees]
  V --> D[Build dependency stack: FlashInfer / DeepGEMM / Triton]
  D --> I[Build service image v0.5.1-rc.1]
  I --> C[Installed source / dependency / 1,297 CPU tests]
  C --> G[4x SM120 SPS autotune and 1214 acceptance suite]
  G --> R[Optional private-registry publish and digest check]
  R --> T[Deploy and verify live API requests]
```

Use a clean checkout on the Linux amd64 build host and follow [BUILDING](../BUILDING.md):

```bash
export COMPAT_MAX_JOBS=4
bash scripts/build-compat.sh --dry-run
bash scripts/build-compat.sh
```

The expected local target is `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`. The script builds the dependency stack, then the service image, running installed source-identity, dependency and CPU test gates (`1,297 passed, 2 skipped, 1,720 subtests passed` on the reference build). On hosts where Docker's default bridge network cannot reach external TLS endpoints, set `COMPAT_BUILD_NETWORK=host`. Build dry-run writes ignored temporary recipes; the real build requires a clean working tree and does not publish or deploy.

To monitor host resources during a build, replace the real build command with `python3 scripts/run-build-monitored.py`. It stops its build process group below 96 GiB available RAM or 200 GiB free disk, without stopping other services.

Restricted networks can use `COMPAT_BASE_IMAGE`, `COMPAT_BASE_SOURCE`, `COMPAT_BASE_RECEIPT` and `COMPAT_SOURCE_CACHE` as documented in [BUILDING](../BUILDING.md). Mirrored bases must pass raw-manifest, config and ordered-RootFS checks; cached sources must pass commit, patch and effective-tree checks. Matching tags alone are insufficient.

Build integration fixes install FlashInfer compiler dependencies before enabling `FLASHINFER_BUILD_NO_PIP=1`, pass Triton's test-build setting through `TRITON_APPEND_CMAKE_ARGS`, and retain `pipefail` when filtering repetitive cubin output. Logs remain readable without converting compiler failures into successful builds.

## 5. Deploying `v0.5.1-rc.1`

This repository currently provides a source-first release for `v0.5.1-rc.1` (no public GHCR image is published yet). Build `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` on the target host (or pull your organization's verified internal copy by immutable digest), then download `deepseek-ai/DeepSeek-V4.1-Flash-1214` (or point `MODEL_DIR` at an existing `1017` checkpoint):

```bash
git clone https://github.com/loon-hejw/sglang-deepseek-v41-flash-sm120-compat.git
cd sglang-deepseek-v41-flash-sm120-compat
git checkout v0.5.1-rc.1-1214

# Build local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1 (see Section 4)
export IMAGE=local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1
docker image inspect --format '{{.Id}}' "$IMAGE"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /srv/models/DeepSeek-V4.1-Flash-1214

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export CACHE_DIR=/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4
export GPU_DEVICES=0,1,2,3
export HOST_PROFILE=shared
# Example only: match this node to the GPU topology inspected above.
export NUMA_MEMORY_NODE=0
export HICACHE_RATIO=0.1
# Use MAX_JOBS=2 on the first empty-cache cold start under a 224 GiB limit.
export MAX_JOBS=2
export PORT=18001
export CONTAINER_NAME=deepseek-v41-flash-sm120-compat-tp4
bash examples/serve-compat-tp4.sh --dry-run
bash examples/serve-compat-tp4.sh
```

Serving dry-run requires `config.json` in the model directory, writes no cache directory, starts no Docker container and masks the API key. The real launcher exposes exactly the selected four GPUs, mounts weights read-only, sets `--engram-config '{"placement": "cpu", "replication": "none"}'` and persists `/root/.cache`. The detached container is retained after exit with restart policy `no`. Set `API_KEY` in the environment to enable bearer authentication; network exposure is managed by the deployment environment.

### Retained profile versus defaults

| Item | Retained shared-host configuration | Interface or qualification |
| --- | --- | --- |
| Parallelism | TP4 / attention DP1 / EP2 | Fixed TP4/EP2 (`--moe-a2a-backend none`); no DP attention or DP LM head |
| Speculation | DSPARK block 5, SPS auto, aligned verify tiers | Fixed profile; SPS sampling temperature/top_p 1, `SGLANG_DSPARK_BUDGET_SURVIVAL_EMA=0.15` |
| Memory / KV | 0.85 / FP8 E4M3 | `MEM_FRACTION=0.85` does not cap every CUDA allocation |
| Engram placement | `--engram-config '{"placement": "cpu", "replication": "none"}'` | `v0.5.0` CLI flag replacing old `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE*` env vars |
| Context / running requests | 1,048,576 / 16 | `CONTEXT_LENGTH` / `MAX_RUNNING_REQUESTS`; this launcher supports at most 16 |
| Prefill / decode graph | 8192 / 16 | Both chunk and max prefill tokens are 8192 |
| Backends | dsv4 / flashinfer_mxfp4 / flashinfer_cutlass | Attention / MoE (with persistent workspace patch 30) / FP8 GEMM |
| Host / cache | 224 GiB, no swap, 16 CPUs, THP disabled for this process tree, HiCache 0.1 | Requires explicit `HOST_PROFILE=shared` and a NUMA memory node; set `MAX_JOBS=2` on first cold boot |
| Without shared selection | Dedicated; HiCache default 2 | Does not apply those CPU/memory caps; differs from the retained shared-host recipe |
| Request sampling | OpenAI defaults, temperature/top_p 1 | Explicit client fields override defaults; low coding profile is selected separately |

See [RUN](../RUN.md) and [examples/serve-compat-tp4.sh](../examples/serve-compat-tp4.sh) for all options and fixed switches. An inherited `HICACHE_RATIO` overrides profile defaults, so set it explicitly when reproducing results.

### Readiness and request checks

```bash
docker logs --follow "$CONTAINER_NAME"
```

After readiness, verify health, model listing and the full 12-scenario `1214` acceptance suite from another terminal:

```bash
curl --fail http://127.0.0.1:18001/health
curl --fail -H "Authorization: Bearer ${API_KEY}" http://127.0.0.1:18001/v1/models
python3 scripts/verify-1214-acceptance.py \
  --base-url http://127.0.0.1:18001 \
  --model deepseek-v4.1-flash-1214
```

Omit the authorization header when no key is configured, and pass `--api-key "${API_KEY}"` to `verify-1214-acceptance.py` when authentication is enabled. Health HTTP 200 alone does not establish answer correctness or parser integrity.

For a coding check, save this as `request.json` and use the existing client:

```json
{
  "model": "deepseek-v4.1-flash-1214",
  "messages": [{"role": "user", "content": "Implement Python valid_brackets(text) for matching ()[]{} while ignoring other characters. Return only Python code."}]
}
```

```bash
INFERENCE_BASE_URL=http://127.0.0.1:18001/v1 python3 examples/code-request.py --request request.json
```

The authentication variable is `INFERENCE_API_KEY`. The client fills temperature 1, reasoning effort low, top_p 1 and max_tokens 12288 while preserving explicit overrides. Truncation, abnormal termination or empty final content is an error; reasoning is not promoted to code and no retry is automatic. Run application tests on generated code.

Thinking activation is separate from its default strength. With `SGLANG_DEFAULT_THINKING` unset, omitting both the effort and thinking toggle uses chat mode; supplying a non-none effort enables thinking unless the caller explicitly disables it. The historical [quality-policy guide](QUALITY.md) documents `v0.4.4-rc.4` (`1017`) measured encoding checks, task-specific profiles and held-out qualification; it does not change server defaults.

## 6. Caches, restarts and moving hosts

| Object | Reuse boundary |
| --- | --- |
| Image and build layers | Compatible hosts can pull a verified built image; every startup does not require a full source rebuild |
| FlashInfer / TorchInductor / Triton / TileLang caches | Persist under `/root/.cache`; key compiled SM120 modules include `fused_moe_120`, `mxfp8_gemm_cutlass_sm120`, `sparse_mla_sm120` and `pcie_ipc_*`. Compatibility depends on image, CUDA/GPU architecture and shapes |
| SPS cost tables (`dspark_sps_*.json`) | 56-cell fitted tables reflect host hardware and PCIe communication costs; re-profile on a different host rather than copying across distinct machines |
| CUDA Graphs | Process-local; captured again after every restart, not portable disk artifacts |
| Weights and Engram tables | Loaded and initialized on each start (`instanttensor` + positioned CPU reads); compilation caches avoid JIT spikes, not weight loading |

Keep a version-specific cache directory per release (for example `/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4`) instead of reusing a `v0.4.4-rc.4` cache directory, because SGLang, FlashInfer (`0.7.2`) and Triton (`3.8.x`) binary artifacts and SPS profiles differ across the `v0.5.0` rebase.

Before migration, verify platform, GPU capacity/P2P, driver, NUMA, RAM, disk, image digest and weights. Use a separate target cache directory and record weight loading, compilation/cache reuse, SPS fit (`rms` / `max residual`), graph capture, readiness and `verify-1214-acceptance.py` results separately when qualifying the target.

## 7. Stop, upgrade and rollback

Normal lifecycle commands preserve the container and cache:

```bash
docker stop --time 120 "$CONTAINER_NAME"
docker start "$CONTAINER_NAME"
```

`docker start` uses the saved container configuration, not new shell parameters. Parameter changes require a new container; the launcher fails if its name already exists rather than replacing it.

For an upgrade from `1017` (`v0.4.4-rc.4`) to `1214` (`v0.5.1-rc.1`):

1. Record the old image digest, configuration, port and cache location.
2. Build or pull and verify the `v0.5.1-rc.1` image (`local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` or internal digest-pinned copy) and download `DeepSeek-V4.1-Flash-1214` weights (`config.json` and tokenizer are drop-in compatible with `1017`).
3. Choose a new container name and a new version-specific cache directory (so `v0.5.1-rc.1` JIT artifacts and the 56-cell SPS table are generated cleanly without contaminating the `v0.4.4-rc.4` cache). Run `--dry-run` first.
4. During the maintenance window (or on spare GPUs if parallel qualification is feasible), stop the old instance to free its four GPUs, start the new container (using `MAX_JOBS=2` or `>=260 GiB` RAM on first cold start) and run `scripts/verify-1214-acceptance.py`.
5. To roll back, stop the new container and `docker start` the retained `v0.4.4-rc.4` container against its preserved cache and weights.

Parallel qualification on spare GPUs requires separate ports, names, caches and matching NUMA placement, plus host RAM for a second ~189 GiB Engram allocation. The launcher does not implement traffic switching or automatic rollback.

## 8. Private registries and publication

For a private registry, use environment-specific `REGISTRY_HOST` and `REGISTRY_PROJECT` values. Prepare a project and account with write access, push or copy the verified runtime manifest without rebuilding, and verify the target Linux amd64 manifest, config and all layers. Repackaging or rebuilding produces a new artifact that must pass its own validation gates before inheriting qualification.

The historical `v0.4.4-rc.4` release (preserved on tag `v0.4.4-rc.4`) reused its tested runtime manifest and config without rebuilding. For `v0.5.1-rc.1`, no public GHCR image is currently published; teams deploying across multiple nodes should build once on a verified Linux amd64 host, confirm the container CPU gate (`1,297 passed, 2 skipped, 1,720 subtests passed`), push to their private registry and deploy by immutable `@sha256:...` digest.

GitHub `validate.yml` checks main pushes. Image-input changes require a new candidate version; published release tags for images should remain immutable. Documentation and launcher changes do not rebuild an existing runtime image.

## 9. Validation and troubleshooting

| Layer | `v0.5.1-rc.1` (`1214`) recorded result and meaning |
| --- | --- |
| Local source-body CPU | 279 passed; isolated real function bodies (`scripts/test-compat.sh`), not GPU execution |
| Installed-image CPU gate | 1,297 passed, 2 skipped (CUDA-only), 1,720 subtests passed; dependency and source-identity gates passed |
| DSPARK SPS autotune | 56/56 cells fitted, `failed_cells: []`, `fit rms 0.120 ms`, `max residual 0.370 ms` (`bs=1/tier=6`: `11.55 ms/step`; `bs=16/tier=96`: `36.57 ms/step`) |
| 1214 acceptance suite | `scripts/verify-1214-acceptance.py`: 12/12 passed (parallel 3-tool stream/non-stream, DSML whitespace `#53065`, literal closing tag `#57242`, literal image token, multi-image `0.185 s`, 28.8K prefix cache `1.798 s -> 0.162 s` 99.5% hit, c=1/4/16) |
| Patch 42 tool-literal boundary | Stream & non-stream passed, `reasoning_content` leak = 0 |
| Thinking decode (512 tok/req) | c=1: `200.63 tok/s` (TTFT `0.132 s`); c=4: `538.66 tok/s` (`149.68 tok/s`/req, TTFT `0.221 s`); c=16: `1,308.70 tok/s` (`89.40 tok/s`/req, TTFT `0.273 s`) |
| Deep context (`185,626` tok) | Cold TTFT `8.819 s` (`21,048.4 tok/s`); warm cache hit `185,600 / 185,626` (99.99%) in `0.414 s` (21.3x speedup) |
| 30-min continuous stability | 61/61 health 200, 0 container restarts, 0 CUDA/NCCL/OOM runtime errors |

Prepare Python 3.12 as in [README](../README.md) and run `scripts/test-compat.sh` and `scripts/check-migration.py` against the prepared patched sources. A stale source cache can fail hashes or behavior; verify the locked tree rather than changing expectations to hide the mismatch. Use `scripts/verify-1214-acceptance.py` for live 1214 endpoint acceptance and `scripts/validate-gpu.py` (starting with `--dry-run`) for controlled API comparisons.

| Symptom | Investigation and response |
| --- | --- |
| First cold start OOMKilled (`ExitCode 137`) during `fused_moe_120` JIT compile | Four concurrent `cicc` processes (`MAX_JOBS=4`) add ~22 GiB peak RAM on top of ~189 GiB Engram host tables, exceeding a 224 GiB cgroup cap. Lower `MAX_JOBS=2` or raise container RAM to `>=260 GiB` (`280 GB`) for the first cold boot so `.so` caches persist in `/root/.cache` |
| No KV pool after weight loading | Check GPU memory and topology; 0.80 failed and 0.85 passed for TP4/EP2, while experimental DP4 needed 0.90. These are observations, not a universal instruction to raise memory fraction |
| Host memory pressure | Account for ~189 GiB Engram per instance, HiCache, other services and NUMA headroom; a container cap is not a guarantee of available host memory |
| Build appears stuck | Distinguish resource pressure, installer locks, network pulls and actual compilation; inspect monitored logs and exit codes, not elapsed time alone |
| Unauthorized image pull | Check account/package access, target project and full image reference; keep tokens out of public logs |
| Code exhausts output budget | Inspect `finish_reason`, reasoning-token use and final content; explicitly try the tested low profile, then validate harder workloads separately |
| Tool literals are wrong | Compare raw generation with parsing; parser fidelity (Patch 42) does not guarantee semantic generation correctness on every prompt. Validate arguments without silently reconstructing them from prompts |
| `token/s` disagrees with logs | Align per-request versus aggregate rates, TTFT, reasoning tokens, concurrency, input lengths and cache state |

Full 1M input stress, TP8, matched 1M/256K workloads and independent DSPARK/SPS sweeps remain unqualified. Handoffs should include artifact identity, configuration, hardware, cache state, acceptance results, rollback entry points and unfinished checks. Publish only sanitized summaries.
