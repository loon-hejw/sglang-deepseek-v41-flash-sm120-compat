# From SGLang compatibility work to DeepSeek-V4.1-Flash (1017 & 1214) validation

[中文](RETROSPECTIVE.zh-CN.md) · [Overview](../README.md) · [Engineering handbook](ENGINEERING.md) · [Test overview](../TESTING.md)

Updated on 2026-12-18 (originally compiled 2026-11-05 for `v0.4.4-rc.4` / `1017`, extended for the `v0.5.1-rc.1` / `1214` rebase on `ormandj` `v0.5.0`). Operational instructions belong to the handbook; per-experiment data belongs to TESTING. This work changed inference software and deployment policies, not the model weights through training or fine-tuning.

## 1. Where the work started

[ormandj's V4.1 SM120 project](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120) supplied pinned sources, the build stack, SM120 patches, DSPARK/SPS and a TP4/EP2 recipe. [Ombori's 0731 project](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) supplied earlier deployment experience and correctness patches. This fork added compatibility assessment, applicable ports, `1214` DSML/RoPE backports, regressions, build integration, deployment and validation. Upstream algorithms and kernels remain attributed to their authors in [NOTICE](../NOTICE.md), the original patches and PR references.

The objective was not wholesale transplantation of old code and parameters. New SGLang fields, layouts and interfaces already covered some fixes and made others inapplicable. All 33 legacy `0731` decisions are accounted for: 7 ported, 22 already equivalent and 4 not applicable, with evidence in the [migration record](../compat/migration.json).

## 2. Identify what the current implementation still lacks

| Problem | Change and tradeoff | Evidence |
| --- | --- | --- |
| A speculative step can commit several tokens, making one-token penalty updates inaccurate | Track committed output through reuse/filter/merge and apply repetition scaling to actual logits signs | [Penalties](../patches/31-compat-verify-penalties.patch), [state](../patches/32-compat-committed-penalty-state.patch) |
| Final chunks can carry complete names and arguments; multiple tools need complete finalization | Flush every completed call once, including final name chunks | [Tool completion](../patches/33-compat-tool-final-flush.patch) |
| SSE boundaries can split markers in ordinary text | Add ordinary-text prefix holdback using existing final-flush behavior | [Marker prefixes](../patches/34-compat-reasoning-prefix.patch) |
| Batch slicing loses a routing field | Preserve `routing_key` rather than introducing a new routing policy | [Request field](../patches/35-compat-request-routing-key.patch) |
| Even the smallest warmup shape can exceed memory; degenerate scores can leave invalid ids | Choose supported shapes within budget and keep draft ids inside vocabulary bounds | [Warmup](../patches/36-compat-deepgemm-warmup-budget.patch), [sentinel](../patches/37-compat-draft-sentinel.patch) |
| 1214 DSML tool calls lose indentation, drop calls with literal closing tags, or exceed RoPE during overlapped verify | Backport three targeted upstream SGLang PRs onto `v0.5.0` instead of tracking unstable `main` | [Whitespace](../patches/38-1214-dsml-keep-whitespace.patch), [closing tag](../patches/39-1214-dsml-closing-tag-in-arg.patch), [RoPE lookahead](../patches/40-1214-dspark-rope-lookahead.patch) |

These primarily establish correctness boundaries. Passing regressions does not demonstrate throughput improvement, and all 42 current SGLang patches cannot be counted as new optimizations by this fork (30 are inherited from upstream `v0.5.0`).

## 3. Rebase onto `v0.5.0` for `DeepSeek-V4.1-Flash-1214` (`v0.5.1-rc.1`)

When `DeepSeek-V4.1-Flash-1214` was released with the same `config.json` and tokenizer as `1017`, we evaluated rebasing directly onto moving SGLang `main` versus `ormandj` `v0.5.0` (SGLang `974831643f`, FlashInfer `0.7.2`, DeepGEMM `v0.2.3.post2`, Triton `3.8.x`). Staying on `v0.5.0` preserved the audited 30-patch SM120 optimization series (including persistent CUTLASS MoE workspace allocation in [patch 30](../patches/30-flashinfer-cutlass-moe-workspace.patch) and the `--engram-config '{"placement": "cpu", "replication": "none"}'` interface) while cleanly cherry-picking only the three upstream `1214` fixes (`#53065`, `#57242`, `#53094`).

Two concrete engineering lessons emerged during the `v0.5.1-rc.1` rebase and 4x RTX PRO 6000 validation:

1. **Reasoning/tool detector inheritance change in `v0.5.0` (`patch 42`):** Upstream `v0.5.0` refactored `DeepSeekV4Detector` with `tool_start_at_line_start = False` by default. When porting [patch 42](../patches/42-v41-tool-literal-reasoning.patch), setting `self.tool_start_at_line_start = True` inside `DeepSeekV41ReasoningDetector.__init__` was required so inline mentions of `<｜DSML｜function_calls>` or literal `<think>` markers inside tool arguments do not prematurely flip reasoning/tool parser state. Both streaming and non-streaming tests then passed with zero `reasoning_content` leak, and the container CPU gate reached 1,297 passed / 2 skipped / 1,720 subtests passed.
2. **Cold-start JIT memory spike on `fused_moe_120`:** Under `v0.5.0` with FlashInfer `0.7.2`, compiling `fused_moe_120` on an empty `/root/.cache` with `MAX_JOBS=4` spawns four concurrent `cicc` processes (~22 GiB combined peak). Combined with ~189 GiB Engram CPU tables, this pushed a 224 GiB (`241 GB`) container over its cgroup memory limit and triggered OOMKill (`ExitCode 137`). Dropping cold-start parallelism to `MAX_JOBS=2` (or providing `>=260 GiB` RAM on first boot) allowed all SM120 `.so` modules to compile and persist cleanly into `/root/.cache`, after which SPS autotune (56/56 cells, `rms 0.120 ms`), `verify-1214-acceptance.py` (12/12), `c=1/4/16` thinking decode (`200.63 / 538.66 / 1,308.70 tok/s`), `185.6K` deep-context prefill (`8.819 s` cold / `0.414 s` warm) and a 30-minute stability soak (`61/61` health 200) all passed with zero errors.

## 4. Build reliability is part of delivery

FlashInfer builds could encounter nested installer-lock waiting. The integration installs pinned compiler requirements first, then enables `FLASHINFER_BUILD_NO_PIP=1`. Triton's intended test-build option must reach CMake through its supported `TRITON_APPEND_CMAKE_ARGS` hook rather than an ineffective environment setting. Repetitive cubin output is filtered while retaining `pipefail`, so real compiler failures remain failures.

Mirror bases and source caches help restricted networks only while manifest/config/layer checks and commit/patch/effective-tree checks remain mandatory. On hosts where Docker's default bridge blocks outbound TLS, `COMPAT_BUILD_NETWORK=host` keeps build fetches working without disabling hash verification.

Qualification remained layered: 279 local source-body CPU cases; 1,297 installed-image CPU cases and 1,720 subtests with two CUDA-only skips on `v0.5.1-rc.1` (1,198 cases and 691 subtests on historical `v0.4.4-rc.4`, plus 8 separate native CUDA cases); and live 4x SM120 serving acceptance. These layers cannot be summed into a single model-quality score.

## 5. Tool arguments: parsing fidelity versus generation correctness

When a tool argument had to preserve `<think>literal</think>`, observed responses on `1017` damaged the literal and one modified-framework response returned no tool call. Investigation followed input encoding, raw tokens, reasoning parsing, tool parsing and API output rather than treating HTTP 200 as success.

The [parser fix](../patches/42-v41-tool-literal-reasoning.patch) distinguishes tool-body literals from structural reasoning markers and checks chunk-invariant argument handling. Candidate checks observed zero parser-caused argument changes on both `1017` (`v0.4.4-rc.4`) and `1214` (`v0.5.1-rc.1`), but historical end-to-end literal stress pass rates on `1017` stayed low. The supported conclusion therefore concerns parser fidelity only.

A 442-request diagnosis on `v0.4.4-rc.4` found 20 captured inputs token-identical to the official checkpoint encoder. At reproduced positions, the target model already preferred the wrong closing marker before grammar masking; the correct marker remained allowed, and native generation without tool grammar reproduced the error. Neither disabling DSPARK nor low reasoning guaranteed preservation. Evidence did not justify another transparent framework patch or reconstructing arguments from prompts to hide the original output. `literal_generation_diagnosis` in the [validation record](../compat/validation.json) retains counts and numerical/backend limits.

## 6. Coding: compare request policies first

A temperature-zero coding request on `1017` exhausted 12,288 output tokens without final code. Reasoning consumes the same budget, so the symptom alone does not establish lost transmission or parsing.

The historical `v0.4.4-rc.4` experiment fixed eight small tasks, five repeats, concurrency 1, top_p 1 and a 12,288-token budget, testing temperature/reasoning combinations with DSPARK both enabled and disabled. Temperature 1 / low passed 40/40 in each mode; temperature 0 / high still truncated, and no-thinking requests also produced coding errors. TESTING contains all four profiles.

The result is an [opt-in preset](../examples/code-request-profile.json) and [example client](../examples/code-request.py), not changed global defaults. Explicit overrides remain effective; truncation and empty final content fail, reasoning is not substituted for code, and no automatic retry replaces the failure. This is a policy choice for small coding tasks, not a guarantee of broad coding ability or literal preservation.

## 7. Test parallelism assumptions on the same model

A functioning TP4 / attention DP4 / EP4 deployment for 0731 does not imply faster V4.1 inference. The historical `1017` experiment compared the same `v0.4.4-rc.4` image and weights on four GPUs per instance. The original profile retained TP4 / attention DP1 / EP2, DSPARK block 5, SPS auto and memory fraction 0.85. The experimental side enabled a DP LM head and needed fraction 0.90 to allocate KV.

In completed short-input Chinese-explanation measurements, the original profile had higher aggregate throughput at C1/C4/C8. All 204 main quality requests completed. The operator ended the experiment after 18/48 speed batches; C16, coding speed and additional low-thinking coding checks remained incomplete. Exact values, three-repeat medians, TTFT and cache conditions are in the [topology record](../compat/topology-comparison-20261103.json).

DP, EP, LM head, memory fraction, physical GPU/NUMA placement and derived scheduler parameters changed together. The difference cannot be assigned to DP alone. Retaining TP4 / attention DP1 / EP2 identifies a better observed configuration for completed workloads, not an optimum across all concurrency, long contexts or eight-GPU topologies.

The independent 0731/1017 comparison also changed model, framework, DSPARK block size and resource limits. It describes two deployments, not an isolated parameter improvement. The [deployment record](../compat/deployment-comparisons-20261103.json) stays separate from the same-model experiment; speeds and quality scores are not mixed across runs.

## 8. Conclusions and limits for further work

- Delivered: `v0.5.0` rebase for `DeepSeek-V4.1-Flash-1214`, 1214 DSML/RoPE backports (`#53065`, `#57242`, `#53094`), compatibility ports (`31-37`), V4.1 tool-body parsing repair (`42`), `verify-1214-acceptance.py`, opt-in coding policy, shared-host launcher profile and qualification records.
- Known limits: generated literals can still be wrong on adversarial prompts; difficult code can exhaust its budget; supplied seeds do not establish strict determinism; first empty-cache cold start needs `MAX_JOBS=2` or `>=260 GiB` RAM.
- Unfinished: matched 1M/256K workloads, TP8, same-model DSPARK block/SPS sweeps, full 1M stress, broad real-world `1214` quality benchmarks and sustained multi-hour load.
- Maintenance rule: identify weights, source, image and runtime configuration separately; check cache behavior and actual requests separately; update conclusions from new evidence without relabeling unfinished work as verified.

The current candidate target is `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` (tagged `v0.5.1-rc.1-1214` / `v0.5.1-rc.1`; previous `1017` release preserved at `v0.4.4-rc.4`). Further changes follow [build and release rules](../BUILDING.md); operation follows the [handbook](ENGINEERING.md). This retrospective summarizes recorded engineering work without publishing private addresses, credentials or raw conversations.
