# DeepSeek-V4.1-Flash（1214／1017）／SGLang 工程交付手册

[English](ENGINEERING.md) · [项目总览](../README.zh-CN.md) · [技术复盘](RETROSPECTIVE.zh-CN.md) · [测试记录](../TESTING.zh-CN.md)

本文整理于 2026-12-18，面向部署、运维和后续开发。范围是 DeepSeek-V4.1-Flash-1214（与 DeepSeek-V4.1-Flash-1017 权重即插即用兼容）在四张 SM120 GPU 上基于 SGLang `v0.5.1-rc.1` 的推理框架适配、镜像工程和运行策略；没有训练或修改模型权重。实验日期、样本及限制以测试记录为准，本文不是实时服务状态页。

## 1. 交付物与来源

| 项目 | 当前依据（`v0.5.1-rc.1`） |
| --- | --- |
| 模型 | `deepseek-ai/DeepSeek-V4.1-Flash-1214`（`main`；与 `DeepSeek-V4.1-Flash-1017` 共享完全一致的 `config.json` 与分词器） |
| 候选产物 | `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`（源码优先发布，暂未公开推送 GHCR 镜像） |
| 上游基线 | `ormandj/sglang-deepseek-v41-flash-sm120` `v0.5.0`（CUDA 13.0.3 基础镜像 `nightly-dev-cu13-20261029-c10e0e17`） |
| 锁定 SGLang 源码树 | 提交 `974831643fd5a4944b506439d4404ae64fe69539` + 42 个补丁 -> `effective_tree` `0bde2a4c690b6e6098b63775f50e26c826eafb43` |
| 锁定内核栈 | FlashInfer `0.7.2`（`453a7e2450`）+ `fi-01`、DeepGEMM `v0.2.3.post2`（`b7f3816c7c`）、Triton `release/3.8.x`（`c01b6774b1`）+ `tr-01` |
| 版本状态 | 候选版，已完成 4x RTX PRO 6000 Blackwell（SM120）实机验收；旧版 `1017` 交付保留在 tag `v0.4.4-rc.4` |
| 可追溯记录 | [源码锁定](../stack.lock.json)、[迁移决定](../compat/migration.json)、[验证记录](../compat/validation.json) |

本项目基于 [ormandj 的 V4.1 SM120 项目](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120)（`v0.5.0`），保留从 [Ombori 的 0731 项目](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)迁移而来的兼容补丁，并回移了面向 DeepSeek-V4.1-Flash-1214 的上游 DSML／RoPE 修复。框架、算法、内核及原补丁的贡献属于原作者，完整声明见 [NOTICE](../NOTICE.md) 和 [README 补丁表](../README.md#source-and-patches)。

```mermaid
flowchart LR
  U[上游 v0.5.0 与固定源码] --> P[42 个经核验的 SGLang 补丁与内核补丁]
  P --> S[SGLang 服务]
  P --> K[FlashInfer / DeepGEMM / Triton]
  B[基础镜像 CUDA 13.0.3 / PyTorch / 运行库] --> I[兼容镜像 v0.5.1-rc.1]
  S --> I
  K --> I
  W[独立下载的 1214 或 1017 模型权重] --> R[TP4 / EP2 推理实例]
  I --> R
  C[持久化 /root/.cache 与主机资源] --> R
  R --> A[OpenAI 兼容 API]
```

基础镜像只提供运行环境，不能替代 SGLang 等组件的源码溯源。锁文件记录 SGLang、FlashInfer、DeepGEMM、Triton 的提交、补丁哈希和结果源码树。当前 SGLang 系列共 42 个补丁，包括继承自 `v0.5.0` 的 30 个上游补丁（`01-30`）、7 个 0731 兼容迁移补丁（`31-37`）、3 个 `1214` DSML／RoPE 上游回移补丁（`38-40`）、1 个 CPU 回归测试套件（`41`）和 1 个 V4.1 工具解析边界修复（`42`）。

## 2. 修改范围与代码入口

| 行为 | 处理方法与入口 | 验证重点 |
| --- | --- | --- |
| 上游 `v0.5.0` 底座与 CUTLASS MoE workspace | 继承 `01-30`，含 [持久化 CUTLASS MoE workspace](../patches/30-flashinfer-cutlass-moe-workspace.patch) 及 `--engram-config '{"placement": "cpu", "replication": "none"}'` | 消除每个 prefill chunk 约 1 GiB MoE workspace 反复申请释放抖动；替代旧 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE*` 环境变量 |
| 推测解码惩罚 | [惩罚计算](../patches/31-compat-verify-penalties.patch)与[已提交 token 状态](../patches/32-compat-committed-penalty-state.patch)；累计已提交输出，在实际 logits 符号上应用重复惩罚 | 加性／乘性组合、跨零、批复用、过滤和合并 |
| 工具调用收尾 | [完整参数刷新](../patches/33-compat-tool-final-flush.patch)；处理全部工具和最终名称分片，避免重复发出 | 1214 并行多工具调用、最终分片、重复结束 |
| 普通正文标签分片 | [前缀暂存](../patches/34-compat-reasoning-prefix.patch)；补齐普通正文状态的跨分片处理 | 标签被 SSE 分片拆开时不泄漏、不吞掉正文 |
| 批请求路由 | [保留 routing_key](../patches/35-compat-request-routing-key.patch) | 切片后请求字段保持一致 |
| 预热与采样边界 | [DeepGEMM 内存预算](../patches/36-compat-deepgemm-warmup-budget.patch)、[草稿 sentinel](../patches/37-compat-draft-sentinel.patch) | 无可容纳形状时跳过预热；退化分数下草稿 token id 不越界 |
| 1214 DSML 空白与缩进保真 | [保留 DSML 字符串空白](../patches/38-1214-dsml-keep-whitespace.patch)（上游 `#53065`） | 保留工具参数字符串中的前导／尾随缩进和换行 |
| 1214 DSML 字面量闭合标签 | [闭合标签在参数内不丢工具调用](../patches/39-1214-dsml-closing-tag-in-arg.patch)（上游 `#57242`） | 非流式 DSML 工具参数包含字面量闭合标签时保持工具调用完整 |
| 1214 DSpark RoPE 前瞻预留 | [预留 RoPE 前瞻行](../patches/40-1214-dspark-rope-lookahead.patch)（上游 `#53094`） | 防止上下文上限附近重叠 DSpark 验证越界访问 RoPE |
| V4.1 工具体中的字面量 | [解析状态边界](../patches/42-v41-tool-literal-reasoning.patch)；在 `v0.5.0` `DeepSeekV4Detector` 上派生 `DeepSeekV41ReasoningDetector` 并设置 `tool_start_at_line_start = True` | 区分工具体内字面量 `<think>`／DSML 标签与结构状态转换，保证分片无关；解析保真与模型生成正确性分开判定 |
| 回归覆盖与实机验收 | [CPU 回归](../patches/41-compat-cpu-regressions.patch)、[迁移核验](../scripts/check-migration.py)、[1214 实机验收脚本](../scripts/verify-1214-acceptance.py) | 核对固定源码、镜像内 CPU 门禁与 12 项端到端 1214 API 场景 |
| 构建与部署工程 | [构建入口](../scripts/build-compat.sh)、[资源监控构建](../scripts/run-build-monitored.py)、[启动入口](../examples/serve-compat-tp4.sh) | 来源可追溯、失败可见、参数显式、API Key 在 dry-run 中隐藏 |

0731 的 33 项历史迁移决定维持为 7 项迁移、22 项已有等效实现、4 项不适用，详见[迁移记录](../compat/migration.json)。本项目没有恢复旧版 C4 布局，也没有把 0731 的 DP4、256 并发、block 7 配方设为默认值。

## 3. 环境与资源准备

实测硬件为每实例四张 96 GB RTX PRO 6000 Blackwell、PCIe P2P、无 NVLink；宿主机双路 Xeon Platinum 8480+、503 GiB RAM，驱动 610.43.02，单卡功率上限 600 W。这些是测量条件，不是对其他硬件的性能承诺。

权重约占 480 GiB 磁盘，需另留镜像、构建和缓存空间。Engram 主机表（`--engram-config '{"placement": "cpu", "replication": "none"}'`）约占 189 GiB 主机内存，除此之外还有 HiCache、运行时和系统开销；同机运行两个实例会分别分配各自的主机表。

**首次空缓存冷启动 JIT 编译内存说明：** 当 `/root/.cache` 为空首次启动时，FlashInfer 会现场 JIT 编译 `fused_moe_120` 等 SM120 内核。在默认 `MAX_JOBS=4` 下，4 个并发 `cicc` 编译进程会在 ~189 GiB Engram 主机表与 Python／PyTorch 常驻内存之上额外叠加约 22 GiB 峰值内存，可能触碰 224 GiB（`241 GB`）容器 cgroup 上限导致 OOMKill（`ExitCode 137`）。首次空缓存冷启动若内存限额较紧，请设置 `MAX_JOBS=2`（或为首次冷启动分配 `>=260 GiB`／`280 GB` 内存）；待编译生成的 `.so` 持久化到 `/root/.cache` 后，后续重启直接复用缓存，不再出现该编译峰值。

在 Linux amd64 Docker 主机上检查 GPU 可见性、驱动、P2P、内存和磁盘。以下命令是只读检查；GPU 编号和 NUMA 节点必须按目标机器选择：

```bash
nvidia-smi
nvidia-smi topo -m
numactl --hardware
free -h
df -h /srv
docker info --format '{{.OSType}}/{{.Architecture}}'
```

独占选定 GPU 的安排由集群调度器或运维流程完成。公共启动器不预留 Kubernetes 资源，也不持续监督主机余量。

## 4. 构建与供应链校验

```mermaid
flowchart TD
  L[固定 v0.5.0 提交 / 42 补丁 / 基础镜像] --> V[核验哈希与结果源码树]
  V --> D[构建依赖栈：FlashInfer / DeepGEMM / Triton]
  D --> I[构建服务镜像 v0.5.1-rc.1]
  I --> C[镜像内源码 / 依赖 / 1,297 项 CPU 检查]
  C --> G[4x SM120 SPS 自动调优与 1214 验收套件]
  G --> R[可选私有仓库推送与摘要核对]
  R --> T[目标机器部署和实际 API 请求验收]
```

在 Linux amd64 构建机上使用干净 checkout，并按 [BUILDING](../BUILDING.md) 执行：

```bash
export COMPAT_MAX_JOBS=4
bash scripts/build-compat.sh --dry-run
bash scripts/build-compat.sh
```

预期生成 `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`，依次构建依赖栈和服务镜像，并执行镜像内源码身份、依赖与 CPU 测试门禁（参考构建实测 `1,297 passed, 2 skipped, 1,720 subtests passed`）。若构建机 Docker 默认 bridge 网络访问外部 TLS 受限，可设置 `COMPAT_BUILD_NETWORK=host`。构建 dry-run 会写入被 Git 忽略的临时构建配方；实际构建要求干净工作区，不自动推送或部署。

需要监控构建资源时，用 `python3 scripts/run-build-monitored.py` 替代上面的实际构建命令。它在可用内存低于 96 GiB 或磁盘低于 200 GiB 时中止构建进程组，不停止其他服务。

受限网络可使用 `COMPAT_BASE_IMAGE`、`COMPAT_BASE_SOURCE`、`COMPAT_BASE_RECEIPT` 和 `COMPAT_SOURCE_CACHE`，具体接口见 [BUILDING](../BUILDING.md)。基础镜像源必须通过原始 manifest、config 和有序 RootFS 层核验；源码缓存必须通过提交、补丁和结果树核验，不能用“标签相同”替代来源检查。

构建集成修复包括先安装 FlashInfer 编译依赖再设置 `FLASHINFER_BUILD_NO_PIP=1`，避免嵌套安装锁；通过 `TRITON_APPEND_CMAKE_ARGS` 传递测试构建开关；过滤重复 cubin 日志时保留 `pipefail`，保证编译错误仍会使构建失败。

## 5. 部署 `v0.5.1-rc.1`

当前仓库针对 `v0.5.1-rc.1` 采用源码优先发布方式，暂未提供公开 GHCR 预构建镜像。请在目标宿主机按第 4 节构建 `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`（或按不可变摘要拉取团队私有仓库中已验证的镜像），随后下载 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 权重（或直接指向已有 `1017` 权重目录）：

```bash
git clone https://github.com/loon-hejw/sglang-deepseek-v41-flash-sm120-compat.git
cd sglang-deepseek-v41-flash-sm120-compat
git checkout v0.5.1-rc.1-1214

# 按第 4 节构建 local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1
export IMAGE=local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1
docker image inspect --format '{{.Id}}' "$IMAGE"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /srv/models/DeepSeek-V4.1-Flash-1214

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export CACHE_DIR=/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4
export GPU_DEVICES=0,1,2,3
export HOST_PROFILE=shared
# 示例值，须与 nvidia-smi topo -m 和 numactl 的检查结果相符。
export NUMA_MEMORY_NODE=0
export HICACHE_RATIO=0.1
# 224 GiB 限额下首次空缓存冷启动建议设置 MAX_JOBS=2，避免编译峰值 OOM。
export MAX_JOBS=2
export PORT=18001
export CONTAINER_NAME=deepseek-v41-flash-sm120-compat-tp4
bash examples/serve-compat-tp4.sh --dry-run
bash examples/serve-compat-tp4.sh
```

dry-run 需要模型目录中的 `config.json`，不创建缓存目录或启动容器，输出中的 API Key 会隐藏。实际启动只向容器暴露指定四张卡，权重只读挂载，启用 `--engram-config '{"placement": "cpu", "replication": "none"}'`，缓存挂到 `/root/.cache`；容器退出后保留，重启策略为 `no`。可在当前环境设置 `API_KEY` 启用鉴权，网络暴露策略由部署环境管理。

### 保留配置与默认值

| 项目 | 实测保留的共享主机配置 | 启动器接口或说明 |
| --- | --- | --- |
| 并行 | TP4 / Attention DP1 / EP2 | 固定 TP4/EP2（`--moe-a2a-backend none`），未开启 DP attention 或 DP LM head |
| 推测解码 | DSPARK block 5，SPS auto，对齐 verify tier | 固定 profile；SPS 采样 temperature/top_p 为 1，`SGLANG_DSPARK_BUDGET_SURVIVAL_EMA=0.15` |
| 显存 / KV | 0.85 / FP8 E4M3 | `MEM_FRACTION=0.85`，不是全部 CUDA 分配的总上限 |
| Engram 放置 | `--engram-config '{"placement": "cpu", "replication": "none"}'` | `v0.5.0` 新命令行接口，替代旧 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE*` 环境变量 |
| 上下文 / 运行请求数 | 1,048,576 / 16 | `CONTEXT_LENGTH` / `MAX_RUNNING_REQUESTS`；当前入口最多 16 |
| Prefill / decode graph | 8192 / 16 | chunk 和 max prefill tokens 均为 8192 |
| 后端 | dsv4 / flashinfer_mxfp4 / flashinfer_cutlass | 分别为 attention / MoE（含持久化 workspace 补丁 30）/ FP8 GEMM |
| 主机 / 缓存 | 224 GiB、无 swap、16 CPU、THP 仅本进程树关闭、HiCache 0.1 | 必须显式设置 `HOST_PROFILE=shared` 和 NUMA 节点；首次冷启动建议 `MAX_JOBS=2` |
| 未选择 shared 时 | dedicated；HiCache 默认 2 | 不自动套用上述 CPU/内存限额；与共享主机配方不同 |
| 请求采样 | OpenAI 默认值；temperature/top_p 1 | 客户端显式字段优先；代码 low 预设需要另外选择 |

更多环境变量、固定开关和约束以 [RUN](../RUN.md) 与 [examples/serve-compat-tp4.sh](../examples/serve-compat-tp4.sh) 为准。已有 shell 中残留的 `HICACHE_RATIO` 会覆盖 profile 默认值，复现时应明确设置。

### 就绪与请求检查

```bash
docker logs --follow "$CONTAINER_NAME"
```

就绪后在另一个终端依次检查健康接口、模型列表以及 12 项 `1214` 实机验收脚本：

```bash
curl --fail http://127.0.0.1:18001/health
curl --fail -H "Authorization: Bearer ${API_KEY}" http://127.0.0.1:18001/v1/models
python3 scripts/verify-1214-acceptance.py \
  --base-url http://127.0.0.1:18001 \
  --model deepseek-v4.1-flash-1214
```

未启用鉴权时省略 `Authorization` 头；若启用鉴权，给 `verify-1214-acceptance.py` 传入 `--api-key "${API_KEY}"`。健康接口返回 200 本身不能证明答案正确性或解析器无回归。

代码任务可以保存以下内容为 `request.json` 并使用已有客户端：

```json
{
  "model": "deepseek-v4.1-flash-1214",
  "messages": [{"role": "user", "content": "Implement Python valid_brackets(text) for matching ()[]{} while ignoring other characters. Return only Python code."}]
}
```

```bash
INFERENCE_BASE_URL=http://127.0.0.1:18001/v1 python3 examples/code-request.py --request request.json
```

鉴权环境变量为 `INFERENCE_API_KEY`。客户端默认补充 temperature 1、reasoning_effort low、top_p 1、max_tokens 12288，保留显式覆盖；截断、异常结束或空正文会报错，不把推理正文当代码，也不自动重试。生成代码仍需应用自身测试。

思考开关与默认强度是两回事。未设置 `SGLANG_DEFAULT_THINKING` 时，同时省略强度与思考开关会进入非思考模式；显式传入非 none 强度会启用思考，除非调用方显式关闭。历史[质量策略说明](QUALITY.zh-CN.md)记录了 `v0.4.4-rc.4`（`1017`）上的实际编码核对、分任务预设和留出验收，不改变服务默认值。

## 6. 缓存、重启和更换主机

| 对象 | 复用边界 |
| --- | --- |
| 镜像与基础构建层 | 兼容机器可直接拉取已验证构建镜像，不必每次启动重新编译整个框架 |
| FlashInfer / TorchInductor / Triton / TileLang 缓存 | 持久化在 `/root/.cache`；关键 SM120 编译产物包括 `fused_moe_120`、`mxfp8_gemm_cutlass_sm120`、`sparse_mla_sm120`、`pcie_ipc_*`。复用依赖镜像版本、GPU 架构与运行形状 |
| SPS 代价表（`dspark_sps_*.json`） | 56 格拟合表反映宿主机硬件与 PCIe 通信代价；换主机应重新测量，不能跨异构机器直接复用 |
| CUDA Graph | 属于当前进程，每次重启均需重新捕获，不能作为磁盘缓存搬走 |
| 模型权重和 Engram 表 | 每次启动仍需加载并初始化（`instanttensor` + 定位读）；有编译缓存可避免 JIT 峰值，但不等于免加载瞬间就绪 |

请为每个版本使用独立缓存目录（如 `/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4`），不要直接复用 `v0.4.4-rc.4` 的旧缓存目录；`v0.5.0` 重基后 SGLang、FlashInfer（`0.7.2`）和 Triton（`3.8.x`）的二进制产物及 SPS 表均已变化。

迁移主机时先核对目标平台、GPU 容量与 P2P、驱动、NUMA、RAM 和磁盘，验证镜像摘要与权重；为目标实例准备独立缓存目录，按加载、编译／缓存命中、SPS 拟合（`rms`／`max residual`）、图捕获、就绪和 `verify-1214-acceptance.py` 分阶段记录结果后再判定合格。

## 7. 停止、升级与回滚

普通生命周期命令保留容器和缓存：

```bash
docker stop --time 120 "$CONTAINER_NAME"
docker start "$CONTAINER_NAME"
```

`docker start` 使用旧容器保存的命令，不读取新的 shell 参数。改参数需要创建新容器；同名容器已存在时启动器会失败，而不是替换它。

从 `1017`（`v0.4.4-rc.4`）升级到 `1214`（`v0.5.1-rc.1`）的推荐步骤：

1. 记录旧实例镜像摘要、运行参数、端口和缓存路径。
2. 构建或拉取并核验 `v0.5.1-rc.1` 镜像（`local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1` 或团队内部按 digest 固定的镜像），并下载 `DeepSeek-V4.1-Flash-1214` 权重（与 `1017` 共享 `config.json` 与分词器，可平滑切换）。
3. 为新实例选择不同容器名和独立版本缓存目录（确保 `v0.5.1-rc.1` 的 JIT 产物与 56 格 SPS 表干净生成，不污染旧版缓存），先执行 `--dry-run`。
4. 在维护窗口停止旧实例释放所选四张 GPU（或利用同机其余四张空闲 GPU 并行验证），启动新容器（首次空缓存冷启动设置 `MAX_JOBS=2` 或分配 `>=260 GiB` 内存），并运行 `scripts/verify-1214-acceptance.py`。
5. 如需回滚，先停止新容器，再 `docker start` 保留的 `v0.4.4-rc.4` 原容器及其缓存与权重。

同机利用空闲 GPU 并行验证时，端口、容器名、缓存和 NUMA 绑定都要独立，并计入第二份约 189 GiB Engram 主机内存。当前启动器不实现流量切换或自动回滚。

## 8. 私有仓库与发布

目标私有仓库按环境设置为 `REGISTRY_HOST` 和 `REGISTRY_PROJECT`。先准备具备写权限的目标项目并登录，在不重新编译的前提下推送或复制已验证的运行清单，核对目标 Linux amd64 manifest、config 和全部层。重新打包或重新构建会产生新产物，必须重新通过门禁验证，不能静默沿用原验收身份。

历史版本 `v0.4.4-rc.4`（保留在 tag `v0.4.4-rc.4`）曾直接复用实测运行 manifest 与 config。当前 `v0.5.1-rc.1` 暂未发布公开 GHCR 镜像；多节点部署团队应在单台 Linux amd64 机器完成构建并确认镜像内 CPU 门禁（`1,297 passed, 2 skipped, 1,720 subtests passed`）后，推送至内部仓库并按不可变 `@sha256:...` 摘要拉取部署。

GitHub 的 `validate.yml` 在 main 推送时校验；修改镜像输入必须提升候选版本，已发布的镜像 tag 应保持不可变。文档或启动脚本调整不等于重建运行镜像。

## 9. 验证与故障处理

| 层级 | `v0.5.1-rc.1`（`1214`）已记录结果与解释 |
| --- | --- |
| 本地源码体 CPU | 279 项通过；隔离加载真实函数体（`scripts/test-compat.sh`），不替代 GPU |
| 镜像内 CPU 门禁 | 1,297 项通过、2 项跳过（CUDA 专用）、1,720 个子测试通过；依赖与源码身份门禁全部通过 |
| DSPARK SPS 自动调优 | 56/56 格拟合成功，`failed_cells: []`，`fit rms 0.120 ms`，`max residual 0.370 ms`（`bs=1/tier=6`：`11.55 ms/step`；`bs=16/tier=96`：`36.57 ms/step`） |
| 1214 实机验收套件 | `scripts/verify-1214-acceptance.py`：12/12 通过（并行 3 工具流式／非流式、DSML 4 空格缩进 `#53065`、字面量闭合标签 `#57242`、字面量图像标记、多图 `0.185 s`、28.8K 前缀缓存 `1.798 s -> 0.162 s` 命中 99.5%、c=1/4/16） |
| 补丁 42 工具字面量边界 | 流式与非流式均通过，`reasoning_content` 泄漏为 0 |
| 思考解码吞吐（512 tok/req） | c=1：`200.63 tok/s`（TTFT `0.132 s`）；c=4：`538.66 tok/s`（单请求 `149.68 tok/s`，TTFT `0.221 s`）；c=16：`1,308.70 tok/s`（单请求 `89.40 tok/s`，TTFT `0.273 s`） |
| 185.6K 深上下文 | 冷启动 TTFT `8.819 s`（`21,048.4 tok/s`）；热缓存命中 `185,600 / 185,626`（99.99%）仅 `0.414 s`（21.3 倍加速） |
| 30 分钟连续稳定性 | 61/61 健康检查 200、0 重启、0 CUDA／NCCL／OOM 运行期错误 |

开发环境按 [README.zh-CN.md](../README.zh-CN.md) 准备 Python 3.12，然后显式使用已应用补丁的源码目录运行 `scripts/test-compat.sh` 和 `scripts/check-migration.py`。错误版本的源码缓存会导致哈希或行为不匹配；先核对锁定源码树，不能通过改期望值掩盖问题。上线验收可使用 `scripts/verify-1214-acceptance.py`，API 双侧对照入口为 `scripts/validate-gpu.py`（先 `--dry-run`）。

| 现象 | 检查与处理 |
| --- | --- |
| 首次冷启动编译 `fused_moe_120` 时被 OOMKill（`ExitCode 137`） | `MAX_JOBS=4` 并发 4 个 `cicc` 进程在 ~189 GiB Engram 主机表上额外叠加约 22 GiB 峰值内存，突破 224 GiB 容器上限。首次空缓存冷启动请降为 `MAX_JOBS=2` 或提升容器内存至 `>=260 GiB`（`280 GB`），待 `.so` 写入 `/root/.cache` 后即可稳定复用 |
| 权重加载后无法分配 KV | 对照显存和并行拓扑；TP4/EP2 下 0.80 不可行、0.85 可行，实验性 DP4 另需 0.90。这不是通用的盲目加显存比例建议 |
| 主机内存吃紧 | 核算单实例 ~189 GiB Engram、HiCache、其他服务和 NUMA 节点余量；容器限额不是整机剩余内存保证 |
| 编译长时间无输出 | 区分资源耗尽、安装锁、网络拉取与实际编译；查看监控构建日志和退出码，不以等待时长单独判死锁 |
| 镜像拉取未授权 | 核对登录账户与包读取权限、目标项目和完整镜像引用；不要在公开日志中粘贴令牌 |
| 代码输出耗尽预算 | 检查 `finish_reason`、推理 token 与最终正文；可显式使用已测 low 请求预设，但更复杂任务仍需测试 |
| 工具参数含错误字面量 | 区分原始生成错误与解析改变；补丁 42 保证解析保真，但不能保证模型在所有提示下都生成正确字面量，应用需自行校验参数 |
| `token/s` 与日志不一致 | 区分单请求／合计吞吐、TTFT、推理 token、并发、输入长度和缓存状态，再比较同一口径 |

完整 1M 输入压力、TP8、1M/256K 同负载对比及 DSPARK block/SPS 等逐项扫描尚未验证。交接时应附镜像身份、配置、硬件、缓存状态、验收记录、回滚入口和未完成项；公开仓库仅保留脱敏摘要。
