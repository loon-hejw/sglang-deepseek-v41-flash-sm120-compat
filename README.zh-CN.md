# DeepSeek-V4.1-Flash（1214 / 1017）SM120 TP4 兼容优化

基于 [ormandj/sglang-deepseek-v41-flash-sm120](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120) `v0.5.0` 基线，保留锁定的 SM120 算子与依赖栈，迁入 [0731 项目](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000) 正确性修复、精准回迁 `DeepSeek-V4.1-Flash-1214` 专属 DSML/RoPE 补丁及 V4.1 工具参数字面 `<think>` 保护，并提供已在四张 RTX PRO 6000 Blackwell 上完成端到端验收的通用 TP4 启动与验收工具链。

当前 `v0.5.1-rc.1`（标签 `v0.5.1-rc.1-1214` / `v0.5.1-rc.1`）以源码、42 项锁定补丁、启动脚本与脱敏验收摘要形式发布，暂未推送公开预构建镜像，请按 [BUILDING.md](BUILDING.md) 本地构建 `local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1`。旧版 `1017`（`v0.4.4-rc.4`）历史记录保留在 `v0.4.4-rc.4` 标签。上游稳定镜像 `ghcr.io/ormandj/sglang-deepseek-v41-flash-sm120:v0.5.0` 不包含本项目新增的补丁 31-42。

## 按用途阅读

本项目调整推理框架、镜像工程与运行参数，模型权重保持官方修订，不重新训练或微调。

| 用途 | 文档入口 |
| --- | --- |
| 首次构建与启动 | 本页[构建与启动](#构建与启动)，完整参数见 [RUN.md](RUN.md) |
| 运维交接与后续开发 | [工程交付手册](docs/ENGINEERING.zh-CN.md)：来源、构建、资源、缓存、主机迁移、升级回滚 |
| 了解修改过程与取舍 | [技术复盘](docs/RETROSPECTIVE.zh-CN.md)：问题、证据、处理与结论边界 |
| 查看 1214 验收与 1017 对比 | [测试与对比总览](TESTING.zh-CN.md)：`v0.5.1-rc.1`（1214）实测、与 1017 对比及历史实验 |
| 调整请求质量 | [质量策略](docs/QUALITY.zh-CN.md)：思考开关、分任务预设、留出验证与速度门槛 |
| 构建与发布新产物 | [BUILDING.md](BUILDING.md)、[版本记录](CHANGELOG.md) |

## 致谢与项目来源

- **[ormandj/sglang-deepseek-v41-flash-sm120](https://github.com/ormandj/sglang-deepseek-v41-flash-sm120)**：提供 `v0.5.0` SM120 主基线（SGLang `974831643f`、FlashInfer 0.7.2 + `fi-01`、DeepGEMM `v0.2.3.post2`、Triton 3.8.x + `tr-01`、30 项 SM120/DSPARK 补丁、`--engram-config` CPU 表配置及 TP4/EP2 配方）。
- **[Ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000](https://github.com/ombori/deepseek-v4-flash-0731-sglang-4x-rtx-pro-6000)**：提供 0731 四卡部署经验及 7 项迁移正确性修复（全部 33 项旧补丁核对见[迁移清单](compat/migration.json)）。

## 补丁栈总览（42 项 SGLang + 1 FlashInfer + 1 Triton）

- **01-30（上游 `v0.5.0` SM120 / DSPARK 系列）**：含 InstantTensor 宿主机常驻读取、Engram 定位读、SM120 候选索引器、FlashMLA split buffers、MXFP8/BF16 skinny GEMM、PCIe-IPC all-reduce/gather、DSPARK SPS 自动调优、`serving_coverage` 全路径预热、128K+ 索引器分块显存预算优化（`#43376` / `#42985`）以及高并发 CUTLASS MoE workspace 修复（补丁 30）。
- **31-37 & 41（0731 兼容迁移与回归套件）**：DSPARK 惩罚与已提交状态追踪、工具参数收尾刷新、正文思考标记碎片暂存、`routing_key` 保留、DeepGEMM 显存预算预热保护、Markov 退化哨兵保护及 279 项 CPU 回归测试。
- **38-40（1214 精准回迁）**：
  - `38-1214-dsml-keep-whitespace.patch`（`#53065`）：保留 DSML 工具字符串参数首尾空白与代码缩进；
  - `39-1214-dsml-closing-tag-in-arg.patch`（`#57242`）：工具参数包含字面 DSML 闭合标签时不再提前截断；
  - `40-1214-dspark-rope-lookahead.patch`（`#53094`）：修复 DSpark RoPE 前瞻步进对齐。
- **42（V4.1 字面 `<think>` 保护）**：在 `v0.5.0` `DeepSeekV4Detector` 上派生 `DeepSeekV41ReasoningDetector`（设置 `tool_start_at_line_start = True`），工具参数中的字面 `<think>`/`</think>` 不再泄漏到 `reasoning_content`，思考正文行中提及 DSML 标签也不会误关闭思考。

完整版本锁定、补丁哈希与最终源码树哈希（`0bde2a4c690b6e6098b63775f50e26c826eafb43`）见 [stack.lock.json](stack.lock.json)。

## 构建与启动

需要 Linux amd64 Docker 主机、四张 96 GB RTX PRO 6000 Blackwell GPU 及可用 PCIe P2P。已验证硬件为双路 Xeon Platinum 8480+、503 GiB 内存、驱动 610.43.02、单卡 600 W。Engram CPU 表约占 189 GiB 主机内存；**首次冷启动编译 FlashInfer `fused_moe_120` 时建议预留 >=260 GiB 可用内存或设置 `MAX_JOBS=2`**，编译完成后缓存持久化复用。

```bash
git clone https://github.com/loon-hejw/sglang-deepseek-v41-flash-sm120-compat.git
cd sglang-deepseek-v41-flash-sm120-compat
bash scripts/build-compat.sh

hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /srv/models/DeepSeek-V4.1-Flash-1214

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export CACHE_DIR=/srv/cache/sglang-deepseek-v41-compat-v0.5.1-rc.1-tp4
export GPU_DEVICES=0,1,2,3
export IMAGE=local/sglang-deepseek-v41-flash-sm120-compat:v0.5.1-rc.1
# 在受限内存容器首次冷启动时建议加 MAX_JOBS=2；需要鉴权时在环境中设置 API_KEY。
bash examples/serve-compat-tp4.sh --dry-run
bash examples/serve-compat-tp4.sh
```

服务就绪后可直接运行 12 项 1214 验收脚本：

```bash
python3 scripts/verify-1214-acceptance.py \
  --base-url http://127.0.0.1:18001 \
  --model deepseek-v4.1-flash-1214
```

## 已验证的 TP4 配置

| 项目 | 配置 |
| --- | --- |
| 模型 | `deepseek-ai/DeepSeek-V4.1-Flash-1214`（修订 `main`，与 `1017` 权重架构/分词器完全一致，可直接互换） |
| 并行 | TP4 / Attention DP1 / EP2，`--moe-a2a-backend none` |
| 推测解码 | DSPARK block 5，auto SPS，compact ragged verify，graph tier 对齐 |
| 上下文 / 并发 | 1,048,576 / 最多 16 路 |
| KV / 静态显存比例 | `fp8_e4m3` / **0.85** |
| Prefill | chunk 8192、max prefill tokens 8192 |
| 后端 | attention `dsv4`、MoE `flashinfer_mxfp4`、FP8 GEMM `flashinfer_cutlass` |
| 主机内存与缓存 | `--engram-config '{"placement": "cpu", "replication": "none"}'`；默认 HiCache ratio 2（共享主机 `HOST_PROFILE=shared` 为 `0.1`），encoder/decoder SWA bounded replay |
| 解析与默认采样 | reasoning `deepseek-v41`、tool calls `deepseekv41`；OpenAI 默认采样（temperature 1.0、top_p 1.0） |

完整参数、共享主机配置及代码请求预设见 [RUN.md](RUN.md)。

## `v0.5.1-rc.1`（1214）四卡实测验收摘要

2026-12-18 在四张 96 GB RTX PRO 6000 Blackwell 上完成构建与全量验证（完整明细与历史 `v0.4.4-rc.4` 记录见 [TESTING.zh-CN.md](TESTING.zh-CN.md) 与 [compat/validation.json](compat/validation.json)）：

- **构建与容器内 CPU 门禁**：`1,297 passed, 2 skipped (CUDA-only), 1,720 subtests passed`，依赖门禁与源码身份校验全部通过。
- **DSPARK SPS 自动调优**：56/56 网格全部通过（`failed_cells: []`，`fit rms 0.120 ms`，`max residual 0.370 ms`，`bs=1/tier=6` 为 `11.55 ms/step`）。
- **1214 验收套件（`scripts/verify-1214-acceptance.py`）**：**12/12 全部通过**，含并行 3 工具（流式/非流式）、DSML 4 空格缩进保留（`#53065`）、字面闭合标签防截断（`#57242`）、字面图像占位符抗报错、多图视觉（`0.185 s`）、28.8K 前缀缓存（`1.798 s -> 0.162 s`，命中 99.5%）、1/4/16 并发。
- **Patch 42 工具参数字面 `<think>` 专项**：流式与非流式双通过，`reasoning_content` 零泄漏。
- **思考模式持续解码（每路 512 tokens）**：`c=1` 单路 **`200.63 tok/s`**（TTFT `0.132 s`），`c=4` 系统 **`538.66 tok/s`**（单路 `149.68 tok/s`，TTFT `0.221 s`），`c=16` 系统 **`1,308.70 tok/s`**（单路 `89.40 tok/s`，TTFT `0.273 s`）。
- **185.6K 深上下文冷预填充（`185,626` tokens）**：冷 TTFT **`8.819 s`**（**`21,048.4 tok/s`**），热前缀命中 `185,600 / 185,626`（99.99%）、热 TTFT **`0.414 s`**（21.3x 加速）。
- **30 分钟连续稳定性观察**：61/61 次健康采样 200 OK，0 重启、0 CUDA/NCCL/OOM 错误日志。

## 开发验证

```bash
bash -n scripts/*.sh build/*.sh examples/*.sh
bash scripts/validate-release.sh
bash scripts/validate-docs.sh
python3 scripts/test_serve_compat_tp4.py
python3 scripts/test_code_request.py
python3 scripts/test_validate_publish_release.py
python3 scripts/test_verify_release_target.py
```

公开仓库不包含模型权重、内部部署地址、生产凭据或对话正文。本项目源码使用 [Apache-2.0](LICENSE)，第三方归属见 [NOTICE.md](NOTICE.md)。
