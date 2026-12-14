# GLM-5.3-Flash Atlas A3 16-die 长上下文综合吞吐推荐配置与部署指南

> **更新时间**：2026-12-14｜**定位**：Atlas 800I A3 单机 16-die `DP4 TP4 + EP16 + max_batch=16384 + P0 MRv2 调度优化`（无 EPLB、无 StaticKernel）的跨团队部署、压测复现与优化归档指南。

---

## 1. 方案概览与适用场景

本部署方案面向 **GLM-5.3-Flash-w8a8**（MoE 混合专家 + 3:1 KDA:DSA 混合注意力）在 **Atlas 800I A3 单机 16-die** 上的高并发长上下文（`32K~256K`）推理，核心优化包括：
- **MRv2 纯软件调度优化（P0-1/3/4）**：消除每步设备长度主机同步、跳过 SFA/DSA FULL ACLGraph 空流同步、容器下回收 IRQ 核给 `DPEngineCoreProc` 并隔离 Worker 下发与 HCCL 线程。
- **自定义无损算子与排布**：`RecurrentKda B2 v5` AscendC 算子、`KPOOL_DYNAMIC_SHARD` 动态 TP 行分片、`eh_proj` 转置 `FRACTAL_NZ`、`FAST_MOE_ADD`、`--api-server-count 1`。
- **在线量化与 KV 扩容（可选，默认开启）**：`MoE W4A8_NZ`、`KDA Linear W8A8_NZ`、`lm_head W8A8_NZ` 与 `INT8 KV Cache` / `Indexer KV INT8`。

### 三类典型场景配置建议

> **为什么没有唯一“绝对最优”**：`DP4 TP4 + max_batch=16384` 在高缓存命中场景吞吐全面领先，但在低命中（`hit0`）大并发冷 Prefill 下会因 `16384` 块大小触发跨 DP 锁步抖动；单请求极致低时延则取决于单并发 `TP` 宽度与 `MTP` 步数。请按业务 SLO 选用：

| 目标场景 | 推荐配置 | 实测特征与适用边界 |
| :--- | :--- | :--- |
| **高缓存命中长文综合吞吐** *(默认推荐)* | **`DP4 TP4 + EP16`**<br>`max_num_batched_tokens=16384`, `max_num_seqs=32`, `MTP_N=3` | 全量 17 项 `hit90` **0/17 落后**天宽，平均吞吐 **`1.93×`**、TTFT **`4.46×`**、TPOT **`1.43×`**（`c64_32k_hit90` 峰值 **`2011.27 tok/s`**） |
| **低缓存命中（`hit0`）中高并发** | **`DP4 TP4 + EP16`** 回调 **`max_num_batched_tokens=4096~8192`**<br>*(严苛 TTFT 场景可选 **`DP2 TP8 + EP16`** 或 PD 分离)* | `DP4+MB16K` 在 `hit0` 有 **12/17 项吞吐落后**天宽、TPOT 均值 `0.93×`（如 `c32_64k_hit0` Output TPS `-23.6%` / TPOT `+41.4%` vs `DP8+SK`），主因是 `16384` 单块冷 Prefill 约 `1.95s` 引发跨 DP 锁步毒化，并非 `DP8` 更优（`DP8 TP2` 单请求仅 2 Die 反而不利冷 Prefill）；应通过缩小 Chunked Prefill 粒度消除长 Prefill 对穿插 Decode 的阻塞 |
| **单请求 / 中低并发极致低时延** | `c1~c32` 设 **`MTP_NUM_TOKENS=4`**（可选叠加 `ENABLE_SK=1`）；严苛 `hit0` TTFT 可切 `DP1 TP16` / `DP2 TP8` | 8-die 实测 `MTP_N=4` 在 `c1~c32` 领跑（`c1` 可达 `101.51 tok/s` / `TPOT 9.6ms`），`c64` 仍建议 `MTP_N=3` |

---

## 2. 硬件环境与软件版本

| 组件 | 当前归档实测版本 / 规格 |
| :--- | :--- |
| **硬件节点** | Atlas 800I A3 单机 8×910C（`Ascend910_93`，16 Die，64 GB HBM/Die） |
| **主机环境** | `aarch64` 640 核，2.0 TiB RAM，openEuler 22.03 SP4（Kernel `5.10.0-216`） |
| **NPU 驱动 / CANN** | `npu-smi 26.1.1` / `Ascend-cann-toolkit 9.1.0` |
| **推理框架** | `vLLM 0.34.0` + `vllm_ascend 0.34.0rc1`（MRv2，`VLLM_USE_V2_MODEL_RUNNER=1`）+ `torch 2.10.0` |
| **模型权重** | `GLM-5.3-Flash-w8a8` |
| **评测工具** | `evalscope 1.14.0`（精度）+ `aisbench_test.py`（长上下文压测） |

---

## 3. 分支选择与代码安装

### 为什么有两个分支
本仓库从同一基线 `4bf614d`（`perf/kda-decode-optimizations`）分叉出两个分支，**目的是将“纯净的 `vllm-ascend` 框架源码改动”与“异仓脚本、overlay、算子源码及实验报告归档”解耦**，避免机房脚本与实验产物污染可编译安装、可提 PR 或可 rebase 上游的框架代码树：

| 分支 | 定位与适用场景 | `vllm_ascend/` 源码树状态 | 包含内容 |
| :--- | :--- | :--- | :--- |
| **`perf/glm53-p0-mrv2-sched-opt`**<br>*(提交 `397f70e`)* | **纯净框架源码分支**<br>用于源码安装、二次开发、提 PR 或 rebase 上游 | **已直接合入 P0-1/2/3/4 源码修改与单测**（基于 `df0aadd` 共 2 笔提交、17 文件 `+1089/-29`） | 仅含 `vllm_ascend/` 源码与 `tests/ut/` 单测 |
| **`backup/glm53-flash-opt-20261204`**<br>*(本分支)* | **全量工程归档分支**<br>用于复现启动配置、取用 overlay/算子源码及查阅性能/精度报告 | **停留在 `4bf614d`（未直接合入 `397f70e`）**；P0 补丁独立归档于 `glm53_flash_opt_backup/glm53_p0_mrv2_sched_opt.patch` | 新增 `glm53_flash_opt_backup/`（脚本、`py_overlay`、`rkda_b2v5`、P0 补丁、结果 TSV/JSON 与报告） |

### 安装建议（二选一）
- **方式 A（推荐，直接安装源码分支）**：
  ```bash
  git checkout perf/glm53-p0-mrv2-sched-opt
  pip install --no-build-isolation --no-deps -e .
  ```
- **方式 B（在现有 `vllm-ascend` 基线上打入 P0 补丁）**：
  若无法重装环境，可从基础包拷贝一份可写 `vllm_ascend` 到工作目录（如 `VLLM_ASCEND_P0_DIR=/path/to/vllm_ascend_p0`），打入补丁 `glm53_flash_opt_backup/glm53_p0_mrv2_sched_opt.patch` 后通过环境变量传入启动脚本。

---

## 4. 自定义算子编译及 Overlay 部署

在非原机房机器上复现时，需注意以下三类外部依赖均已通过环境变量解耦：

1. **自研 `RecurrentKda B2 v5` 算子（`rkda_b2v5`）**：
   - 源码与补丁位于 `glm53_flash_opt_backup/code_and_ops/rkda_b2v5_src/`（含 `rkda_b2v5.patch` 与 `build_rkda_b2v5.sh`）。
   - 将源码合入对应 `ops-transformer` 仓库后，在目标机器编译安装包并解压至自定义目录，启动时通过 `RKDA_VENDOR=/path/to/vendors/rkda_opt_transformer_transformer` 注入 `ASCEND_CUSTOM_OPP_PATH` 与 `LD_LIBRARY_PATH`。
2. **基础自定义 OPP 包（`prolog` / `kpool` / `fla_npu` / `megamoe`）**：
   - 若环境额外安装了 `prolog`、`kpool` 自定义 OPP 包或 `pyshim_megamoe`，通过 `PROLOG_VENDOR`、`KPOOL_VENDOR`、`MEGAMOE_SHIM_DIR` 传入即可；`FLA_VENDOR` 会自动通过 `python3` 查找已安装的 `fla_npu` 包。未设置的路径会自动跳过。
3. **Python 热补丁层 `py_overlay/`**：
   - 位于 `glm53_flash_opt_backup/code_and_ops/py_overlay/`，通过 `sitecustomize.py` 按环境变量按需挂载（启动脚本默认自动将其加入 `PYTHONPATH`）。
   - 若已采用 `perf/glm53-p0-mrv2-sched-opt` 且不使用任何在线权重量化/`eh_proj`/KPool overlay，可设 `USE_PY_OVERLAY=0`。

---

## 5. 一键启动与服务健康检查

### 5.1 标准启动命令（全参数化，无硬编码依赖）
脚本 [serve_16die_dp4_tp4_p0.sh](code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh) 唯一强制输入为 `MODEL_PATH`，其余外部组件路径均可选传入：

```bash
# 最简启动（假定已激活包含 vllm/vllm-ascend 源码分支的 Python 环境，不使用额外 OPP 路径）
MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 \
  bash glm53_flash_opt_backup/code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh

# 完整组件启动示例（传入 venv、自定义算子与外挂 P0 覆盖目录）
MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 \
VENV_PATH=/path/to/venv_034 \
PROLOG_VENDOR=/path/to/install_prolog/vendors/mkfix_transformer \
KPOOL_VENDOR=/path/to/install_kpool/vendors/kpool_transformer \
RKDA_VENDOR=/path/to/install_rkda_b2v5/vendors/rkda_opt_transformer_transformer \
MEGAMOE_SHIM_DIR=/path/to/pyshim_megamoe \
VLLM_ASCEND_P0_DIR=/path/to/vllm_ascend_p0 \
  bash glm53_flash_opt_backup/code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh
```

> 若使用原机房环境，只需将 `MODEL_PATH=/data_work/models/GLM-5.3-Flash-w8a8`、`VENV_PATH=/data_work/liangliang/glm53/venv_034` 等对应机房路径通过上述环境变量注入，脚本不再包含写死的 `/data_work` 或 `/workspace` 依赖。

### 5.2 健康检查与冒烟验证

```bash
# 1. 检查服务就绪
curl -sf http://127.0.0.1:9200/health

# 2. 对话冒烟测试
curl -sf http://127.0.0.1:9200/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glm53-mk34","messages":[{"role":"user","content":"What is 17 + 25? Answer with just the number."}],"max_tokens":32,"temperature":0.0}'
```

---

## 6. 配置开关、量化模式与优化项生效矩阵

### 6.1 三档量化模式（消除“纯无损”歧义）

| 量化档位 | 环境变量配置 | 实际生效范围与精度特征 |
| :--- | :--- | :--- |
| **1. 全在线量化档** *(启动脚本默认)* | `GLM5_MOE_W4A8=1`<br>`GLM5_KDA_LINEAR_OPT=w8a8_nz`<br>`GLM5_LMHEAD_W8A8=target_draft`<br>`KV_CACHE_DTYPE=int8`, `INDEXER_KV_DTYPE=int8` | 对 MoE 42 层在线转 `W4A8_NZ`、34 层 KDA 转 `W8A8_NZ`、Target+Draft `lm_head` 转 `W8A8_NZ`，同时开启 KV/Indexer `INT8`（⚠️ 存在轻微近似损失，详见第 8 节精度说明） |
| **2. 纯无损权重 + INT8 KV Cache 档** | `GLM5_MOE_W4A8=0`<br>`GLM5_KDA_LINEAR_OPT=none`<br>`GLM5_LMHEAD_W8A8=none` | **完全关闭 Target 与 Draft 的所有在线权重量化**（不量化 MoE、不量化 KDA、也不量化 Draft LM Head），`GLM5_EH_PROJ_NZ=1` 等无损算子与 KV/Indexer `INT8` 仍保留；KV 容量在 16-die 下仍可达 `>25 GiB/die` |
| **3. 彻底无损原生 W8A8 档** | 在档位 2 基础上再设：<br>`KV_CACHE_DTYPE=auto`<br>`INDEXER_KV_DTYPE=auto` | 关闭全部在线权重量化与动态 KV 量化，仅保留纯无损框架调度、图模式与算子/格式优化 |

### 6.2 框架开关（`VLLM_ASCEND_*`）与 Overlay 开关（`GLM5_*` / `KPOOL_*`）的关系
两套环境变量对应两套代码路径，**不可混用，且不要在框架开关与 Overlay 开关上对同一功能同时启用**：
1. **框架内原生开关（`VLLM_ASCEND_*`）**：
   - `VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC`、`VLLM_ASCEND_ISOLATE_MAIN_THREAD` 在 `perf/glm53-p0-mrv2-sched-opt`（提交 `397f70e`）中**默认开启（`"1"`）**，无需外挂 overlay。
   - `VLLM_ASCEND_KDA_LINEAR_W8A8_MODE`、`VLLM_ASCEND_FORCE_BF16_NZ`、`VLLM_ASCEND_RECOVERSSM_A3_OPT`、`VLLM_ASCEND_KPOOL_DYNAMIC_SHARD` 等是合入在 `4bf614d` 源码分支里的可选开关（**默认关闭**）。
2. **外挂 Overlay 开关（`GLM5_*` / `KPOOL_*`）**：
   - `GLM5_MOE_W4A8`、`GLM5_LMHEAD_W8A8`、`GLM5_EH_PROJ_NZ`、`GLM5_FAST_MOE_ADD` **目前仅存在于 `code_and_ops/py_overlay/` 中**（框架主分支尚未合入），因此启动脚本默认挂载 `py_overlay` 并由 `sitecustomize.py` 生效。
   - 若未来全面改用框架内 `VLLM_ASCEND_KDA_LINEAR_W8A8_MODE` 或 `VLLM_ASCEND_KPOOL_DYNAMIC_SHARD`，必须关闭对应的 `GLM5_KDA_LINEAR_OPT=none` 或 `KPOOL_DYNAMIC_SHARD=0`（或设 `USE_PY_OVERLAY=0`），防止重复 patch。

### 6.3 优化项生效核验矩阵

| 优化项 | 代码位置 | 依赖条件 | 开关与默认值 | 关闭方法 | 服务启动/日志生效关键字 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0-1 免设备长度同步 + `kpool` 设备侧精确长度** | `vllm_ascend/worker/v2/model_runner.py`<br>`vllm_ascend/attention/indexer_kpool.py` | MRv2 + `glm5_next_text` + `glm5_next_mtp` + SFA | `VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC` *(脚本/框架均默认 `1`)* | 设 `=0` | `Enabled device-length fast path for GLM-5.3-Flash + glm5_next_mtp` *(或 `vllm_ascend_p0` `[P0-1]`)* |
| **P0-2 GDN 子类缓存修复** | `vllm_ascend/attention/gdn_attn_builder.py`<br>`vllm_ascend/models/glm5next/kda.py` | 含 `supports_update_block_table` 属性的框架版本（`pcp_size==1`） | 源码默认开启 | 源码改动 | *(无单独日志；`20012` 旧 `venv_034` 未触发)* |
| **P0-3 SFA/DSA FULL 图去空流同步** | `vllm_ascend/attention/sfa_v1.py`, `dsa_v41.py`<br>`compilation/acl_graph.py`, `worker/v2/aclgraph_utils.py` | `FULL` / `FULL_DECODE_ONLY` | 源码默认开启 | 源码改动 | `ACL graph replay is active for the V2 target model` *(或 `vllm_ascend_p0` `[P0-3]`)* |
| **P0-4 容器 IRQ 核回收 + 主下发/HCCL 独核隔离** | `vllm_ascend/cpu_binding.py`<br>`vllm_ascend/worker/worker.py` | ARM CPU + `/proc/irq` 不可写 + 每卡 `>=6` 核 + `enable_cpu_binding=true` | `VLLM_ASCEND_ISOLATE_MAIN_THREAD` *(默认 `1`)* | 设 `=0` | `NPU0: service=[...] dispatch=[...] hccl=[...] main=[...]` / `Bound parent DPEngineCoreProc` |
| **KPool 动态 TP 行分片** | `py_overlay/kpool_dynamic_shard_overlay.py` *(或源码 `VLLM_ASCEND_KPOOL_DYNAMIC_SHARD`)* | 非 `CUDAGraphMode.FULL` | `KPOOL_DYNAMIC_SHARD` *(脚本默认 `1`)* | 设 `=0` | `KPOOL_DYNAMIC_SHARD overlay enabled:` |
| **`RecurrentKda B2 v5`** | `code_and_ops/rkda_b2v5_src/` | 编译安装并注入 `RKDA_VENDOR` | `ASCEND_CUSTOM_OPP_PATH` 优先加载 | 移除 `RKDA_VENDOR` | Preflight 中 `ASCEND_CUSTOM_OPP_PATH` 含 `rkda_opt_transformer` |
| **`eh_proj` 转置 `FRACTAL_NZ`** | `py_overlay/lmhead_w8a8_overlay.py` | `py_overlay` + `allow_internal_format` | `GLM5_EH_PROJ_NZ` *(脚本默认 `1`)* | 设 `=0` | `[lmhead_w8a8_overlay] converted ...eh_proj to transposed FRACTAL_NZ` |
| **`FAST_MOE_ADD` 融合累加** | `py_overlay/foreach_add_overlay.py` | `py_overlay` | `GLM5_FAST_MOE_ADD` *(脚本默认 `1`)* | 设 `=0` | `[foreach_add_overlay] replaced _foreach_add` |
| **MoE 42 层在线 `W4A8_NZ`** | `py_overlay/moe_w4a8_overlay.py` | `py_overlay` + `MegaMoe (enable_fused_mc2=2)` | `GLM5_MOE_W4A8` *(脚本默认 `1`)* | 设 `=0` / `none` | `[moe_w4a8_overlay]` |
| **KDA Linear 原位 `W8A8_NZ`** | `py_overlay/kda_linear_w8a8_overlay.py` | `py_overlay` | `GLM5_KDA_LINEAR_OPT` *(脚本默认 `w8a8_nz`)* | 设 `=none` / `0` | `[kda_linear_w8a8_overlay] ... mode=w8a8_nz converted=...` |
| **Target+Draft `lm_head W8A8_NZ`** | `py_overlay/lmhead_w8a8_overlay.py` | `py_overlay` | `GLM5_LMHEAD_W8A8` *(脚本默认 `target_draft`)* | 设 `=none` / `0` | `[lmhead_w8a8_overlay] ... mode=target_draft converted=...` |

---

## 7. 性能压测与精度复现

为避免误杀同机其他用户的 vLLM 服务，所有压测与评测脚本均**移除了全局 `pkill -9`**，改用 `setsid` 独立进程组管理并支持直接复用已有服务：

### 7.1 全量 34 项长上下文压测
脚本：[run_16die_dp4_tp4_mb16k_p0_full34.sh](code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_full34.sh)

```bash
# 方式 1（推荐）：复用已拉起的 9200 端口在线服务，不启停任何服务进程
USE_EXISTING_SERVER=1 \
TK_DIR=/path/to/tk_client \
GSM8K_DATASET_PATH=/path/to/gsm8k_local \
EXP_DIR=./exp_full34 \
  bash glm53_flash_opt_backup/code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_full34.sh

# 方式 2：脚本内部自拉起服务并压测（退出时仅 kill 自身 SERVER_PGID；若需压测后保活可加 KEEP_SERVER_ALIVE=1）
MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 \
TK_DIR=/path/to/tk_client \
RUN_GSM8K_GATE=0 \
  bash glm53_flash_opt_backup/code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_full34.sh
```

### 7.2 GPQA-Diamond 64K + 无缝 128K 补测
脚本：[run_16die_dp4_tp4_mb16k_p0_gpqa64k.sh](code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_gpqa64k.sh) 与 [run_gpqa_24_128k.py](code_and_ops/scripts/run_gpqa_24_128k.py)

```bash
# 64K 评测完成后自动复用同一在线服务进行 128K 截断题补测（动态识别任意截断题数，无需重启服务）
USE_EXISTING_SERVER=1 \
RUN_SUPPLEMENT_128K=1 \
GPQA_DATASET_DIR=/path/to/gpqa_diamond_only \
EXP_DIR=./exp_gpqa64k \
  bash glm53_flash_opt_backup/code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_gpqa64k.sh

# 也可对已有 evalscope 输出目录独立运行 128K 补测（支持 0 题或任意截断题数）：
python3 glm53_flash_opt_backup/code_and_ops/scripts/run_gpqa_24_128k.py \
  --evalscope-dir ./exp_gpqa64k/evalscope_gpqa64k \
  --out-dir ./exp_gpqa64k/supplement_128k \
  --api-url http://127.0.0.1:9200/v1 \
  --model glm53-mk34
```

---

## 8. 性能结果、精度口径与已知限制

> **收益边界声明**：下表中 `1.48×` 等指标为**整套部署方案（框架版本 `0.34.0` + `DP4 TP4` + `FULL_DECODE_ONLY` + `W4A8/W8A8` + P0 调度 + 算子优化）相对天宽单机基线（`v0.30.0`, `dp1 tp16`, `enforce_eager`, 原生 `W8A8`）的端到端对比结果**；仅衡量 P0 软件调度本身净增益请看 8.2 节同配置 A/B。

### 8.1 整套方案 34 项长上下文对比天宽单机（`fail_cnt=0`）

| 场景分类 | 用例数 | 吞吐平均加速比 | TTFT 平均加速比 | TPOT 平均加速比 | 吞吐落后天宽用例数 | TTFT 落后天宽用例数 | 较 `DP8 TP2 + SK` 口径说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`hit90`** *(90% 缓存命中)* | 17 | **`1.93×`** | **`4.46×`** | **`1.43×`** | **0 / 17** | 8 / 17 *(集中在低并发 128K/256K)* | 均分领先 `+13.6%`，峰值 `c64_32k_hit90 = 2011.27 tok/s` |
| **`hit0`** *(0% 缓存命中)* | 17 | **`1.03×`** | **`2.64×`** | `0.93×` | **12 / 17** | 11 / 17 | 低并发 `c1/c4` 明显快于 `DP8+SK`，高并发冷 Prefill 落后 |
| **全量汇总** | **34** | **`1.48×`** | **`3.55×`** | **`1.18×`** | **12 / 34** | **19 / 34** | **34 个用例吞吐提升率算术平均为 `+8.05%`** *(两组平均 Output TPS 比值提升 `+12.57%`)* |

- **已知限制**：
  1. `hit90` 全胜，但 34 项中共有 **19 项 TTFT 落后**于天宽 `dp1 tp16`（主要集中在 `c1~c8` 低并发：单请求仅用 4 Die vs 天宽 16 Die），总均值 `3.55×` 主要由高并发 `c32/c64` 的 `12×~17×` TTFT 优势拉高；
  2. `hit0` 有 **12/17 项吞吐落后**（根因是 `max_num_batched_tokens=16384` 单块冷 Prefill 约 `1.95s` 叠加 `DP4+EP16` 跨 DP 锁步毒化，拉高穿插 Decode 的 `TPOT` 与 `ITL`）。

### 8.2 P0 调度优化单项净收益（同机 `20012`，同配置 `DP4 TP4 + max_batch=16384`，无 SK）
- `c1_64k_hit90`：`105.67 -> 107.10 tok/s`（**吞吐 `+1.4%`**，TTFT `1.21s -> 1.18s` **`-2.9%`**，ITL `28.1 -> 27.4ms` **`-2.5%`**）
- `c64_64k_hit90`：`1437.61 -> 1508.42 tok/s`（**吞吐 `+4.9%`**，TTFT `8.05s -> 7.79s` `-3.3%`，TPOT `35.1 -> 33.2ms` **`-5.4%`**）

### 8.3 精度评测口径与缺失基线提示（`evalscope 1.14.0`）

| 基准 | 评测口径 / 指标层级 | 正确数 / 题数 | 准确率 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **GSM8K** | 抽样门禁（`temp=0.0, max_tokens=2048`） | `98 / 100` | **`98.0%`** | 历史同在线量化栈全量参考 `95.6%`（1319 题） |
| **GPQA-Diamond** | 固定 **16K** 预算 (`temp=0.6, top_p=0.95, seed=42`) | `165 / 198` | `83.33%` | 44 题触及 16K 截断 |
| **GPQA-Diamond** | **固定 64K 预算主指标** *(同参数)* | `166 / 198` | **`83.84%`** | 24 题触及 64K 截断 |
| **GPQA-Diamond** | **自适应输出预算补充指标** *(64K + 截断题 128K 补测)* | `176 / 198` | **`88.89%`** | 24 题中 16 题在 128K 内收束且 `16/16` 全对 |
| **GPQA-Diamond** | **截断分析指标** *(合并后排除仍撞满 128K 的 8 题)* | `176 / 190` | `92.63%` | 验证非截断推理链路精度高 |

> ⚠️ **待补齐基线说明**：当前仓库暂未在相同 `evalscope` 参数（`temp=0.6, top_p=0.95, seed=42, max_tokens=65536`）下运行**原生 W8A8（关闭 `MoE W4A8 / KDA W8A8 / lm_head W8A8`）的 GPQA-Diamond 精度对照**。在补测该基线前，现有数据能证明量化栈达到较高可用精度，但还不足以精确量化在线 `W4A8` 引入的边际精度差。

---

## 9. 优化收益汇总、失败实验与 MRv2 源码改动清单

### 9.1 有效收益项与场景权衡项

| 类别 | 优化项 | 结论 | 实测效果（含口径） | 关键说明 / 取舍依据 |
| :--- | :--- | :--- | :--- | :--- |
| **框架调度**<br>*(无损)* | **P0-1 / P0-3 / P0-4** MRv2 纯软件调度优化<br>*(分支 `perf/glm53-p0-mrv2-sched-opt`)* | **正收益**<br>*(已合入)* | 同配置 `DP4 TP4` 无 SK A/B：`c1_64k_hit90` 吞吐 `+1.4%` / TTFT `-2.9%`；`c64_64k_hit90` 吞吐 `+4.9%` / TPOT `-5.4%` | 免 GLM-5+MTP 每步主机长度同步（+`kpool` 设备侧 `seq_lens`）、SFA FULL 图跳过 3 次空流同步、容器 IRQ 核回收 + Worker 主下发/HCCL 独核隔离 |
| **框架调度**<br>*(无损)* | **P0-2** `Glm5NextGDNHostMetadataBuilder` 恢复 `supports_update_block_table=True` | **已合入源码**<br>*(待新框架生效)* | 单元测试 `ALL_GLM53_P0_TESTS_PASSED` | 恢复 `pcp_size==1` 下的 KDA 多组去重与纯 Decode 缓存；线上旧版只读 `venv_034` 未触发该属性 |
| **框架调度**<br>*(无损)* | **`--api-server-count 1`** *(Prefix Cache 预热路由修复)* | **正收益**<br>*(已保留)* | 16-die `DP8` 下 `c1_128k_hit90` TTFT `21.85s -> 2.78s`；`c1_32k_hit90` `4.40s -> 1.34s` | 多 API Server 轮询导致预热仅命中部分 DP，改单 API Server 后消除冷 Prefill |
| **算子/并行**<br>*(无损)* | 自研 AscendC **`RecurrentKda` (`B2 v3 -> v5`)** | **正收益**<br>*(已保留)* | `B2 v3` 8-die 纯 Decode `c1 +11.8%` / `c32 +3.1%` / `c64 +1.4%`；`B2 v5` 单核 `0.000e+00` 无损提速 `+8.5%~+65.2%`，8-die `c64` 压至 `TPOT 22.8ms / ITL 68.8ms` | `B2 v3` 优化变长/stride 与流水；`B2 v5` 以 `Brcb+MulAddDst` 消除低效广播 |
| **算子/并行**<br>*(无损)* | **KPool Indexer 工作量感知动态 TP 行分片** | **正收益**<br>*(已保留)* | 8-die 长文 `c32_32k_hit0 342.03 tok/s`、`c8_128k_hit90 297.32 tok/s` | 基于 `query_len * seq_len` 动态均衡长文非图 Prefill 各 TP 负载，短文零开销 |
| **算子/并行**<br>*(无损)* | **`eh_proj` 转置 `FRACTAL_NZ`** | **正收益**<br>*(已保留)* | 单卡 `[64, 8192]x[8192, 4096]` `1.20×`（`37.60 -> 31.25us`，`max_diff=0`）；叠 `MB=4096` 助 8-die `c64` 达 `2585.11 tok/s` | 预转置为硬件亲和 `[K, N]` `FRACTAL_NZ` 格式 |
| **算子/并行**<br>*(无损)* | **`FAST_MOE_ADD=1` + `SHARED_EXP_DP=true`** | **正收益**<br>*(已保留)* | 与 `lm_head W8A8` 协同在 8-die 纯 Decode 获 `c1 +7.1%` / `c32 +2.8%` / `c64 +4.1%` 净增益 | `foreach_add` 减少 MoE 小算子下发并配合共享专家 DP 切分 |
| **算子/并行**<br>*(无损)* | 16-die 并行策略 **`DP4 TP4 + EP16`** *(vs `DP8 TP2 + SK`)* | **正收益**<br>*(长文吞吐推荐)* | 全量 34 项逐项吞吐提升率算术平均 `+8.05%`；`hit90` 均提 `+13.6%`（峰值 `2011.27 tok/s`） | 增大单请求 TP 并行、兼顾 KV 容量与低并发计算能力 |
| **算子/并行**<br>*(无损)* | **MegaKernelMc2 MTP Stage 30/31 + Full ACLGraph** *(独立私仓 `OrangePure/glm53f-megakernel`)* | **单层正收益**<br>*(未接入整网)* | A3 8 卡 `TP8/EP8` 单层 Eager/Graph 均 `max_diff=0.0000`；`eff_TPOT` 最高 `3.93×`（`bs=1, K=3: 0.556ms/tok`），`bs=32, K=3` 达 `2.04×` | 融合 mHC+Conv+KDA+Router+MoE 与 P2P，已完成单层与 Graph 闭环，待合入整网 |
| **在线量化**<br>*(轻微近似)* | **MoE 42 层在线 per-channel `W4A8_NZ`** *(可一键关闭)* | **高收益**<br>*(注意合规边界)* | 单卡 `1.24×~1.39×`（`cos=0.966`）；8-die 叠 `FUSED_MC2=2` 后 KV 扩至 `2.93×`（`8.13 -> 23.80 GiB/die`），`c16 +9.5%` / `c32 +22.3%` / `c64 +13.8%` | 加载期在线 RTN 量化；`GLM5_MOE_W4A8=0` 可一键还原 |
| **在线量化**<br>*(轻微近似)* | **34 层 KDA Linear 原位 `W8A8_NZ` + 显存回收** | **正收益**<br>*(已保留)* | 8-die 叠 `B2 v3`：`c1 +6.4%` / `c32 +5.0%` / `c64 +0.9%`，释放 `2.16 GiB/die` 回流 KV；GSM8K `98.0%` | 原位转 INT8 `FRACTAL_NZ` 并扣减 `model_memory_usage` |
| **在线量化**<br>*(轻微近似)* | **Target + Draft `lm_head` 原位分块 `W8A8_NZ`** | **正收益**<br>*(已保留)* | 单卡 `cos=0.999927`，双头省 `0.59 GiB/die`（使 8-die KV 达 `27.7 GiB/die` / `3.4×`）；8-die 协同 `c16 +15.1%` | 按 `chunk_rows=8192` 分块量化并释放原 BF16 |
| **场景权衡** | **`StaticKernel + SuperKernel (SK2)`** | **权衡项**<br>*(无损)* | 16-die/8-die 纯 Decode 吞吐再提约 `+5%~+10%` | 消除算子下发间隔，但首启编译耗时长且黑名单跳过 `PoolKeyIndexer` / `QuantBatchMatmulV3` |
| **场景权衡** | **`MTP_N=4` vs `MTP_N=3`** | **权衡项**<br>*(无损)* | 8-die 低中并发（`c1~c32`）`MTP_N=4` 最优（`c1=101.51 / c32=1682.98`）；高并发 `c64` `MTP_N=3` 高 `+7%~+9%`（`2585.11`） | 按并发档位择一配置 |
| **场景权衡** | **`MAX_BATCH=16384`** *(16-die `DP4 TP4`)* | **权衡项** | `hit90` 与低并发 `hit0`（`c1/c4` 涨 `+5%~+30.4%`）TTFT 更优；高并发 `hit0` 拖累明显（如 `c32_64k_hit0` Output TPS `-23.6%` [`273.15 -> 208.76`]、TPOT **`+41.4%`** [`92.1 -> 130.2 ms`] vs `DP8+SK`） | `16384` 单块冷 Prefill 约 `1.95s` 引发跨 DP 锁步毒化；高并发 `hit0` 场景建议回调至 `8192/4096` |
| **场景权衡** | **`RecoverSSM + BV=128` (`B3`)** | **权衡项** | 8-die KV 容量 `+44%`（`845k -> 1,225k tok`） | 依赖 `TP=4` 与 `MAX_BATCH=512` 组合换取最大 KV 槽位 |
| **场景权衡** | **`entropy` 拒绝采样** *(`posterior_threshold=0.95, alpha=0.4`)* | **权衡项**<br>*(近似采样)* | 线上 `temp=0.6` 随机采样：`c16 +2.4%` / `c32 +6.9%`，GSM8K `98.0%` | 放宽低熵 token 拒绝率；`temp=0` 贪心不触发且改变采样分布（严格无损口径禁用） |

### 9.2 无收益 / 负收益 / 受限止损项

| 类别 | 优化项 | 结论 | 实测表现 | 止损 / 回退原因 |
| :--- | :--- | :--- | :--- | :--- |
| **精度故障** | **动态 EPLB**（`--enable-eplb`, `E=19`） | **已回退** | 触发输出复读、GSM8K 乱码与 MTP 接受率虚高 | 与在线 `W4A8_NZ` 路由映射不兼容；关闭后恢复 `GSM8K 96%~98%` |
| **负收益** | **`LOCAL_ARGMAX=1`** | **已关闭** | 8-die 使 `c1` `90.59 -> 85.09`、`c32` `1576.82 -> 1450.14`，GSM8K 降 `1pp` | 局部归约开销叠加精度轻微下降，关闭后全并发反超 |
| **负收益** | **`kda_zero_copy`** | **已止损** | 8-die `c16 -2.6%`、`c64` 跌 `-4.4%`（`2078 -> 1986`） | 跳过 `core_attn_out` 原位拷贝破坏 ACLGraph 固定输出缓冲指针，引发访存退化 |
| **负收益** | **纯 AIV `MegaMhc`**（`mhc/mega_mhc`） | **已还原源码** | 单卡 `M=64` 耗时 `218.27us` vs 原生 `MIX_AIC` `64.47us`（慢 `3.4×`） | `HcPre` 含 `[4096, 24]` 矩阵投影，纯 AIV 算力远不如 Cube（`MIX_AIC`） |
| **收益不足** | **`HcPre` Sinkhorn 步数裁剪**（`20 -> 6~10`） | **已止损** | 单卡 `npu_hc_pre_v2` 仅快 `1.0%~6.4%`（`< 2.5us`） | 受 `x [B, 4, 4096]` 访存与 launch 主导，未达 `15%` 门槛 |
| **负收益** | **`RecurrentKda B2 v4`**（`INPUT_BUFFER_NUM=2` 双缓冲） | **已还原 `v3`** | 单卡慢于 `B2 v3` `-4.0%~-8.8%` | 证实 `B2 v3` 的 `INPUT_BUFFER_NUM=1` 已是 UB 甜点 |
| **负收益** | **`MoE W4A8` per-group (`g=128`)** | **已放弃** | 单卡慢于 `W8A8`（`0.76×~0.83×`） | 解码耗时反增且 `MegaMoe` 算子不支持 per-group W4A8 |
| **负收益** | **`eh_proj` 在线 `W8A8_NZ` 量化** | **已放弃** | 单卡 `0.81×` 更慢（`40.1us -> 49.5us`） | 动态量化 + 量化乘两步开销大于单次 64MB BF16 搬运 |
| **负收益** | **`MEGAMOE_COMBINE_COMM_MODE=1`（卡内去重）+ 非内置 23 参** | **已回退** | 8-die 全并发变慢：`c1 85.59` / `c64 2428.34`（vs `2550.74`） | A3 机内 HCCS 带宽充裕，MTE 去重与归约开销大于通信节省 |
| **算子受限** | **`FUSED_MC2=3`**（37 参 MegaMoe 融合 Shared Expert） | **已回退 `2`** | `NnopbaseExecutorMatchCache` 匹配失败早退 | `install_megamoe` 二进制未注册 `INT4 routed + INT8 shared` 混合精度组合 |
| **架构对比** | **8-die `DP8 TP1 EP8`**（vs `DP4 TP2`） | **已回退** | 8-die `c1` 降 `90.59 -> 84.59`，`c64` TTFT 放大至 `1273ms` | 取消 TP=2 使单 die 非专家权重搬运翻倍，且 8 DP 调度长尾放大延迟 |
| **负收益** | **`MAX_SEQS=64`**（8-die，vs `32`） | **已回退 `32`** | 8-die `c16~c64` 全面慢于 `MAX_SEQS=32`（`c64 2402` vs `2557`） | 多余 KDA/Mamba 状态槽位与 ACLGraph 档位变化拖慢执行 |
| **显存退化** | **`Draft lm_head INT8` 懒加载初版** | **已重构修复** | 8-die `c64` 暴跌 `1864 -> 1367`，KV 少 `3.03 GiB` | `profile_run` 阶段懒量化未释放原 BF16 且 `.float()` 产生 `1.2 GiB` 峰值；改为加载期分块量化+回收后已转正 |
| **零收益** | **Indexer 外层分块 `128->2048` & `TopK sorted=False`** | **无需修改** | 0 增益 | 源码已内置 `TRITON_PREFILL_POOL_TILE=2048`，且线上走 CANN `pool_key_indexer` 不走 Triton |
| **硬件/框架受限** | **A3 硬件 TBO / `NOTALLOC_KEEP` / 原生 `DP>1` 动态 MTP** | **已止损** | 未落地整网 | A3（`arch22`）缺少 `arch35`（950）`NOTALLOC_KEEP` 与低开销双流 TBO；`num_speculative_tokens_per_batch_size` 在 `DP>1` 下静默禁用 |

### 9.3 当前 MRv2 分支源码改动清单（`perf/glm53-p0-mrv2-sched-opt` vs `main`）

分支 `perf/glm53-p0-mrv2-sched-opt` 基于上游 `main`（`df0aadd`）共包含 **2 笔核心提交、17 个文件（`+1,089 / -29` 行）**：

#### 提交 `397f70e`：P0 MRv2 纯软件调度优化（12 文件 `+528/-21`，默认开启生效）

| 文件 | 变更 | 核心改动与关键符号 | 默认状态 / 开关 |
| :--- | :---: | :--- | :--- |
| `vllm_ascend/worker/v2/model_runner.py` | `+75` | 新增 `_init_glm5_mtp_cpu_length_sync()`，放行 `glm5_next_text + glm5_next_mtp (SFA)` 跳过每步 `num_computed_tokens_event.synchronize()`（P0-1） | 默认开启<br>*(可设 `VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC=0` 关闭)* |
| `vllm_ascend/attention/indexer_kpool.py` | `+15` | `_build_indexer_row_shard()` 改用设备侧精确 `seq_lens` 计算 `local_visible_dev`、`seq_lens` 与 `pool_tail`，避免混合批次偏移（P0-1 配套修复） | 默认生效 |
| `vllm_ascend/attention/gdn_attn_builder.py`<br>`vllm_ascend/models/glm5next/kda.py` | `+6` / `+6` | 引入 `_supports_update_block_table_cls()`，在 `pcp_size == 1` 下恢复 `Glm5NextGDNHostMetadataBuilder` 的 `supports_update_block_table = True`（P0-2） | 默认生效<br>*(需新版上层框架支撑)* |
| `vllm_ascend/attention/sfa_v1.py`<br>`vllm_ascend/attention/dsa_v41.py` | `+2` / `+2` | 在 `AscendSFAImpl` / `AscendDSAV41Impl` 标记 `noop_graph_params_update = True`（P0-3） | 默认生效 |
| `vllm_ascend/compilation/acl_graph.py` | `+12` | 新增 `needs_full_graph_param_update()` 判定辅助函数（P0-3） | 默认生效 |
| `vllm_ascend/worker/v2/aclgraph_utils.py`<br>`vllm_ascend/worker/v2/spec_decode/target_dependent_ar/aclgraph.py` | `+11` / `+13` | `ModelAclGraphManager` 与 `AutoRegressiveAclGraphManager` 在 `noop_graph_params_update=True` 时跳过目标+草稿 FULL 图每步 3 次空转 `update_stream.wait_stream` 与 `set_forward_context`（P0-3） | 默认生效 |
| `vllm_ascend/cpu_binding.py`<br>`vllm_ascend/worker/worker.py` | `+115` / `+1` | 新增 `_can_bind_npu_irq()`、`_min_cpus_per_npu()`、`_bind_parent_engine_core()` 及 `bind_cpus(..., is_tp_rank0=...)`；容器 `/proc/irq` 不可写且每卡 `>=6` 核时回收前 2 核给 `DPEngineCoreProc`，Worker 内主下发与 HCCL 线程独核隔离（P0-4） | 默认开启<br>*(可设 `VLLM_ASCEND_ISOLATE_MAIN_THREAD=0` 关闭)* |
| `tests/ut/models/test_glm53_p0_sched_opts.py` | `+291` | 新增 P0-1/2/3/4 单元测试（已通过 `ALL_GLM53_P0_TESTS_PASSED`） | 单元测试 |

#### 提交 `4bf614d`：KDA `W8A8_NZ` 与 Decode 特性开关（8 文件 `+561/-8`，均默认关闭、按需开启）

| 文件 | 变更 | 核心改动与关键符号 | 默认状态 / 开关 |
| :--- | :---: | :--- | :--- |
| `vllm_ascend/envs.py` | `+21` | 注册 8 个 Decode 优化与量化控制环境变量（`VLLM_ASCEND_KDA_LINEAR_W8A8_MODE`、`VLLM_ASCEND_FORCE_BF16_NZ`、`VLLM_ASCEND_RECOVERSSM_A3_OPT`、`VLLM_ASCEND_KPOOL_DYNAMIC_SHARD` 等） | 全部默认关闭/保守值 |
| `vllm_ascend/models/glm5next/kda_w8a8.py`<br>`vllm_ascend/worker/v2/model_runner.py` | `+252` / `+10` | 新增 `_KdaW8A8QuantMethod`、`convert_kda_linears()`、`convert_missing_bf16_weights_to_nz()` 与 `apply_kda_post_load_optimizations()`，支持加载后 34 层 KDA Linear 原位 `W8A8_NZ` 与剩余 BF16 转 `FRACTAL_NZ` | `VLLM_ASCEND_KDA_LINEAR_W8A8_MODE` / `VLLM_ASCEND_FORCE_BF16_NZ` |
| `vllm_ascend/attention/indexer_kpool.py` | `+20` | `AscendIndexerKPoolMetadataBuilder` 增加基于 `query_len * seq_len` 工作量的动态 TP 行分片 | `VLLM_ASCEND_KPOOL_DYNAMIC_SHARD=1` |
| `vllm_ascend/ops/triton/kda/recoverssm.py` | `+11` | `KDARecoverSSMCommitContext` 在 A3 上支持放大主 commit 分块至 `BV=128` | `VLLM_ASCEND_RECOVERSSM_A3_OPT=1` |
| `vllm_ascend/models/glm5next/kda.py` | `+21` | `Glm5NextLinearAttention` 增加纯投机验证步跳过输出拷贝实验开关 *(实测负收益，已止损禁用)* | `VLLM_ASCEND_KDA_ZERO_COPY_OUT=0` |
| `vllm_ascend/models/glm5next/mtp.py` | `+69` | `Glm5NextMultiTokenPredictor` 增加 `_ensure_draft_lmhead_int8_cache()` 懒加载实验开关 *(懒加载初版已止损，正式版在 overlay 重构为加载期分块量化)* | `VLLM_ASCEND_DRAFT_LMHEAD_INT8=0` |
| `tests/ut/models/test_kda_decode_optimizations.py` | `+165` | 新增上述 KDA W8A8 与 Decode 特性单元测试 | 单元测试 |
