# GLM-5.3-Flash Atlas A3 16-die 最优配置与启动指南（2026-12-08）

## 1. 仓库分支说明
- **`perf/glm53-p0-mrv2-sched-opt`**（推荐代码分支，基于 `perf/kda-decode-optimizations`）：
  - 包含 KDA `W8A8_NZ` + Decode 优化，以及 **P0 MRv2 调度优化（提交 `397f70e`）**：
    - `P0-1`：`glm5_next_text + Glm5NextMTPModel` 免每步 `num_computed_tokens_event.synchronize()` 主机同步（+ `indexer_kpool` 混合批次改用设备侧精确 `seq_lens`）
    - `P0-2`：`Glm5NextGDNHostMetadataBuilder` 恢复 `supports_update_block_table=True`（KDA 多组去重 + 纯 Decode 缓存）
    - `P0-3`：SFA/DSA_V41 FULL ACLGraph 回放跳过每步 3 次空转流同步与 Context 切换
    - `P0-4`：`cpu_binding.py` 容器 `/proc/irq` 核回收（转给 `DPEngineCoreProc`）+ Worker Python 主下发/HCCL 独核隔离
- **`backup/glm53-flash-opt-20261204`**（本分支）：
  - 归档全部自定义 `py_overlay`、`RecurrentKda B2v5` 源码与补丁、独立启动与压测脚本、`glm53_p0_mrv2_sched_opt.patch`、全量 34 项性能对比表（MD/XLSX）、实验台账及 GPQA-Diamond / GSM8K 精度报告。

## 2. 一键拉起最优服务（16-die `DP4 TP4 + EP16 + max_batch=16384 + P0`）
直接执行脚本（详见 `code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh`）：
```bash
bash glm53_flash_opt_backup/code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh
```
- **纯无损模式切换**（关闭在线量化，仅保留无损优化）：
```bash
GLM5_MOE_W4A8=0 GLM5_KDA_LINEAR_OPT=none GLM5_LMHEAD_W8A8=draft_only \
  bash glm53_flash_opt_backup/code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh
```
- **压测与精度评测脚本**：
  - 全量 34 项长上下文压测（跳过短序列）：`code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_full34.sh`
  - GPQA-Diamond 64K 全量评测：`code_and_ops/scripts/run_16die_dp4_tp4_mb16k_p0_gpqa64k.sh`
  - 截断题 128K 补测：`code_and_ops/scripts/run_gpqa_24_128k.py`

## 3. 核心实测结果汇总（Atlas 800I A3 单机 16-die）
- **性能（全量 34 项长上下文，vs 天宽单机 16-die，`fail_cnt=0`）**：
  - `hit90`（17 项平均）：吞吐 **`1.93×`**、TTFT **`4.46×`**、TPOT **`1.43×`**（峰值 `c64_32k_hit90 = 2011.27 tok/s`，`4.38×`）
  - `hit0`（17 项平均）：吞吐 **`1.03×`**、TTFT **`2.64×`**、TPOT `0.93×`
  - **全量 34 项总平均**：吞吐 **`1.48×`**、TTFT **`3.55×`**、TPOT **`1.18×`**（较上一代 `DP8 TP2 + SK` 总吞吐再提 `+8.0%`）
- **精度（`evalscope 1.14.0`）**：
  - **GSM8K（100 题）**：**`98.0%`**（同量化栈全量 1319 题参考 `95.6%`）
  - **GPQA-Diamond（198 题）**：16K `83.33%` / 64K `83.84%` / **64K+24 题 128K 合并 `88.89%`**（未截断 190 题 **`92.63%`**）
