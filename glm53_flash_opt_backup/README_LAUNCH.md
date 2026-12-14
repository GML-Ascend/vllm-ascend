# GLM-5.3-Flash Atlas A3 16-die 最优配置与启动指南（2026-12-08）

## 1. 仓库分支说明（为什么有两个分支）

本仓库除基础 `main` / `perf/kda-decode-optimizations` 外，另维护两个同源分支（均从 `perf/kda-decode-optimizations` 提交 `4bf614d` 分叉），**目的是将“纯净的 `vllm-ascend` 框架源码改动”与“异仓脚本、overlay、算子源码及实验报告归档”解耦**，避免机房部署脚本、Excel 报告和实验产物污染可安装、可提 PR 或可 rebase 上游的框架源码分支：

| 分支 | 定位与适用场景 | 源码树状态（`vllm_ascend/`） | 包含内容 |
| :--- | :--- | :--- | :--- |
| **`perf/glm53-p0-mrv2-sched-opt`**<br>（提交 `397f70e`） | **纯净框架源码分支**<br>用于直接 `pip install -e .` 编译安装、二次开发、向社区提 PR 或基于上游 rebase | 在 `4bf614d` 基础上**已直接合入 P0-1/2/3/4 源码修改与单测**（共 12 个文件） | 仅含 `vllm_ascend/` 核心源码与 `tests/ut/` 单测，不含任何脚本/报告/overlay |
| **`backup/glm53-flash-opt-20261204`**<br>（本分支） | **全量工程归档分支**<br>用于一键拉起服务、复现压测与精度评测、查阅实验台账和性能对比表 | **停留在 `4bf614d`（未直接合入 `397f70e`）**；P0 源码改动以独立补丁归档于 `glm53_flash_opt_backup/glm53_p0_mrv2_sched_opt.patch` | 新增 `glm53_flash_opt_backup/` 目录，涵盖启动/压测脚本、`py_overlay`、`rkda_b2v5` 算子源码、P0 补丁、MD/XLSX 对比表及 GPQA/GSM8K 报告 |

> **日常选用建议**：安装或二次开发 `vllm-ascend` 框架代码，请检出 **`perf/glm53-p0-mrv2-sched-opt`**；获取机房一键启动脚本、overlay 与压测/精度报告，请检出本分支 **`backup/glm53-flash-opt-20261204`**（若需在本分支树上同步应用 P0 源码修改，可执行 `git apply glm53_flash_opt_backup/glm53_p0_mrv2_sched_opt.patch`）。

### 各分支核心内容明细
- **`perf/glm53-p0-mrv2-sched-opt`（提交 `397f70e`）**：
  - 包含 KDA `W8A8_NZ` + Decode 优化，以及 **P0 MRv2 纯软件调度优化**：
    - `P0-1`：`glm5_next_text + Glm5NextMTPModel` 免每步 `num_computed_tokens_event.synchronize()` 主机同步（+ `indexer_kpool` 混合批次改用设备侧精确 `seq_lens`）
    - `P0-2`：`Glm5NextGDNHostMetadataBuilder` 恢复 `supports_update_block_table=True`（KDA 多组去重 + 纯 Decode 缓存）
    - `P0-3`：SFA/DSA_V41 FULL ACLGraph 回放跳过每步 3 次空转流同步与 Context 切换
    - `P0-4`：`cpu_binding.py` 容器 `/proc/irq` 核回收（转给 `DPEngineCoreProc`）+ Worker Python 主下发/HCCL 独核隔离
- **`backup/glm53-flash-opt-20261204`（本分支 `glm53_flash_opt_backup/`）**：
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

---

## 4. 优化工作全量汇总（有效项、权衡项与止损项）

### 4.1 有效收益项与场景权衡项

| 类别 | 优化项 | 结论 | 实测效果（含口径） | 关键说明 / 取舍依据 |
| :--- | :--- | :--- | :--- | :--- |
| **框架调度**<br>*(无损)* | **P0-1 / P0-3 / P0-4** MRv2 纯软件调度优化<br>*(分支 `perf/glm53-p0-mrv2-sched-opt`)* | **正收益**<br>*(已合入)* | 16-die `DP4 TP4`（无 SK）A/B：<br>`c1_64k_hit90` 吞吐 `+1.4%` / TTFT `-2.9%`；<br>`c64_64k_hit90` 吞吐 `+4.9%` / TPOT `-5.4%`；GSM8K `98.0%` | P0-1 免 GLM-5+MTP 每步主机长度同步（+`kpool` 设备侧 `seq_lens`）；P0-3 SFA FULL 图跳过 3 次空流同步；P0-4 容器 IRQ 核回收给 `DPEngineCoreProc` + Worker 主下发/HCCL 独核隔离 |
| **框架调度**<br>*(无损)* | **P0-2** `Glm5NextGDNHostMetadataBuilder`<br>恢复 `supports_update_block_table=True` | **已合入源码**<br>*(待新框架生效)* | 单元测试 `ALL_GLM53_P0_TESTS_PASSED` | 恢复 `pcp_size==1` 下的 KDA 多组去重与纯 Decode 缓存；当前线上只读 `venv_034` 较旧未触发该属性 |
| **框架调度**<br>*(无损)* | **`--api-server-count 1`**<br>*(Prefix Cache 预热路由修复)* | **正收益**<br>*(已保留)* | 16-die `DP8` 下 `c1_128k_hit90` TTFT `21.85s -> 2.78s`；`c1_32k_hit90` `4.40s -> 1.34s` | 多 API Server 轮询导致 `aisbench` 预热仅命中部分 DP，改单 API Server 后消除冷 Prefill |
| **算子/并行**<br>*(无损)* | 自研 AscendC **`RecurrentKda` (`B2 v3 -> v5`)** | **正收益**<br>*(已保留)* | `B2 v3` 8-die 纯 Decode `c1 +11.8%` / `c32 +3.1%` / `c64 +1.4%`；`B2 v5` 单核 `0.000e+00` 无损提速 `+8.5%~+65.2%`，8-die `c64` 压至 `TPOT 22.8ms / ITL 68.8ms` | `B2 v3` 优化变长/stride 与流水；`B2 v5` 以 `Brcb+MulAddDst` 消除低效广播，全精度无损 |
| **算子/并行**<br>*(无损)* | **KPool Indexer 工作量感知动态 TP 行分片** | **正收益**<br>*(已保留)* | 8-die 长文 `c32_32k_hit0 342.03 tok/s`、`c8_128k_hit90 297.32 tok/s` | 基于 `query_len * seq_len` 动态均衡长文非图 Prefill 的各 TP 负载，短文零开销 |
| **算子/并行**<br>*(无损)* | **`eh_proj` 转置 `FRACTAL_NZ`** | **正收益**<br>*(已保留)* | 单卡 `[64, 8192]x[8192, 4096]` `1.20×`（`37.60 -> 31.25us`，`max_diff=0`）；叠 `MB=4096` 使 8-die `c64` 达 `2585.11 tok/s` | 预转置为硬件亲和 `[K, N]` `FRACTAL_NZ` 格式 |
| **算子/并行**<br>*(无损)* | **`FAST_MOE_ADD=1` + `SHARED_EXP_DP=true`** | **正收益**<br>*(已保留)* | 与 `lm_head W8A8` 协同在 8-die 纯 Decode 获 `c1 +7.1%` / `c32 +2.8%` / `c64 +4.1%` 净增益 | `foreach_add` 减少 MoE 小算子下发并配合共享专家 DP 切分 |
| **算子/并行**<br>*(无损)* | 16-die 并行策略 **`DP4 TP4 + EP16`**<br>*(vs `DP8 TP2 + SK`)* | **正收益**<br>*(主推配置)* | 全量 34 项总平均吞吐再提 `+8.0%`（vs 天宽 `1.48×`）；`hit90` 均提 `+13.6%`（`1.93×`，峰值 `c64_32k_hit90 = 2011.27 tok/s`） | 增大单请求 TP 并行、兼顾 KV 容量与低并发计算能力 |
| **算子/并行**<br>*(无损)* | **MegaKernelMc2 MTP Stage 30/31 + Full ACLGraph**<br>*(独立私仓 `OrangePure/glm53f-megakernel`)* | **单层正收益**<br>*(未接入整网)* | A3 8 卡 `TP8/EP8` 单层 Eager/Graph 均 `max_diff=0.0000`；`eff_TPOT` 最高 `3.93×`（`bs=1, K=3: 0.556ms/tok`），`bs=32, K=3` 达 `2.04×` | 融合 mHC+Conv+KDA+Router+MoE 与 P2P，当前已完成单层算子与 Graph 闭环，待合入整网服务 |
| **在线量化**<br>*(轻微近似)* | **MoE 42 层在线 per-channel `W4A8_NZ`**<br>*(可一键关闭)* | **高收益**<br>*(已过精度门禁)* | 单卡 `1.24×~1.39×`（`cos=0.966`）；8-die 叠 `FUSED_MC2=2` 后 KV 扩至 `2.93×`（`8.13 -> 23.80 GiB/die`），`c16 +9.5%` / `c32 +22.3%` / `c64 +13.8%` | 加载期在线 RTN 量化，全栈 GSM8K `98%~99%`、GPQA 合并 `88.89%`（未截断 `92.63%`）；设 `GLM5_MOE_W4A8=0` 可一键还原 |
| **在线量化**<br>*(轻微近似)* | **34 层 KDA Linear 原位 `W8A8_NZ` + 显存回收** | **正收益**<br>*(已保留)* | 8-die 叠 `B2 v3`：`c1 +6.4%` / `c32 +5.0%` / `c64 +0.9%`，释放 `2.16 GiB/die` 回流 KV；GSM8K `98.0%` | 将 `in_proj`/`o_proj` 原位转为 INT8 `FRACTAL_NZ` 并扣减 `model_memory_usage` |
| **在线量化**<br>*(轻微近似)* | **Target + Draft `lm_head` 原位分块 `W8A8_NZ`** | **正收益**<br>*(已保留)* | 单卡 `cos=0.999927`，双头省 `0.59 GiB/die`（使 8-die KV 达 `27.7 GiB/die` / `3.4×`）；8-die 协同 `c16 +15.1%` | 按 `chunk_rows=8192` 分块量化并释放原 BF16，避免初始化峰值膨胀 |
| **场景权衡** | **`StaticKernel + SuperKernel (SK2)`** | **权衡项**<br>*(无损)* | 16-die/8-die 纯 Decode 吞吐再提约 `+5%~+10%` | 消除算子下发间隔，但首启编译耗时长且黑名单跳过 `PoolKeyIndexer` / `QuantBatchMatmulV3`，适合常驻/终极验收 |
| **场景权衡** | **`MTP_N=4` vs `MTP_N=3`** | **权衡项**<br>*(无损)* | 8-die 低中并发（`c1~c32`）`MTP_N=4` 最优（`c1=101.51 / c32=1682.98`）；高并发 `c64` `MTP_N=3` 高 `+7%~+9%`（`2585.11`） | 按业务并发档位择一配置 |
| **场景权衡** | **`MAX_BATCH=16384`** *(16-die `DP4 TP4`)* | **权衡项** | `hit90` 与低并发 `hit0`（`c1/c4` 涨 `+5%~+30.4%`）TTFT 更优；高并发 `hit0` 拖累 TPOT（`c32_64k_hit0 -23.6%` vs `DP8+SK`） | `16384` 单块冷 Prefill 约 `1.95s`，引发跨 DP 锁步毒化；长文高并发 `hit0` 可回调 `8192` |
| **场景权衡** | **`RecoverSSM + BV=128` (`B3`)** | **权衡项** | 8-die KV 容量 `+44%`（`845k -> 1,225k tok`） | 依赖 `TP=4` 与 `MAX_BATCH=512` 组合以换取最大 KV 槽位 |
| **场景权衡** | **`entropy` 拒绝采样**<br>*(`posterior_threshold=0.95, alpha=0.4`)* | **权衡项**<br>*(近似采样)* | 线上 `temp=0.6` 随机采样：`c16 +2.4%` / `c32 +6.9%`，GSM8K `98.0%` | 放宽低熵 token 拒绝率；`temp=0` 贪心不触发且改变采样分布（严格无损口径禁用） |

### 4.2 无收益 / 负收益 / 受限止损项

| 类别 | 优化项 | 结论 | 实测表现 | 止损 / 回退原因 |
| :--- | :--- | :--- | :--- | :--- |
| **精度故障** | **动态 EPLB**（`--enable-eplb`, `E=19`） | **已回退** | 触发输出复读、GSM8K 乱码与 MTP 接受率虚高 | 与在线 `W4A8_NZ` 路由映射不兼容；关闭后恢复 `GSM8K 96%~98%` |
| **负收益** | **`LOCAL_ARGMAX=1`** | **已关闭** | 8-die 使 `c1` `90.59 -> 85.09`、`c32` `1576.82 -> 1450.14`，GSM8K 降 `1pp` | 局部归约开销叠加精度轻微下降，关闭后全并发全面反超 |
| **负收益** | **`kda_zero_copy`** | **已止损** | 8-die `c16 -2.6%`、`c64` 跌 `-4.4%`（`2078 -> 1986`） | 跳过 `core_attn_out` 原位拷贝破坏 ACLGraph 固定输出缓冲指针，引发图外/访存退化 |
| **负收益** | **纯 AIV `MegaMhc`**（`mhc/mega_mhc`） | **已还原源码** | 单卡 `M=64` 耗时 `218.27us` vs 原生 `MIX_AIC` `64.47us`（慢 `3.4×`） | `HcPre` 含 `[4096, 24]` 矩阵投影，纯 AIV 向量算力打不过 Cube（`MIX_AIC`） |
| **收益不足** | **`HcPre` Sinkhorn 步数裁剪**（`20 -> 6~10`） | **已止损** | 单卡 `npu_hc_pre_v2` 仅快 `1.0%~6.4%`（`< 2.5us`） | 算子受 `x [B, 4, 4096]` 访存与 launch 主导，远未达 `15%` 立项门槛 |
| **负收益** | **`RecurrentKda B2 v4`**（`INPUT_BUFFER_NUM=2` 双缓冲） | **已还原 `v3`** | 单卡慢于 `B2 v3` `-4.0%~-8.8%` | 证实 `B2 v3` 的 `INPUT_BUFFER_NUM=1` 本身已是 UB 甜点 |
| **负收益** | **`MoE W4A8` per-group (`g=128`)** | **已放弃** | 单卡慢于 `W8A8`（`0.76×~0.83×`） | 解码耗时反增且 `MegaMoe` 算子不支持 per-group W4A8 |
| **负收益** | **`eh_proj` 在线 `W8A8_NZ` 量化** | **已放弃** | 单卡 `0.81×` 更慢（`40.1us -> 49.5us`） | 动态量化 + 量化乘两步开销大于单次 64MB BF16 搬运 |
| **负收益** | **`MEGAMOE_COMBINE_COMM_MODE=1`（卡内去重）+ 非内置 23 参** | **已回退** | 8-die 全并发变慢：`c1 85.59` / `c64 2428.34`（vs `2550.74`） | A3 机内 HCCS 带宽充裕，MTE 去重搬运与归约同步开销大于节省的传输时间 |
| **算子受限** | **`FUSED_MC2=3`**（37 参 MegaMoe 融合 Shared Expert） | **已回退 `2`** | `NnopbaseExecutorMatchCache` 匹配失败早退 | `install_megamoe` 二进制未注册 `INT4 routed + INT8 shared` 混合精度组合 |
| **架构对比** | **8-die `DP8 TP1 EP8`**（vs `DP4 TP2`） | **已回退** | 8-die `c1` 降 `90.59 -> 84.59`，`c64` TTFT 放大至 `1273ms` | 取消 TP=2 使单 die 非专家权重搬运翻倍，且 8 DP 调度长尾放大延迟 |
| **负收益** | **`MAX_SEQS=64`**（8-die，vs `32`） | **已回退 `32`** | 8-die `c16~c64` 全面慢于 `MAX_SEQS=32`（`c64 2402` vs `2557`） | 多余 KDA/Mamba 状态槽位与 ACLGraph 档位变化拖慢执行 |
| **显存退化** | **`Draft lm_head INT8` 懒加载初版** | **已重构修复** | 8-die `c64` 暴跌 `1864 -> 1367`，KV 少 `3.03 GiB` | `profile_run` 阶段懒量化未释放原 BF16 且 `.float()` 产生 `1.2 GiB` 峰值；重构为加载期分块量化+回收后已转正 |
| **零收益** | **Indexer 外层分块 `128->2048` & `TopK sorted=False`** | **无需修改** | 0 增益 | 源码已内置 `TRITON_PREFILL_POOL_TILE=2048`，且线上走 CANN `pool_key_indexer` 不走 Triton |
| **硬件/框架受限** | **A3 硬件 TBO / `NOTALLOC_KEEP` / 原生 `DP>1` 动态 MTP** | **已止损** | 未落地整网 | A3（`arch22`）缺少 `arch35`（950）`NOTALLOC_KEEP` 与低开销双流 TBO；`num_speculative_tokens_per_batch_size` 在 `DP>1` 下静默禁用 |
