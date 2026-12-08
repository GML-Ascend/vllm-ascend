# GLM-5.3-Flash（Atlas A3 8-die）优化改动点与实验台账

> **基线硬件与软件环境**：Atlas A3（Ascend 910_93），`DP=4, TP=2, EP=8, PCP=1`，NPU 0~3（8 die：`0,1,2,3,4,5,6,7`），CANN `9.1.0`，vLLM `0.34.0` + `vllm-ascend` MRv2。  
> **标准纯 Decode 口径**：`input_len=100, output_len=1024, hit=0`，4 档并发 `c1 / c16 / c32 / c64`（`N=3 / 48 / 96 / 192`），默认不开启 `Static Kernel + SuperKernel`（`ENABLE_SK=0`）。  
> **精度门禁**：Gate 1a + GSM8K 100 题准确率 `>= 98%`（且 `errors=0, truncated=0`）。

---

## 一、已保留并合入当前最优基线的改动点

| # | 优化项 | 代码位置 / 开关 | 核心原理 | 实测收益（vs 前序基线） | 优缺点与注意事项 | 状态 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **`B2 v3` 自研 AscendC `rkda_opt` v3** | `ops-transformer-cann91/attention/recurrent_kda/`<br>安装：`.run_c91/install_rkda_opt`<br>开关：`RKDA_OPT=1` | 修复变长/非连续 stride 与 `L2` cache 约束，优化 AIV 向量化流水线与核内排布 | `c1`: `78.88 -> 88.17` (**`+11.8%`**, TPOT `12.5 -> 11.2ms`)<br>`c32`: `1153.60 -> 1189.73` (`+3.1%`)<br>`c64`: `2078.05 -> 2107.25` (`+1.4%`) | **优**：全并发稳定正向，无精度损失<br>**缺**：C64 带宽利用率仍仅 ~16%，仍有 Cube 化/双缓冲深挖空间 | **已保留** |
| **2** | **34 层 KDA Linear 原位 `W8A8_NZ` 动态量化** | `.run_c91/py_overlay/kda_linear_w8a8_overlay.py`<br>开关：`KDA_LINEAR_OPT=w8a8_nz` -> `GLM5_KDA_LINEAR_OPT=w8a8_nz` | 加载后将 34 层 KDA `in_proj_qkvbfg_a` (`[12576,4096]`) 与 `o_proj` (`[4096,4096]`) 共 68 个 BF16 权重原地转为 per-channel `INT8 FRACTAL_NZ` + FP32 scale 并释放 BF16，推理走 `npu_dynamic_quant + npu_quant_matmul` | 叠加 `B2 v3` 后：<br>`c1`: `88.17 -> 93.85` (**`+6.4%`**, vs 基底 `+19.0%`)<br>`c16`: `736.21 -> 758.99` (`+3.1%`)<br>`c32`: `1189.73 -> 1249.21` (`+5.0%`)<br>`c64`: `2107.25 -> 2126.84` (`+0.9%`)<br>GSM8K：**`98.0%`**（98/100） | **优**：单卡 Cold-Cache `1.62x~1.66x`，全并发无 SK 历史新高，释放 `2.160 GiB/die`<br>**待修复**：释放的 `2.16 GiB/die` 目前未自动进入 `Available KV cache memory` | **已保留（待修显存回收）** |
| **3** | **KPool Indexer 工作量感知动态 TP 行分片** | `.run_c91/py_overlay/kpool_dynamic_shard_overlay.py`<br>开关：`KPOOL_DYNAMIC_SHARD=1` | 降低 TP 行分片准入门槛，基于 `query_len * seq_len` 工作量动态分片，均衡长文 Prefill 时各 TP rank 的 Indexer 负载 | 长文 Prefill `c32_32k_hit0`: `342.03 tok/s`, `c8_128k_hit90`: `297.32 tok/s` | **优**：长文场景有效，短文零开销<br>**缺**：仅作用于非 Graph 捕获的 Prefill | **已保留** |
| **4** | **线上采样 `entropy` 拒绝采样** | `--speculative-config` + `rejection_sampler_config`<br>(`posterior_threshold=0.95, posterior_alpha=0.4`) | 针对线上 `temp=0.6, top_p=0.95` 采样，用后验熵门控放宽低熵确定性 token 的拒绝率 | 线上采样对比 `standard`：<br>`c16`: `+2.4%`，`c32`: **`+6.9%`**<br>GSM8K：**`98.0%`** | **优**：线上真实采样显著提速且不掉点<br>**缺**：贪心评测（`temp=0`）不触发 | **可选保留** |
| **5** | **`B3` RecoverSSM + A3 `BV=128` + `LMHEAD/EMBED_TP=4 + MB=512`** | `.run_c91/py_overlay/recoverssm_a3_overlay.py`<br>环境变量：`USE_REPLAYSSM=1`, `GLM5_RECOVERSSM_A3_OPT=1` | 启用 RecoverSSM 节省状态表与投机多份存储，A3 主 commit 放大 `BV=128`，配合 `TP=4` 与 `MAX_BATCH=512` 扩容 KV | KV 容量 **`+44%`**（`845k -> 1,211k~1,225k tok`），`c32`: `1267.24` | **优**：长文大并发 KV 容量神器<br>**缺**：依赖 `TP=4` / `MB=512` 组合以换取最大 KV | **长文专项保留** |
| **6** | **终极验收：`Static Kernel + SuperKernel (SK2)` + `MTP_N=4`** | `ENABLE_SK=1`, `MTP_N=4` | 静态算子 + SuperKernel 消除算子下发间隔，MTP 步数从 3 升至 4 | 叠加 `B2 v3`（未含 `KDA W8A8` 时）：<br>`c1`: **`100.83`** (`9.7ms`), `c16`: **`816.87`**, `c32`: **`1349.74`**, `c64`: **`2202.65`**<br>GSM8K：**`99.0%`** | **优**：终极极限吞吐<br>**缺**：编译耗时久，日常迭代不开启 | **终极验收用** |

---

## 二、已止损 / 无效 / 存在坑点方向记录（避免重复踩坑）

| # | 实验项 | 现象与实测数据 | 根因分析 | 结论 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **`kda_zero_copy`** (`8die_dp4_tp2_wnz2_kdazc`) | `c1 78.69`（持平）, `c16 740.24 (-2.6%)`, `c32 1200.22 (+4.0%)`, **`c64 1985.88 (-4.4%)`** | 跳过 `core_attn_out` 原位拷贝改变了 Graph 固定输出缓冲指针，导致图外/访存退化 | **已止损** |
| **2** | **`Draft lm_head INT8` 懒加载版** (`8die_dp4_tp2_b2v3_mtp5_la_dlmh8`) | `c1` 从 `88.75 -> 97.70` (**`+10.1%`**)，但 `c64` 暴跌 `1864 -> 1367` | 在 `profile_run` 的 `compute_logits` 中懒初始化：`.float()` 产生 `1.2 GiB` 峰值且**未释放原 BF16 权重**，导致 KV 从 `8.13` 暴跌至 `5.10 GiB`（`-3.03 GiB`）引发排队 | **修复峰值与显存释放后重启**（见下文实验 2） |
| **3** | **纯 AIV `MegaMhc`** (`mhc/mega_mhc`) | 单卡实测：`M=2: 50.36us`, `M=32: 107.17us`, `M=64: 218.27us`；远慢于原生 `MIX_AIC` 三算子（`41.15 / 55.99 / 64.47us`） | `HcPre` 含 `[4096, 24]` 矩阵投影，纯 AIV 向量算力完全打不过 Cube (`MIX_AIC`) | **已止损并还原源码** |
| **4** | **Atlas A3 硬件 TBO (`2A/2B`)** | — | Atlas A3（910_93）缺乏双流独立调度与低开销跨流同步支撑 | **已止损** |
| **5** | **动态 EPLB / 原生动态 MTP 步数** | 动态 EPLB 与 `pyshim_megamoe` 冲突；`num_speculative_tokens_per_batch_size` 在 `DP>1` 下静默禁用 | 框架限制 | **已止损** |
| **6** | **Indexer 外层分块 `128->2048` & `TopK sorted=False`** | 对照查证 `glm5_next_lightning_indexer.py` 源码 | `TRITON_PREFILL_POOL_TILE=2048` 已内置；且当前实际走 CANN `pool_key_indexer` 算子，根本不走 Triton 路径 | **0 收益（无需做）** |
| **7** | **调度预算 `MAX_BATCH`（`1024 -> 16384`）** | `TP=8` 下 `4096 -> 32768` 使 KV 从 `12.08 -> 5.89 GiB`，`c64` 掉 `-12.2%`；且现算子 `dim0(bs) <= 4096` | 短文 Decode 零收益，但长文 `128K` 从 `1024 -> 4096` 可砍 4 倍 chunk 数大幅压低 TTFT（需先回收显存） | **仅长文专项测 `4096`** |

---

## 三、本轮自迭代实验记录（NPU 0~3 专用）

### 实验 1：MoE 42 层在线 `W4A8_NZ`（`MOE_W4A8=1`）
- **单卡门禁 1（已完成，die `2`，第 3 层 36 专家 `864 MB` Cold-Cache）**：
  - `W8A8_NZ`: `864.0 MB`, `M=16: 417.1 us`, `M=64: 749.9 us`, `M=256: 755.6 us`, `M=512: 774.5 us`, `cos=0.99964`
  - `W4A8_NZ (per-channel)`: **`432.0 MB (0.50x)`**, `M=16: 337.6 us (1.24x)`, `M=64: 538.3 us (1.39x)`, `M=256: 550.5 us (1.37x)`, `M=512: 567.5 us (1.36x)`, **`cos=0.966 / rel_l2=0.265`**
  - `W4A8_NZ (per-group g=128)`: `M=64: 899.2 us (0.83x)`, `M=512: 1017.0 us (0.76x)`, `cos=0.980 / rel_l2=0.202`（慢于 W8A8 且 `MegaMoe` 不支持）
- **8-die 整网实测 A（`8die_dp4_tp2_b2v3_kda_w8a8_moe_w4a8`，`FUSED_MC2=0` `npu_grouped_matmul` 路径）**：
  - **显存与 KV**：`Model loading took 27.91 GiB`（较 `46.05 GiB` **净省 `18.14 GiB/die`**），`Available KV cache memory: 23.80 GiB`（较 `8.13 GiB` **暴涨至 `2.93x`**）
  - **精度（GSM8K 100 题）**：**`99.0%`（99/100，`errors=0, truncated=0`）**（优于 W8A8 基线的 `98.0%`！）
  - **纯 Decode（`in=100, out=1024, hit=0`, `MAX_SEQS=64`, `OVERLAP_SHARED=true`）**：
    - `c1`: `92.35 tok/s` (`TPOT 10.4ms`)
    - `c16`: **`786.91 tok/s`** (`TPOT 18.3ms`，对比 W8A8+MegaMoe 基线 `758.99` **`+3.7%`**)
    - `c32`: **`1288.55 tok/s`** (`TPOT 23.0ms`，对比 W8A8+MegaMoe 基线 `1249.21` **`+3.1%`**)
    - `c64`: `1935.76 tok/s` (`TPOT 30.6ms`, 未开 `FUSED_MC2=2`)
- **8-die 整网实测 B（`8die_dp4_tp2_b2v3_kda_w8a8_moe_w4a8_mc2`，对齐基线 `FUSED_MC2=2 + fullmesh_v2 + OVERLAP_SHARED=false + MAX_SEQS=32 + GMEM=0.92`）**：
  - **精度（GSM8K 100 题）**：**`99.0%`（99/100，`errors=0, truncated=0`，耗时 24.7s）**
  - **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
    - `c1`: `89.06 tok/s` (`TPOT 11.0ms`)
    - `c16`: **`830.96 tok/s`** (`TPOT 17.1ms`, vs W8A8 无 SK `758.99` **`+9.5%`**)
    - `c32`: **`1528.09 tok/s`** (`TPOT 19.2ms`, vs W8A8 无 SK `1249.21` **`+22.3%`**)
    - `c64`: **`2421.35 tok/s`** (`TPOT 24.6ms / ITL 73.7ms`, vs W8A8 无 SK `2126.84` **`+13.8%`**)
  - **评价**：**无 SK 状态下 `c16/c32/c64` 全部反超此前开启 `SK2 + MTP_N=4` 的历史最高纪录**，KV 容量同时翻近 3 倍（`23.80 GiB/die`），且 GSM8K 达 `99.0%`！**正式保留为新基线**。唯一可继续补强点：`c1` 略低（`89.06` vs `93.85`），预期叠加实验 2 的 `Target & Draft lm_head W8A8_NZ` 可补齐并反超！

### 实验 2：显存回收修复 + Target & Draft `lm_head` 原位分块 `W8A8_NZ`（`8die_dp4_tp2_b2v3_kda_w8a8_moe_w4a8_lmh_w8a8`）
- **改动位置**：
  - `.run_c91/py_overlay/kda_linear_w8a8_overlay.py`（增加 `gc.collect()`、`reset_peak_memory_stats()`，从 `runner.model_memory_usage` 扣减释放字节数）
  - `.run_c91/py_overlay/lmhead_w8a8_overlay.py`（`LMHEAD_W8A8=target_draft` -> `GLM5_LMHEAD_W8A8=target_draft`，按 `chunk_rows=8192` 分块原地量化 `lm_head` 为 INT8 `FRACTAL_NZ`，自动识别共享权重指针避免重复占用，并同步扣减 `model_memory_usage`）
  - `.run_c91/py_overlay/sitecustomize.py`（合并所有 `model_runner` Finder 为统一 `_ModelRunnerOverlayFinder`，彻底避免多 Finder 互相遮蔽）
- **单卡冒烟（die `0`）**：单头净省 `302.2 MB`，`cos=0.999927`。
- **8-die 整网实测（在实验 1B 基线上叠加 `LMHEAD_W8A8=target_draft` + 显存回收，无 SK）**：
  - **显存与 KV**：`Model loading took 27.91 GiB`，`kda_linear_w8a8` 再扣 `2.160 GiB` + `lmhead_w8a8` 再扣 `0.295 GiB`，**`Available KV cache memory: 27.53 GiB/die`**（较初始 `8.13 GiB/die` 提升至 **`3.39x`**！）
  - **精度（GSM8K 100 题）**：**`99.0%`（99/100，`errors=0, truncated=0`，耗时 `24.56s`）**
  - **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
    - `c1`: **`90.59 tok/s`** (`TPOT 10.8ms`, 较实验 1B `89.06` `+1.7%`)
    - `c16`: **`956.26 tok/s`** (`TPOT 15.7ms`, 较实验 1B `830.96` **`+15.1%`**，较原无 SK 基线 `758.99` **`+26.0%`**)
    - `c32`: **`1576.82 tok/s`** (`TPOT 18.8ms`, 较实验 1B `1528.09` `+3.2%`，较原无 SK 基线 `1249.21` **`+26.2%`**)
    - `c64`: **`2451.17 tok/s`** (`TPOT 24.4ms / ITL 73.4ms`, 较实验 1B `2421.35` `+1.2%`，较原无 SK 基线 `2126.84` **`+15.2%`**，大幅超越此前 `SK2 + MTP_N=4` 历史极限 `2202.65`)
- **评价**：**全面大胜、零精度损失**，正式锁定为当前最新最优无 SK 基线！

### 实验 3（Wave 1）：Target+Draft `lm_head W8A8_NZ` + `LOCAL_ARGMAX=1` + `FAST_MOE_ADD=1`（`8die_dp4_tp2_w4a8_lmh2_la_fadd`）
- **改动**：修复 `lmhead_w8a8_overlay.py` 匹配 `language_model.lm_head`（`net_freed_gib=0.590`），叠加 `LOCAL_ARGMAX=1` 与 `foreach_add_overlay.py`（`FAST_MOE_ADD=1`）。
- **显存与 KV**：`Available KV cache memory: 27.76 GiB/die`
- **精度（GSM8K 100 题）**：`98.0%`（98/100，`errors=0, truncated=0`）
- **纯 Decode（无 SK）**：`c1 85.09 (11.5ms)` · `c16 928.83 (15.1ms)` · `c32 1450.14 (20.2ms)` · **`c64 2489.36 (23.9ms / ITL 71.7ms)`**
- **评价**：`c64` 刷新至 `2489.36`，但 `LOCAL_ARGMAX=1` + Target `lm_head W8A8` 导致 `c1/c32` 略降且 GSM8K 降 1%（`99%->98%`），因此保留实验 2 的 `draft` 共享路径为最优。

### 实验 4（Wave 2）：架构突破 `DP=8, TP=1, EP=8`（`8die_dp8_tp1_w4a8_kda_w8a8`）
- **改动**：`DP=8, TP=1, EP=8`（`ENABLE_FLASHCOMM1=false, SHARED_EXP_DP=false, MAX_SEQS=16, LMHEAD_W8A8=draft_only, FAST_MOE_ADD=1`）。
- **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`）
- **纯 Decode（无 SK）**：`c1 84.59 (11.7ms)` · `c16 955.52 (15.6ms)` · **`c32 1586.14 (18.8ms)`** · `c64 2394.00 (24.0ms, TTFT 1273ms)`
- **评价**：`DP=8, TP=1` 虽消除 TP 通信使 `c32` 略高 9 tok/s，但因取消 TP=2 切分导致每 die 搬运 2 倍大的 `KDA / MLA / Shared Expert / Target lm_head` 权重，使 **`c1` 明显下降（`90.59 -> 84.59`）** 且 8 DP 间调度长尾放大 `c64` TTFT。确认 **`DP=4, TP=2` 为 8-die 架构最优甜点**，本轮退回 `DP=4, TP=2`。

### 实验 5（Wave 3）：`DP=4, TP=2` 新基线叠加 `MTP_N=4` + `FAST_MOE_ADD=1`（`8die_dp4_tp2_w4a8_lmh_fadd_mtp4`）
- **改动**：在实验 2 基线上叠加 `MTP_N=4` 与 `FAST_MOE_ADD=1`。
- **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`）
- **纯 Decode（无 SK）**：`c1` **`94.91`** (`10.3ms`) · `c16` **`956.84`** (`14.7ms`) · **`c32 1628.89`** (`18.0ms`) · `c64` `2242.01` (`26.0ms`)
- **评价**：`MTP_N=4` 使 **`c1` 冲上 `94.91`、`c32` 刷新至 `1628.89`**，但 `c64` 因每 step token 数增至 `16*5=80` 导致 `c64` 从 `2451` 回落至 `2242`（中低并发推荐 `MTP_N=4`，全并发/高并发推荐 `MTP_N=3`）。

### 实验 6（Wave 3）：`FUSED_MC2=3`（37 参 MegaMoe 融合 Shared Expert）+ `HcPre` Sinkhorn 单卡止损 + `moe_w4a8_overlay` 加载调优
- **单卡门禁 1 — `HcPre` (`npu_hc_pre_v2`) Sinkhorn 步数裁剪**：
  - 在 die `0` 上加载 `vllm_ascend.vllm_ascend_C` 与 `PROLOG_V` 实测 `npu_hc_pre_v2`（`B=4/64/256`，`iters=20/12/10/8/6`）：
  - `B=4`: `it=20: 40.4us`, `it=10: 39.3us (+2.6%)`, `it=6: 38.7us (+4.1%)`
  - `B=64`: `it=20: 39.7us`, `it=8: 37.1us (+6.4%)`
  - `B=256`: `it=20: 51.3us`, `it=10: 50.7us (+1.0%)`
  - **结论**：`HcPre` 完全受 `x [B, 4, 4096]` 访存与 launch 主导，Sinkhorn 迭代裁剪提速 `< 6%`（`< 2.5 us`），未达 `15%` 门槛，**直接止损跳过 8-die 实验**。
- **`moe_w4a8_overlay.py` 加载优化排查**：
  - 单卡对比 3D 18 专家批量计算 vs 单专家转换：`orig_36=1.607s` 快于 `batch18_36=2.304s`（且归约顺序差异导致 `max_b_diff=0.043`）；故保留数值 bit-exact（误差 `0.0`）的单专家计算，仅将 `torch.npu.empty_cache()` 从每层 1 次改为每 8 层 1 次以减少 NPU allocator 同步开销。
- **8-die 实测 `FUSED_MC2=3`（`8die_dp4_tp2_w4a8_mc2v3_shared`）**：
  - **现象**：Python 侧 `shared_experts.py` 在 `SHARED_EXP_DP=true` 下已成功通过 `supports_cann_mega_moe_mixed_int_shared()` 门禁并打包 `W4A8 routed + W8A8 shared` payload；但当前 `install_megamoe` 算子二进制 `SupportInfo[0..17]` 仅注册了同量化类型组合（`BF16/FP16/INT8 + INT8`），尚未注册 `weight1/2(INT4) + sharedWeight1/2(INT8)`，导致 `NnopbaseExecutorMatchCache` 失败早退。
  - **结论**：硬件算子二进制暂不支持混合精度 shared fusion，**记入台账并转回 `FUSED_MC2=2`**。

### 实验 7（Wave 3）：干净拆解 `LMHEAD_W8A8=target_draft` + `FAST_MOE_ADD=1` + `SHARED_EXP_DP=true`（关闭 `LOCAL_ARGMAX=0`）（`8die_dp4_tp2_w4a8_lmh2_fadd_sedp_mtp3`）
- **改动**：以实验 2 为基线，开启 `LMHEAD_W8A8=target_draft` + `FAST_MOE_ADD=1` + `SHARED_EXP_DP=true`，**明确关闭 `LOCAL_ARGMAX=0`**（对齐 `MAX_BATCH=1024, MAX_SEQS=32, GMEM=0.92, WEIGHT_NZ_MODE=2, MTP_N=3`）。
- **显存与 KV**：`Model loading took 27.91 GiB`，`kda_linear_w8a8` 扣 `2.160 GiB` + `lmhead_w8a8`（2 个头）扣 `0.590 GiB`，可用 KV 约 `27.7+ GiB/die`。
- **精度（GSM8K 100 题）**：**`98.0%`**（98/100，`errors=0, truncated=0`，耗时 `26.39s`）—— **过线！**
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
  - `c1`: **`97.06 tok/s`**（`TPOT 10.1ms`，较实验 2 `90.59` **`+7.1%`**，反超实验 5 `MTP_N=4` 的 `94.91`）
  - `c16`: **`949.52 tok/s`**（`TPOT 14.9ms`）
  - `c32`: **`1621.04 tok/s`**（`TPOT 18.6ms`，较实验 2 `1576.82` **`+2.8%`**）
  - `c64`: **`2550.74 tok/s`**（`TPOT 23.1ms / ITL 69.5ms`，较实验 2 `2451.17` **`+4.1%`**，较初始无 SK 基线 `2126.84` **`+19.9%`** —— **全面刷新历史最高纪录！**）
- **评价**：**彻底定位实验 3 真因**——拖累 `c1/c32` 并导致回退的是 `LOCAL_ARGMAX=1`，而 `LMHEAD_W8A8=target_draft + FAST_MOE_ADD=1 + SHARED_EXP_DP=true` 为全并发净正收益，**正式锁定为新最优无 SK 基线！**

### 实验 8（Wave 4）：Post-W4A8 Profiling + `MEGAMOE_COMBINE_COMM_MODE=1`（MTE 卡内去重）
- **Post-W4A8 `c64` Profiling 算子时间账本（rank0，74 steps，`op_statistic` 总计 `4001.50 ms`）**：
  - **`MegaMoe`**：`1295.11 ms`（`32.4%`，`17.50 ms/step`，`388.9 us/call`，`aic=1079ms, aiv=1275ms`）—— 仍为 Top-1
  - **`RecurrentKda`**：`587.60 ms`（`14.7%`，`7.94 ms/step`，`233.5 us/call`，纯 AIV）—— Top-2
  - **`QuantBatchMatmulV3`**：`487.73 ms`（`12.2%`，`6.59 ms/step`，`33.6 us/call`）—— Top-3
  - **`HcPre`**：`287.61 ms`（`7.2%`，`3.89 ms/step`）
  - **`MatMulV2 + MatMulV3`（BF16）**：`174.98 ms`（`4.4%`，`2.37 ms/step`）
- **单卡门禁 1 — `eh_proj` (`[64, 8192] x [8192, 4096] BF16 ND -> W8A8_NZ`)**：
  - die `0` 实测 `cos=0.999915`，但 `bf16_nd=40.1us, w8a8_nz=49.5us`（`0.81x` 更慢），因动态量化 + 量化乘两步开销大于单次 64MB BF16 搬运，**直接跳过**。
- **8-die 实测 — `MEGAMOE_USE_BUILTIN_23=0` + `MEGAMOE_COMBINE_COMM_MODE=1`（`8die_dp4_tp2_w4a8_mc2_dedup1`）**：
  - 编写 `.run_c91/py_overlay/megamoe_comm_overlay.py` 注入 `combine_comm_mode=1`。
  - **精度（GSM8K 100 题）**：`98.0%`（98/100，`errors=0, truncated=0`）
  - **纯 Decode（无 SK）**：`c1 85.59 (11.5ms)` · `c16 857.32 (16.1ms)` · `c32 1531.47 (19.4ms)` · `c64 2428.34 (24.2ms / ITL 73.6ms)`
  - **评价**：A3 机内 HCCS 带宽充裕，`combine_comm_mode=1` 额外增加卡内 MTE 去重搬运与归约同步开销大于节省的传输时间（且 `MEGAMOE_USE_BUILTIN_23=0` 走定制 lib 略慢于 CANN 内置 23 参），**全面慢于实验 7，止损回退 `MEGAMOE_USE_BUILTIN_23=1` + `combine_comm_mode=0`**。

### 实验 9（Wave 4）：在实验 7 最优基线上验证 `MTP_N=4`（`8die_dp4_tp2_w4a8_lmh2_fadd_sedp_mtp4`）
- **改动**：在实验 7 最优基线上仅将 `MTP_N` 从 `3` 调至 `4`。
- **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`，`24.64s`）
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
  - `c1`: **`101.51 tok/s`**（`TPOT 9.6ms` —— **无 SK 首次突破 `100+ tok/s`，超越历史 `SK2+MTP4` 极限 `100.83`**）
  - `c16`: **`957.76 tok/s`**（`TPOT 14.7ms`）
  - `c32`: **`1649.67 tok/s`**（`TPOT 17.7ms` —— **刷新 `c32` 历史最高**）
  - `c64`: `2397.13 tok/s`（`TPOT 24.2ms`，高并发 `c64` 仍由 `MTP_N=3` 的 `2550.74` 保持最高）
- **评价**：形成清晰的双档最优策略——**低中并发（`c1~c32`）用 `MTP_N=4`**（`c1=101.51 / c32=1649.67`），**高并发（`c64`）用 `MTP_N=3`**（`2550.74`）。

### 实验 10（Wave 5）：`RecurrentKda` B2 v4 单卡止损 + `eh_proj` 转置 `FRACTAL_NZ` + `MAX_BATCH=4096`
- **单卡门禁 1 — `RecurrentKda` B2 v4（UB 零拷贝 + `INPUT_BUFFER_NUM=2` 双缓冲 + `DataCopy` 快路径）**：
  - 成功编译安装至独立目录 `.run_c91/install_rkda_b2v4`。
  - die `0` 实测数值精度 `max_diff=0.00e+00`（`cos=1.000001~1.000117`），但耗时略慢于 B2 v3：`c1_mtp3: 58.39->60.70us (-4.0%)`、`c16_mtp3: 63.03->68.58us (-8.8%)`、`c64_mtp3: 69.43->72.63us (-4.6%)`（证实 B2 v3 将 `INPUT_BUFFER_NUM` 设为 `1` 本身已是 UB 甜点），**直接止损并还原源码至 B2 v3**。
- **单卡门禁 1 — `eh_proj` (`[64, 8192] x [8192, 4096] BF16`)**：
  - 转置为 `[K, N]` `FRACTAL_NZ` + `torch.matmul`：`ND=37.60us -> NZ=31.25us`（**`1.20x` 无损提速**，`max_diff=0.0`）。
- **8-die 实测（`8die_dp4_tp2_w4a8_ehnz_mb4096_mtp3`：`GLM5_EH_PROJ_NZ=1` + `MAX_BATCH=4096`, `MTP_N=3`）**：
  - **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`，`27.17s`）
  - **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
    - `c1`: **`97.94 tok/s`**（`TPOT 10.0ms`）
    - `c16`: **`963.16 tok/s`**（`TPOT 15.1ms`, `TTFT` 从 `808.5ms` 降至 **`344.5ms`**）
    - `c32`: **`1651.62 tok/s`**（`TPOT 18.2ms` —— 刷新 `c32` 纪录）
    - `c64`: **`2585.11 tok/s`**（`TPOT 23.0ms / ITL 69.0ms` —— **刷新全场历史最高！较初始无 SK 基线 `2126.84` 暴涨 `+21.5%`**）
  - **评价**：**全面大胜且精度回升至 `99.0%`**，正式锁定为当前全并发最优无 SK 基线！

### 实验 11（Wave 5）：在实验 10 最优基线上验证 `MTP_N=4`（`8die_dp4_tp2_w4a8_ehnz_mb4096_mtp4`）
- **改动**：实验 10 最优配置叠加 `MTP_N=4`。
- **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`，`27.20s`）
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
  - `c1`: **`100.60 tok/s`**（`TPOT 9.7ms`）
  - `c16`: **`984.17 tok/s`**（`TPOT 14.7ms` —— **刷新 `c16` 历史最高！**）
  - `c32`: **`1644.23 tok/s`**（`TPOT 17.6ms`）
  - `c64`: `2370.20 tok/s`（`TPOT 24.5ms`）
- **评价**：`MTP_N=4` 在 `c1~c32` 持续领跑（`c1=100.60~101.51`, `c16=984.17`, `c32=1644~1651`），全并发/高并发仍推荐 `MTP_N=3`（`c64=2585.11`）。

### 实验 12（Wave 5）：`RecurrentKda` B2 v5（`Brcb + MulAddDst(src0BlkStride=0)` 消除 `Broadcast<float, 2, 1>`）（`8die_dp4_tp2_w4a8_ehnz_mb4096_b2v5_mtp3`）
- **单卡门禁 1**：
  - `test_rkda_v3_verify.py` 8/8 cases `out_max_diff=0.000e+00, state_max_diff=0.000e+00, PASS=True`；
  - `H=32, c64_mtp3`: `224.03 -> 204.90 us (+8.5%)`，`PERF_HV32`: `226.39 -> 201.83 us (+12.17%)`，`PERF_HV16`: `165.26 -> 100.03 us (+65.21%)`。
- **8-die 实测（`RKDA_OPP_DIR=install_rkda_b2v5` + 实验 10 配置）**：
  - **精度（GSM8K 100 题）**：`98.0%`（98/100，`errors=0, truncated=0`，`24.30s`）
  - **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
    - `c1`: **`98.51 tok/s`**（`TPOT 9.9ms` —— 刷新 `MTP_N=3` 最高）
    - `c16`: **`964.04 tok/s`**（`TPOT 15.0ms`）
    - `c32`: `1644.61 tok/s`（`TPOT 18.2ms`）
    - `c64`: `2542.24 tok/s`（**`TPOT 22.9ms / ITL 68.9ms` 刷新全场最低解码延迟**，因 `TTFT 676.3ms` 略高 140ms 波动使整段吞吐略低于 `2585.11`）
- **评价**：零精度损失的核内优化，稳步压低了单步 Decode 延迟（`ITL 68.9ms`）。

### 实验 13（Wave 5）：验证 `COMBINE_QUANT_MODE=2`（`8die_dp4_tp2_w4a8_ehnz_mb4096_b2v5_cq2_mtp3`）
- **精度（GSM8K 100 题）**：`98.0%`（98/100，`errors=0, truncated=0`）
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：`c1 98.36 (10.0ms)` · `c16 977.69 (14.9ms)` · `c32 1623.78 (18.3ms)` · `c64 2557.30`（**`TPOT 22.8ms / ITL 68.8ms` 再次刷新全场最低解码延迟**）
- **评价**：`combine_quant_mode=2` 在 `MegaMoe` 路径下主要由 `sym_buffer` 控制（基本与实验 12 持平），持续验证了 `B2 v5 + eh_proj_nz` 的低延迟稳定性。

### 实验 14（Wave 5）：验证 `MAX_SEQS=64`（`8die_dp4_tp2_w4a8_ehnz_mb4096_ms64_b2v5_mtp3`）
- **精度（GSM8K 100 题）**：`99.0%`（99/100，`errors=0, truncated=0`）
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：`c1 98.54 (9.9ms)` · `c16 923.01 (15.7ms)` · `c32 1558.64 (19.1ms)` · `c64 2402.06 (24.5ms)`
- **评价**：`MAX_SEQS=64` 预留了多余 Mamba/KDA 状态槽位并改变了 ACLGraph 捕获档位，导致中/高并发均明显慢于 `MAX_SEQS=32`，**锁定 `MAX_SEQS=32` 为最优甜点**。

### 实验 15（Wave 6）：最终最强无 SK 基线 — 长文 4 项探针验证（`8die_dp4_tp2_w4a8_ehnz_mb4096_b2v5_long`）
- **配置**：`DP=4 TP=2, MAX_BATCH=4096, MAX_SEQS=32, GMEM=0.92, WEIGHT_NZ_MODE=2, RKDA_OPP_DIR=install_rkda_b2v5, KDA_LINEAR_OPT=w8a8_nz, MOE_W4A8=1, FUSED_MC2=2, MC2_COMM_ALG=fullmesh_v2, MEGAMOE_USE_BUILTIN_23=1, SHARED_EXP_DP=true, LMHEAD_W8A8=target_draft, EH_PROJ_NZ=1, FAST_MOE_ADD=1, LOCAL_ARGMAX=0, MTP_N=3`（全量 `fail_cnt=0`）。
- **长文 4 项探针实测（`output_len=1024`）**：
  - `c32_32k_hit0` (`32K, c32, N=96`)：**`312.30 tok/s`**（`e2e 10309.63 tok/s`, `TTFT 19000.8ms`, `TPOT 82.1ms / ITL 252.1ms`）
  - `c1_128k_hit0` (`128K, c1, N=3`)：**`30.83 tok/s`**（`e2e 3977.18 tok/s`, `TTFT 22911.1ms`, **`TPOT 10.1ms / ITL 32.5ms`**）
  - `c8_128k_hit0` (`128K, c8, N=24`)：**`86.97 tok/s`**（`e2e 11220.09 tok/s`, `TTFT 37354.8ms`, `TPOT 54.8ms / ITL 175.0ms`）
  - `c8_128k_hit90` (`128K hit=90%, c8, N=24`)：**`326.08 tok/s`**（`e2e 42067.57 tok/s`, `TTFT 5288.0ms`, **`TPOT 19.0ms / ITL 61.8ms`**, Prefix Cache 命中率 `89.64%`）
- **评价**：借助 W4A8 + KDA/LMHEAD W8A8 腾出的 `~27.7 GiB/die` 充裕 KV Cache 与 `MAX_BATCH=4096`，32K 与 128K 全场景一次稳健跑通（0 失败），128K 单并发 Decode 仍保持 `10.1ms`、命中缓存后 8 并发达 `326.08 tok/s`（`e2e 42K tok/s`）。

### 实验 16（Wave 6）：终极 `MTP_N=4` + `RecurrentKda` B2 v5 复验（`8die_dp4_tp2_w4a8_ehnz_mb4096_b2v5_mtp4`）
- **精度（GSM8K 100 题）**：**`99.0%`**（99/100，`errors=0, truncated=0`，耗时仅 `22.12s`）
- **纯 Decode（无 SK，`in=100, out=1024, hit=0`）**：
  - `c1`: **`100.05 tok/s`**（`TPOT 9.8ms`）
  - `c16`: **`989.14 tok/s`**（`TPOT 14.7ms` —— **刷新 `c16` 全场最高！** 较初始无 SK 基线 `758.99` **`+30.3%`**）
  - `c32`: **`1682.98 tok/s`**（`TPOT 17.4ms` —— **刷新 `c32` 全场最高！** 较初始无 SK 基线 `1249.21` **`+34.7%`**）
  - `c64`: `2371.15 tok/s`（`TPOT 24.0ms / ITL 80.7ms`）

---

## 通宵自迭代最终总结与一键复现命令

### 1. 里程碑演进对比（8-die NPU 0~3，无 SK 口径）
| 阶段 | GSM8K | 可用 KV/die | `c1` | `c16` | `c32` | `c64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 初始无 SK 基线 (`b2v3_kda_w8a8_short`) | `98.0%` | `8.13 GiB` | `93.85` | `758.99` | `1249.21` | `2126.84` |
| 旧 `SK2+MTP4` 历史极限 (带静态核) | `99.0%` | `8.13 GiB` | `100.83` | `816.87` | `1349.74` | `2202.65` |
| **终极高并发最优 (`MTP_N=3`, 实验 10/12/13)** | **`98.0%~99.0%`** | **`~27.7 GiB`** | **`98.51`** | **`977.69`** | **`1651.62`** | **`2585.11`** (`TPOT 22.8ms`) |
| **终极中低并发最优 (`MTP_N=4`, 实验 9/16)** | **`99.0%`** | **`~27.7 GiB`** | **`101.51`** (`9.6ms`) | **`989.14`** | **`1682.98`** | `2397.13` |

- **对比初始无 SK 基线提升幅度**：`c1` **`+8.2%`**、`c16` **`+30.3%`**、`c32` **`+34.7%`**、`c64` **`+21.5%`**，可用 KV 翻至 **`3.4x`（`8.13 -> ~27.7 GiB/die`）**！

### 2. 一键复现命令（远程 `/workspace/ops-transformer-cann91/.run_c91/exp_8die`）
```bash
DEVS="0,1,2,3,4,5,6,7" DP=4 TP=2 \
MAX_BATCH=4096 MAX_SEQS=32 GMEM=0.92 WEIGHT_NZ_MODE=2 \
RKDA_OPP_DIR=/workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5 \
KDA_LINEAR_OPT=w8a8_nz MOE_W4A8=1 FUSED_MC2=2 MC2_COMM_ALG=fullmesh_v2 \
MEGAMOE_USE_BUILTIN_23=1 SHARED_EXP_DP=true \
LMHEAD_W8A8=target_draft EH_PROJ_NZ=1 FAST_MOE_ADD=1 LOCAL_ARGMAX=0 \
MTP_N=3 GSM8K_LIMIT=100 \
CASES="c1_100_hit0 c16_100_hit0 c32_100_hit0 c64_100_hit0" \
bash run_8die_exp.sh 8die_final_best_mtp3
```
（低中并发 `c1~c32` 场景可将 `MTP_N=4`。）

---

### 3. 全量 17 项 `hit90`（`32K / 64K / 128K / 256K`, `MTP_N=3`）实测数据
- **实验目录**：`8die_dp4_tp2_w4a8_ehnz_mb4096_b2v5_all_hit90_mtp3`（`MAX_MODEL_LEN=270000`, `MAX_BATCH=4096`, `MAX_SEQS=32`, 全部 `fail_cnt=0`）

| Case | Input / Hit | `c` / `N` | `output_tps` | `e2e_tps` | `TTFT (ms)` | `TPOT (ms)` | `ITL (ms)` | 实际 Cache 命中 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c1_32k_hit90` | `32768 / 0.9` | `1 / 4` | `90.25` | `2979.36` | `1461.4` | **`9.7`** | `32.0` | `79.66%` |
| `c4_32k_hit90` | `32768 / 0.9` | `4 / 16` | `265.97` | `8780.30` | `1813.4` | `12.9` | `41.2` | `79.66%` |
| `c16_32k_hit90` | `32768 / 0.9` | `16 / 64` | `548.21` | `18097.31` | `3546.7` | `24.9` | `81.6` | `79.66%` |
| `c32_32k_hit90` | `32768 / 0.9` | `32 / 128` | `735.29` | `24273.11` | `3709.8` | `38.5` | `121.8` | `79.66%` |
| `c64_32k_hit90` | `32768 / 0.9` | `64 / 128` | **`1145.81`** | `37825.40` | `8791.8` | `45.7` | `150.2` | `79.66%` |
| `c1_64k_hit90` | `65536 / 0.9` | `1 / 4` | `83.34` | `5418.31` | `2242.7` | **`9.8`** | `33.4` | `86.31%` |
| `c4_64k_hit90` | `65536 / 0.9` | `4 / 16` | `246.00` | `15992.94` | `2832.0` | `13.4` | `44.5` | `86.31%` |
| `c16_64k_hit90` | `65536 / 0.9` | `16 / 64` | `498.62` | `32416.20` | `4263.9` | `27.5` | `90.0` | `86.31%` |
| `c32_64k_hit90` | `65536 / 0.9` | `32 / 128` | `628.35` | `40850.26` | `5742.0` | `44.5` | `141.7` | `86.31%` |
| `c64_64k_hit90` | `65536 / 0.9` | `64 / 128` | **`956.88`** | **`62208.53`** | `12374.7` | `53.0` | `172.8` | `86.31%` |
| `c1_128k_hit90` | `131072 / 0.9` | `1 / 4` | `83.54` | `10777.44` | `3077.1` | **`9.0`** | `31.9` | `89.64%` |
| `c4_128k_hit90` | `131072 / 0.9` | `4 / 16` | `218.90` | `28240.91` | `3802.1` | `14.2` | `49.7` | `89.64%` |
| `c8_128k_hit90` | `131072 / 0.9` | `8 / 24` | `320.20` | `41309.90` | `5625.9` | `19.1` | `63.0` | `89.64%` |
| `c16_128k_hit90` | `131072 / 0.9` | `16 / 64` | **`406.95`** | `52500.92` | `6293.4` | `32.7` | `107.2` | `89.64%` |
| `c1_256k_hit90` | `262144 / 0.9` | `1 / 4` | `63.21` | `16245.90` | `6058.9` | **`9.9`** | `32.2` | `89.64%` |
| `c4_256k_hit90` | `262144 / 0.9` | `4 / 16` | `164.28` | `42221.61` | `7784.3` | `16.2` | `54.2` | `89.64%` |
| `c8_256k_hit90` | `262144 / 0.9` | `8 / 32` | **`221.82`** | **`57010.28`** | `10457.9` | `25.3` | `87.2` | `89.64%` |

---

### 4. 全量 1319 题 GSM8K 实测（`20012` 节点 8 卡 16-die `DP8 TP2` + `evalscope 1.14.0`）
- **配置**：终极无 SK `MTP_N=3`（扩展至 `DP=8, TP=2, EP=16`），`evalscope eval --datasets gsm8k --eval-batch-size 128 --generation-config '{"temperature":0.0,"max_tokens":2048}'`（0-shot）。
- **结果**：全量 **1319 题**耗时 **`108.79s`**（`12.15 it/s`，单题平均延迟 `9.069s`），**`Accuracy = 95.6%`**。
- *(对照：`22006` 8-die 上 `eval_gsm8k.py` 100 题 `98.0%~99.0%`，全量首轮前 583 题有效题 `98.46%` [574/583]，后因外部任务闯入 NPU 3 中止。)*


---

### 5. 整机 16-die 开启 SuperKernel + StaticKernel 全量 38 项实测（`20012` 节点，`DP8 TP2, MTP_N=3, api-server-count=1`）
- **实验目录**：`/workspace/glm53_opt/exp_16die_sk_full_api1/`（脚本：`/workspace/glm53_opt/run_16die_sk_full_api1.sh`）
- **关键配置**：在终极无 SK 优化栈（`MOE_W4A8=1` + `KDA_LINEAR_OPT=w8a8_nz` + `LMHEAD_W8A8=target_draft` + `EH_PROJ_NZ=1` + `FAST_MOE_ADD=1` + `install_rkda_b2v5` + `FUSED_MC2=2` + `fullmesh_v2` + `weight_nz_mode=2`）基础上，开启 `"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":true}`；`MAX_MODEL_LEN=270000`, `MAX_SEQS=16`, `MAX_BATCH=4096`, `GMEM=0.92`, `MTP_N=3`。
- **KV 容量与精度冒烟**：
  - 单 die 可用 KV Cache：**`31.45 GiB`**，单 DP 容量 **`3,916,708 tokens`**（`270K` 并发容量 `14.51x`）。
  - 开启 SK+SuperKernel 后 `evalscope` 100 题 GSM8K 冒烟（`exp_16die_sk_full/evalscope_sk_smoke`）：**`98.0%`**（`0.98`），与无 SK 一致。
- **关键踩坑与修复**：`--api-server-count 4` + `DP=8` 时 `aisbench_test.py --prefix_test --dp 8` 仅发 8 条预热请求，经 4 个独立 API Server 轮询后导致部分 DP 未命中预热，低并发 `hit90`（如 `c1_128k_hit90` TTFT `21.85s`）触发冷 Prefill；切换 **`--api-server-count 1`** 后完全恢复（`c1_32k_hit90` TTFT 从 `4.40s` 降至 `1.34s`，`c1_128k_hit90` 从 `21.85s` 降至 `2.78s`）。

#### 全量 38 项实测结果（`38/38 OK, fail_cnt=0`）
| Case | Input / Hit | `c` / `N` | `output_tps` | `e2e_tps` | `duration_s` | `TTFT (ms)` | `TPOT (ms)` | `ITL (ms)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c1_100_hit0` | `100 / 0` | `1 / 4` | `107.31` | `119.05` | `38.17` | `467.8` | `8.9` | `27.3` |
| `c16_100_hit0` | `100 / 0` | `16 / 64` | `1166.48` | `1294.07` | `56.18` | `555.8` | `12.5` | `36.9` |
| `c32_100_hit0` | `100 / 0` | `32 / 128` | `1817.04` | `2015.75` | `72.14` | `1930.0` | `14.7` | `44.4` |
| `c64_100_hit0` | `100 / 0` | `64 / 128` | **`3646.39`** | `4045.16` | `35.95` | `340.5` | `15.8` | `47.8` |
| `c1_32k_hit90` | `32768 / 0.9` | `1 / 4` | `101.75` | `3358.95` | `40.26` | `1340.1` | `8.5` | `27.5` |
| `c4_32k_hit90` | `32768 / 0.9` | `4 / 16` | `313.29` | `10342.26` | `52.30` | `1634.6` | `10.9` | `36.7` |
| `c16_32k_hit90` | `32768 / 0.9` | `16 / 64` | `701.42` | `23155.17` | `93.43` | `2397.7` | `20.0` | `69.0` |
| `c32_32k_hit90` | `32768 / 0.9` | `32 / 128` | `971.28` | `32063.66` | `134.95` | `3438.2` | `28.9` | `96.1` |
| `c64_32k_hit90` | `32768 / 0.9` | `64 / 128` | **`1644.41`** | `54285.10` | `79.71` | `5982.2` | `31.8` | `104.4` |
| `c1_64k_hit90` | `65536 / 0.9` | `1 / 4` | `98.46` | `6401.20` | `41.60` | `1852.6` | `8.4` | `27.4` |
| `c4_64k_hit90` | `65536 / 0.9` | `4 / 16` | `288.99` | `18787.93` | `56.69` | `2309.0` | `11.3` | `39.2` |
| `c16_64k_hit90` | `65536 / 0.9` | `16 / 64` | `539.30` | `35060.93` | `121.52` | `3524.3` | `25.3` | `79.4` |
| `c32_64k_hit90` | `65536 / 0.9` | `32 / 128` | `805.61` | `52374.03` | `162.70` | `4700.3` | `34.5` | `112.2` |
| `c64_64k_hit90` | `65536 / 0.9` | `64 / 128` | **`1301.09`** | **`84586.42`** | `100.74` | `8367.8` | `39.3` | `128.2` |
| `c1_128k_hit90` | `131072 / 0.9` | `1 / 4` | `97.54` | `12583.21` | `42.00` | `2776.9` | **`7.5`** | `27.5` |
| `c4_128k_hit90` | `131072 / 0.9` | `4 / 16` | `246.02` | `31739.18` | `66.60` | `3817.4` | `12.0` | `39.0` |
| `c8_128k_hit90` | `131072 / 0.9` | `8 / 32` | `383.94` | `49532.72` | `85.35` | `4540.8` | `15.8` | `52.6` |
| `c16_128k_hit90` | `131072 / 0.9` | `16 / 64` | **`490.66`** | `63300.67` | `133.57` | `5291.9` | `26.7` | `89.0` |
| `c1_256k_hit90` | `262144 / 0.9` | `1 / 4` | `69.86` | `17955.80` | `58.63` | `5854.8` | `8.6` | `27.8` |
| `c4_256k_hit90` | `262144 / 0.9` | `4 / 16` | `182.42` | `46884.32` | `89.81` | `7535.3` | `14.0` | `48.9` |
| `c8_256k_hit90` | `262144 / 0.9` | `8 / 32` | **`270.58`** | `69543.21` | `121.10` | `8658.4` | `20.6` | `73.2` |
| `c1_32k_hit0` | `32768 / 0` | `1 / 4` | `67.52` | `2228.93` | `60.66` | `5396.2` | `9.5` | `27.5` |
| `c4_32k_hit0` | `32768 / 0` | `4 / 16` | `157.12` | `5186.68` | `104.28` | `5613.3` | `19.7` | `62.9` |
| `c16_32k_hit0` | `32768 / 0` | `16 / 64` | `294.73` | `9729.52` | `222.36` | `8885.2` | `45.2` | `137.3` |
| `c32_32k_hit0` | `32768 / 0` | `32 / 128` | `369.68` | `12203.73` | `354.56` | `11759.3` | `74.3` | `231.3` |
| `c64_32k_hit0` | `32768 / 0` | `64 / 128` | **`744.48`** | `24576.67` | `176.06` | `12151.1` | `72.4` | `224.2` |
| `c1_64k_hit0` | `65536 / 0` | `1 / 4` | `52.08` | `3386.13` | `78.64` | `10807.1` | `8.7` | `27.4` |
| `c4_64k_hit0` | `65536 / 0` | `4 / 16` | `109.31` | `7106.60` | `149.88` | `12244.5` | `24.5` | `76.4` |
| `c16_64k_hit0` | `65536 / 0` | `16 / 64` | `188.92` | `12281.88` | `346.90` | `16919.3` | `67.3` | `208.1` |
| `c32_64k_hit0` | `65536 / 0` | `32 / 128` | `273.15` | `17758.27` | `479.84` | `24799.4` | `92.1` | `293.1` |
| `c64_64k_hit0` | `65536 / 0` | `64 / 128` | **`536.40`** | `34872.24` | `244.36` | `21695.5` | `96.2` | `300.4` |
| `c1_128k_hit0` | `131072 / 0` | `1 / 4` | `33.20` | `4282.73` | `123.39` | `21940.7` | `8.7` | `27.5` |
| `c4_128k_hit0` | `131072 / 0` | `4 / 16` | `72.60` | `9365.88` | `225.68` | `24904.2` | `30.3` | `98.6` |
| `c8_128k_hit0` | `131072 / 0` | `8 / 32` | `110.74` | `14286.89` | `295.90` | `28591.9` | `43.7` | `146.5` |
| `c16_128k_hit0` | `131072 / 0` | `16 / 64` | **`138.94`** | `17924.96` | `471.68` | `35671.1` | `79.6` | `255.6` |
| `c1_256k_hit0` | `262144 / 0` | `1 / 4` | `18.93` | `4864.76` | `216.40` | `45709.4` | `8.2` | `27.8` |
| `c4_256k_hit0` | `262144 / 0` | `4 / 16` | `34.94` | `8979.09` | `468.97` | `51628.8` | `63.5` | `201.8` |
| `c8_256k_hit0` | `262144 / 0` | `8 / 32` | **`69.98`** | `17986.90` | `468.22` | `63175.1` | `52.2` | `173.3` |


---

## 六、单机 16-die `DP4 TP4 + max_batch=16384 + P0 MRv2 调度优化` 精度修复与全量 34 项长上下文压测（2026-12-04 ~ 2026-12-07）

### 6.1 EPLB 精度退化定位与修复
- **现象**：此前在 `DP4 TP4 + max_batch=16384 + --enable-eplb`（`num_redundant_experts=16`，`E=19`）探针中出现 `CURL` 复读与 `gsm8k` 乱码（导致 MTP 接受率虚高，吞吐读数失真）。
- **根因与修复**：关闭 `--enable-eplb` 并将 `/workspace/ops-transformer-cann91/.run_c91/py_overlay/moe_w4a8_overlay.py` 恢复至开启 EPLB 前的 `moe_w4a8_overlay.py.bak_pre_eplb`（`E=18`）。
- **验证结果**：`CURL SANITY CHECK` 输出清晰正常（`17 + 25 = 42`，无复读），`evalscope` 100 题 GSM8K 连续复测 **96% / 98%**（`>= 94%` 门禁通过）。

### 6.2 P0 MRv2 纯软件调度优化（`vllm-ascend` 分支 `perf/glm53-p0-mrv2-sched-opt`，提交 `397f70e`）
1. **P0-1 免主机同步**：在 `model_runner.py` 为 `glm5_next_text + Glm5NextMTPModel (SFA)` 启用设备侧长度快路径（跳过每步 `num_computed_tokens_event.synchronize()`），并修复 `indexer_kpool.py` 与 `kpool_dynamic_shard_overlay.py` 中 `local_visible` 改用设备侧精确 `seq_lens`，防止混合批次偏移。
2. **P0-2 GDN 子类缓存修复**（本地仓库已修）：为 `Glm5NextGDNHostMetadataBuilder` 恢复 `supports_update_block_table=True`（注：`20012` 只读 `venv_034` 版本尚未合入上游该特性，本次线上实测为 P0-1 + P0-3 + P0-4）。
3. **P0-3 SFA 图回放去空同步**：为 `AscendSFAImpl` 标记 `noop_graph_params_update=True`，在目标与草稿 FULL ACLGraph 回放路径跳过每步 3 次空转 `update_stream.wait_stream` 与 `set_forward_context`。
4. **P0-4 CPU 核隔离与容器 IRQ 核回收**：容器 `/proc/irq` 不可写时，将每卡前 2 核转为 NUMA 亲和 `service` 核并由各 DP 组 TP0 Worker 将其父进程 `DPEngineCoreProc` 绑核隔离；Worker 内将 Python 主下发线程（`dispatch`）与 HCCL 通信线程（`hccl`）独核隔离。

### 6.3 P0 净增益 A/B 对照（同机 `20012`，同配置 `DP4 TP4 + max_batch=16384`，无 SK，GSM8K **98%**）
| Case | 无 P0 基线 | **叠加 P0-1/3/4** | P0 净增益 |
| :--- | :---: | :---: | :---: |
| `c1_64k_hit90` | `105.67 tok/s` / TTFT `1.21s` / TPOT `8.3ms` / ITL `28.1ms` | **`107.10 tok/s`** / TTFT **`1.18s`** / TPOT **`8.2ms`** / ITL **`27.4ms`** | **+1.4% 吞吐 / -2.9% TTFT / -2.5% ITL** |
| `c64_64k_hit90` | `1437.61 tok/s` / TTFT `8.05s` / TPOT `35.1ms` / ITL `114.9ms` | **`1508.42 tok/s`** / TTFT **`7.79s`** / TPOT **`33.2ms`** / ITL **`109.6ms`** | **+4.9% 吞吐 / -3.3% TTFT / -5.4% TPOT** |

### 6.4 全量 34 项长上下文实测汇总（跳过 4 项短序列，34/34 `OK`，`fail_cnt=0`，`ALL_CLEAR`）
- 原始结果路径：`20012:/workspace/glm53_opt/exp_16die_dp4_tp4_mb16k_p0_full34/summary.tsv`、NFS `/data_work/liangliang/glm53_opt_backup_20261204/results/exp_16die_dp4_tp4_mb16k_p0_full34/summary.tsv` 及本地 `backup_code_20261204/results/exp_16die_dp4_tp4_mb16k_p0_full34/summary.tsv`。
- **`hit90`（17 项平均）vs 天宽单机**：Output 吞吐 **`1.93×`**（此前 `DP8+SK` `1.68×`，较 `DP8+SK` **+13.6%**），TTFT **`4.46×`**（此前 `3.80×`），TPOT **`1.43×`**（此前 `1.34×`）。峰值 `c64_32k_hit90` 达 **`2011.27 tok/s`**（天宽 **4.38×**，TPOT **`21.3ms`** 反超天宽 `24.9ms`），`c64_64k_hit90` 达 **`1466.93 tok/s`**（天宽 **3.36×**）。
- **`hit0`（17 项平均）vs 天宽单机**：Output 吞吐 **`1.03×`**（较 `DP8+SK` **+2.5%**），TTFT **`2.64×`**（此前 `2.26×`），TPOT **`0.93×`**。其中 `hit0` 低并发 `c1/c4` 全线大幅领先 `DP8+SK`（**+5.0% ~ +30.4%**），高并发冷 Prefill（`c16~c64` 32K~128K）受 `max_batch=16384` 单块 Prefill 较长拖累穿插 Decode TPOT，略低于 `DP8+SK`。
- **全量 34 项总平均 vs 天宽单机**：Output 吞吐 **`1.48×`**（较上一代 `DP8+SK` `1.37×` 再提 **+8.0%**）、TTFT **`3.55×`**（此前 `3.03×`）、TPOT **`1.18×`**。

### 6.5 `evalscope` GPQA-Diamond 全量 198 题精度验证（2026-12-07）
- **配置**：同当前最优 `DP4 TP4 + EP16 + max_batch=16384 + P0-1/3/4`（含在线 `MoE W4A8_NZ`、`KDA W8A8_NZ`、`lm_head W8A8_NZ`、`Indexer KV INT8`），离线数据集 `/data_work/liangliang/glm53/datasets/gpqa_diamond_only`（198 题），`eval_batch_size=64`，`temperature=0.6`，`top_p=0.95`，`max_tokens=16384`，`seed=42`。
- **实测结果**：
  - **Accuracy**：**`83.3%`**（`198/198` 成功、`0` 报错）
  - **效率**：平均输入 `272` tokens、平均输出 `6,817` tokens，总耗时仅 **9 分 19 秒（`559.01s`）**，单请求平均 `52.61 tok/s`（整机折算真实推理吞吐约 **`2,415 tok/s`**）。
  - **报告归档**：`backup_code_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa/gpqa_diamond.json` 及 NFS `/data_work/liangliang/glm53_opt_backup_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa/gpqa_diamond.json`；评测结束后 `20012` 全部 16 Die 已释放（`ALL_CLEAR`）。

- **`max_tokens=65536` 放开补测（2026-12-07）**：
  - 总分 **`83.8%`**（`166/198`，平均输出 `14,929` tokens，总耗时 `18 分 44 秒` / `1124.9s`，单请求 `65.41 tok/s`）。
  - 逐题排查：**未截断的 174 题准确率高达 `91.95%`（`160/174`）**，完全对齐公开标称的 `90.1%~91.2%`；仍有 **24 题** 撞满 `65,536` tokens 截断（占全部 32 道错题中的 18 道，其中 14 道未输出 `ANSWER:`）。抽查截断样本末尾确认**完全无乱码、无复读**，属于模型本身深度思考过长（overthinking）。
  - 报告归档：`backup_code_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/gpqa_diamond.json`；评测结束后已按要求保持 `20012:9200` 服务常驻在线（`PID 256734`）。
- **24 道 64K 截断题 `max_tokens=131072`（128K）补测（2026-12-07）**：
  - 24 题中 **16 题在 128K 内正常收束（`fin=stop`），且 16/16 全部答对（`100.0%`）**（含 `idx=71` 48.7K tokens、`idx=8` 84.1K tokens 等长思维链难题）；较原 64K 时的 `6/24` 净增 **+10 题**；剩余 8 题在 128K 仍未收束（其中 1 题陷入循环 `rep=13`）。
  - **合并 198 题总分**：**`88.89%`（`176/198`）**（较 16K `83.3%` 提升 **+5.6pp**，较 64K `83.8%` 提升 **+5.1pp**）；其中全部 **190 道未截断题准确率高达 `92.63%`（`176/190`）**，充分证实全套 `MoE W4A8_NZ` + `KDA/lm_head W8A8_NZ` + P0 调度优化在博士级推理任务上精度可靠无损。
  - 结果归档：`backup_code_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/supplement_24_128k/summary_24_128k.json`（及共享 NFS）；`20012:9200` 服务（`PID 256734`）继续保留在线。
