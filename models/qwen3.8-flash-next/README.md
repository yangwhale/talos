[talos](../../README.md) ｜ Qwen3.8-Flash-Next 冻结 PLE 预训练 · v7x 64 片

# Qwen3.8-Flash-Next 冻结 PLE 预训练 · v7x 64 片 · 看板

对象：基于上游 MaxText 的 Qwen3.8-Flash-Next 冻结 PLE 预训练实现（上游 main 之上一个提交，下文「实现原样」），跑在 v7x 64 片（4x4x4，128 个 JAX device）上。我们的修改在 yangwhale/maxtext 分支 [`qwen38-flash-next-ple`](https://github.com/yangwhale/maxtext/tree/qwen38-flash-next-ple)（保留实现原样的提交与作者署名，我们的补丁叠在上面）。

数字都能在 [REPORT.md](REPORT.md)、[LEDGER.md](LEDGER.md)、[log.md](log.md) 里找到。

## 口径

- **形状**：第 1–3 批（旧口径）每 device 每步 1 行 × 8192 token，全局每步 128 行（约 1.05M token）；第 4 批起（新口径）序列 4096、每 device 行数按显存往上加（见 [log 的口径切换](log.md#2026-12-10-0310-起口径切换序列-4096每-device-批量按显存往上加)）。梯度累积 1，FSDP 128。
- **数据**：公开的 FineWeb-Edu 样本（parquet），MaxText grain 在线分词（Qwen3.8 分词器）、打包；非填充 token 约 97%。**随机初始化**，不加载 HF 权重（性能与训练机制验证；冻结语义用表逐位不变核对）。
- **步时**：20 步，第 5–15 步中位数；作业之间不混用窗口。
- **MFU（MaxText 口径）** = MaxText 打印的每 device TFLOP/s ÷ 1155（v7x 每 device BF16 峰值，见仓库 [MFU 口径](../../docs/methodology/mfu.md)）。MaxText 的公式按每 device 每步 386.91 TFLOP 计（含 MTP 层；注意力占 5.16%）。
- **有效 MFU** ≈ MaxText 口径 × 非填充比例 0.970（推导：分子里线性部分占 94.8%，按非填充 token 缩；注意力项按整行因果算、未按文档内因果重算，差别在 0.2 个百分点以内，推断）。
- **显存**：离线编译（CPU 上为 tpu7x-128 编）报的峰值，每 device，上限 94.74 GiB。
- **数值类别**：逐位 / 改求和顺序 / 改舍入 / 修 bug。判法：同一配置重跑损失逐位相同；只换编译排布的格之间 20 步主损失最大差 3e-4 到 3e-3，作为尺子。

## 现状

**旧口径（每 device 1 × 8192 token）：8.938 → 6.817 s / 步（−23.7%），有效 MFU 3.63% → 4.76%。** **新口径（序列 4096，第 6 批，64 片）：实现原样 4096 × 2 有效 MFU 3.73%；当前配置 4096 × 4 是 9.443 s、有效 MFU 6.90%；单分片三刀（MoE 精简派发、GDN 两段式、QSA 下标）7.336 s（−22.3%）、8.88%；每 device 6 行 + 重新整理的 libtpu 开关组 + bf16 专家输出 + 词表切块：9.442 s / 每 device 24576 token，MFU（MaxText）10.58%、有效 MFU 10.40%；再把小 all-reduce 卸到 SparseCore、GDN 批量矩阵乘降为单遍 bf16：9.327 s、有效 MFU 10.53%；再加 GDN 块逆 `high`：9.201 s、10.67%；GDN 改用 Tokamax 的分块 gated delta rule 训练内核：7.642 s、12.85%；再把 gmm 行块调到 256：7.475 s、13.14%；GDN 打包卷积改写 + 内核调优：7.046 s、13.94%；再加 Gated Residual 融合核：6.763 s、14.52%；省下的显存放进第 7 行（4096 × 7）：7.493 s、15.31%；再关掉 all-reduce-scatter 融合：7.442 s、15.41%；**Tokamax 递推链精度 `high`：7.417 s，有效 MFU 15.46%（最好，复跑逐位）**。** 32 片对照上同形状的单项拆分见 [REPORT 3.2](REPORT.md)。目标有效 MFU 25%，差距账在 [REPORT 第 4 节](REPORT.md#4-瓶颈在哪推荐配置的-profile)。

| 口径 | 配置 | 作业 | 步时 | MFU（MaxText） | 有效 MFU | tokens/s/chip | 离线峰值 |
|---|---|---|---|---|---|---|---|
| 8192 × 1 | 实现原样 | `qw38-b0` | 8.938 s | 3.75% | 3.63% | 1833 | 87.08 GiB |
| 8192 × 1 | 推荐配置（`qw38-g4d`，6.878 s，逐位于 `qw38-g4`）再加 reduce-scatter 两个开关 | `qw38-g4rs` | **6.817 s** | **4.91%** | **4.76%** | 2403 | 58.69 GiB |
| 4096 × 2 / × 4 / × 5（64 片） | 实现原样 / 当前配置 / 当前配置 + 切块 | 离线编好，未排上卡 | — | — | — | — | 81.42 / 84.59 / 88.35 GiB |
| 4096 × 2（**32 片**对照） | 当前配置 + Gated Residual 改写 | `qw38-s32`/`s6b2` | 10.940 s | 3.04% | 2.93% | 1498 | 78.66 GiB（tpu7x-64） |
| 4096 × 4（64 片） | 当前配置 + P9 | `qw38-k6b4` | 9.443 s | 7.06% | 6.90% | 3470 | 82.46 GiB |
| 4096 × 4（64 片） | + P12 P13 P14 | `qw38-k10b4` | 7.336 s | 9.08% | 8.88% | 4467 | 87.42 GiB |
| 4096 × 2（64 片） | 实现原样（新口径起点） | `qw38-k0b2` | 8.630 s | 3.86% | 3.73% | 1898 | 81.42 GiB |
| 4096 × 6（64 片） | + P15 + 词表切块 4 + libtpu 开关组 L3 | `qw38-k11b6tL3` | 9.442 s | 10.58% | 10.40% | 5206 | 88.21 GiB |
| 4096 × 6（64 片） | + L4a + P20 | `qw38-k21b6tL4ad` | 9.327 s | 10.71% | 10.53% | 5270 | 88.32 GiB |
| 4096 × 6（64 片） | + L4a + P18 + P20 | `qw38-k23b6` | 9.201 s | 10.86% | 10.67% | 5342 | 88.32 GiB |
| 4096 × 6（64 片） | + GDN Tokamax 内核（P22） | `qw38-g1b6` | 7.642 s | 13.08% | 12.85% | 6432 | 88.45 GiB |
| 4096 × 6（64 片） | + gmm 行块 256（P21） | `qw38-m1b6` | 7.475 s | 13.37% | 13.14% | 6576 | 88.45 GiB |
| 4096 × 6（64 片） | + 移位卷积 + Tokamax mini_batch 24（P24） | `qw38-g2b6mb24` | 7.046 s | 14.18% | 13.94% | 6976 | 88.41 GiB |
| 4096 × 6（64 片） | + 块长 128 + Gated Residual 融合核 v2（P25 P26） | `qw38-n4b6` | 6.763 s | 14.78% | 14.52% | 7268 | 81.46 GiB |
| 4096 × 7（64 片） | 同上，每 device 7 行 | `qw38-n4b7` | 7.493 s | 15.56% | 15.31% | 7653 | 87.64 GiB |
| 4096 × 7（64 片） | + 关掉 all-reduce-scatter 融合（L6） | `qw38-n5b7` | 7.442 s | 15.67% | 15.41% | 7705 | 87.63 GiB |
| **4096 × 7（64 片）** | + 递推链精度 `high` | `qw38-n6b7` | **7.417 s** | **15.72%** | **15.46%** | **7731** | 87.63 GiB |
| 4096 × 2（32 片对照） | + P12 P13 P14 + libtpu 开关组 L3 | `qw38-t10b2L3` | 7.377 s | 4.52% | 4.38% | 2221 | 68.97 GiB（tpu7x-64） |
| 4096 × 4（32 片对照） | 同上 + P15 + 词表切块 4 | `qw38-t11b4tL3` | 9.656 s | **6.90%** | **6.69%** | 3394 | 88.47 GiB（tpu7x-64） |

## 正确性结论

- **能跑**：实现原样在 64 片上第一次就跑通，20 步损失 13.81 → 11.31，无 NaN、无 OOM。
- **冻结的 PLE 实现原样没冻住**：实现用查表时 `stop_gradient` 冻结，表仍被 AdamW 权重衰减每步改动，优化器还为它建了两份全零动量。P1 改用 `UntrainableParam`、bf16 存储后，表逐位不变（CPU 上用检查点对比；卡上 32 片作业 `qw38-s32` 用第 0 步前 / 第 19 步后的指纹核对，首尾完全相同），每 device 显存 −3.72 GiB。
- **打包时 PLE 的 n-gram 跨文档**：Qwen3.8 分词器给文档补的 eos（248046）不是 PLE 重置用的 248044；P2 按段起点重置，与 HF 的 `seq_idx` 同义（[案例 01](cases/01-packing-consistency.md)）。
- **与 HF 对拍**：上游自带、在实现作者环境里被跳过的 HF `qwen4_exp` 对拍测试，98 项全过。
- **没补齐的**：QSA 索引器没有训练信号（梯度恒零）、`mfu_peak_tflops_per_device` 不是配置项等，清单在 [REPORT 1.6](REPORT.md#16-缺口清单建议给实现作者)。

## 推荐配置

[`configs/best.args`](configs/best.args) + [`configs/best.libtpu`](configs/best.libtpu)，代码 yangwhale/maxtext `qwen38-flash-next-ple` `956c2008` 及以后。

| 开关 | 作用 | 数值 |
|---|---|---|
| P1 `ple_freeze_table`（默认开）、P2（总是开） | 正确性 | 修 bug |
| `ple_routed_lookup=true` | PLE 表按行号路由查表 | 查表逐位 |
| `ple_peel_first_cycle=true` | PLE 所在循环移出扫描（不慢、省显存） | 改求和顺序 |
| `moe_gate_up_3d=true` | 专家 gate_up 存 3D | 逐位（CPU） |
| `moe_fsdp_on_experts=true` | 专家权重沿专家维 FSDP | 逐位（CPU） |
| TensorCore 最高频率档（libtpu） | | 逐位 |
| GDN `gdn_matmul_precision=high`（可选） | 分块矩阵乘 3 遍 bf16，−2.9% | 改舍入，过第一道轻检查 |
| SparseCore reduce-scatter 两个 libtpu 开关（可选） | −0.9% | 改求和顺序 |

显存紧时再叠 [`configs/memory.args`](configs/memory.args)。HF 检查点转换目前产出 4D 的 gate_up；开 `moe_gate_up_3d` 加载 HF 权重时要多一步 reshape（未做）。

## 最重要的优化点

| # | 改了什么 | 收益（单项，对同批基线） | 数值 | 台账 |
|---|---|---|---|---|
| 1 | PLE 查表按行号路由（替换「每 device 查全局批 + reduce-scatter 5.4 GB」） | −14.4% | 查表逐位 | A1，[案例 02](cases/02-ple-lookup.md) |
| 2 | 专家 gate_up 存 3D（去掉每次使用的整份重排） | −5.7% | 逐位 | A3，[案例 05](cases/05-expert-weight-layout.md) |
| 3 | TensorCore 最高频率档 | −3.8% | 逐位 | A5 |
| 4 | GDN 分块矩阵乘 `high` 精度 | −2.9% | 改舍入，过第一道轻检查 | A6 |
| 5 | 专家权重沿专家维 FSDP | 步时 −0.3%，显存 −18 GiB | 逐位 | A4，[案例 05](cases/05-expert-weight-layout.md) |

## 当前瓶颈与下一步

新口径 64 片最好的格是 `qw38-k23b6`（4096 × 6，9.201 s，有效 MFU 10.67%）；`qw38-k11b6tL3`（9.43 s，10.4%）的 profile（[REPORT 4.3](REPORT.md)）：GDN 37.5%、Gated Residual 16.7%（含一个每步 0.66 s 的同步小 all-reduce）、路由专家 14%（其中约 0.7 s 等通信）、gmm 11%、QSA 8%。64 片上与 token 无关的通信已基本被 libtpu 开关组 L3 重叠掉，**主要时间在随 token 增长的计算上**；32 片（无环绕链路）则是专家权重通信占一半以上，两种规模的瓶颈不同（REPORT 4.1–4.3）。下一步按收益排：

1. **GDN 融合核**：块内的批量小矩阵乘（64 × 64 / 64 × 128，FP32）与块逆、投影占 GDN 的大半；降 MXU 遍数只快 0.6–1%（时间不在遍数上），要一个网格步处理多块的融合核（第一版 Pallas 核慢 12% 的原因正是一步一块，[案例 07](cases/07-gdn-pallas.md)）。
2. **Gated Residual**：反向那个同步小 all-reduce 改走 SparseCore 卸载（L4a，离线 HLO 已确认，64 片待测）；逐元素部分做融合核。
3. **小专家 gmm**（512 × 640）与 QSA 的块稀疏 flash。
4. **专家并行**只在路由均衡时、且通信是瓶颈的规模（如 32 片）才划算：上游 RoutedMoE 的 EP 8 在 32 片均衡路由下 −15.7%，64 片 +47.7%；真实路由要有超容量整步回放（目前与离线编译产物不兼容）。用真实权重重测暂缓。
5. 每 device 行数：64 片目前最多 6 行（7 行临时量 96.8 GiB）；省显存能再加行（推断：每层存下来的层输入是 4 路残差流 bf16，4096 × 4 时离线报告里是 4–5 份 3.44 GiB 的 `[11, 4, 4096, 10240]`，6 行按比例约 20–25 GiB）。

## 最近更新

- 第 6 批（12-10 08:20 起）：64 片 4096 × 6 有效 MFU 10.40%（当前配置 4096 × 4 是 6.90%）；32 片对照拆单项：MoE 精简派发 −8.2%、GDN 两段式 −1.2%、QSA 下标 −1.4%、libtpu 开关组 L3 −24.6%（累计 −32.6%）；4 行 MFU 6.90%；环形专家并行受路由偏斜拖累，没成（[log](log.md)，案例 08–11）
- 第 5 批：64 片排不上卡，改 32 片三格对照：Gated Residual 改写 −3.6%；GDN Pallas 核能跑、数值对但慢 12%；卡上核对冻结（PLE 表首尾指纹相同）
- 第 4 批（12-10 03:10 起）：口径换成序列 4096、每 device 多行；离线编译确定每 device 最多 5 行；新开关 `hc_fused`、`gdn_kernel=pallas`、`scan_cycle_unroll` 离线编过（[log](log.md)）
- 第 3 批：专家 gate_up 存 3D −5.7%，专家权重沿专家维 FSDP 显存 −18 GiB，频率档 −3.8%（逐位），GDN `high` −2.9%
- 第 2 批：第一份 profile；专家权重在 shard_map 内收省 8.6 GiB 但慢 10%；专家并行 +44%；PLE 循环移出扫描持平
- 第 1 批：64 片跑通，起点 8.938 s；PLE 路由查表 −14.4%

## 目录

- [REPORT.md](REPORT.md)：正确性结论、补丁与缺口清单、站表、没成的
- [LEDGER.md](LEDGER.md)：逐项台账
- [log.md](log.md)：逐批记录（读数、profile、解读）
- [RECIPE.md](RECIPE.md)：复现（镜像、数据、离线编译、上卡、profile、冻结核对）
- [cases/](cases/README.md)：案例（打包一致性、PLE 查表、专家梯度、专家权重排布、Gated Residual 改写、GDN Pallas 核）
- [configs/](configs/README.md)：起点与推荐配置
- [results/](results/)：冻结核对的原始输出
