[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › 案例 07

# 案例 07：GDN 分块递推的 Pallas 核（`gdn_kernel=pallas`），以及上游现成核为什么不能直接用

## 一句话

36 层 Gated DeltaNet 在 profile（`qw38-g4`）里约 1.7 s / 步：纯 JAX 的 FP32 分块实现，对 128 个 64 token 的块做 `lax.scan`，每块一串很小的 FP32 矩阵乘（含块倍增求逆）。我们先查上游现成的 TPU 核，都不能直接用于这个模型的训练；于是写了自己的 Pallas 前向与反向核（P11），语义与纯 JAX 版完全一致（含打包文档的边界清状态），CPU 解释模式下对 FP32 参考逐层 rel L2 ≤ 2.3e-8（输出）、≤ 7.5e-7（梯度），满尺寸离线编译通过。**上卡（32 片、4096 × 2）能跑、数值对，但比 XLA 编出来的纯 JAX 版慢 11.8%**（10.940 → 12.232 s，作业 `qw38-s32`），没有进推荐配置。

## 上游现成的核

| 来源 | 是什么 | 能不能用于这里的训练 |
|---|---|---|
| 上游 MaxText `kernels/attention/tokamax_gdn.py` | Tokamax `gated_delta_net` 的适配层（Qwen3-Next 在用，块 64） | **镜像里的 tokamax 0.0.17 没有 `gated_delta_net` 算子**，适配层导入即失败；哪个版本开始有，没查到 |
| tokamax 0.0.17 `ops/causal_conv1d_gated_delta_rule` | 因果卷积 + gated delta rule 融合 | 推理用的变长（ragged）算子，**没有反向** |
| tokamax 0.0.17 `ops/kda`（`kimi_delta_attention`，Mosaic，前向 + 反向） | KDA 核，与 GDN 基本同构 | 能接，但要：把每头一个标量的门控广播到 key 维；q / k 复制 3 份（KDA 没有 GQA，这里 16 个 key 头对 48 个 value 头）；换成头在前的排布；打包文档按 cu_seqlens 处理、每篇补到 64 的倍数、每行文档数有静态上限。行内有填充时结果错误（rel L2 0.27、梯度 NaN），见下表 |

KDA 路径做成了 `gdn_kernel=tokamax`（只在每行填充都在尾部、文档数不超过 `gdn_kda_max_segments` 时正确），只作对照，不推荐。

## 我们的 Pallas 核（`gdn_pallas.py`）

- **前向**：一个网格步处理一个块、一个 key 头及其 3 个 value 头；q / k 每组只读一次，递推状态留在片上 VMEM。打包文档的掩码直接复用 `gdn_boundary.prepare_chunk_masks`，与纯 JAX 版一致。在 `shard_map` 里按批（以及头，如果头被切分）分开跑。
- **反向**：也是 Pallas。先重跑前向重建各块状态，再倒序扫块。序列 ≤ 8192 时状态放得进 VMEM，更长的序列放 HBM（多占显存，能跑）。`gdn_pallas_backward=false` 时退回纯 JAX 的 VJP。
- 有初始 / 末尾递推状态（推理）时退回纯 JAX 路径。
- 单元测试 `tests/unit/m3/qwen3_8_flash_next/gdn_pallas_test.py`，10 项全过。

代码：yangwhale/maxtext 分支 `qwen38-flash-next-ple`，提交 `a75d7dd1`（前向）到 `7e4ac768`（反向与整理），默认关。

## 数值（CPU，Pallas 解释模式，对 FP32 纯 JAX；b 2，2 个 key 头 / 6 个 value 头，头维 128，序列 256 与 200，含梯度）

| 路径 | 情形 | 输出 rel L2 | 梯度 rel L2（q、k、v、g、beta） |
|---|---|---|---|
| pallas | FP32，不打包或打包（含行内填充） | ≤ 2.3e-8（最大差 7.5e-9） | ≤ 2.1e-7，dg ≤ 7.5e-7 |
| pallas | bf16 输入 | 逐位相同 | bf16 舍入以内（≤ 2.8e-3） |
| pallas | 相关的 key、弱衰减，序列 512 | 2.9e-7 | ≤ 3.4e-6，dg 1.9e-5 |
| tokamax（KDA） | FP32，不打包 | 1.5e-6 | ≤ 1.5e-6 |
| tokamax（KDA） | FP32，打包、填充只在行尾 | 1.4e-6 | ≤ 1.5e-6 |
| tokamax（KDA） | 打包、行内有填充 | **0.27（错）** | NaN |

整模型 CPU 小模型（FP32，2 步）：`hc_fused` + `gdn_kernel=pallas` 对全关，损失相对差 5e-7。

## 离线编译（tpu7x-128，当前配置）

| 序列 × 每 device 行数 | `jax` | `pallas` | `tokamax` |
|---|---|---|---|
| 4096 × 2 | 59.73 GiB | 59.22 GiB | — |
| 4096 × 4 | 84.59 GiB | 85.34 GiB | 87.49 GiB |

单层核在 tpu7x 上编译：序列 4096 前向 + 反向临时量 0.49 GiB、8192 为 0.98 GiB、16384 走 HBM 状态路径也能编。4096 × 4 时 pallas 的峰值高 0.75 GiB，峰值在损失附近的大词表 logits 而不在 GDN 层，原因未查清（推断是调度差异）。

## 上卡

| 格（`qw38-s32`，32 片，4096 × 2） | 步时 | 损失最大差 |
|---|---|---|
| `s6b2`（纯 JAX GDN，含 P9） | 10.940 s | — |
| `s7b2`（+ `gdn_kernel=pallas`） | 12.232 s（+11.8%） | 2.3e-3（对 `s6b2`），与换编译排布的格同量级 |

## 局限与下一步

- 前向每块每头约 12 个串行的 64 × 64 FP32 矩阵乘（求逆），可能仍受计算限制；上卡后看 profile，再考虑降低求逆与块内矩阵乘的精度、一个网格步处理多个块。
- 没有核对 `gdn_matmul_precision=high` 在 Mosaic 里是否真的少跑几遍。
