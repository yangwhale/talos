[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › 案例 05

# 案例 05：专家权重每用一次就整份重排一次——4D 的 gate_up 和不对齐的 FSDP 切分维；存成 3D、FSDP 改切专家维以后重排没了，暴露出来的是专家梯度的 reduce-scatter

## 一句话

第一份 profile（`qw38-p1r`，7.57 s / 步）里，TensorCore 上「data formatting」类算子每步 1.77 s，其中约 1.37 s 是专家权重的整份重排：收齐后的 gate_up 从 4D `[512, 2560, 2, 640]` 排成 gmm 要的 3D `[512, 2560, 1280]`、down 换一次排布、tgmm 出来的梯度再排回 4D，每次 1.6–3.2 GB，每层前向、重算、反向各一遍。两个补丁去掉了它们：P7 把 gate_up 直接存成 3D（7.603 → 7.170 s，−5.7%），P8 把专家权重的 FSDP 切分从隐藏维改到专家维（重排拷贝清零，离线峰值 76.8 → 58.7 GiB，步时再 −0.3%）。重排没了以后，专家梯度的 reduce-scatter 成了 TensorCore 等待的大头。

## 1. 现象

`qw38-p1r` profile 里按名字聚合的 data formatting：

| 算子 | 单次 | 每步次数（TC 0） | 每步 |
|---|---:|---:|---:|
| `reshape.*.rhs_ref_weight`：收齐的 gate_up 4D → 3D | 约 7 ms | 18 | 655 ms |
| `reshape`：tgmm 梯度 3D → 4D（排布 `T(2,128)`） | 约 7 ms | 9 + | 577 ms（含其他 reshape） |
| `copy.*.rhs_ref_weight`：收齐的 down 换排布 | 约 10 ms | 14 | 141 ms |

单次 7 ms 正好是读写一份 3.2 GB 的时间量级。

## 2. 原因

- **4D 存储**：模型把 gate_up 存成 `(E, H, 2, I)`（0 = gate、1 = up），gmm 要 `(E, H, 2I)`。在 TPU 的分块排布里，大小为 2 的那一维排在次低位时要单独分块（编译产物里是 `T(2,128)`），4D 与 3D 之间的 reshape 不是改个形状，而是整份重排。
- **切分维不对齐**：专家权重按隐藏维做 FSDP，128 份时每份 2560 / 128 = 20 行，不是分块的整数倍；XLA 把这一维排成最高位来避免补齐，于是 all-gather 出来的结果排布和 gmm 要的不一样，又要整份拷一次。

## 3. 改法

- **P7**（`moe_gate_up_3d`，提交 `4a0f5816`）：gate_up 直接存 `(E, H, 2I)`，[gate | up] 沿最后一维排，和 4D reshape 的元素顺序相同；初始化分布不变（同一随机数序列，同一 fan-in）。上游共享 MoE 执行器本来就支持 3D 融合权重（要求张量并行为 1）。HF 检查点转换仍然产出 4D，加载 HF 权重时要多一步 reshape（未做）。
- **P8**（`moe_fsdp_on_experts`，提交 `956c2008`）：专家权重的 FSDP 切分改到专家维（逻辑轴 `embed`，即 fsdp × fsdp_transpose × context × expert；512 / 128 = 4 个专家一份），all-gather 沿最外维收。只改放置，不改数值。

两项在 CPU 4 device 小模型上与原来逐位相同（3 步损失与梯度范数）。

## 4. 结果

| 作业 | 相对上一行 | 步时 | 离线峰值 | data formatting | TC 等集合通信 |
|---|---|---|---|---:|---:|
| `qw38-p1r` | 基线 | 7.603 s | 76.77 GiB | 1772 ms | 1010 ms |
| `qw38-g3` | + P7 | 7.170 / 7.181 s（两次） | 76.76 GiB | 未取 profile | |
| `qw38-g4` | + P8 | 7.149 s | **58.69 GiB** | 629 ms | **1773 ms** |

P8 把重排拷贝清零（编译产物里 `bf16[512,…]` 的 reshape / copy 从 50 处到 0 处），data formatting 又少了约 0.5 s，但整步只快 0.3%：专家梯度沿专家维切以后自然变成 reduce-scatter（P8 之前是整份 all-reduce，见[案例 03](03-expert-weight-all-reduce.md)），SparseCore 上 reduce-scatter 每步 1515 ms，比原来的 all-reduce（1002 ms）还长，TensorCore 等集合通信从 1010 ms 涨到 1773 ms。省下的计算被露出来的通信吃掉了，下一步要处理的是 reduce-scatter 的速度和重叠（见 [log](../log.md)）。
