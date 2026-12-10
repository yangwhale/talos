[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › [案例](README.md) ｜ 08

# 08 环形专家并行：专家权重只在 1/EP 的组里收

## 问题

纯 FSDP 下，每个 MoE 层每个 device 都要把 512 个专家的权重全部收齐：gate_up `[512, 2560, 1280]` 加 down `[512, 640, 2560]`，bf16 共约 5.0 GB。前向收一次、重算的前向再收一次、反向再收一次，梯度再 reduce-scatter 一次同样大小。这部分通信和每 device 的 token 数无关：

- 旧口径（8192 × 1）`qw38-g4` 的 profile：TensorCore 等专家梯度 reduce-scatter 1065 ms、等专家权重 all-gather 704 ms（一步 7135 ms）。
- 32 片对照（4096 × 2，无环绕链路）`s6b2` 的 profile：等专家权重 all-gather 约 4.1 s、reduce-scatter 2.6 s（一步 10.9 s）。

m3 原有的专家并行（ragged all-to-all）在第 2 批量过，EP 4 / 8 都慢 44%（当时还是 4D gate_up，每次使用都整份重排，[案例 05](05-expert-weight-layout.md)）。

## 做法（P16 `moe_ring_ep`）

**权重布局不动**：专家权重已经按专家维做 FSDP（P8），切分轴是 m3 的权重 `embed` 轴 `(fsdp, fsdp_transpose, context, expert)`，EP 轴在最内。设每个 device 存 c 个专家（512 / 128 = 4），专家 g 在第 s = g // c 份上，s = f · EP + e。于是：

- 专家 g 归 EP 组 e = s % EP；
- EP 组 e 在自己的 FSDP 组里（e 固定、f 变）收齐以后，g 的本地编号是 (s // EP) · c + g % c。

每个 EP 组只收自己那 512 / EP 个专家，权重字节是原来的 1/EP；存储的切分不用变，shard_map 的输入规格就是存储规格。

**派发**（每个 device）：

1. 自己的路由槽按（归属组，本地专家）排序，记下每个组那一段的起点和长度；
2. token 在 EP 轴上 all-gather（`[EP·T, D]`），每个槽的 token 号、本地专家号、权重和各段长度也 all-gather（都是小整数 / 标量）；
3. 每个组从各个 peer 取发给自己的那一段，拼成一个有界缓冲（`moe_ring_buffer_factor` 倍的公平份额，默认 2 倍），按本地专家排序后跑 gmm。

只有本地的 `T·k` 个槽和缓冲里的行要排序，不对 `EP·T·k` 个槽整体排序。

**合并**两种写法：

- 默认：加权的部分结果 scatter-add 进 FP32 的 `[EP·T, D]`，在 EP 轴上 reduce-scatter；
- `moe_ring_return_a2a`：每行按「从哪个 peer 取来的」顺序排好，ragged all-to-all 送回原 device，落下来正好是那个 device 自己排序时的顺序；再按逆排列还原、对 k 个槽 FP32 求和（与 P12 的合并共用代码）。反向同样把行梯度用 all-to-all 送回去求和。全程没有 scatter-add，也没有 `[EP·T, D]` 的缓冲。

**超出缓冲**：某一步发给某个组的行数超过缓冲时，该层输出 NaN，不静默丢 token。

**数值**：CPU 上 8 个 device（fsdp 2 × expert 4）对单分片路径（fsdp 8）：FP32 输出与梯度差 3e-7；bf16 输出 4.3e-5、梯度 3.3e-3（规约结构不同带来的 bf16 舍入）。

## 通信量估算（推断，每 device 每层，4096 × 4）

| | 纯 FSDP | EP 8 环形 |
|---|---:|---:|
| 专家权重 all-gather（前向、重算、反向各一次） | 3 × 5.0 GB | 3 × 0.63 GB |
| 专家梯度 reduce-scatter | 5.0 GB | 0.63 GB |
| token all-gather（前向、重算） | — | 2 × 0.59 GB |
| 合并 / 回传（前向、重算、反向两次） | — | 4 × 约 0.7–0.8 GB |

推导：5.0 GB = 512 × 2560 × (1280 + 640) × 2 字节；0.63 = 5.0 / 8；token all-gather 收 7/8 × 8 × 16384 × 2560 × 2 字节；all-to-all 回传 16384 × 10 × 2560 × 2 字节 = 0.84 GB（每个 device 发出的量）。合计约 20 GB → 约 6 GB。

## 卡上读数

见 [log 第 6 批](../log.md)。
