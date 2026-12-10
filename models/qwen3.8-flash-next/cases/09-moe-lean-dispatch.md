[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › [案例](README.md) ｜ 09

# 09 单分片 MoE 派发的三处浪费（P12 `moe_lean_dispatch`）

## 问题

旧口径 `qw38-g4` 的 profile 里，路由专家（不含 gmm 核、不含等通信）约 0.7 s / 步，按算子拆：

| 来源 | ms / 步 |
|---|---:|
| 有效行掩码（`jnp.where` 的 select，前向、反向、gmm 内外） | 177 |
| token gather 的反向：scatter-add 回 token | 117 |
| gather（派发、还原） | 约 200 |
| `[T·k, D] → [T, k, D]` 的重排（data formatting） | 约 100 |
| 合并的乘与求和 | 约 120 |

m3 的派发为容量截断、缓冲截断、专家并行写成通用形式：每一步都按「有效行」做掩码；先按 token 复制成 `T·k` 行，再按专家排序（两次整份 gather）；合并时 `[T·k, D]` reshape 成 `[T, k, D]`，k = 10 不是 8 的倍数，触发整份重排；token gather 的反向自动微分成 scatter-add。

单分片（EP 1）、不截断时，top-k 选出的专家号都在范围内，每个槽都有效，这些都可以省。

## 做法

- 槽按「第几个专家 × token」排（`s = j·T + t`）：合并变成 `[k, T, D]` 对第 0 维求和，reshape 不搬数据；
- 排序后的行一次 gather（`x[perm % T]`），自定义反向：按逆排列 gather、k 个槽 FP32 求和，再一次舍入成 bf16；
- 合并的自定义反向：输出梯度按 token gather（不 scatter）；
- gmm 加 `rows_all_valid`，跳过所有有效行掩码。

## 数值

前向逐位；gate_up 梯度逐位；down 梯度只差求和顺序（2e-5）；输入梯度改舍入（FP32 求和后一次舍入），对 FP32 真值的误差 5.7e-3 → 5.2e-3（CPU，4 device，bf16）。

## 读数

离线峰值 +5 GiB（4096 × 4：82.46 → 87.44 GiB）。卡上读数见 [log 第 6 批](../log.md)。
