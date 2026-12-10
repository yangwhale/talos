[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › [案例](README.md) ｜ 11

# 11 QSA 索引器的 `[B, S, topk]` gather（P14）

## 问题

旧口径 `qw38-g4` 的 profile 里最贵的单个算子是 `gather_fusion.10`：每个 QSA 层 23.9 ms，11 次 / 步，共 263 ms。HLO 的 op_name 指向索引器里的 `take_along_axis`：把每个查询选中的 512 个块号换成文档内下标，`(group_starts[top_indices] − doc_start) // c`，输出 `s32[4194304]`（8192 × 512），是逐元素的 gather。

## 做法

一行文档的块在 `group_starts` 里是连续的，起点是 `doc_start + c·j`。所以对每个选中的（同文档的）块 m，文档内下标 = m − 「doc_start 之前的块起点个数」。后者是块起点标记的前缀和在 `doc_start` 处的值：每个查询一个 `[B, S]` 的查表，不打包的行连查表都不用。

## 数值

整数逐位相同；训练路径（不生成 token 掩码）与带掩码路径的对拍测试（含内部填充、多文档）通过。

## 读数

见 [log 第 6 批](../log.md)。
