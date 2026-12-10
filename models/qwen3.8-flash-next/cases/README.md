[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) ｜ 案例

# 案例

| 编号 | 题目 | 一句话 |
|---|---|---|
| [01](01-packing-consistency.md) | 打包一致性检查 | 拼在一行的文档应与单独跑一致；实现原样只有 PLE 的 n-gram 会跨文档（最大差 1.77），P2 修好 |
| [02](02-ple-lookup.md) | PLE 查表 | 分区器让每 device 为全局批查表再 reduce-scatter 5.4 GB；按行号路由的 all-to-all，整步 −14.4% |
| [03](03-expert-weight-all-reduce.md) | 专家梯度整份 all-reduce | 权重在 shard_map 外收齐，反向只能 psum；改成里面收（P4），显存 −8.6 GiB，但整步慢 10% |
| [05](05-expert-weight-layout.md) | 专家权重的整份重排 | 4D gate_up 与 20 行一份的 FSDP 切分；3D 存储 −5.7%，切专家维显存 −18 GiB，露出 reduce-scatter |
| [06](06-gated-residual-fused.md) | 四路 Gated Residual 改写 | 按 2560 宽切片 + 自定义反向，FP32 大张量写入约降到 1/5（`hc_fused`） |
| [07](07-gdn-pallas.md) | GDN 的 Pallas 核 | 上游现成核都不能直接用于训练；自写前向 + 反向，对 FP32 参考 rel L2 ≤ 2.3e-8（`gdn_kernel=pallas`） |
| [08](08-ring-of-experts.md) | 环形专家并行 | 专家权重只在 1/EP 的组里收；token 在 EP 轴 all-gather，部分和 reduce-scatter 或 all-to-all 回传（`moe_ring_ep`） |
| [09](09-moe-lean-dispatch.md) | 单分片 MoE 派发 | 去掉有效行掩码、scatter-add 反向与 k=10 的重排（`moe_lean_dispatch`） |
| [10](10-gdn-two-phase.md) | GDN 两段式 | 扫描里只留状态更新，其余按块批量（`gdn_two_phase`） |
| [11](11-qsa-indexer-gather.md) | QSA 索引器 gather | `[B, S, topk]` 的逐元素 gather 换成一次前缀和查表（整数逐位） |

工具：[`tools/pack_test.py`](tools/pack_test.py)（打包一致性）、[`tools/coll.py`](tools/coll.py)（按集合通信大小列出 HLO 里的通信）。
