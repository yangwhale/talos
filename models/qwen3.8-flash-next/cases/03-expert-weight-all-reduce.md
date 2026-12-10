[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › 案例 03

# 案例 03：专家权重的梯度被整份 all-reduce——权重在 shard_map 外收齐，反向就只能 psum；改成带着 FSDP 切分进 shard_map、在里面收

## 一句话

FSDP 128、专家并行 1 时，每层 512 个专家的权重（gate_up bf16 [512, 2560, 2, 640] 3.2 GB、down [512, 640, 2560] 1.6 GB）前向要收齐。上游 m3 的 MoE 执行器把权重以「`expert_embed` 维不切」的规格传进 `shard_map`，于是收齐发生在 `shard_map` 外面，而 `shard_map` 的一个复制输入在反向就是 psum：每层专家梯度先在 128 个 device 上**整份 all-reduce**，再切回自己那 1/128。补丁 P4（`moe_gather_weights_in_shard_map`）让权重带着 FSDP 切分进 `shard_map`、在里面 `all_gather`，它的反向是 `psum_scatter`（reduce-scatter）。

## 怎么发现

离线编译的 HLO 按集合通信结果大小排（[`tools/coll.py`](tools/coll.py)，循环体只算一次）：P3 之后的编译产物里 all-reduce 合计 29.4 GB，前几名全是 `bf16[512,2560,2,640]` 与 `bf16[512,640,2560]`，即每个 MoE 层的专家梯度；同样形状的 all-gather 前向一次、重算一次。

代码在 `m3/core/moe.py::_sharded_grouped`：

```python
proj_specs = (P(experts_ax, None, None, mlp_ax), P(experts_ax, mlp_ax, None))   # expert_embed 维写 None
```

而参数本身按 `("experts", "expert_embed", None, "expert_mlp")` 声明、`expert_embed` 落在 FSDP 轴上。规格里写 `None`，分区器就在进 `shard_map` 前把它收齐；对复制输入求导，JAX 给出的是对所有 device 的 psum。

这正是上游 m3 README「上下文并行 KV」一节推荐的写法反过来的情形：把要收齐的张量带着切分传进 `custom_vjp` / `shard_map`、在里面 `all_gather`，反向用 `psum_scatter`，而不是存一份复制的、反向再 all-reduce。

## 怎么改（P4）

- `MoEExecutor` 新加一个字段 `weight_fsdp`，记专家权重 `expert_embed` 维所在的 FSDP 轴；配置 `moe_gather_weights_in_shard_map=true` 时由 `moe_from_config` 填上。
- `_sharded_grouped` 的 `in_specs` 在 `expert_embed` 维写上这些轴，`per_device` 开头对三份（或两份融合的）专家权重各做一次 `jax.lax.all_gather(..., tiled=True)`。
- 专家并行、张量并行的切法不变；`weight_fsdp` 里与 EP / TP 重叠或大小为 1 的轴自动去掉。

代码：yangwhale/maxtext 分支 `qwen38-flash-next-ple` 的提交 `46787991`，默认关。

## 结果

- **编译产物**：all-reduce 合计 29.4 GB → 5.4 GB（剩下的是词嵌入、输出头与稠密参数），专家梯度改成 reduce-scatter。
- **显存**：离线峰值 83.36 → 74.80 GiB（−8.56 GiB，整份梯度缓冲不再出现）。
- **CPU**：4 device 小模型开 / 关损失逐位相同。
- **上卡**：见 [log 第 2 批](../log.md)。
