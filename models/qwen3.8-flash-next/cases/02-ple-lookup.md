[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) › 案例 02

# 案例 02：PLE 查表——每个 device 为整个全局批查一遍、再 reduce-scatter 5.4 GB；改成按行号路由的 all-to-all，整步 −14%

## 一句话

PLE 的 n-gram 表有 3.2 亿行（16 个哈希头 × 约 2000 万行，每行 160 维，合计 51.2B 参数），按行切在 128 个 device 上。实现原样在查表前把 n-gram 下标约束成「全复制」，分区器于是让每个 device 为**整个全局批**（128 行 × 8192 × 16 个下标）在本地行里查一遍，得到 bf16 [128, 8192, 16, 160]（5.4 GB），再 reduce-scatter 成按批切的结果；全重算时反向前还要再来一遍。补丁 P3 把它换成按行号所属 device 的两次 all-to-all：整步 8.928 → 7.644 s（−14.4%）。

## 怎么发现

profile 在满尺寸作业上没取到（见 [log 第 1 批](../log.md#2026-12-09-第-1-批64-片跑通起点读数第一轮单变量)），改从离线编译的 HLO 找：按集合通信的结果大小排（[`tools/coll.py`](tools/coll.py)），PLE 处有两条 `reduce-scatter`，结果是 `bf16[1,8192,16,160]`、输入是整个全局批的 `[128,8192,16,160]`，一条在前向、一条在反向里的重算。

```
ROOT %reduce-scatter.470 = bf16[1,8192,16,160] reduce-scatter(...), replica_groups=mesh[... 'fsdp'=128 ...]
```

代码里的原因（`Qwen3_8NGramEmbedding.__call__`）：

```python
ngram_ids = jax.lax.with_sharding_constraint(ngram_ids, jax.sharding.PartitionSpec())   # 下标全复制
embeds = shard_batch(_frozen_embed_lookup(self.ngram_embedding, ngram_ids), self.sharding)
```

表按行切、下标全复制、输出按批切，分区器能给出的就是「本地掩码查全量 + reduce-scatter」。每个 device 每步要读写约 5.4 GB 的查表结果并参与两次 5.4 GB 输入的 reduce-scatter。

## 怎么改（P3，`ple_routed_lookup`）

思路和稀疏嵌入在 TPU 上的常规做法一样：下标保持按批切，谁的行谁来查。

1. `shard_map` 里，每个 device 拿到自己那 8192 × 16 = 131072 个下标；行号整除每份行数得到拥有者 device。
2. 按拥有者稳定排序，每个（device，拥有者）一个定长槽位段，容量取平均的 2 倍（131072 ÷ 128 × 2 = 2048）。
3. 第一次 `all_to_all` 把行号发给拥有者；拥有者在本地块里 `take`；第二次 `all_to_all` 把行发回。
4. 按原顺序放回。

**不丢下标**：某个（device，拥有者）段超过容量时不报错也不截断，而是再来一轮（`fori_loop`，轮数取全网最满段 ÷ 容量，向上取整）。哈希下标基本均匀，一轮是常态；CPU 上专门测了 70% 下标是同一行的批，多轮结果仍逐位正确。

**只有前向**：表冻结（P1），查表不需要反向，没有散射累加。

代码：yangwhale/maxtext 分支 `qwen38-flash-next-ple` 的提交 `0e51935f`；默认关，配置 `ple_routed_lookup=true` 打开；行数或批不能被份数整除时自动退回原来的写法。

## 结果

| 作业 | 代码 | 步时（第 5–15 步中位） | MFU（MaxText 口径） | 与基线损失最大差（20 步） |
|---|---|---|---|---|
| `qw38-f2p` | + P1 P2 | 8.928 s | 3.75% | — |
| `qw38-r1` | + P3 | **7.644 s（−14.4%）** | 4.38% | 9.4e-4 |

- **数值**：查表本身逐位（CPU 8 device 对普通 gather：均匀下标、集中下标两种批都逐位相同）。整步的损失差 9.4e-4，和换编译排布的其他格（`num_vocab_tiling` 4.4e-4、libtpu 开关组 5.1e-4）同量级，按改求和顺序记。
- **显存**：离线编译峰值不变（83.36 GiB），5.4 GB 的查表结果不在峰值时刻。
- 编译产物里 PLE 处两条大 reduce-scatter 消失，多出 4 条小 all-to-all（每条 128 × 2048 个行号或行，回程每 device 约 84 MB）。

## 与通用做法的关系

PLE 是 n-gram 嵌入，与 DeepSeek 风格的 Engram（上游 MaxText 有实现）同类。大表按行切、下标按批切时，「按行号所属 device 路由、拥有者本地查、再发回」是稀疏嵌入查表的通用做法；PLE 表冻结，所以只有前向，没有反向的散射累加。
