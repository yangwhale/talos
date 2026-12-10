[talos](../../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练](../README.md) ｜ 配置

# 配置

| 文件 | 是什么 |
|---|---|
| [`baseline.args`](baseline.args) | 起点：实现原样，只给形状与数据（作业 `qw38-b0`） |
| [`best.args`](best.args) | 推荐配置的 MaxText 覆盖（逐位或已过轻检查的项） |
| [`best.libtpu`](best.libtpu) | 推荐配置的 libtpu 环境（只有频率档一项） |
| [`best-4096.args`](best-4096.args) | 新口径（序列 4096）推荐配置：单分片 + P12–P15 + 词表切块，每 device 4 行；64 片可放到 6 行（`per_device_batch_size=6`，有效 MFU 10.40%，4096 × 7 编不过），代码 `18321f2c` 及以后（含 Tokamax GDN 内核与移位卷积） |
| （libtpu） | 新口径用开关组 L6（L3 的 13 项 + SparseCore all-reduce 卸载最小字节门槛降到 1 KiB + 关掉 all-reduce-scatter 融合），逐项说法与取值见 [log 第 6 批](../log.md)；开关原文不随公开版发布 |
| [`memory.args`](memory.args) | 省显存的附加项（不改速度或略慢），显存紧时叠在 `best.args` 上 |

代码：yangwhale/maxtext 分支 `qwen38-flash-next-ple`（推荐配置要 `956c2008` 及以后）。

## 怎么跑

1. 在 CPU 上为 tpu7x-128 离线编译（`train_compile`，`compile_topology=tpu7x-128 compile_topology_num_slices=1 compiled_trainstep_file=<产物>`，其余覆盖与上卡完全相同），看编译日志里的峰值显存。
2. 上卡时 `python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml <覆盖> compiled_trainstep_file=<产物>`，`LIBTPU_INIT_ARGS` 与离线编译时一致。

镜像：jax 0.12.1、jaxlib 0.12.1、libtpu 0.0.53.1、flax 0.12.12、tokamax 0.0.17、transformers 5.23（跑 HF 对拍测试另装 CPU 版 torch）。

## libtpu 开关组

第 1、2 批试过的「开关组」是 16 个 libtpu 开关（调度器、SparseCore 上的 reduce-scatter / all-to-all 卸载、异步集合通信并发数、scoped VMEM 上限等），是一组常见的 MoE 训练调优开关。在本模型上它每次都不如只开频率档（[LEDGER](../LEDGER.md) B3），所以推荐配置只保留频率档。具体开关名不在这里列出，需要时按「做什么」重新挑选。
