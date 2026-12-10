[talos](../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练 · v7x 64 片](README.md) ｜ 实验记录

# Qwen3.8-Flash-Next 冻结 PLE 预训练 · v7x 64 片 · 实验记录

按批次追加，旧条目不改；发现旧条目错了，追加更正并写明原因。时间一律香港时间（HKT）。

对象：基于上游 MaxText 的 Qwen3.8-Flash-Next 冻结 PLE 预训练实现（上游 main 之上一个提交，下文称「实现原样」）；我们的修改是在它上面叠的补丁，编号 P1、P2……，见 [REPORT.md](REPORT.md#15-补丁清单)。口径见 [README 的口径一节](README.md#口径)。

## 批次目录

| 批次 | 时间 | 一句话 |
|---|---|---|
| [第 0 批](#2026-12-09-第-0-批读代码cpu-小模型核对冻结与打包边界) | 12-09 22:20–23:00 | 读代码；CPU 小模型上查出「冻结」没冻住（权重衰减照样改表）和打包时 n-gram 跨文档两个问题，补丁 P1、P2 |
| [第 1 批](#2026-12-09-第-1-批64-片跑通起点读数第一轮单变量) | 12-09 22:36–23:50 | 64 片跑通，起点 8.938 s / 3.75%；PLE 路由查表 −14.4%；频率档 −3.2%（逐位） |
| [第 2 批](#2026-12-10-第-2-批在路由查表上继续专家权重的通信专家并行ple-移出扫描第一份-profile) | 12-10 00:00–00:45 | 第一份 profile；专家权重在 shard_map 内收（+10%）、专家并行（+44%）没成 |
| [第 3 批](#2026-12-10-第-3-批专家权重的重排p7p8频率档与-gdn-精度叠上去显存选项) | 12-10 00:45–02:00 | gate_up 存 3D −5.7%；专家维 FSDP 显存 −18 GiB；当前最好 6.817 s / 4.91% |
| [口径切换](#2026-12-10-0310-起口径切换序列-4096每-device-批量按显存往上加) | 12-10 03:10 | 序列 4096、每 device 多行；目标有效 MFU 25% |
| [第 4 批](#2026-12-10-第-4-批新口径的离线编译显存能放几行与两个新开关) | 12-10 03:10– | 新口径离线编译（最多 5 行）；`hc_fused`、`gdn_kernel=pallas`、`scan_cycle_unroll` |
| [第 5 批](#2026-12-10-第-5-批32-片上的新开关对照64-片排不上卡时的替代) | 12-10 05:53–06:15 | 32 片对照：Gated Residual 改写 −3.6%；GDN Pallas 核慢 12%；卡上核对冻结 |

---

## 2026-12-09 第 0 批：读代码，CPU 小模型核对冻结与打包边界

### 实现补了什么

实现原样比上游 main 多一个提交，改了 12 个文件（+809 / −57），作用是让 m3 目录下的 Qwen3.8-Flash-Next 能走上游的 `trainers/pre_train/train.py` 训练：

| 部分 | 文件 | 做了什么 |
|---|---|---|
| 损失桥 | `m3/train/pre_train_bridge.py`（新） | `train.py` 的 `loss_fn` 遇到 m3 模型时，按注册表找到模型族自己的 `compute_total_loss`，把结果翻成 `train.py` 要的 `(loss, aux)`；MoE 负载均衡、MTP 损失、z-loss、梯度累积的按 token 求和都接上 |
| 词表切块交叉熵 | `m3/train/pre_train_tiled_ce.py`（新）、`utils/vocabulary_tiling.py` | `num_vocab_tiling > 1` 时主损失按词表块算，不物化整份 248320 宽的 logits；标签从 one-hot 改成整数下标（`take_along_axis`），不再生成词表宽的 one-hot |
| 打包边界 | `m3/models/qwen3_8_flash_next/gdn_boundary.py`（新）、模型文件 | GDN 的分块与逐步两条路径、GDN 的因果卷积、PLE 的空洞短卷积都按 `segment_ids` 在文档边界清状态 |
| 冻结 PLE | 模型文件 | n-gram 表查表时套 `stop_gradient` |
| 其他 | `metric_logger.py`、`qwen3_8_config.py`、配置 yml | 加 `perf/mfu` 指标（读 `mfu_peak_tflops_per_device`，但没有加这个配置项，见下）；QSA 默认核改成 `flash` |

### 对照 HF 参考实现的结构

HF 侧是 transformers 的 `qwen4_exp`（模型卡写：125B 激活 6B，另有 51B n-gram 嵌入、4B MTP；48 层 = 12 ×（3 层 Gated DeltaNet + 1 层 QSA），每层后接 512 选 10 的 MoE 加 1 个共享专家；4 路 Gated Residual；n-gram 嵌入只在第 2 层）。MaxText m3 侧逐项都有对应实现。上游自带的 HF 逐项对拍测试（`tests/unit/m3/qwen3_8_flash_next/` 里标 `requires internal transformers qwen4_exp` 的那批）在实现作者的环境里是跳过的（提交说明里 27 个 skipped）；我们在带 torch 和 transformers 5.23（含 `qwen4_exp`）的镜像里把它们跑了，结果见下文「HF 对拍」。

### 发现一：「冻结」的 PLE 表其实每步都在变（P1 修）

- **现象**：CPU 上 4 个假设备跑小模型（`qwen3.8-flash-next-mini`，学习率 1e-3，其余默认），第 0 步与第 5 步的检查点对比：n-gram 表 `decoder/ple/ple_embedding/ngram_embedding/embedding` **不逐位相同**，相对变化 2.3e-4；优化器给它分配了 `mu`、`nu`（全为零）。
- **原因**：`stop_gradient` 只让梯度为零。表仍是普通 `nnx.Param`，AdamW 的解耦权重衰减（默认 `adam_weight_decay=0.1`）照样每步把它乘 `(1 − lr·wd)`；优化器也照样为它建两份 fp32 动量。满尺寸时这两份动量约 51.2B × 8 B ≈ 410 GB，128 个 device 每个约 3.2 GB，全是零。
- **修法（P1）**：新配置项 `ple_freeze_table`（默认开）。开着时表以上游已有的 `UntrainableParam` 存：上游 `optimizers.freeze_params` 对它用 `set_to_zero`（不更新、不衰减、不建状态），它的 `get_value` 自带 `stop_gradient`。冻结的表按计算精度（bf16）存：查表本来就要转成 bf16，从 bf16 检查点加载的表读出来逐位相同，表本身也小一半。
- **验证**：同一小模型重跑，第 0 步与第 5 步之间表逐位不变，优化器里没有它的动量，其余权重照常更新。满尺寸离线编译（tpu7x-128，每 device 8192 token）：训练状态每 device 15.74 → 12.02 GiB，XLA 报的峰值 87.08 → 83.36 GiB（−3.72 GiB）。

### 发现二：QSA 的索引器没有训练信号（未修，记为缺口）

同一组检查点里，三份索引器参数（`indexer/index_qk_proj/kernel`、两个 RMSNorm 的 scale，主干和 MTP 层各一套）的 Adam 一阶动量全为零，即梯度恒为零。原因：HF 的索引器用 top-k 选块，选出的下标不可导，主损失传不到它；HF 侧只有推理代码，没有索引器自己的损失，实现原样的损失桥也写明「m3 没有索引器 KL」。后果：从头预训练或继续预训练时，序列长于 2048（QSA 的 token 预算）的层用的是随机初始化或从检查点读来、不再更新、还会被权重衰减慢慢缩小的索引器。修法需要定训练目标（例如 DeepSeek V3.2 那样对稠密注意力分布做 KL 蒸馏，或先稠密预热），属于建模决策，留给原作者，见 [REPORT 缺口清单](REPORT.md#16-缺口清单建议给实现作者)。

### 发现三：打包时 n-gram 上下文跨文档（P2 修）

- **现象**：自写的打包一致性检查（[`cases/01-packing-consistency.md`](cases/01-packing-consistency.md)）：小模型 fp32、稠密 QSA，把两篇文档拼在一行、带 `segment_ids` 前向，和每篇单独前向比 logits。前一篇以 PLE 的 EOS（248044 在小模型里对应 127）结尾时两边一致（最大差 4.4e-6）；**不以它结尾时，第二篇每个位置都不一致，最大差 1.77**。
- **原因**：n-gram 哈希只在遇到 `ple_eos_token_id`（248044，`<|endoftext|>`）时重置上下文，不看 `segment_ids`。而 MaxText 打包时给每篇文档补的是分词器的 eos：Qwen3.8 分词器的 `eos_token` 是 `<|im_end|>`（248046）。所以真实预训练数据打包后，每篇文档开头的二元、三元组都混进了上一篇的末尾 token；PLE 的输出再经短卷积和 GDN 的递推带到整篇文档。HF 侧对打包序列用 `seq_idx` 在边界重置，实现原样没有对应。
- **修法（P2）**：`compute_ngram_ids` 接收 `segment_ids`，在新文档开始处重置上下文（与 HF 的 `seq_idx` 写法同义）。不打包、或每篇都以 248044 结尾时与原来逐位相同。
- **验证**：同一检查，两种结尾下第二篇都和单独前向一致（最大差 4.4e-6）。实现原样新加的 GDN、卷积边界逻辑在这项检查里是对的。

### 其他小问题

- `metric_logger.py` 读 `mfu_peak_tflops_per_device`，但配置里没有这个字段，命令行给它会直接报错退出（我们第一次上卡就是这样退的，作业 `qw38-b0` 第一次提交），不给则 `perf/mfu` 永远不出。本记录的 MFU 一律按口径节自己算。
- 数据读失败时 `train.py` 只打一行「Training stopped」然后以退出码 0 结束，作业看起来是成功的；判断一次运行是否有效要看完成的步数。

---

## 2026-12-09 第 1 批：64 片跑通，起点读数，第一轮单变量

### 形状与口径

- v7x 4x4x4（64 芯、128 个 JAX device），每 device 每步 1 行 × 8192 token（`per_device_batch_size=1 max_target_length=8192`），全局每步 128 行、约 1.05M token，梯度累积 1。
- 数据：公开的 FineWeb-Edu 样本（`HuggingFaceFW/fineweb-edu` 的 `sample/10BT/000_00000.parquet`，拆成 32 个 parquet），MaxText grain 读 parquet、Qwen3.8 分词器在线分词、打包（默认 `packing=true`）。每步非填充 token 约占 97%。
- 权重随机初始化（只验证训练机制与性能，不加载 HF 权重；冻结 PLE 的语义用「表逐位不变」核对，与表的初值无关）。
- 并行：默认 `ici_fsdp_parallelism=-1`（FSDP 128），专家并行 1；重算 `remat_policy=full`（默认）；学习率等超参全用 MaxText 默认值（3e-5，AdamW，权重衰减 0.1）。
- 上卡前在 CPU 上为 tpu7x-128 离线编译（`train_compile` + `compiled_trainstep_file`），上卡直接加载。
- 读数：20 步，步时取第 5–15 步中位数；MFU（MaxText 口径）= MaxText 打印的每 device TFLOP/s ÷ 1155；每 device 每步 386.91 TFLOP（MaxText 公式，其中注意力 5.16%）。有效 MFU ≈ MaxText 口径 × 非填充比例（0.970），推导见 [README 口径](README.md#口径)。

### 读数

| 作业 | 代码 | 改了什么（相对上一行的基线） | 步时 | MFU（MaxText） | 损失与基线的最大差（20 步） | 数值类别 |
|---|---|---|---|---|---|---|
| `qw38-b0` | 实现原样 | 起点 | 8.938 s | 3.75% | — | — |
| `qw38-f2` / `qw38-f2p` | + P1 P2 | 冻结修复、打包边界修复 | 8.939 / 8.928 s | 3.75% | 两次重跑逐位相同；对 `qw38-b0` 3.2e-3（P1 让随机初始化的表按 bf16 生成，初值不同） | 改语义（修 bug） |
| `qw38-f2ep8` | + P1 P2 | 专家并行 8（FSDP 16） | 12.309 s（第 3 步 10.26 s，随训练越来越慢） | 2.72% | 1.4e-3 | 改求和顺序 |
| `qw38-f2vt4` | + P1 P2 | `num_vocab_tiling=4` | 9.022 s（+1.0%） | 3.71% | 4.4e-4 | 改求和顺序 |
| `qw38-f2dvfs` | + P1 P2 | TensorCore 最高频率档（libtpu 电源档开关） | 8.639 s（−3.2%） | 3.88% | 0（逐位） | 逐位 |
| `qw38-f2lia` | + P1 P2 | 一组 libtpu 调度与 SparseCore 集合通信开关（含上一行的频率档，清单见 [configs/README](configs/README.md#libtpu-开关组)） | 8.809 s（−1.3%） | 3.80% | 5.1e-4 | 改求和顺序 |
| `qw38-ggh` | + P1 P2 + `8cc9802e` | GDN 分块矩阵乘精度 `high`（3 遍 bf16） | 8.740 s（−2.1%） | 3.83% | 2.2e-3 | 改舍入 |
| `qw38-ggd` | 同上 | GDN 分块矩阵乘精度 `default`（1 遍 bf16） | 8.584 s（−3.9%） | 3.90% | 3.1e-3 | 改舍入 |
| `qw38-r1` | + P1 P2 + `0e51935f` | PLE 表路由查表（`ple_routed_lookup=true`，见下） | **7.644 s（−14.4%）** | 4.38% | 9.4e-4 | 查表本身逐位；整步改求和顺序 |

显存（离线编译报的峰值，每 device）：实现原样 87.08 GiB；+P1 83.36 GiB；专家并行 8 为 61.25 GiB、16 为 69.66 GiB、4 为 74.50 GiB、32 为 68.26 GiB；`num_vocab_tiling=4` 79.35 GiB；libtpu 开关组 74.75 GiB；路由查表 83.36 GiB（大缓冲不在峰值处）。

损失：所有作业第 0 步 13.81，第 19 步 11.31（MaxText 总损失；主损失 12.54 → 10.18），无 NaN、无 OOM。

### 解读

- **起点 3.75% 非常低**。离线编译出的 HLO 里按集合通信的结果大小排（[`tools/coll.py`](cases/tools/coll.py)，循环体只算一次），前几十名全是 MoE 专家权重：每层 gate_up（bf16 [512, 2560, 2, 640]，3.2 GB）与 down（1.6 GB）前向各 all-gather 一次、重算再一次，反向的梯度是**整份 all-reduce** 而不是 reduce-scatter。原因见[案例 03](cases/03-expert-weight-all-reduce.md)。
- **专家并行 8 更慢**：省掉了权重 all-gather，但每步越跑越慢（10.3 → 13.4 s），负载随训练变偏时按专家分到设备上的计算不均衡，加上 ragged all-to-all；在拿到 profile 前不再投入。
- **GDN 精度不是大头**：把分块矩阵乘从 6 遍降到 1 遍只快 3.9%。
- **PLE 查表是第一个确定的大头**：见[案例 02](cases/02-ple-lookup.md)。实现把 n-gram 下标先复制到每个 device，表按行切在 128 个 device 上，分区器的做法是每个 device 为整个全局批查一遍本地行（[128, 8192, 16, 160] bf16，5.4 GB），再 reduce-scatter 成按批切；重算再来一遍。路由查表（P3）把这一步换成两次小 all-to-all。
- **profile 没取到**：MaxText 自带的 profiler 与 `jax.collect_profile` 在满尺寸作业上都没有产出（后者报「No trace event was collected」），同一镜像、同一代码在 1 台主机的小模型上能正常产出 xplane（作业 `qw38-ptest`、`qw38-ptest2`，后者也是加载离线编译产物）。原因待查，本批的定位都来自离线编译的 HLO。

---

## 2026-12-10 第 2 批：在路由查表上继续——专家权重的通信、专家并行、PLE 移出扫描；第一份 profile

基线 `qw38-r1`（P1–P3，7.644 s）。口径同第 1 批。

### 读数

| 作业 | 代码 | 相对 `qw38-r1` 改了什么 | 步时 | MFU（MaxText） | 损失最大差（对 `qw38-r1`，20 步） | 数值类别 | 离线峰值 |
|---|---|---|---|---|---|---|---|
| `qw38-r1dvfs` | `0e51935f` | TensorCore 最高频率档 | **7.338 s（−4.0%）** | 4.57% | 0 | 逐位 | 83.36 GiB |
| `qw38-r1lia` | `0e51935f` | libtpu 开关组（含频率档） | 7.491 s（−2.0%） | 4.47% | 1.1e-3 | 改求和顺序 | 74.75 GiB |
| `qw38-r1ep8` | `0e51935f` | 专家并行 8 | 11.012 s（+44%） | 3.04% | 1.1e-3 | 改求和顺序 | 61.25 GiB |
| `qw38-m1` | `46787991` | 专家权重带 FSDP 切分进 shard_map（P4，[案例 03](cases/03-expert-weight-all-reduce.md)） | 8.416 s（**+10.1%**） | 3.98% | 7.2e-4 | 改求和顺序 | 74.80 GiB |
| `qw38-m1ep8` / `qw38-m1ep4` | `46787991` | P4 + 专家并行 8 / 4 | 11.041 / 11.017 s | 3.03% / 3.04% | 1.3e-3 / 8.5e-4 | 改求和顺序 | 70.07 / 73.98 GiB |
| `qw38-p1` | `071d022d` | P4 + PLE 所在循环移出扫描（P5） | 8.423 s（对 `qw38-m1` +0.1%） | 3.98% | 1.1e-3 | 改求和顺序 | 72.96 GiB |
| `qw38-p1r` | `071d022d` | P5（不开 P4） | 7.603 s（−0.5%） | 4.41% | 1.1e-3 | 改求和顺序 | 76.77 GiB |

### 第一份 profile（`qw38-p1r`，第 17 步，TPU 0）

满尺寸作业的 profile 一直取不到，原因查清：xplane 只写在 **JAX 进程 0** 所在的 pod 上，而进程 0 不一定是编号 0 的 pod（这次是第 15 号），我们只看了 0 号 pod；pod 又没有写桶的权限。改成作业结束前在 16 个 pod 里找 xplane、用 `kubectl cp` 取回。

一步 7571 ms，TensorCore 空闲只有 11 ms，SparseCore 上集合通信的并集 2253 ms（all-gather 1087、all-reduce 1002、reduce-scatter 165）。TensorCore 上的时间按模块（前向、重算、反向合计）：

| 模块 | ms / 步 | 主要内容 |
|---|---:|---|
| 路由专家（各层 mlp/experts 与 gmm 核） | 约 3100 | **专家权重的重排约 1370**（收齐后的 gate_up 从 4D 重排成 gmm 要的 3D、down 换排布、tgmm 出来的梯度再排回 4D，每次整份 3.2 / 1.6 GB）；TC 等 SparseCore 上的 all-gather 约 670；gmm / tgmm 本身约 545 |
| GDN 线性注意力 | 1719 | 分块的 FP32 矩阵乘（反向 616、前向 227）、因果卷积、逐元素 |
| QSA 注意力 | 679 | **索引器前向 335**（其中 `take_along_axis` 的 gather 263）；块稀疏 flash 265 |
| Gated Residual（4 路残差） | 872 | FP32 的范数与混合，逐元素 |
| TC 上的 all-reduce | 319 | |
| PLE | 92 | 路由查表之后已经很小 |

### 解读

- **P4 让显存 −8.6 GiB，但慢了 10%**。编译产物里专家梯度确实从 all-reduce 变成了 reduce-scatter，all-gather 也仍是异步的；没有 P4 那份的 profile 对照，慢在哪还没拆。只作为省显存的选项保留，不进推荐配置。
- **专家并行在 m3 现在的 MoE 路径上不合算**：EP 4、8 都在 11 s 左右，与是否开 P4 无关。编译产物里每层有一批 ragged all-to-all（静态合计约 40 GB 的缓冲，按 2 倍接收缓冲分配），负载随训练变偏时还要多轮。要用专家并行，得先换派发路径（例如按 token 在专家环上做 all-gather / reduce-scatter 的环形派发），这超出今晚的范围。
- **P5 没有收益**（−0.5%，在噪声内）：profile 里暴露的通信主要是专家权重的 all-gather 等待，不是被扫描体里 PLE 的条件分支挡住。P5 保留为可选（省显存）。
- **下一刀**：profile 里最大的一块是专家权重的重排（约 1.37 s），其次是 QSA 索引器的 gather（263 ms）。

---

## 2026-12-10 第 3 批：专家权重的重排（P7、P8）、频率档与 GDN 精度叠上去、显存选项

基线 `qw38-p1r`（P1–P3 + P5，7.603 s）。口径同第 1 批。

### 读数

| 作业 | 代码 | 相对谁 | 改了什么 | 步时 | 收益 | MFU | 损失差（对「相对谁」） | 数值类别 | 离线峰值 |
|---|---|---|---|---|---|---|---|---|---|
| `qw38-qr` | `4a0f5816` | `qw38-p1r` | QSA 索引器 reshape 掩码 | 7.605 s | 0 | 4.41% | 0 | 逐位 | 76.77 GiB |
| `qw38-g3` | `4a0f5816` | `qw38-p1r` | gate_up 存 3D（P7） | 7.170 / 7.181 s（同作业被抢占后重跑了一遍） | **−5.7%** | 4.66% | 7.2e-4 | CPU 逐位，卡上改求和顺序 | 76.76 GiB |
| `qw38-g4` | `956c2008` | `qw38-g3` | 专家权重 FSDP 切专家维（P8） | 7.149 s | −0.3% | 4.69% | 2.6e-3 | CPU 逐位，卡上改求和顺序 | **58.69 GiB** |
| `qw38-g4d` | `956c2008` | `qw38-g4` | TensorCore 最高频率档 | **6.878 s** | **−3.8%** | 4.87% | 0 | 逐位 | 58.69 GiB |
| `qw38-g4h` | `956c2008` | `qw38-g4` | GDN 分块矩阵乘 `high` | 6.942 s | −2.9% | 4.83% | 6.8e-4 | 改舍入（在尺子内） | 58.69 GiB |
| `qw38-g4c` | `956c2008` | `qw38-g4` | 自定义重算：存 q/k/v 投影、注意力输出、out_proj | 7.114 s | −0.5% | 4.71% | 3.2e-4 | 改求和顺序 | 64.56 GiB |
| `qw38-g4rs` | `956c2008` | `qw38-g4d` | + SparseCore reduce-scatter 两颗 SC、分层 | 6.817 s | −0.9% | 4.91% | 2.8e-4 | 改求和顺序 | 58.69 GiB |
| `qw38-g4lia` | `956c2008` | `qw38-g4` | libtpu 开关组 | 7.114 s | −0.5%（不如只开频率档） | 4.71% | 1.7e-3 | 改求和顺序 | 57.81 GiB |
| `qw38-t1` | `4459cf3a` | `qw38-r1` | `num_vocab_tiling=4` + MTP 切块（P6） | 7.714 s | +0.9% | 4.34% | 4.3e-4 | 改求和顺序 | 75.52 GiB（−7.8） |
| `qw38-b2t` | `4459cf3a` | `qw38-m1` | **改口径**：每 device 2 行（16384 token）+ P4 + 切块 | 13.016 s | 每 token −23% | 5.15% | — | — | 88.50 GiB |

### profile（`qw38-g4`，第 17 步，TPU 0）

一步 7135 ms，TensorCore 空闲 11 ms。和 `qw38-p1r` 比：data formatting 1772 → 629 ms（专家权重的重排拷贝没了，编译产物里 `bf16[512,…]` 的 reshape / copy 从 50 处到 0 处）；但 TensorCore 等集合通信从 1010 → 1773 ms，其中等 reduce-scatter 1065 ms、等 all-gather 704 ms。原因：专家梯度沿专家维切以后，梯度归约自然变成 reduce-scatter（之前是整份 all-reduce），SparseCore 上 reduce-scatter 每步 1515 ms，比原来的 all-reduce（1002 ms）还长，而且没被盖住。按模块：GDN 1690 ms、路由专家约 1500 ms（另 gmm / tgmm 核约 530 ms）、等 reduce-scatter 1065 ms、QSA 678 ms、Gated Residual 866 ms、PLE 92 ms。

### 解读

- 专家权重的两处排布问题去掉以后，**省下的约 1.1 s 计算被露出来的 reduce-scatter 吃掉了大半**，整步只从 7.60 到 7.15 s；显存则大降（76.8 → 58.7 GiB）。
- 打开 SparseCore reduce-scatter 的两个开关只快 0.9%：reduce-scatter 本身没快多少。怀疑等待来自层扫描的循环边界（一个循环体里发出的 reduce-scatter 要在这一轮结束前完成），在离线编译一个不扫描、48 层展开的版本验证（第 4 批）。
- 改口径的 `qw38-b2t`：每 device token 翻倍，步时只多 55%（8.416 → 13.016 s，同为 P4 底座），按「固定部分 + 随 token 线性部分」拆约为 3.8 s + 4.6 s / 8192 token（推断）：每步有约 3.8 s 和 token 数无关（权重收集、梯度归约、重排、优化器）。所以每 device token 越多越划算，这条留给定全局批的人参考，不进本口径的比较。
- GDN `high` 精度的损失差 6.8e-4 落在只换编译排布的那几格（3e-4 到 3e-3）之内，第一道轻检查算过；没有 GPU 或 float64 尺子，第二道没做。

---

## 2026-12-10 03:10 起：口径切换——序列 4096、每 device 批量按显存往上加

第 1–3 批的口径是每 device 每步 1 行 × 8192 token。第 3 批的改口径格（每 device 2 行）显示每步约有 3.8 s 与 token 数无关的固定开销（权重收集、梯度归约、优化器等），每 device token 越多越划算。项目负责人 03:07 定：本模型的主线改成**序列 4096（基模预训练最常用的长度），每 device 行数按显存往上加**，目标是把 MFU 推高，全局批随之变大可以接受；03:15 定目标为**有效 MFU 25%**。

- 第 1–3 批（8192 × 1）的读数保留，作历史起点，站表单列（[REPORT 第 3 节](REPORT.md)）。
- 从第 4 批起，新口径站表从实现原样在 4096 序列下的读数重新起算。
- 两种口径的关系：同样每 device 8192 token 时，4096 × 2 与 8192 × 1 的线性部分计算量相同，注意力（QSA 稀疏注意力、索引器）随序列长度变短而变少；MaxText 的 FLOP 公式按各自形状算，MFU 可以直接比，步时不能直接比。

## 2026-12-10 第 4 批：新口径的离线编译（显存能放几行）与两个新开关

### 新开关

| 编号 | 提交 | 配置 | 说明 |
|---|---|---|---|
| P10 | `0cbb8e37` | `scan_cycle_unroll` | 层扫描按 N 个循环展开：一个循环体放两个 4 层循环，前一循环末尾发出的专家梯度 reduce-scatter 可以和后一循环重叠（`qw38-g4` 的 profile：每个反向循环末尾集中发出 5 个 reduce-scatter，露出约 80 ms） |
| P9 | `f11311da` | `hc_fused` | 四路 Gated Residual 改写（[案例 06](cases/06-gated-residual-fused.md)） |

### 离线编译峰值（tpu7x-128，每 device，上限 94.74 GiB）

| 产物 | 代码 | 序列 × 每 device 行数 | 配置 | 峰值 |
|---|---|---|---|---|
| `k0b2` | 实现原样 | 4096 × 2 | — | 81.42 GiB |
| `k5b2` | `0cbb8e37` | 4096 × 2 | P3 P5 P7 P8 + GDN high（下称「当前配置」） | 59.73 GiB |
| `k5b4` | `0cbb8e37` | 4096 × 4 | 当前配置 | 84.59 GiB |
| `k5b5t` | `0cbb8e37` | 4096 × 5 | 当前配置 + `num_vocab_tiling=4` + MTP 切块 | 88.35 GiB |
| `k5b6t` | `0cbb8e37` | 4096 × 6 | 同上 | 编不过（临时量 99.56 GiB） |
| `k5b6o` | `0cbb8e37` | 4096 × 6 | 同上 + 层输入卸载到主机（`remat_policy=custom decoder_layer_input=offload`） | 编不过（101.58 GiB） |
| `k5b8t` | `0cbb8e37` | 4096 × 8 | 当前配置 + 切块 8 | 编不过（109.13 GiB） |
| `k6b4` | `f11311da` | 4096 × 4 | 当前配置 + P9 | 82.46 GiB |
| `k6b5t` | `f11311da` | 4096 × 5 | 当前配置 + P9 + 切块 | 88.51 GiB |
| `g5u2` | `0cbb8e37` | 8192 × 1 | 当前配置 + P10（展开 2） | 82.94 GiB（不展开 58.69） |
| `g4u` | `956c2008` | 8192 × 1 | 不扫描（48 层全展开） | 编不过（XLA 内存空间分配报「alternate memory 里着色的缓冲太多」） |

实现原样在 4096 序列下最多放 2 行；当前配置能放 5 行（每 device 20480 token）。

## 2026-12-10 第 5 批：32 片上的新开关对照（64 片排不上卡时的替代）

64 片的作业在可抢占队列里连续两个多小时放不下，改用 32 片（2x4x4，64 个 device，FSDP 64）把三格打成一个作业（`qw38-s32`，05:53 准入）。32 片在这个集群上的子切片没有环绕链路，绝对步时比 64 片慢，只看同作业内的相对差。口径：序列 4096 × 每 device 2 行，其余同前；代码 `6933701d`；三格都开频率档。

| 格 | 相对上一格 | 步时 | 收益 | MFU（MaxText） | 损失最大差（20 步） | 离线峰值（tpu7x-64） |
|---|---|---|---|---|---|---|
| `s5b2` | 当前配置（P3 P5 P7 P8 + GDN high） | 11.345 s | — | 2.94% | — | 80.87 GiB |
| `s6b2` | + Gated Residual 改写（P9） | 10.940 s | **−3.6%** | 3.04% | 2.8e-3（对 `s5b2`） | 78.66 GiB |
| `s7b2` | + GDN Pallas 核（P11） | 12.232 s | **+11.8%**（变慢） | 2.72% | 2.3e-3（对 `s6b2`） | 75.67 GiB |

- **P9 有效**：−3.6%，损失差在尺子上沿；显存 −2.2 GiB。
- **P11 在卡上能跑、数值对，但比 XLA 编出来的纯 JAX 版慢 12%**。损失与 `s6b2` 的差（2.3e-3）和换编译排布的格同量级；与 `s5b2`（同样的 GDN 数学、不同的 Gated Residual 写法）只差 6.7e-4。慢的原因没来得及拆 profile（这一批的 xplane 拷回时中断）；按核的结构推断，前向每块每头约 12 个串行的 64 × 64 FP32 矩阵乘、一个网格步只处理一个块，MXU 利用率低。下一步：一个网格步处理多块、降低求逆精度、用 profile 看是前向还是反向慢。
- **冻结在卡上核对过**：三格都打印了 PLE 表（320,001,536 × 160，bf16）第 0 步前与第 19 步后的指纹，首尾的和、绝对值和、位模式哈希完全相同，同一时刻词嵌入的三个数都变了（[`results/frozen-check-v7x-32chip.txt`](results/frozen-check-v7x-32chip.txt)）。
