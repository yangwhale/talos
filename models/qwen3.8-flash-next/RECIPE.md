[talos](../../README.md) › [Qwen3.8-Flash-Next 冻结 PLE 预训练 · v7x 64 片](README.md) ｜ 复现

# 复现

## 1. 代码与镜像

- 代码：yangwhale/maxtext 分支 `qwen38-flash-next-ple`。打包上卡时只需要 `src/maxtext`（`git archive <提交> src/maxtext`），放到镜像里 `PYTHONPATH` 指向的位置。
- 镜像：jax 0.12.1、jaxlib 0.12.1、libtpu 0.0.53.1、flax 0.12.12、optax 0.2.9、qwix 0.1.10、tokamax 0.0.17、grain 0.2.19、transformers 5.23。上游 requirements 写 tokamax ≥ 0.0.18，0.0.17 上本模型的 gmm v2 路径能编能跑。
- 跑 HF 对拍测试另装 CPU 版 torch：`pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install pytest`，然后
  `JAX_PLATFORMS=cpu PYTHONPATH=src python3 -m pytest tests/unit/m3/qwen3_8_flash_next/`（XLA 的「强制主机设备数」开关设成 4，模拟 4 个 CPU 设备）。

## 2. 数据与分词器

- FineWeb-Edu 样本：`HuggingFaceFW/fineweb-edu` 的 `sample/10BT/000_00000.parquet`（约 2.1 GB，72.6 万篇），只取 `text` 列，按行均分成 32 个 parquet。
- 分词器：`Qwen/Qwen3.8-Flash-Next` 的 `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`。注意它的 `eos_token` 是 `<|im_end|>`（248046），而 PLE 的 n-gram 只在 248044 处重置；打包数据必须带 P2。
- 每台主机作业开始时把 parquet 与分词器拷到本地盘（`/tmp/data`、`/tmp/tok`）。

## 3. 离线编译（CPU，不占卡）

```bash
JAX_PLATFORMS=cpu ALLOW_MULTIPLE_LIBTPU_LOAD=1 TPU_SKIP_MDS_QUERY=1 \
LIBTPU_INIT_ARGS="<与上卡相同>" PYTHONPATH=src \
python3 -m maxtext.trainers.pre_train.train_compile src/maxtext/configs/base.yml \
  compile_topology=tpu7x-128 compile_topology_num_slices=1 compiled_trainstep_file=train_step.pickle \
  dataset_type=synthetic enable_goodput_recording=false monitor_goodput=false \
  $(cat configs/best.args | grep -v -E '^(dataset_type|grain_|tokenizer_|enable_data_shuffling)')
```

满尺寸一次约 6–10 分钟、宿主内存约 30 GB；看日志末尾 `Peak memory`。离线编译用合成数据，形状和上卡相同即可。

## 4. 上卡

16 台主机（4x4x4），每台：

```bash
export PYTHONPATH=<src> LIBTPU_INIT_ARGS="<与离线编译相同>"
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  $(cat configs/best.args) run_name=<名字> base_output_directory=/tmp/out \
  log_period=1 enable_goodput_recording=false monitor_goodput=false metrics_file=/tmp/metrics.jsonl \
  compiled_trainstep_file=train_step.pickle
```

- **profile**：加 `profiler=xplane skip_first_n_steps_for_profiler=17 profiler_steps=1`。xplane 只写在 **JAX 进程 0** 那台主机上（不一定是编号 0 的 pod），作业结束前去每台主机的 `/tmp/out/<名字>/tensorboard/plugins/profile/` 找。满尺寸一步的 xplane 约 200 MB，收集要停顿约 1 分钟。
- **读数**：每步一行 `completed step: N, seconds: …`；步时取第 5–15 步中位数。`metrics_file` 里有全精度的 `learning/lm_loss` 等，比较两格的数值用它。

## 5. 冻结核对

作业里用一个薄包装（`train_utils.setup_train_loop` 返回后、`train_loop` 返回后各算一次），对 PLE 表和词嵌入各算 `sum`、`|·|` 之和与按位置加权的位模式和：PLE 表首尾三个数完全相同、词嵌入变化，即表在卡上逐位没动。
