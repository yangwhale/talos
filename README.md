# talos

TPU 训练性能调优的记录与工具。它回答一个问题：

> **同一个模型、同一份数据、同样的口径，一步还能快多少？快在哪、代价是什么？**

做法：先定口径与基线，全部程序离线编译先行，把一步拆开找瓶颈，每项改动单变量对照、写清数值类别（逐位 / 改求和顺序 / 改舍入 / 修 bug），一个问题写一篇案例。名字取自希腊神话里绕克里特岛一天跑三圈、不知疲倦的青铜巨人 Talos。

> 这是 talos 的公开版，由开发仓库同步生成，不带开发历史。许可：Apache License 2.0，见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。

## 目前公开的内容

**Qwen3.8-Flash-Next 冻结 PLE 预训练在 TPU v7x 64 片上的端到端优化记录**：[`models/qwen3.8-flash-next/`](models/qwen3.8-flash-next/README.md)。从上游 MaxText 的实现原样起步，先查清正确性（冻结语义、打包一致性），再一刀一刀调性能；看板、站表（REPORT）、台账（LEDGER）、实验记录（log）、案例、配置、复现配方都在这个目录里，读数以那里为准。

我们对 MaxText 的修改在公开分支 [`yangwhale/maxtext` · `qwen38-flash-next-ple`](https://github.com/yangwhale/maxtext/tree/qwen38-flash-next-ple)（保留上游实现的提交与作者署名，我们的补丁叠在上面）。

## 仓库地图

| 文件夹 | 放什么 |
|---|---|
| [`models/qwen3.8-flash-next/`](models/qwen3.8-flash-next/README.md) | Qwen3.8-Flash-Next 冻结 PLE 预训练：看板、REPORT、LEDGER、log、`cases/`、`configs/`、RECIPE |
| [`docs/methodology/mfu.md`](docs/methodology/mfu.md) | MFU 的两种口径（MaxText 口径、有效 MFU）怎么算 |
| `tests/` | 文档检查：断链与锚点、节引用、仓库卫生，只要 CPU |

## 上手

```bash
pip install -e '.[dev]'      # pytest、pyyaml、ruff
make check                   # lint + 文档检查，只要 CPU
```

上卡复现照 [`models/qwen3.8-flash-next/RECIPE.md`](models/qwen3.8-flash-next/RECIPE.md)。

## 其他

- 规矩：[`CONTRIBUTING.md`](CONTRIBUTING.md)。数据与安全：[`SECURITY.md`](SECURITY.md)。
- 相关仓库：[janus](https://github.com/yangwhale/janus)（GPU↔TPU 数值对齐）。
