# 参与 talos

问题与建议在本仓库开 issue。

## 规矩

- **每个数写清口径**：步时取哪个窗口的中位数、MFU 的分子分母、显存读哪个数。MFU 口径见 [`docs/methodology/mfu.md`](docs/methodology/mfu.md)。
- **数字要有来源**：作业名、代码提交、覆盖参数。推出来的写「推断」并给推导；查不到的写「未确认」。
- **比较要同口径**：同一份数据、同样的步数、同样的窗口；改了口径的格单独标出。
- **数值类别写清**：逐位 / 改求和顺序 / 改舍入 / 修 bug，以及怎么判的。
- **不进仓库**：密钥、集群设置、真实桶名、内部链接、模型权重与原始日志（见 [`SECURITY.md`](SECURITY.md)）。

## 开发

```bash
pip install -e '.[dev]'   # pytest、pyyaml、ruff
make check                # ruff + 文档检查（断链、节引用、仓库卫生），只要 CPU
```
