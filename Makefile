# talos 的常用命令。全部只要 CPU；`make help` 列出目标。

PYTHON ?= python3
RUFF   ?= $(PYTHON) -m ruff
PYTEST ?= $(PYTHON) -m pytest

FMT_PATHS ?= tests

.PHONY: help dev test lint fmt docs-check check clean

help:            ## 列出目标
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-11s %s\n", $$1, $$2}'

dev:             ## 装开发依赖：pytest、pyyaml、ruff
	$(PYTHON) -m pip install -e '.[dev]'

test:            ## 文档检查：相对链接与锚点、节引用、仓库卫生
	$(PYTEST) tests

lint:            ## ruff check 全仓库 + tests 的格式检查
	$(RUFF) check .
	$(RUFF) format --check $(FMT_PATHS)

fmt:             ## 自动修
	$(RUFF) check --fix .
	$(RUFF) format $(FMT_PATHS)

docs-check: test ## 同 test

check: lint test ## 提 PR 前跑这一个

clean:           ## 删缓存
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
