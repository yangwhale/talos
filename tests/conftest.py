"""pytest 共用设置：tests/ 与 tools/ 各子目录进 sys.path。

- tests/：测试里 `from helpers import …`；
- tools/launch、tools/analysis、tools/data：工具是直接 python 跑的脚本，测试按模块名导入。

测试目录照工具的结构：tests/tools/test_<工具>.py；文档与仓库卫生在 tests/docs/。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tests", ROOT / "tools" / "launch", ROOT / "tools" / "analysis", ROOT / "tools" / "data"):
    sys.path.insert(0, str(p))
