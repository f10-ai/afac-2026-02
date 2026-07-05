"""折叠表策略注册（import 副作用，无需改现有 registry 文件）。"""

from __future__ import annotations

from ..core.registry import MERGE, SPLIT

# 装饰器在子模块 import 时执行 @SPLIT.register / @MERGE.register
from . import merge as _merge  # noqa: F401
from . import split as _split  # noqa: F401

SPLIT_KEYS = ("folded_table_split",)
MERGE_KEYS = ("table_html_2d_folded",)


def registered() -> dict[str, list[str]]:
    """返回已成功注册的策略名。"""
    return {
        "split": [k for k in SPLIT_KEYS if k in SPLIT],
        "merge": [k for k in MERGE_KEYS if k in MERGE],
    }
