"""折叠大表处理（detect / split / merge / pipeline）。"""

from .detect import FoldDetection, detect_folded_table, is_folded_table
from .merge import merge_table_html_2d_folded
from .pipeline import (
    WIRE_INSTRUCTIONS,
    analyze_folded_tables,
    ensure_table_grids,
    route_table_split_strategy,
    run_folded_merge,
    run_folded_pipeline,
    run_folded_split,
)
from .split import split_folded_table

# import register 触发 SPLIT/MERGE 注册（可选，显式 import strategy.folded.register 亦可）
from . import register as _register  # noqa: F401

__all__ = [
    "FoldDetection",
    "WIRE_INSTRUCTIONS",
    "analyze_folded_tables",
    "detect_folded_table",
    "ensure_table_grids",
    "is_folded_table",
    "merge_table_html_2d_folded",
    "route_table_split_strategy",
    "run_folded_merge",
    "run_folded_pipeline",
    "run_folded_split",
    "split_folded_table",
]
