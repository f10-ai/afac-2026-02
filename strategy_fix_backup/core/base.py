"""核心数据结构与阶段函数类型签名。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .context import RunContext

ElementKind = Literal["text", "table", "figure", "header", "footer", "unknown"]


@dataclass
class GridSpec:
    """表格网格规格（行列数 + 可选网格线/合并信息）。"""

    rows: int
    cols: int
    row_lines: list[int] = field(default_factory=list)
    col_lines: list[int] = field(default_factory=list)
    merges: list[tuple[int, int, int, int]] = field(default_factory=list)
    header_rows: list[int] = field(default_factory=list)
    label_cols: list[int] = field(default_factory=list)
    borderless_slanet: bool = False
    # Per-axis provenance from the grid-aware pipeline. ``axis_reliable`` flags
    # whether the axis lines are trustworthy enough to drive grid-aware split;
    # ``axis_source`` records cv|cv+proj|ppocr|ppocr+proj|projection|uniform|single;
    # ``axis_uniform`` is True when the axis fell back to a uniform/single grid.
    axis_reliable: dict = field(default_factory=lambda: {"row": False, "col": False})
    axis_source: dict = field(default_factory=lambda: {"row": "cv", "col": "cv"})
    axis_uniform: dict = field(default_factory=lambda: {"row": False, "col": False})


@dataclass
class Element:
    """文档版面元素。"""

    kind: ElementKind
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    content: str = ""
    confidence: float = 1.0
    grid: Optional[GridSpec] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tile:
    """切分后的图像块。"""

    tile_id: int
    bbox: tuple[int, int, int, int]
    image_path: Optional[str] = None
    elements: list[Element] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkPlan:
    """切分计划：一组 tile 及其元信息。"""

    tiles: list[Tile]
    canvas_size: tuple[int, int]  # width, height
    strategy: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


# 阶段函数类型（供 IDE / 文档参考）
PreprocessFn = Callable[["RunContext", Any], "RunContext"]
StructureFn = Callable[["RunContext", list[Element]], list[Element]]
SplitFn = Callable[["RunContext", list[Element]], ChunkPlan]
MergeFn = Callable[["RunContext", ChunkPlan], str]
FormatFn = Callable[["RunContext", str], str]
