"""折叠大表 pipeline 编排：detect → route → split → merge。"""

from __future__ import annotations

from typing import Any

from PIL import Image

from ..core.base import ChunkPlan, Element
from ..core.context import RunContext
from ..core.registry import MERGE, SPLIT
from ..tools.table_grid import build_grid
from .detect import FoldDetection, detect_folded_table, is_folded_table
from .merge import merge_table_html_2d_folded
from .split import split_folded_table


def route_table_split_strategy(
    table: Element,
    image: Image.Image,
    params: dict[str, Any] | None = None,
) -> str:
    """返回 ``folded_table_split`` 或 ``blank_greedy_map_split``。"""
    return "folded_table_split" if is_folded_table(table, image, params) else "blank_greedy_map_split"


def analyze_folded_tables(
    elements: list[Element],
    image: Image.Image,
    params: dict[str, Any] | None = None,
) -> list[tuple[Element, FoldDetection]]:
    """批量检测，供调试/测试使用。"""
    out: list[tuple[Element, FoldDetection]] = []
    for el in elements:
        if el.kind != "table":
            continue
        out.append((el, detect_folded_table(el, image, params)))
    return out


def ensure_table_grids(
    ctx: RunContext,
    elements: list[Element],
) -> list[Element]:
    """为缺 grid 的 table 元素补建 GridSpec（不修改原列表外的对象）。"""
    struct_params = ctx.get_stage_params("structure")
    updated: list[Element] = []
    for el in elements:
        if el.kind != "table" or el.grid is not None:
            updated.append(el)
            continue
        x0, y0, x1, y1 = el.bbox
        crop = ctx.img.crop((x0, y0, x1, y1))
        grid = build_grid(
            crop,
            el.bbox,
            slanet_dir=str(struct_params.get("slanet_model_dir", "/data/fsz/SLANet_plus")),
            slanet_name=str(struct_params.get("slanet_model_name", "SLANet_plus")),
            device=str(struct_params.get("device", "cpu")),
            use_slanet=bool(struct_params.get("use_slanet", True)),
            borderless_slanet_full=bool(struct_params.get("borderless_slanet_full", False)),
            structure_cfg=struct_params,
        )
        updated.append(
            Element(
                kind=el.kind,
                bbox=el.bbox,
                content=el.content,
                confidence=el.confidence,
                grid=grid,
                meta=dict(el.meta),
            )
        )
    return updated


def run_folded_split(
    ctx: RunContext,
    elements: list[Element],
) -> ChunkPlan:
    """仅 split 阶段（需先 ``import strategy.folded.register`` 注册策略）。"""
    if "folded_table_split" not in SPLIT:
        import strategy.folded.register  # noqa: F401
    fn = SPLIT.get("folded_table_split")
    return fn(ctx, elements)


def run_folded_merge(ctx: RunContext, plan: ChunkPlan) -> str:
    """仅 merge 阶段。"""
    if "table_html_2d_folded" not in MERGE:
        import strategy.folded.register  # noqa: F401
    fn = MERGE.get("table_html_2d_folded")
    return fn(ctx, plan)


def run_folded_pipeline(
    ctx: RunContext,
    elements: list[Element],
    *,
    attach_grids: bool = True,
) -> tuple[ChunkPlan, str]:
    """detect → split → merge 一站式（VLM 需 tile md 已由外部写入）。"""
    import strategy.folded.register  # noqa: F401 — 注册 split/merge

    elems = ensure_table_grids(ctx, elements) if attach_grids else elements
    plan = run_folded_split(ctx, elems)
    text = run_folded_merge(ctx, plan)
    return plan, text


# ---------------------------------------------------------------------------
# 手动接线说明（无法改 pipeline.py / tools/__init__.py 时）
# ---------------------------------------------------------------------------
WIRE_INSTRUCTIONS = """
折叠表策略为纯增量模块，使用前需显式 import 以触发注册：

    import strategy.folded.register   # 或 import strategy.folded

然后在 config YAML 中设置：

    strategies:
      split: folded_table_split
      merge: table_html_2d_folded

或在代码中：

    from strategy.folded.pipeline import run_folded_pipeline
    plan, md = run_folded_pipeline(ctx, elements)

CLI 示例（在 strategy/run.py 同级执行前 import）：

    PYTHONPATH=. python -c "
    import strategy.folded.register
    from strategy.run import run_single
    ...
    "
"""
