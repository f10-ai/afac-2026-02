"""文档结构分析：基于 CV 投影的 hybrid_cv baseline。"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.base import Element, GridSpec
from ..core.context import RunContext
from ..core.registry import STRUCTURE
from ..core.trick import register_trick


def _projection_blocks(arr: np.ndarray, axis: int, threshold_ratio: float = 0.02) -> list[tuple[int, int]]:
    """沿 axis 投影找内容块区间。"""
    proj = arr.mean(axis=axis)
    if proj.max() == 0:
        return [(0, arr.shape[1 - axis])]
    thresh = proj.max() * threshold_ratio
    blocks: list[tuple[int, int]] = []
    in_block, start = False, 0
    for i, v in enumerate(proj):
        if v > thresh and not in_block:
            in_block, start = True, i
        elif v <= thresh and in_block:
            in_block = False
            blocks.append((start, i))
    if in_block:
        blocks.append((start, len(proj)))
    return blocks or [(0, len(proj))]


def _detect_table_like(region: np.ndarray) -> bool:
    """启发式：水平+垂直投影均有多个峰则视为表格。"""
    h_proj = region.mean(axis=1)
    v_proj = region.mean(axis=0)
    h_peaks = np.sum(np.diff((h_proj > h_proj.max() * 0.3).astype(int)) != 0)
    v_peaks = np.sum(np.diff((v_proj > v_proj.max() * 0.3).astype(int)) != 0)
    return h_peaks >= 4 and v_peaks >= 4


@STRUCTURE.register("hybrid_cv")
def structure_hybrid_cv(ctx: RunContext, elements: list[Element]) -> list[Element]:
    """CV 投影 baseline：按行块切分，表格启发式检测。"""
    img = ctx.img.convert("L")
    arr = np.array(img)
    inv = 255 - arr
    h, w = arr.shape

    row_blocks = _projection_blocks(inv, axis=1)
    result: list[Element] = []

    for y0, y1 in row_blocks:
        if y1 - y0 < 10:
            continue
        region = inv[y0:y1, :]
        col_blocks = _projection_blocks(region, axis=0)
        if len(col_blocks) == 1:
            x0, x1 = col_blocks[0]
            kind = "table" if _detect_table_like(region) else "text"
            grid = GridSpec(rows=3, cols=3) if kind == "table" else None
            result.append(
                Element(
                    kind=kind,
                    bbox=(x0, y0, x1, y1),
                    content="",
                    confidence=0.6,
                    grid=grid,
                )
            )
        else:
            for x0, x1 in col_blocks:
                if x1 - x0 < 10:
                    continue
                sub = region[:, x0:x1]
                kind = "table" if _detect_table_like(sub) else "text"
                grid = GridSpec(rows=2, cols=2) if kind == "table" else None
                result.append(
                    Element(
                        kind=kind,
                        bbox=(x0, y0, x1, y1),
                        content="",
                        confidence=0.5,
                        grid=grid,
                    )
                )

    if not result:
        result.append(Element(kind="text", bbox=(0, 0, w, h), content="", confidence=0.3))

    return result


@register_trick("structure", "post", "filter_small")
def trick_filter_small(elements: list[Element], ctx: RunContext, params: dict) -> list[Element]:
    """过滤过小元素。"""
    min_area = int(params.get("min_area", 100))
    return [e for e in elements if (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]) >= min_area]


@register_trick("structure", "post", "merge_overlap")
def trick_merge_overlap(elements: list[Element], ctx: RunContext, params: dict) -> list[Element]:
    """占位：重叠框合并（当前透传）。"""
    return elements


@register_trick("structure", "post", "expand_bbox")
def trick_expand_bbox(elements: list[Element], ctx: RunContext, params: dict) -> list[Element]:
    """占位：扩展 bbox（当前透传）。"""
    return elements
