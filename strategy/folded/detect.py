"""折叠大表检测：在表格 bbox 内寻找宽水平空白谷（折痕/分页缝）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..core.base import Element
from ..tools.table_grid import _row_whitespace_valleys

# 默认：谷宽 >= 30px 且距表缘 >= 5% 跨度，至少 2 条宽谷才视为折叠表
DEFAULT_MIN_VALLEY_WIDTH = 30
DEFAULT_MIN_VALLEY_COUNT = 2
DEFAULT_EDGE_MARGIN_RATIO = 0.05


@dataclass
class FoldDetection:
    """单表折叠检测结果。"""

    is_folded: bool
    cut_lines_abs: list[int]  # 绝对 y 坐标切线（不含首尾边界）
    valley_widths: list[int]
    reason: str = ""


def _table_row_projection(table_img: Image.Image) -> np.ndarray:
    """表格 crop 的行投影（水平空白谷 → 低值带）。"""
    arr = np.asarray(table_img.convert("L"))
    inv = 255 - arr
    return inv.mean(axis=1)


def _wide_valley_regions(
    proj: np.ndarray,
    *,
    min_width: int = DEFAULT_MIN_VALLEY_WIDTH,
    min_gap: int = 20,
    thresh_ratio: float = 0.25,
) -> list[tuple[int, int, int]]:
    """返回 [(center, start, width), ...] 宽空白谷区域。"""
    if len(proj) == 0:
        return []
    p = proj.astype(np.float32)
    kernel = max(3, min_gap // 4)
    if kernel % 2 == 0:
        kernel += 1
    if kernel > 1:
        p = cv2.boxFilter(p, ddepth=-1, ksize=(kernel, 1))
    lo = float(p.min())
    hi = float(p.max())
    if hi <= lo:
        return []
    thresh = lo + (hi - lo) * thresh_ratio

    regions: list[tuple[int, int, int]] = []
    in_valley = False
    start = 0
    for i, v in enumerate(p):
        if v <= thresh:
            if not in_valley:
                in_valley = True
                start = i
        else:
            if in_valley:
                end = i
                width = end - start
                if width >= min_width:
                    regions.append(((start + end) // 2, start, width))
                in_valley = False
    if in_valley:
        end = len(p)
        width = end - start
        if width >= min_width:
            regions.append(((start + end) // 2, start, width))

    # 与 _row_whitespace_valleys 中心对齐，便于交叉校验
    centers = _row_whitespace_valleys(proj, min_gap=min_gap)
    if not regions and centers:
        for c in centers:
            lo_i = max(0, c - min_width // 2)
            hi_i = min(len(proj), c + min_width // 2)
            if hi_i - lo_i >= min_width // 2:
                regions.append((c, lo_i, hi_i - lo_i))
    return regions


def _filter_interior_valleys(
    regions: list[tuple[int, int, int]],
    extent: int,
    edge_margin_ratio: float,
) -> list[tuple[int, int, int]]:
    """剔除贴边的假谷。"""
    margin = max(8, int(extent * edge_margin_ratio))
    return [r for r in regions if margin <= r[0] <= extent - margin]


def detect_folded_table(
    table: Element,
    image: Image.Image,
    params: dict[str, Any] | None = None,
) -> FoldDetection:
    """检测单表是否为折叠/分页大表。

    判定：bbox 内行投影存在 >= ``min_valley_count`` 条宽水平空白谷。
    """
    params = params or {}
    min_width = int(params.get("fold_min_valley_width", DEFAULT_MIN_VALLEY_WIDTH))
    min_count = int(params.get("fold_min_valley_count", DEFAULT_MIN_VALLEY_COUNT))
    min_gap = int(params.get("fold_min_gap", 20))
    edge_ratio = float(params.get("fold_edge_margin_ratio", DEFAULT_EDGE_MARGIN_RATIO))

    x0, y0, x1, y1 = table.bbox
    if x1 <= x0 or y1 <= y0:
        return FoldDetection(False, [], [], reason="invalid_bbox")

    crop = image.crop((x0, y0, x1, y1))
    table_h = y1 - y0
    proj = _table_row_projection(crop)
    regions = _wide_valley_regions(proj, min_width=min_width, min_gap=min_gap)
    regions = _filter_interior_valleys(regions, table_h, edge_ratio)

    if len(regions) < min_count:
        return FoldDetection(
            False,
            [],
            [],
            reason=f"valleys={len(regions)}<{min_count}",
        )

    cut_lines_rel = sorted({int(c) for c, _, _ in regions})
    cut_lines_abs = [y0 + c for c in cut_lines_rel]
    widths = [w for _, _, w in regions]
    return FoldDetection(
        True,
        cut_lines_abs,
        widths,
        reason=f"valleys={len(regions)}",
    )


def is_folded_table(
    table: Element,
    image: Image.Image,
    params: dict[str, Any] | None = None,
) -> bool:
    """折叠表路由谓词。"""
    return detect_folded_table(table, image, params).is_folded
