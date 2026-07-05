"""空白贪心表格切分：hybrid_map_blank_split（独立于 hybrid_map_split）。"""

from __future__ import annotations

import cv2
import numpy as np

from ..core.base import ChunkPlan, Element, Tile
from ..core.context import RunContext
from ..core.registry import SPLIT
from .split_map import (
    _WIDTH_THRESHOLD,
    _TILE_W_WIDE,
    _canvas_dividers,
    _elements_in_bbox,
    _element_y_boundaries,
    _extend_tile_boundary_overlap,
    _fixed_grid_axis,
    _flush_text_table_adjacency,
    _greedy_vertical_segments,
    _line_indices,
    _row_segments_hybrid,
    _segments_from_dividers,
    _table_owner,
)


def _all_blank_valleys(
    proj: np.ndarray,
    *,
    min_gap: int = 2,
    thresh_ratio: float = 0.10,
) -> list[int]:
    """检测投影上所有空白谷值（含窄缝）。"""
    if len(proj) == 0:
        return []
    p = proj.astype(np.float32)
    kernel = max(3, min_gap // 2)
    if kernel % 2 == 0:
        kernel += 1
    if kernel > 1:
        p = cv2.boxFilter(p, ddepth=-1, ksize=(kernel, 1))
    lo = float(p.min())
    hi = float(p.max())
    if hi <= lo:
        return []
    thresh = lo + (hi - lo) * thresh_ratio
    valleys: list[int] = []
    in_valley = False
    start = 0
    for i, v in enumerate(p):
        if v <= thresh:
            if not in_valley:
                in_valley = True
                start = i
        elif in_valley:
            end = i
            if end - start >= 1:
                valleys.append((start + end) // 2)
            in_valley = False
    if in_valley:
        valleys.append((start + len(p) - 1) // 2)
    merged: list[int] = []
    for v in valleys:
        iv = int(v)
        if not merged or iv - merged[-1] >= min_gap:
            merged.append(iv)
    return merged


def _crosses_text_band(
    pos: int,
    proj: np.ndarray,
    band: int = 2,
    thresh_ratio: float = 0.10,
) -> bool:
    """pos ± band 内是否存在显著墨迹。"""
    if len(proj) == 0:
        return False
    pos = int(np.clip(pos, 0, len(proj) - 1))
    hi = float(proj.max())
    thresh = hi * thresh_ratio if hi > 0 else 0.0
    y0 = max(0, pos - band)
    y1 = min(len(proj), pos + band + 1)
    return bool(np.any(proj[y0:y1] > thresh))


def _blank_greedy_segments(
    span: int,
    target: int,
    min_seg: int,
    proj: np.ndarray,
    *,
    offset: int = 0,
    search_radius: int = 80,
    min_gap: int = 2,
    thresh_ratio: float = 0.10,
) -> list[tuple[int, int]]:
    """贪心切分：每刀落在空白谷值，尽量接近 target，宁超宽不穿字。"""
    if span <= 0:
        return []
    if span <= target:
        return [(offset, offset + span)]

    valleys = _all_blank_valleys(proj, min_gap=min_gap, thresh_ratio=thresh_ratio)
    segments: list[tuple[int, int]] = []
    pos = 0

    while pos < span:
        remaining = span - pos
        if remaining <= target:
            segments.append((offset + pos, offset + span))
            break

        win_lo = pos + min_seg
        win_hi = min(pos + target, span)
        ideal = win_hi

        in_window = [
            v
            for v in valleys
            if win_lo <= v <= win_hi and not _crosses_text_band(v, proj, thresh_ratio=thresh_ratio)
        ]
        cut: int | None = None
        if in_window:
            cut = min(in_window, key=lambda v: abs(v - ideal))
        else:
            wide_hi = min(ideal + search_radius, span)
            wide = [
                v
                for v in valleys
                if win_lo <= v <= wide_hi
                and span - v >= min_seg
                and not _crosses_text_band(v, proj, thresh_ratio=thresh_ratio)
            ]
            if wide:
                cut = min(wide, key=lambda v: abs(v - ideal))

        if cut is None:
            segments.append((offset + pos, offset + span))
            break

        segments.append((offset + pos, offset + cut))
        pos = cut

    return segments


def _split_table_tiles_blank(
    table: Element,
    tile_id_start: int,
    max_w: int,
    max_h: int,
    h_proj: np.ndarray,
    v_proj: np.ndarray,
    *,
    min_segment: int,
    row_search_radius: int,
    col_search_radius: int,
    row_min_gap: int,
    col_min_gap: int,
) -> tuple[list[Tile], int]:
    """表格 tile：bbox 由空白贪心决定，col_range/row_range 仍用 grid 逻辑线标注。"""
    x0, y0, x1, y1 = table.bbox
    grid = table.grid
    tiles: list[Tile] = []
    tid = tile_id_start

    table_h, table_w = y1 - y0, x1 - x0
    h_slice = h_proj[y0:y1] if y1 <= len(h_proj) else h_proj[y0:]
    v_slice = v_proj[x0:x1] if x1 <= len(v_proj) else v_proj[x0:]

    row_rel = _blank_greedy_segments(
        table_h,
        max_h,
        min_segment,
        h_slice,
        offset=0,
        search_radius=row_search_radius,
        min_gap=row_min_gap,
    )
    col_rel = _blank_greedy_segments(
        table_w,
        max_w,
        min(max_segment, 32),
        v_slice,
        offset=0,
        search_radius=col_search_radius,
        min_gap=col_min_gap,
    )

    if not row_rel:
        row_rel = [(0, table_h)]
    if not col_rel:
        col_rel = [(0, table_w)]

    row_segs = [(y0 + a, y0 + b) for a, b in row_rel]
    col_segs = [(x0 + a, x0 + b) for a, b in col_rel]

    header_rows = grid.header_rows if grid else []
    label_cols = grid.label_cols if grid else []

    for row_i, (ry0, ry1) in enumerate(row_segs):
        for col_i, (cx0, cx1) in enumerate(col_segs):
            tile_bbox = (cx0, ry0, cx1, ry1)
            row_range = _line_indices(grid.row_lines if grid else [], ry0, ry1)
            col_range = _line_indices(grid.col_lines if grid else [], cx0, cx1)
            meta = {
                "atomic_table": True,
                "table_bbox": table.bbox,
                "header_rows": [r for r in header_rows if r in row_range],
                "label_cols": [c for c in label_cols if c in col_range],
                "row_range": row_range,
                "col_range": col_range,
                "tile_grid_pos": [col_i, row_i],
            }
            if table.meta.get("borderless_slanet"):
                meta["borderless_slanet"] = True
            tiles.append(Tile(tile_id=tid, bbox=tile_bbox, elements=[table], meta=meta))
            tid += 1
    _extend_tile_boundary_overlap(tiles)
    return tiles, tid


@SPLIT.register("hybrid_map_blank_split")
def split_hybrid_map_blank_split(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """全画布无重叠分区：表格 tile 空白贪心切分 + 文本区与 hybrid_map_split 相同逻辑。"""
    params = ctx.get_stage_params("split")
    max_w = int(params.get("max_tile_w", 1200))
    max_h = int(params.get("max_tile_h", 1600))
    target_h = int(params.get("tile_h", max_h))
    min_gap = int(params.get("min_whitespace_gap", 24))
    search_radius = int(params.get("snap_radius", 200))
    cell_budget = int(params.get("table_cell_budget", 48))
    min_segment = int(params.get("min_segment", 1500))
    row_search_radius = int(params.get("blank_row_search_radius", 80))
    col_search_radius = int(params.get("blank_col_search_radius", 100))
    row_min_gap = int(params.get("blank_row_min_gap", 4))
    col_min_gap = int(params.get("blank_col_min_gap", 2))

    w, h = ctx.img.size
    arr = np.array(ctx.img.convert("L"))
    inv = 255 - arr
    h_proj = inv.mean(axis=1)
    v_proj = inv.mean(axis=0)

    tables = [e for e in elements if e.kind == "table"]
    non_tables = [e for e in elements if e.kind != "table"]

    table_x_mandatory = [t.bbox[0] for t in tables] + [t.bbox[2] for t in tables]

    narrow = w < _WIDTH_THRESHOLD
    row_segs = _row_segments_hybrid(
        h, tables, non_tables, target_h, min_segment, h_proj, search_radius, min_gap
    )

    if narrow:
        col_segs = [(0, w)]
    else:
        x_divs = _canvas_dividers(
            w, table_x_mandatory, _TILE_W_WIDE, v_proj, min_gap, search_radius, min_segment
        )
        col_segs = _segments_from_dividers(x_divs)

    tiles: list[Tile] = []
    tile_id = 0
    handled_tables: set[tuple[int, int, int, int]] = set()

    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            cell = (x0, y0, x1, y1)
            owner = _table_owner(cell, tables)
            if owner is not None:
                tb = owner.bbox
                if tb not in handled_tables:
                    table_tiles, tile_id = _split_table_tiles_blank(
                        owner,
                        tile_id,
                        max_w,
                        max_h,
                        h_proj,
                        v_proj,
                        min_segment=min_segment,
                        row_search_radius=row_search_radius,
                        col_search_radius=col_search_radius,
                        row_min_gap=row_min_gap,
                        col_min_gap=col_min_gap,
                    )
                    tiles.extend(table_tiles)
                    handled_tables.add(tb)
                continue

            cell_w, cell_h = x1 - x0, y1 - y0
            width_ok = narrow or cell_w <= max_w
            if width_ok and cell_h <= max_h:
                contained = _elements_in_bbox(non_tables, cell)
                tiles.append(Tile(tile_id=tile_id, bbox=cell, elements=contained, meta={"region": "text"}))
                tile_id += 1
                continue

            sub_y_segs = _greedy_vertical_segments(
                cell_h,
                target_h,
                min_segment,
                h_proj[y0:y1],
                search_radius,
                min_gap,
                y_candidates=_element_y_boundaries(non_tables, y0, y1, relative=True),
                y_offset=y0,
            )
            if narrow:
                sub_x_segs = [(0, cell_w)]
            else:
                sub_x = _canvas_dividers(
                    cell_w, [], max_w, v_proj[x0:x1], min_gap, search_radius, min_segment
                )
                sub_x_segs = _segments_from_dividers(sub_x)
            for sy0, sy1 in sub_y_segs:
                for sx0, sx1 in sub_x_segs:
                    sub_cell = (x0 + sx0, sy0, x0 + sx1, sy1)
                    if _table_owner(sub_cell, tables) is not None:
                        continue
                    contained = _elements_in_bbox(non_tables, sub_cell)
                    tiles.append(
                        Tile(tile_id=tile_id, bbox=sub_cell, elements=contained, meta={"region": "text"})
                    )
                    tile_id += 1

    _flush_text_table_adjacency(tiles, h_proj, v_proj)

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="hybrid_map_blank_split",
        meta={
            "num_elements": len(elements),
            "num_tables": len(tables),
            "max_tile_w": max_w,
            "max_tile_h": max_h,
            "table_cell_budget": cell_budget,
        },
    )
