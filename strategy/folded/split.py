"""折叠表切分：折痕硬切为 K 段子表 + 各段 grid-aware 列 tile 切分。"""

from __future__ import annotations

import copy

import numpy as np

from ..core.base import ChunkPlan, Element, GridSpec, Tile
from ..core.context import RunContext
from ..core.registry import SPLIT
from ..tools.split_blank_greedy import _split_table_tiles_grid_aware
from ..tools.split_map import (
    _WIDTH_THRESHOLD,
    _TILE_W_WIDE,
    _canvas_dividers,
    _element_y_boundaries,
    _elements_in_bbox,
    _extend_tile_boundary_overlap,
    _flush_text_table_adjacency,
    _greedy_vertical_segments,
    _row_segments_hybrid,
    _segments_from_dividers,
    _table_owner,
)
from .detect import detect_folded_table


def _hard_segment_table(
    table: Element,
    cut_lines_abs: list[int],
) -> list[Element]:
    """沿水平折痕 y 切线为 K 段语义子表，段间零重叠。"""
    x0, y0, x1, y1 = table.bbox
    cuts = sorted({int(c) for c in cut_lines_abs if y0 < c < y1})
    boundaries = [y0] + cuts + [y1]
    if len(boundaries) < 3:
        return [table]

    grid = table.grid
    segments: list[Element] = []
    for seg_idx, (sy0, sy1) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if sy1 - sy0 < 8:
            continue
        seg_bbox = (x0, sy0, x1, sy1)
        seg_grid = _slice_grid_for_y_segment(grid, sy0, sy1) if grid else None
        meta = dict(table.meta)
        meta["fold_segment_idx"] = seg_idx
        meta["fold_parent_bbox"] = table.bbox
        meta["fold_segment_count"] = len(boundaries) - 1
        segments.append(
            Element(
                kind=table.kind,
                bbox=seg_bbox,
                content=table.content,
                confidence=table.confidence,
                grid=seg_grid,
                meta=meta,
            )
        )
    return segments or [table]


def _slice_grid_for_y_segment(
    grid: GridSpec,
    seg_y0: int,
    seg_y1: int,
) -> GridSpec:
    """将全表 grid 裁剪到 y 段：row_lines 截断并重映射，col_lines 保留。"""
    row_lines = [int(v) for v in grid.row_lines]
    col_lines = [int(v) for v in grid.col_lines]
    if not row_lines:
        return copy.deepcopy(grid)

    interior = [y for y in row_lines if seg_y0 <= y <= seg_y1]
    if seg_y0 not in interior:
        interior = [seg_y0] + interior
    if seg_y1 not in interior:
        interior = interior + [seg_y1]
    interior = sorted(set(interior))

    old_to_new: dict[int, int] = {}
    for i in range(len(interior) - 1):
        old_to_new[i] = i

    header_rows: list[int] = []
    for hr in grid.header_rows:
        # 保留落在段内的表头行索引（相对段 grid）
        for i in range(len(interior) - 1):
            if interior[i] <= row_lines[min(hr, len(row_lines) - 1)] <= interior[i + 1]:
                header_rows.append(i)
                break
    if not header_rows and len(interior) > 2:
        header_rows = [0]

    merges: list[tuple[int, int, int, int]] = []
    for r0, c0, r1, c1 in grid.merges:
        if r0 < len(row_lines) - 1 and row_lines[r0] >= seg_y0 and row_lines[min(r1, len(row_lines) - 1)] <= seg_y1:
            merges.append((r0, c0, r1, c1))

    return GridSpec(
        rows=max(1, len(interior) - 1),
        cols=grid.cols,
        row_lines=interior,
        col_lines=list(col_lines),
        merges=merges,
        header_rows=sorted(set(header_rows)),
        label_cols=list(grid.label_cols),
        borderless_slanet=grid.borderless_slanet,
        axis_reliable=dict(grid.axis_reliable),
        axis_source=dict(grid.axis_source),
        axis_uniform=dict(grid.axis_uniform),
    )


def _split_folded_table(
    table: Element,
    tile_id_start: int,
    max_w: int,
    max_h: int,
    min_segment: int,
    h_proj: np.ndarray,
    v_proj: np.ndarray,
    cut_lines_abs: list[int],
) -> tuple[list[Tile], int]:
    """折叠表：硬切 K 段 → 每段 grid-aware tile；段间不共享 overlap。"""
    segments = _hard_segment_table(table, cut_lines_abs)
    tiles: list[Tile] = []
    tid = tile_id_start
    parent_bbox = table.bbox

    for seg in segments:
        seg_tiles, tid = _split_table_tiles_grid_aware(
            seg, tid, max_w, max_h, min_segment, h_proj, v_proj
        )
        for t in seg_tiles:
            t.meta["folded_table"] = True
            t.meta["fold_parent_bbox"] = parent_bbox
            t.meta["fold_segment_idx"] = seg.meta.get("fold_segment_idx", 0)
            t.meta["fold_segment_count"] = seg.meta.get("fold_segment_count", 1)
            t.meta["fold_schema_cols"] = (
                len(seg.grid.col_lines) - 1 if seg.grid and seg.grid.col_lines else None
            )
        tiles.extend(seg_tiles)

    # 段内保留列切 overlap；段间 bbox 不重叠，无需跨段 extend
    by_segment: dict[int, list[Tile]] = {}
    for t in tiles:
        si = int(t.meta.get("fold_segment_idx", 0))
        by_segment.setdefault(si, []).append(t)
    for seg_tiles in by_segment.values():
        _extend_tile_boundary_overlap(seg_tiles)
    return tiles, tid


@SPLIT.register("folded_table_split")
def split_folded_table(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """折叠表路由切分：折叠表走硬切+段内 grid-aware；普通表沿用 blank_greedy 逻辑。"""
    params = ctx.get_stage_params("split")
    max_w = int(params.get("max_tile_w", 1200))
    max_h = int(params.get("max_tile_h", 1600))
    target_h = int(params.get("tile_h", max_h))
    min_gap = int(params.get("min_whitespace_gap", 24))
    search_radius = int(params.get("snap_radius", 200))
    cell_budget = int(params.get("table_cell_budget", 48))
    min_segment = int(params.get("min_segment", 1500))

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
    folded_tables = 0

    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            cell = (x0, y0, x1, y1)
            owner = _table_owner(cell, tables)
            if owner is not None:
                tb = owner.bbox
                if tb not in handled_tables:
                    det = detect_folded_table(owner, ctx.img, params)
                    if det.is_folded:
                        table_tiles, tile_id = _split_folded_table(
                            owner,
                            tile_id,
                            max_w,
                            max_h,
                            min_segment,
                            h_proj,
                            v_proj,
                            det.cut_lines_abs,
                        )
                        folded_tables += 1
                    else:
                        table_tiles, tile_id = _split_table_tiles_grid_aware(
                            owner, tile_id, max_w, max_h, min_segment, h_proj, v_proj
                        )
                    tiles.extend(table_tiles)
                    handled_tables.add(tb)
                continue

            cell_w, cell_h = x1 - x0, y1 - y0
            width_ok = narrow or cell_w <= max_w
            if width_ok and cell_h <= max_h:
                contained = _elements_in_bbox(non_tables, cell)
                tiles.append(
                    Tile(tile_id=tile_id, bbox=cell, elements=contained, meta={"region": "text"})
                )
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
                        Tile(
                            tile_id=tile_id,
                            bbox=sub_cell,
                            elements=contained,
                            meta={"region": "text"},
                        )
                    )
                    tile_id += 1

    _flush_text_table_adjacency(tiles, h_proj, v_proj)

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="folded_table_split",
        meta={
            "num_elements": len(elements),
            "num_tables": len(tables),
            "folded_tables": folded_tables,
            "max_tile_w": max_w,
            "max_tile_h": max_h,
            "table_cell_budget": cell_budget,
        },
    )
