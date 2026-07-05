"""空白贪心切分：blank_greedy_map_split。"""

from __future__ import annotations

import numpy as np

from ..core.base import ChunkPlan, Element, Tile
from ..core.context import RunContext
from ..core.registry import SPLIT
from .split_map import (
    _WIDTH_THRESHOLD,
    _TILE_W_WIDE,
    _canvas_dividers,
    _element_y_boundaries,
    _elements_in_bbox,
    _extend_tile_boundary_overlap,
    _flush_text_table_adjacency,
    _greedy_vertical_segments,
    _line_indices,
    _row_segments_hybrid,
    _segments_from_dividers,
    _table_owner,
)
from .split_plan import _fixed_grid_axis


def _all_blank_valleys(
    proj: np.ndarray,
    min_gap: int = 2,
    thresh_ratio: float = 0.10,
) -> list[int]:
    """检测所有空白谷值中点；允许较窄间隙。"""
    if len(proj) == 0:
        return []
    peak = float(proj.max())
    if peak <= 0:
        return []
    thresh = peak * thresh_ratio
    valleys: list[int] = []
    in_valley, start = False, 0
    for i, v in enumerate(proj):
        if v <= thresh and not in_valley:
            in_valley, start = True, i
        elif v > thresh and in_valley:
            in_valley = False
            if i - start >= min_gap:
                valleys.append((start + i) // 2)
    if in_valley and len(proj) - start >= min_gap:
        valleys.append((start + len(proj) - 1) // 2)
    return valleys


def _crosses_text_band(
    pos: int,
    proj: np.ndarray,
    band: int = 2,
    thresh_ratio: float = 0.10,
) -> bool:
    """判断切线 pos 是否穿过文本墨迹带。"""
    if len(proj) == 0:
        return False
    pos = int(np.clip(pos, 0, len(proj) - 1))
    thresh = float(proj.max()) * thresh_ratio if proj.max() > 0 else 0.0
    lo = max(0, pos - band)
    hi = min(len(proj), pos + band + 1)
    if np.any(proj[lo:hi] > thresh):
        return True
    if 0 < pos < len(proj) - 1 and proj[pos - 1] > thresh and proj[pos + 1] > thresh:
        return True
    return False


def _blank_greedy_segments(
    span: int,
    target: int,
    min_seg: int,
    proj: np.ndarray,
    search_radius: int = 80,
    min_gap: int = 2,
    thresh_ratio: float = 0.10,
) -> list[tuple[int, int]]:
    """贪心切分：切线仅落在空白谷值，尽量接近 target 尺寸。"""
    if span <= 0:
        return []
    if span <= target:
        return [(0, span)]

    valleys = _all_blank_valleys(proj, min_gap, thresh_ratio)
    safe_valleys = [v for v in valleys if not _crosses_text_band(v, proj, thresh_ratio=thresh_ratio)]

    segments: list[tuple[int, int]] = []
    pos = 0

    while pos < span:
        remaining = span - pos
        if remaining <= target:
            segments.append((pos, span))
            break

        win_lo = pos + min_seg
        win_hi = min(pos + target, span)
        ideal = win_hi

        in_window = [v for v in safe_valleys if win_lo <= v <= win_hi]
        cut: int | None = None
        if in_window:
            cut = min(in_window, key=lambda v: abs(v - ideal))
        else:
            widened = [
                v
                for v in safe_valleys
                if ideal - search_radius <= v <= ideal + search_radius and v >= win_lo
            ]
            if widened:
                cut = min(widened, key=lambda v: abs(v - ideal))

        if cut is None:
            segments.append((pos, span))
            break

        cut = int(np.clip(cut, win_lo, win_hi))
        segments.append((pos, cut))
        pos = cut

    return segments


def _split_oversize_atomic_cells(
    segs: list[tuple[int, int, int, int]],
    axis_lines: list[int],
    proj: np.ndarray,
    max_span: int,
    mode: str,
) -> list[tuple[int, int, int, int]]:
    """S1（保留入口，已切换为 _expand_oversize_cells 预插入方案）。"""
    return segs


def _expand_oversize_cells(
    axis_lines: list[int],
    proj: np.ndarray,
    median_gap: int,
    mode: str,
) -> list[int]:
    """S1: 在可靠分支 bundling 之前，对 span>4*median_gap 的单格做局部投影再切，
    把子切点插回 axis_lines，使后续 bundling 把怪兽格当成多个独立行/列处理。

    只对单格（相邻 axis_lines 间距）触发；列 cell 小不触发 → 不影响列。
    局部投影用更低的 thresh_ratio=0.08 捕捉密集数值行间微弱空白谷。
    """
    if len(axis_lines) < 3 or len(proj) == 0:
        return axis_lines
    big_threshold = max(int(4 * median_gap), 100)
    expanded = [axis_lines[0]]
    for i in range(len(axis_lines) - 1):
        a, b = axis_lines[i], axis_lines[i + 1]
        span = b - a
        if span <= big_threshold or b - a < 8:
            expanded.append(b)
            continue
        local_proj = proj[a:b]
        # 局部 target 取 ~2*median_gap，让切分贴近真实行距；min_seg 取 median_gap
        target = max(int(2 * median_gap), 40)
        min_seg = max(int(median_gap), 24)
        sub = _blank_greedy_segments(
            span, target, min_seg, local_proj,
            search_radius=max(60, median_gap * 2), min_gap=2, thresh_ratio=0.08,
        )
        if len(sub) <= 1:
            expanded.append(b)
            continue
        for _s_a, s_b in sub:
            expanded.append(a + s_b)
    # 去重保序
    seen: set[int] = set()
    deduped: list[int] = []
    for v in expanded:
        if v not in seen:
            seen.add(v)
            deduped.append(v)
    return sorted(deduped)


def _split_axis_grid_aware(
    axis_lines: list[int],
    reliable: bool,
    extent: int,
    max_span: int,
    proj: np.ndarray,
    mode: str,
) -> list[tuple[int, int, int, int]]:
    """网格感知单轴切分：返回 [(px_a, px_b, idx_a, idx_b), ...]（相对坐标）。

    - 可靠轴：沿网格线累积，单段不超过 max_span；单格超 max_span 仍保留（不跳过）。
    - 不可靠轴：尝试投影空白谷吸附切分；无谷则按 max_span 均分。
    - axis_lines 至少含 [0, extent]；extent <= max_span 或 <=2 条线时单段返回。
    """
    if extent <= 0:
        return [(0, 0, 0, 0)]
    if not axis_lines or len(axis_lines) < 2:
        axis_lines = [0, extent]
    if extent <= max_span or len(axis_lines) <= 2:
        return [(0, extent, 0, len(axis_lines) - 1)]

    segs: list[tuple[int, int, int, int]] = []
    if reliable:
        # S1: bundling 前对超大单格做局部投影再切，把怪兽格拆成多个独立网格行。
        gaps = [axis_lines[i + 1] - axis_lines[i] for i in range(len(axis_lines) - 1)]
        pos_gaps = [g for g in gaps if g > 0]
        median_gap = sorted(pos_gaps)[len(pos_gaps) // 2] if pos_gaps else 4
        axis_lines = _expand_oversize_cells(axis_lines, proj, median_gap, mode)
        start_idx = 0
        while start_idx < len(axis_lines) - 1:
            end_idx = start_idx + 1
            while end_idx < len(axis_lines) - 1:
                span = axis_lines[end_idx + 1] - axis_lines[start_idx]
                if span > max_span:
                    break
                end_idx += 1
            segs.append(
                (axis_lines[start_idx], axis_lines[end_idx + 1] if end_idx + 1 < len(axis_lines) else extent,
                 start_idx, end_idx)
            )
            start_idx = end_idx
        return segs

    # 不可靠轴：投影空白谷吸附，受 max_span 硬约束。
    valleys = _all_blank_valleys(proj, min_gap=2, thresh_ratio=0.10)
    segs = []
    pos = 0
    idx_pos = 0
    n = len(axis_lines) - 1
    while pos < extent:
        remaining = extent - pos
        if remaining <= max_span:
            # 最后一段强制覆盖到末尾索引
            segs.append((pos, extent, idx_pos, n))
            break
        ideal = pos + max_span
        win_lo = pos + max(1, max_span // 4)
        win_hi = min(ideal, extent)
        in_win = [v for v in valleys if win_lo <= v <= win_hi]
        if in_win:
            cut = min(in_win, key=lambda v: abs(v - ideal))
        else:
            widened = [v for v in valleys if ideal - max_span <= v <= ideal + max_span and v >= win_lo]
            cut = min(widened, key=lambda v: abs(v - ideal)) if widened else win_hi
        cut = int(np.clip(cut, win_lo, win_hi))
        # 映射到网格区间索引（按 cut 落在哪两个 axis_lines 之间）
        idx_end = idx_pos
        for i in range(idx_pos + 1, len(axis_lines)):
            if axis_lines[i] <= cut:
                idx_end = i
            else:
                break
        # 保证 idx_end >= idx_pos 且不超过 n，避免下一段 idx_pos 越界回绕
        idx_end = max(idx_end, idx_pos)
        idx_end = min(idx_end, n)
        segs.append((pos, cut, idx_pos, idx_end))
        pos = cut
        idx_pos = idx_end
    if not segs:
        segs = [(0, extent, 0, len(axis_lines) - 1)]
    return segs


def _split_table_tiles_grid_aware(
    table: Element,
    tile_id_start: int,
    max_w: int,
    max_h: int,
    min_segment: int,
    h_proj: np.ndarray,
    v_proj: np.ndarray,
) -> tuple[list[Tile], int]:
    """表格 tile 切分（grid-aware v2）。

    row/col_lines 取自 table.grid（绝对坐标），内部转相对后按 _split_axis_grid_aware
    切分。tile 同时写入 tile_grid_range（主）与 row_range/col_range（兼容快照）。
    """
    x0, y0, x1, y1 = table.bbox
    grid = table.grid
    table_w = x1 - x0
    table_h = y1 - y0

    if grid and grid.row_lines and grid.col_lines:
        row_lines_rel = [int(v) - y0 for v in grid.row_lines]
        col_lines_rel = [int(v) - x0 for v in grid.col_lines]
        row_reliable = bool(grid.axis_reliable.get("row", False))
        col_reliable = bool(grid.axis_reliable.get("col", False))
        row_source = grid.axis_source.get("row", "cv")
        col_source = grid.axis_source.get("col", "cv")
    else:
        # 空 grid 兜底：uniform
        from .table_grid import _grid_lines_uniform
        struct_rows = grid.rows if grid else 1
        struct_cols = grid.cols if grid else 1
        row_lines_rel = _grid_lines_uniform(max(1, struct_rows), table_h)
        col_lines_rel = _grid_lines_uniform(max(1, struct_cols), table_w)
        row_reliable = False
        col_reliable = False
        row_source = "uniform"
        col_source = "uniform"

    row_segs = _split_axis_grid_aware(
        row_lines_rel, row_reliable, table_h, max_h, h_proj[y0:y1], "row"
    )
    col_segs = _split_axis_grid_aware(
        col_lines_rel, col_reliable, table_w, max_w, v_proj[x0:x1], "col"
    )

    header_rows = grid.header_rows if grid else []
    label_cols = grid.label_cols if grid else []

    tiles: list[Tile] = []
    tid = tile_id_start
    for row_i, (ry0, ry1, k0, k1) in enumerate(row_segs):
        for col_i, (cx0, cx1, j0, j1) in enumerate(col_segs):
            abs_ry0, abs_ry1 = y0 + ry0, y0 + ry1
            abs_cx0, abs_cx1 = x0 + cx0, x0 + cx1
            tile_data_bbox = (abs_cx0, abs_ry0, abs_cx1, abs_ry1)
            tile_grid_range = {"row": list(range(k0, k1 + 1)), "col": list(range(j0, j1 + 1))}
            row_range = list(range(k0, k1 + 1))
            col_range = list(range(j0, j1 + 1))
            meta = {
                "atomic_table": True,
                "table_bbox": table.bbox,
                "tile_data_bbox": tile_data_bbox,
                "tile_vlm_bbox": tile_data_bbox,
                "tile_grid_range": tile_grid_range,
                "row_range": row_range,
                "col_range": col_range,
                "header_in_tile": [r for r in header_rows if k0 <= r <= k1],
                "label_in_tile": [c for c in label_cols if j0 <= c <= j1],
                "header_rows": [r for r in header_rows if k0 <= r <= k1],
                "label_cols": [c for c in label_cols if j0 <= c <= j1],
                "tile_grid_pos": [col_i, row_i],
                "axis_source": {"row": row_source, "col": col_source},
            }
            if table.meta.get("borderless_slanet"):
                meta["borderless_slanet"] = True
            tiles.append(
                Tile(tile_id=tid, bbox=tile_data_bbox, elements=[table], meta=meta)
            )
            tid += 1
    _extend_tile_boundary_overlap(tiles)
    return tiles, tid


@SPLIT.register("blank_greedy_map_split")
def split_blank_greedy_map_split(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """全画布无重叠分区：文本区沿用 hybrid 逻辑，表格 tile 用空白贪心投影切分。"""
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

    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            cell = (x0, y0, x1, y1)
            owner = _table_owner(cell, tables)
            if owner is not None:
                tb = owner.bbox
                if tb not in handled_tables:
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
        strategy="blank_greedy_map_split",
        meta={
            "num_elements": len(elements),
            "num_tables": len(tables),
            "max_tile_w": max_w,
            "max_tile_h": max_h,
            "table_cell_budget": cell_budget,
        },
    )
