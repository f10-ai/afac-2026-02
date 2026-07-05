"""模型驱动无重叠全画布切分：hybrid_map_split。"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..core.base import ChunkPlan, Element, Tile
from ..core.context import RunContext
from ..core.registry import SPLIT
from .split_plan import (
    _best_valley_in_window,
    _cut_crosses_text,
    _fixed_grid_axis,
    _inter_line_gap_centers,
    _whitespace_valleys,
)

_WIDTH_THRESHOLD = 1600
_TILE_W_WIDE = 1600


def _merge_close(values: Iterable[int], min_gap: int = 2) -> list[int]:
    merged: list[int] = []
    for v in sorted(set(int(x) for x in values)):
        if not merged or v - merged[-1] >= min_gap:
            merged.append(v)
        else:
            merged[-1] = (merged[-1] + v) // 2
    return merged


def _prune_dividers(dividers: list[int], min_segment: int) -> list[int]:
    """合并产生过窄区间的分割点。"""
    if len(dividers) < 2 or min_segment <= 1:
        return dividers
    pruned = [dividers[0]]
    for d in dividers[1:]:
        if d - pruned[-1] < min_segment:
            if d == dividers[-1]:
                pruned[-1] = d
            continue
        pruned.append(d)
    if pruned[-1] != dividers[-1]:
        if dividers[-1] - pruned[-1] >= min_segment:
            pruned.append(dividers[-1])
        else:
            pruned[-1] = dividers[-1]
    return pruned


def _pick_cut_in_window(
    win_lo: int,
    win_hi: int,
    y_ideal: int,
    proj: np.ndarray,
    valleys: list[int],
    search_radius: int,
    low_thresh: float,
    min_gap: int,
    extra_candidates: list[int] | None = None,
) -> int:
    """在 [win_lo, win_hi] 内选行间空白中点切线：优先接近 ideal，同距时取更深谷值。"""
    gap_centers = _inter_line_gap_centers(proj, min_gap)
    in_window = [(y, depth) for y, depth in gap_centers if win_lo <= y <= win_hi]
    safe_gaps = [(y, depth) for y, depth in in_window if not _cut_crosses_text(y, proj)]
    if safe_gaps:
        return min(safe_gaps, key=lambda cd: (abs(cd[0] - y_ideal), -cd[1]))[0]

    best = _best_valley_in_window(y_ideal, proj, valleys, search_radius, low_thresh, min_gap)
    if best is not None and win_lo <= best <= win_hi and not _cut_crosses_text(best, proj):
        return best

    if not _cut_crosses_text(y_ideal, proj):
        return y_ideal

    if extra_candidates:
        safe_extra = [
            c for c in extra_candidates if win_lo <= c <= win_hi and not _cut_crosses_text(c, proj)
        ]
        if safe_extra:
            return min(safe_extra, key=lambda c: abs(c - y_ideal))

    if in_window:
        return min(in_window, key=lambda cd: (abs(cd[0] - y_ideal), -cd[1]))[0]

    return win_hi


def _greedy_vertical_segments(
    band_h: int,
    target_h: int,
    min_h: int,
    proj: np.ndarray,
    search_radius: int,
    min_gap: int,
    y_candidates: list[int] | None = None,
    y_offset: int = 0,
) -> list[tuple[int, int]]:
    """贪心累积至 ~target_h，在 [cursor+min_h, cursor+target_h] 窗口内吸附空白谷值切分。"""
    if band_h <= 0:
        return []
    if band_h <= target_h:
        return [(y_offset, y_offset + band_h)]

    valleys = _whitespace_valleys(proj, min_gap)
    low_thresh = float(proj.max()) * 0.05 if len(proj) and proj.max() > 0 else 0.0
    rel_candidates = y_candidates or []

    segments: list[tuple[int, int]] = []
    y_cursor = 0

    while y_cursor < band_h:
        remaining = band_h - y_cursor
        if remaining <= target_h:
            segments.append((y_offset + y_cursor, y_offset + band_h))
            break

        win_lo = y_cursor + min_h
        win_hi = min(y_cursor + target_h, band_h)
        y_ideal = win_hi

        cut_rel = _pick_cut_in_window(
            win_lo,
            win_hi,
            y_ideal,
            proj,
            valleys,
            search_radius,
            low_thresh,
            min_gap,
            extra_candidates=rel_candidates,
        )
        cut_rel = int(np.clip(cut_rel, win_lo, win_hi))
        segments.append((y_offset + y_cursor, y_offset + cut_rel))
        y_cursor = cut_rel

    return segments


def _hybrid_row_boundaries(
    canvas_h: int,
    tables: list[Element],
) -> tuple[list[int], list[tuple[int, int]]]:
    """表格外框顶/底作为纵向硬切线；文本区段与之无缝相邻。"""
    cuts: set[int] = {0, canvas_h}
    table_bands: list[tuple[int, int]] = []

    for table in sorted(tables, key=lambda t: (t.bbox[1], t.bbox[0])):
        top, bottom = table.bbox[1], table.bbox[3]
        table_bands.append((top, bottom))
        cuts.add(top)
        cuts.add(bottom)

    return sorted(cuts), table_bands


def _row_segments_hybrid(
    canvas_h: int,
    tables: list[Element],
    non_tables: list[Element],
    target_h: int,
    min_h: int,
    h_proj: np.ndarray,
    search_radius: int,
    min_gap: int,
) -> list[tuple[int, int]]:
    """表格顶/底用表格外框硬切；纯文本区段用贪心累积切分。"""
    if canvas_h <= 0:
        return []
    if not tables:
        return _greedy_vertical_segments(
            canvas_h,
            target_h,
            min_h,
            h_proj,
            search_radius,
            min_gap,
            y_candidates=_element_y_boundaries(non_tables, 0, canvas_h),
        )

    hard_cuts, table_bands = _hybrid_row_boundaries(canvas_h, tables)
    segments: list[tuple[int, int]] = []
    for i in range(len(hard_cuts) - 1):
        y0, y1 = hard_cuts[i], hard_cuts[i + 1]
        if y1 <= y0:
            continue
        in_table = any(ts <= y0 and y1 <= te for ts, te in table_bands)
        if in_table:
            segments.append((y0, y1))
        else:
            segments.extend(
                _greedy_vertical_segments(
                    y1 - y0,
                    target_h,
                    min_h,
                    h_proj[y0:y1],
                    search_radius,
                    min_gap,
                    y_candidates=_element_y_boundaries(non_tables, y0, y1, relative=True),
                    y_offset=y0,
                )
            )
    return segments


def _canvas_dividers(
    length: int,
    mandatory: list[int],
    max_size: int,
    proj: np.ndarray,
    min_gap: int,
    search_radius: int,
    min_segment: int = 32,
) -> list[int]:
    """生成覆盖 [0,length] 的分割点，mandatory 边界优先，长区间再细分。"""
    dividers = _merge_close([0, length] + mandatory, min_gap=2)
    valleys = _whitespace_valleys(proj, min_gap)
    low_thresh = float(proj.max()) * 0.05 if len(proj) and proj.max() > 0 else 0.0

    result = [dividers[0]]
    for i in range(len(dividers) - 1):
        a, b = dividers[i], dividers[i + 1]
        if b - a <= max_size:
            if result[-1] != b:
                result.append(b)
            continue
        pos = a
        while pos < b:
            nxt = min(pos + max_size, b)
            if nxt < b:
                if _cut_crosses_text(nxt, proj):
                    best = _best_valley_in_window(nxt, proj, valleys, search_radius, low_thresh, min_gap)
                    if (
                        best is not None
                        and a < best < b
                        and best - pos <= max_size
                        and b - best >= min_segment
                    ):
                        nxt = best
                if nxt not in result:
                    result.append(nxt)
            pos = nxt
        if result[-1] != b:
            result.append(b)
    return _prune_dividers(sorted(set(result)), min_segment)


def _segments_from_dividers(dividers: list[int]) -> list[tuple[int, int]]:
    return [(dividers[i], dividers[i + 1]) for i in range(len(dividers) - 1) if dividers[i + 1] > dividers[i]]


def _effective_grid_segments(
    lines: list[int],
    span: int,
    max_span: int,
    cell_budget: int,
    fixed_segments_fn,
) -> list[tuple[int, int]]:
    """网格线切分；单段超高/超宽时回退到固定步长切分。"""
    if not lines or len(lines) < 2:
        return fixed_segments_fn(span, max_span)
    segs = _table_grid_segments(lines, max_span, cell_budget)
    if len(segs) == 1 and (segs[0][1] - segs[0][0]) > max_span:
        return fixed_segments_fn(span, max_span)
    return segs


def _table_grid_segments(
    lines: list[int],
    max_span: int,
    cell_budget: int,
) -> list[tuple[int, int]]:
    if len(lines) < 2:
        return []
    segments: list[tuple[int, int]] = []
    start_idx = 0
    while start_idx < len(lines) - 1:
        end_idx = start_idx + 1
        while end_idx < len(lines) - 1:
            span = lines[end_idx] - lines[start_idx]
            cells = end_idx - start_idx
            if span > max_span or cells > cell_budget:
                break
            end_idx += 1
        if end_idx == start_idx + 1 and lines[end_idx] - lines[start_idx] > max_span:
            segments.append((lines[start_idx], lines[start_idx + 1]))
            start_idx += 1
            continue
        segments.append((lines[start_idx], lines[end_idx]))
        start_idx = end_idx
    return segments


def _line_indices(lines: list[int], a: int, b: int) -> list[int]:
    if not lines:
        return []
    return [i for i in range(len(lines) - 1) if lines[i] >= a - 1 and lines[i + 1] <= b + 1]


def _elements_in_bbox(elements: list[Element], bbox: tuple[int, int, int, int]) -> list[Element]:
    x0, y0, x1, y1 = bbox
    return [
        e
        for e in elements
        if e.bbox[0] >= x0 and e.bbox[1] >= y0 and e.bbox[2] <= x1 and e.bbox[3] <= y1
    ]


def _element_y_boundaries(
    elements: list[Element],
    y0: int,
    y1: int,
    *,
    relative: bool = False,
) -> list[int]:
    """从结构元素 bbox 收集纵向切分候选（元素顶/底边）。"""
    boundaries: list[int] = []
    for e in elements:
        ey0, ey1 = e.bbox[1], e.bbox[3]
        if ey1 <= y0 or ey0 >= y1:
            continue
        for y in (ey0, ey1):
            if y0 < y < y1:
                boundaries.append(y - y0 if relative else y)
    return boundaries


def _table_owner(cell: tuple[int, int, int, int], tables: list[Element]) -> Element | None:
    x0, y0, x1, y1 = cell
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    for t in tables:
        tx0, ty0, tx1, ty1 = t.bbox
        if tx0 <= cx < tx1 and ty0 <= cy < ty1:
            return t
    return None


def _is_table_tile(tile: Tile) -> bool:
    return bool(tile.meta.get("atomic_table") or tile.meta.get("table_bbox"))


def _axis_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return max(a0, b0) < min(a1, b1)


def _tile_has_body_content(tile: Tile, h_proj: np.ndarray, v_proj: np.ndarray) -> bool:
    """文本 tile 是否有实质内容：结构元素或投影墨迹。"""
    if tile.elements:
        return True
    if tile.meta.get("region") != "text":
        return False
    x0, y0, x1, y1 = tile.bbox
    if y1 <= y0 or x1 <= x0:
        return False
    for proj in (h_proj[y0:y1], v_proj[x0:x1]):
        if len(proj) == 0:
            continue
        peak = float(proj.max())
        if peak > 0 and (proj > peak * 0.05).any():
            return True
    return False


def _flush_text_table_adjacency(tiles: list[Tile], h_proj: np.ndarray, v_proj: np.ndarray) -> None:
    """后处理：有内容的文本 tile 与相邻表格 tile 共享边对齐到表格外框。"""
    table_tiles = [t for t in tiles if _is_table_tile(t)]
    if not table_tiles:
        return

    table_frames: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
    for t in table_tiles:
        raw = t.meta.get("table_bbox") or t.bbox
        frame = tuple(int(v) for v in raw)
        table_frames[frame] = frame

    for tile in tiles:
        if _is_table_tile(tile) or not _tile_has_body_content(tile, h_proj, v_proj):
            continue

        tx0, ty0, tx1, ty1 = tile.bbox
        nx0, ny0, nx1, ny1 = tx0, ty0, tx1, ty1

        for fx0, fy0, fx1, fy1 in table_frames.values():
            x_overlap = _axis_overlap(tx0, tx1, fx0, fx1)
            y_overlap = _axis_overlap(ty0, ty1, fy0, fy1)

            # 文本在表格上方：text bottom = table top
            if x_overlap and ty1 <= fy0:
                ny1 = max(ny1, fy0)
            # 文本在表格下方：text top = table bottom
            if x_overlap and ty0 >= fy1:
                ny0 = min(ny0, fy1)
            # 文本在表格左侧：text right = table left
            if y_overlap and tx1 <= fx0:
                nx1 = max(nx1, fx0)
            # 文本在表格右侧：text left = table right
            if y_overlap and tx0 >= fx1:
                nx0 = min(nx0, fx1)

        if (nx0, ny0, nx1, ny1) != (tx0, ty0, tx1, ty1):
            tile.bbox = (nx0, ny0, nx1, ny1)


def _extend_tile_boundary_overlap(tiles: list[Tile]) -> None:
    """v2: tile_grid_range 已是完整索引列表。邻接 tile 共享边界索引时，把上/左 tile
    的最后一个索引 prepend 到当前 tile 列表前面（若不存在）。同步兼容快照
    row_range/col_range。"""
    by_pos: dict[tuple[int, int], Tile] = {}
    for tile in tiles:
        pos = tile.meta.get("tile_grid_pos") or [0, 0]
        tx = int(pos[0]) if pos else 0
        ty = int(pos[1]) if len(pos) > 1 else 0
        by_pos[(tx, ty)] = tile
    for tile in tiles:
        grid_range = tile.meta.get("tile_grid_range")
        if not grid_range:
            continue
        pos = tile.meta.get("tile_grid_pos") or [0, 0]
        tx = int(pos[0]) if pos else 0
        ty = int(pos[1]) if len(pos) > 1 else 0
        row_list = [int(v) for v in (grid_range.get("row") or [])]
        col_list = [int(v) for v in (grid_range.get("col") or [])]
        # 上邻 tile：共享其最后一行索引
        if ty > 0:
            up = by_pos.get((tx, ty - 1))
            if up is not None:
                up_row = (up.meta.get("tile_grid_range") or {}).get("row") or []
                if up_row:
                    shared_row = int(up_row[-1])
                    if shared_row not in row_list:
                        row_list = [shared_row] + row_list
        # 左邻 tile：共享其最后一列索引
        if tx > 0:
            left = by_pos.get((tx - 1, ty))
            if left is not None:
                left_col = (left.meta.get("tile_grid_range") or {}).get("col") or []
                if left_col:
                    shared_col = int(left_col[-1])
                    if shared_col not in col_list:
                        col_list = [shared_col] + col_list
        grid_range["row"] = row_list
        grid_range["col"] = col_list
        tile.meta["row_range"] = row_list
        tile.meta["col_range"] = col_list


def _split_table_tiles(
    table: Element,
    tile_id_start: int,
    max_w: int,
    max_h: int,
    cell_budget: int,
    h_proj: np.ndarray | None = None,
    v_proj: np.ndarray | None = None,
) -> tuple[list[Tile], int]:
    """表格 tile 切分（hybrid_map_split 路径）：复用 grid-aware v2 切分核心。

    h_proj/v_proj 由调用方传入（hybrid 路径已计算）；缺省时构造空投影，
    不可靠轴将退化为 max_span 均分。
    """
    if h_proj is None:
        h_proj = np.zeros(max(1, table.bbox[3] - table.bbox[1]), dtype=np.float32)
    if v_proj is None:
        v_proj = np.zeros(max(1, table.bbox[2] - table.bbox[0]), dtype=np.float32)
    from .split_blank_greedy import _split_table_tiles_grid_aware  # lazy: avoid circular import

    return _split_table_tiles_grid_aware(table, tile_id_start, max_w, max_h, 0, h_proj, v_proj)


@SPLIT.register("hybrid_map_split")
def split_hybrid_map_split(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """全画布无重叠分区：文本密度预算 + 空白吸附 + 表格网格原子切分。"""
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
                    table_tiles, tile_id = _split_table_tiles(owner, tile_id, max_w, max_h, cell_budget, h_proj, v_proj)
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
        strategy="hybrid_map_split",
        meta={
            "num_elements": len(elements),
            "num_tables": len(tables),
            "max_tile_w": max_w,
            "max_tile_h": max_h,
            "table_cell_budget": cell_budget,
        },
    )
