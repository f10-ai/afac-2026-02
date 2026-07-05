"""切分计划：density_adaptive 策略与 trick。"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.base import ChunkPlan, Element, Tile
from ..core.context import RunContext
from ..core.registry import SPLIT
from ..core.trick import register_trick


def _inter_line_gap_centers(proj: np.ndarray, min_gap: int = 20) -> list[tuple[int, float]]:
    """行间空白带：(中点 y, 谷深)；谷深越大表示两行之间空白越宽。"""
    if len(proj) == 0:
        return []
    peak = float(proj.max())
    if peak <= 0:
        return []
    thresh = peak * 0.05
    gaps: list[tuple[int, float]] = []
    in_valley, start = False, 0
    for i, v in enumerate(proj):
        if v <= thresh and not in_valley:
            in_valley, start = True, i
        elif v > thresh and in_valley:
            in_valley = False
            if i - start >= min_gap:
                mid = (start + i) // 2
                depth = thresh - float(proj[start:i].min())
                gaps.append((mid, depth))
    if in_valley and len(proj) - start >= min_gap:
        mid = (start + len(proj) - 1) // 2
        depth = thresh - float(proj[start:].min())
        gaps.append((mid, depth))
    return gaps


def _whitespace_valleys(proj: np.ndarray, min_gap: int = 20) -> list[int]:
    """在投影曲线中找行间空白谷值中点。"""
    return [y for y, _ in _inter_line_gap_centers(proj, min_gap)]


def _partition_axis(length: int, cuts: list[int], max_size: int) -> list[tuple[int, int]]:
    """根据切分点与最大尺寸生成区间。"""
    points = [0] + sorted(cuts) + [length]
    segments: list[tuple[int, int]] = []
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        if b - a <= max_size:
            segments.append((a, b))
        else:
            pos = a
            while pos < b:
                segments.append((pos, min(pos + max_size, b)))
                pos += max_size
    return [(a, b) for a, b in segments if b - a > 0]


@SPLIT.register("density_adaptive")
def split_density_adaptive(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """密度自适应切分：全画布分区 + 空白谷值 + 表格原子化。"""
    params = ctx.get_stage_params("split")
    max_w = int(params.get("max_tile_w", 1200))
    max_h = int(params.get("max_tile_h", 1600))
    min_gap = int(params.get("min_whitespace_gap", 24))

    img = ctx.img.convert("L")
    arr = np.array(img)
    h, w = arr.shape
    inv = 255 - arr

    h_cuts = _whitespace_valleys(inv.mean(axis=1), min_gap)
    v_cuts = _whitespace_valleys(inv.mean(axis=0), min_gap)

    row_segs = _partition_axis(h, h_cuts, max_h)
    col_segs = _partition_axis(w, v_cuts, max_w)

    tiles: list[Tile] = []
    tile_id = 0

    table_elements = [e for e in elements if e.kind == "table"]

    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            tile_bbox = (x0, y0, x1, y1)
            contained = [
                e
                for e in elements
                if e.bbox[0] >= x0 and e.bbox[1] >= y0 and e.bbox[2] <= x1 and e.bbox[3] <= y1
            ]
            tiles.append(Tile(tile_id=tile_id, bbox=tile_bbox, elements=contained))
            tile_id += 1

    # 表格原子化：跨 tile 的表格单独成块
    for te in table_elements:
        covered = any(
            te.bbox[0] >= t.bbox[0]
            and te.bbox[1] >= t.bbox[1]
            and te.bbox[2] <= t.bbox[2]
            and te.bbox[3] <= t.bbox[3]
            for t in tiles
        )
        if not covered:
            tiles.append(Tile(tile_id=tile_id, bbox=te.bbox, elements=[te], meta={"atomic_table": True}))
            tile_id += 1

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="density_adaptive",
        meta={"num_elements": len(elements), "num_tables": len(table_elements)},
    )


_WIDTH_THRESHOLD = 1600
_TILE_H = 2600
_TILE_W_WIDE = 1600


def _fixed_grid_axis(length: int, tile_size: int) -> list[tuple[int, int]]:
    """沿单轴无重叠固定尺寸分区；末段可短于 tile_size。"""
    segments: list[tuple[int, int]] = []
    pos = 0
    while pos < length:
        segments.append((pos, min(pos + tile_size, length)))
        pos += tile_size
    return segments


@SPLIT.register("vertical_strip_2600")
def split_vertical_strip_2600(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """纵向条带切分：宽图 1600×2600 网格，窄图全宽×2600 纵条，无重叠。"""
    w, h = ctx.img.size

    if w < _WIDTH_THRESHOLD:
        col_segs = [(0, w)]
    else:
        col_segs = _fixed_grid_axis(w, _TILE_W_WIDE)
    row_segs = _fixed_grid_axis(h, _TILE_H)

    tiles: list[Tile] = []
    tile_id = 0
    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            tile_bbox = (x0, y0, x1, y1)
            contained = [
                e
                for e in elements
                if e.bbox[0] >= x0 and e.bbox[1] >= y0 and e.bbox[2] <= x1 and e.bbox[3] <= y1
            ]
            tiles.append(Tile(tile_id=tile_id, bbox=tile_bbox, elements=contained))
            tile_id += 1

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    table_elements = [e for e in elements if e.kind == "table"]
    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="vertical_strip_2600",
        meta={"num_elements": len(elements), "num_tables": len(table_elements)},
    )


# vertical_strip_2600_overlap_snap 默认参数（可通过 params.split 覆盖）:
#   tile_h=2600, overlap_px=150, snap_radius=200, min_whitespace_gap=24
_DEFAULT_OVERLAP_PX = 150
_DEFAULT_SNAP_RADIUS = 200


def _snap_y_to_whitespace(
    y: int,
    h_proj: np.ndarray,
    valleys: list[int],
    search_radius: int,
) -> int:
    """若 y 落在墨迹行，在 ±search_radius 内吸附到最近空白谷值；已在谷值则保持。"""
    if len(h_proj) == 0:
        return y
    y = int(np.clip(y, 0, len(h_proj) - 1))
    thresh = float(h_proj.max()) * 0.05 if h_proj.max() > 0 else 0.0
    if h_proj[y] <= thresh:
        return y
    if not valleys:
        return y
    nearest: int | None = None
    best_dist = search_radius + 1
    for v in valleys:
        d = abs(v - y)
        if d <= search_radius and d < best_dist:
            nearest = v
            best_dist = d
    return nearest if nearest is not None else y


def _overlapping_row_segments(
    canvas_h: int,
    tile_h: int,
    overlap_px: int,
    h_proj: np.ndarray,
    valleys: list[int],
    snap_radius: int,
) -> list[tuple[int, int]]:
    """生成重叠纵条区间；nominal stride=tile_h-overlap，切线吸附空白谷值。"""
    if canvas_h <= 0:
        return []
    if canvas_h <= tile_h:
        return [(0, canvas_h)]
    stride = max(1, tile_h - overlap_px)
    segments: list[tuple[int, int]] = []
    i = 0
    while True:
        y0_nom = i * stride
        if y0_nom >= canvas_h:
            break
        y1_nom = min(y0_nom + tile_h, canvas_h)
        is_first = i == 0
        is_last = y1_nom >= canvas_h

        y0 = 0 if is_first else _snap_y_to_whitespace(y0_nom, h_proj, valleys, snap_radius)
        y1 = canvas_h if is_last else _snap_y_to_whitespace(y1_nom, h_proj, valleys, snap_radius)

        y0 = int(np.clip(y0, 0, canvas_h - 1))
        y1 = int(np.clip(y1, 1, canvas_h))
        if y1 <= y0:
            y0 = int(np.clip(y0_nom, 0, canvas_h - 1))
            y1 = int(np.clip(y1_nom, 1, canvas_h))
            if y1 <= y0:
                y1 = min(y0 + 1, canvas_h)
        segments.append((y0, y1))
        if is_last:
            break
        i += 1
    return segments


def _cut_crosses_text(y: int, h_proj: np.ndarray, band: int = 2) -> bool:
    """判断水平切线 y 是否穿过文本行。"""
    if len(h_proj) == 0:
        return False
    y = int(np.clip(y, 0, len(h_proj) - 1))
    thresh = float(h_proj.max()) * 0.05 if h_proj.max() > 0 else 0.0
    y0 = max(0, y - band)
    y1 = min(len(h_proj), y + band + 1)
    if np.any(h_proj[y0:y1] > thresh):
        return True
    if 0 < y < len(h_proj) - 1 and h_proj[y - 1] > thresh and h_proj[y + 1] > thresh:
        return True
    return False


def _best_valley_in_window(
    y_ideal: int,
    h_proj: np.ndarray,
    valleys: list[int],
    search_radius: int,
    low_thresh: float,
    min_gap: int = 24,
) -> int | None:
    """在 [y_ideal ± search_radius] 内找最接近 ideal 的行间空白中点；同距时优先更深谷值。"""
    y_min = max(0, y_ideal - search_radius)
    y_max = min(len(h_proj) - 1, y_ideal + search_radius)
    gap_centers = _inter_line_gap_centers(h_proj, min_gap)
    in_window = [(y, d) for y, d in gap_centers if y_min <= y <= y_max]
    if in_window:
        return min(in_window, key=lambda cd: (abs(cd[0] - y_ideal), -cd[1]))[0]
    in_window_legacy = [v for v in valleys if y_min <= v <= y_max]
    if in_window_legacy:
        return min(in_window_legacy, key=lambda v: abs(v - y_ideal))
    window = h_proj[y_min : y_max + 1]
    if len(window) == 0:
        return None
    local_idx = int(np.argmin(window))
    if window[local_idx] <= low_thresh:
        return y_min + local_idx
    return None


def _snapped_non_overlapping_row_segments(
    canvas_h: int,
    tile_h: int,
    h_proj: np.ndarray,
    search_radius: int = 400,
    min_segment: int = 800,
    min_gap: int = 24,
) -> list[tuple[int, int]]:
    """理想等距切线吸附到行间空白，无重叠纵条。"""
    if canvas_h <= 0:
        return []
    if canvas_h <= tile_h:
        return [(0, canvas_h)]

    valleys = _whitespace_valleys(h_proj, min_gap)
    low_thresh = float(h_proj.max()) * 0.05 if h_proj.max() > 0 else 0.0

    ideal_internals = list(range(tile_h, canvas_h, tile_h))
    snapped: list[int] = []
    for y_ideal in ideal_internals:
        y = y_ideal
        if _cut_crosses_text(y, h_proj):
            best = _best_valley_in_window(y, h_proj, valleys, search_radius, low_thresh)
            if best is not None:
                y = best
        snapped.append(y)

    cuts = [0] + snapped + [canvas_h]
    for i in range(1, len(cuts) - 1):
        cuts[i] = max(cuts[i], cuts[i - 1] + min_segment)
    for i in range(len(cuts) - 2, 0, -1):
        cuts[i] = min(cuts[i], cuts[i + 1] - min_segment)
    for i in range(1, len(cuts) - 1):
        cuts[i] = int(np.clip(cuts[i], cuts[i - 1] + 1, cuts[i + 1] - 1))

    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


@SPLIT.register("vertical_strip_2600_snap")
def split_vertical_strip_2600_snap(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """纵向条带切分（空白吸附）：与 vertical_strip_2600 同尺寸，切线吸附行间空白，无重叠。"""
    params = ctx.get_stage_params("split")
    tile_h = int(params.get("tile_h", _TILE_H))
    search_radius = int(params.get("snap_radius", 400))
    min_segment = int(params.get("min_segment", 800))
    min_gap = int(params.get("min_whitespace_gap", 24))

    w, h = ctx.img.size
    arr = np.array(ctx.img.convert("L"))
    inv = 255 - arr
    h_proj = inv.mean(axis=1)

    if w < _WIDTH_THRESHOLD:
        col_segs = [(0, w)]
    else:
        col_segs = _fixed_grid_axis(w, _TILE_W_WIDE)

    row_segs = _snapped_non_overlapping_row_segments(
        h, tile_h, h_proj, search_radius, min_segment, min_gap
    )

    tiles: list[Tile] = []
    tile_id = 0
    for y0, y1 in row_segs:
        for x0, x1 in col_segs:
            tile_bbox = (x0, y0, x1, y1)
            contained = [
                e
                for e in elements
                if e.bbox[0] >= x0 and e.bbox[1] >= y0 and e.bbox[2] <= x1 and e.bbox[3] <= y1
            ]
            tiles.append(Tile(tile_id=tile_id, bbox=tile_bbox, elements=contained))
            tile_id += 1

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    table_elements = [e for e in elements if e.kind == "table"]
    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="vertical_strip_2600_snap",
        meta={
            "num_elements": len(elements),
            "num_tables": len(table_elements),
            "tile_h": tile_h,
            "search_radius": search_radius,
            "min_segment": min_segment,
        },
    )


@SPLIT.register("vertical_strip_2600_overlap_snap")
def split_vertical_strip_2600_overlap_snap(ctx: RunContext, elements: list[Element]) -> ChunkPlan:
    """纵向条带切分（重叠 + 空白谷值吸附）：宽图 1600 列带，目标高 ~2600，相邻 tile 重叠。"""
    params = ctx.get_stage_params("split")
    tile_h = int(params.get("tile_h", _TILE_H))
    overlap_px = int(params.get("overlap_px", _DEFAULT_OVERLAP_PX))
    snap_radius = int(params.get("snap_radius", _DEFAULT_SNAP_RADIUS))
    min_gap = int(params.get("min_whitespace_gap", 24))

    w, h = ctx.img.size
    arr = np.array(ctx.img.convert("L"))
    inv = 255 - arr

    if w < _WIDTH_THRESHOLD:
        col_segs = [(0, w)]
    else:
        col_segs = _fixed_grid_axis(w, _TILE_W_WIDE)

    tiles: list[Tile] = []
    tile_id = 0
    for x0, x1 in col_segs:
        h_proj = inv[:, x0:x1].mean(axis=1)
        valleys = _whitespace_valleys(h_proj, min_gap)
        row_segs = _overlapping_row_segments(h, tile_h, overlap_px, h_proj, valleys, snap_radius)
        for y0, y1 in row_segs:
            tile_bbox = (x0, y0, x1, y1)
            contained = [
                e
                for e in elements
                if e.bbox[0] >= x0 and e.bbox[1] >= y0 and e.bbox[2] <= x1 and e.bbox[3] <= y1
            ]
            tiles.append(Tile(tile_id=tile_id, bbox=tile_bbox, elements=contained))
            tile_id += 1

    if not tiles:
        tiles.append(Tile(tile_id=0, bbox=(0, 0, w, h), elements=elements))

    table_elements = [e for e in elements if e.kind == "table"]
    return ChunkPlan(
        tiles=tiles,
        canvas_size=(w, h),
        strategy="vertical_strip_2600_overlap_snap",
        meta={
            "num_elements": len(elements),
            "num_tables": len(table_elements),
            "tile_h": tile_h,
            "overlap_px": overlap_px,
            "snap_radius": snap_radius,
            "stride": max(1, tile_h - overlap_px),
        },
    )


@register_trick("split", "pre", "snap_whitespace")
def trick_snap_whitespace(elements: list[Element], ctx: RunContext, params: dict) -> list[Element]:
    """占位：snap 到空白边界（当前透传）。"""
    return elements


@register_trick("split", "post", "full_coverage")
def trick_full_coverage(plan: ChunkPlan, ctx: RunContext, params: dict) -> ChunkPlan:
    """确保全画布覆盖：若存在 uncovered 区域则补 tile。"""
    w, h = plan.canvas_size
    covered = np.zeros((h, w), dtype=bool)
    for t in plan.tiles:
        x0, y0, x1, y1 = t.bbox
        covered[y0:y1, x0:x1] = True
    if covered.all():
        return plan
    # 补全画布
    if not any(t.bbox == (0, 0, w, h) for t in plan.tiles):
        plan.tiles.insert(
            0,
            Tile(tile_id=-1, bbox=(0, 0, w, h), elements=[], meta={"full_canvas": True}),
        )
        for i, t in enumerate(plan.tiles):
            t.tile_id = i
    return plan


@register_trick("split", "post", "table_atomic")
def trick_table_atomic(plan: ChunkPlan, ctx: RunContext, params: dict) -> ChunkPlan:
    """确保每个 table 元素独占 tile（简化版）。"""
    tables = [e for t in plan.tiles for e in t.elements if e.kind == "table"]
    existing = {t.bbox for t in plan.tiles}
    next_id = max((t.tile_id for t in plan.tiles), default=-1) + 1
    for te in tables:
        if te.bbox not in existing:
            plan.tiles.append(
                Tile(tile_id=next_id, bbox=te.bbox, elements=[te], meta={"atomic_table": True})
            )
            existing.add(te.bbox)
            next_id += 1
    return plan
