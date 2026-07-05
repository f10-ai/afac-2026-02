"""折叠表合并：段内水平 merge + 固定列 schema + 段间垂直 stack。"""

from __future__ import annotations

from collections import defaultdict

from tqdm import tqdm

from ..core.base import ChunkPlan, Tile
from ..core.context import RunContext
from ..core.registry import MERGE
from ..tools.merge import _tile_sort_key
from ..tools.table_merge_2d import (
    _group_table_tiles_by_position,
    _is_table_tile,
    _merge_table_group_by_content,
    _get_tile_text,
    _vstack_bands,
)
from ..tools.table_parse import normalize_cell, to_gt_html, build_gt_style_header


def _schema_col_count(tiles: list[Tile]) -> int:
    """从 grid col_lines / col_range 推断全表列数。"""
    for tile in tiles:
        n = tile.meta.get("fold_schema_cols")
        if n is not None and int(n) > 0:
            return int(n)
        grid_range = tile.meta.get("tile_grid_range") or {}
        col_idx = grid_range.get("col") or tile.meta.get("col_range") or []
        if col_idx:
            return max(int(c) for c in col_idx) + 1
        for el in tile.elements:
            if el.grid and el.grid.col_lines:
                return max(1, len(el.grid.col_lines) - 1)
    return 0


def _pad_matrix_to_schema(matrix: list[list[str]], n_cols: int) -> list[list[str]]:
    """尾部补空单元格以对齐固定列 schema。"""
    if n_cols <= 0 or not matrix:
        return matrix
    out: list[list[str]] = []
    for row in matrix:
        cells = [normalize_cell(c) for c in row]
        if len(cells) < n_cols:
            cells = cells + [""] * (n_cols - len(cells))
        elif len(cells) > n_cols:
            cells = cells[:n_cols]
        out.append(cells)
    return out


def _strip_duplicate_header_rows(
    top: list[list[str]],
    bottom: list[list[str]],
    header_row_count: int = 1,
) -> list[list[str]]:
    """去掉下一段重复表头行（按文本逐行比较）。"""
    if not bottom or header_row_count <= 0:
        return bottom
    start = 0
    n = min(header_row_count, len(top), len(bottom))
    for i in range(n):
        ta = [normalize_cell(c) for c in top[-(n - i)]]
        tb = [normalize_cell(c) for c in bottom[i]]
        if ta == tb:
            start = i + 1
        else:
            break
    return bottom[start:]


def _merge_folded_segment_bands(
    ctx: RunContext,
    tiles: list[Tile],
    schema_cols: int,
    pbar: tqdm | None = None,
) -> list[list[str]]:
    """单折 segment 内水平 merge（复用 table_html_2d 逻辑）。"""
    html = _merge_table_group_by_content(ctx, tiles, pbar=pbar)
    if not html.strip():
        return []
    from ..tools.table_parse import parse_table

    matrix = parse_table(html)
    if schema_cols > 0:
        matrix = _pad_matrix_to_schema(matrix, schema_cols)
    return matrix


def _merge_folded_table_tiles(
    ctx: RunContext,
    tiles: list[Tile],
    pbar: tqdm | None = None,
) -> str:
    """K 段折叠表：段内 hmerge → 段间 vstack（label/row_range 对齐 + 去重表头）。"""
    schema_cols = _schema_col_count(tiles)
    by_segment: dict[int, list[Tile]] = defaultdict(list)
    for tile in tiles:
        si = int(tile.meta.get("fold_segment_idx", 0))
        by_segment[si].append(tile)

    segment_matrices: list[list[list[str]]] = []
    for seg_idx in sorted(by_segment):
        seg_tiles = by_segment[seg_idx]
        matrix = _merge_folded_segment_bands(ctx, seg_tiles, schema_cols, pbar=pbar)
        if matrix:
            segment_matrices.append(matrix)

    if not segment_matrices:
        return ""

    matrix = segment_matrices[0]
    params = ctx.get_stage_params("merge")
    header_rows = int(params.get("header_row_count", 1))

    for seg_matrix in segment_matrices[1:]:
        trimmed = _strip_duplicate_header_rows(matrix, seg_matrix, header_rows)
        overlap_matrix = None
        matrix = _vstack_bands(matrix, trimmed, overlap_matrix=overlap_matrix)

    if schema_cols > 0:
        matrix = _pad_matrix_to_schema(matrix, schema_cols)

    caption = ""
    matrix, merges, hdr_rows = build_gt_style_header(matrix, caption)
    return to_gt_html(matrix, merges=merges, header_rows=hdr_rows)


@MERGE.register("table_html_2d_folded")
def merge_table_html_2d_folded(ctx: RunContext, plan: ChunkPlan) -> str:
    """折叠表 merge：带 fold_segment_idx 的表走段 stack，其余同 table_html_2d。"""
    text_tiles = [t for t in plan.tiles if not _is_table_tile(t)]
    table_tiles = [t for t in plan.tiles if _is_table_tile(t)]

    folded_groups: list[list[Tile]] = []
    normal_groups: list[list[Tile]] = []
    for group in _group_table_tiles_by_position(table_tiles):
        if any(t.meta.get("folded_table") for t in group):
            folded_groups.append(group)
        else:
            normal_groups.append(group)

    segments: list[tuple[int, int, str]] = []
    total = len(text_tiles) + sum(len(g) for g in folded_groups) + sum(len(g) for g in normal_groups)

    with tqdm(total=total, desc="Merge tiles (folded)", unit="tile") as pbar:
        for group in folded_groups:
            x0 = min(t.bbox[0] for t in group)
            y0 = min(t.bbox[1] for t in group)
            html = _merge_folded_table_tiles(ctx, group, pbar=pbar)
            if html.strip():
                segments.append((y0, x0, html))

        for tiles in normal_groups:
            x0 = min(t.bbox[0] for t in tiles)
            y0 = min(t.bbox[1] for t in tiles)
            html = _merge_table_group_by_content(ctx, tiles, pbar=pbar)
            if html.strip():
                segments.append((y0, x0, html))

        for tile in sorted(text_tiles, key=_tile_sort_key):
            text = _get_tile_text(ctx, tile)
            if text.strip():
                segments.append((tile.bbox[1], tile.bbox[0], text))
            x0, y0, _, _ = tile.bbox
            pbar.set_postfix(pos=f"{x0},{y0}", tile_id=tile.tile_id)
            pbar.update(1)

    segments.sort(key=lambda s: (s[0], s[1]))
    return "\n\n".join(content for _, _, content in segments if content.strip())
