"""表格切分后处理 trick。"""

from __future__ import annotations

from ..core.base import ChunkPlan
from ..core.context import RunContext
from ..core.trick import register_trick


@register_trick("split", "post", "inject_table_anchors")
def trick_inject_table_anchors(plan: ChunkPlan, ctx: RunContext, params: dict) -> ChunkPlan:
    """v2: 只动 tile_vlm_bbox 与 tile.bbox；tile_data_bbox / tile_grid_range 不变。

    当 tile 不含表头行（tile_grid_range.row[0] > 0）时向上拉少量表头作上下文，
    最多往上拉 context_max_header_rows 个估算行高的像素，且不超过表头线
    grid.row_lines[0]；左拉标签列同理（tile_grid_range.col[0] > 0）。
    """
    include_header = bool(params.get("context_include_header", True))
    include_label = bool(params.get("context_include_label", True))
    max_header_rows = int(params.get("context_max_header_rows", 2))
    max_label_cols = int(params.get("context_max_label_cols", 1))

    def _median_step(lines):
        gaps = [int(lines[i + 1]) - int(lines[i]) for i in range(len(lines) - 1)]
        gaps = [g for g in gaps if g > 0]
        if not gaps:
            return 0
        gaps.sort()
        mid = len(gaps) // 2
        return gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) // 2

    for tile in plan.tiles:
        if not tile.meta.get("atomic_table"):
            continue
        if not tile.elements:
            continue

        table = tile.elements[0]
        grid = table.grid
        if not grid:
            continue

        grid_range = tile.meta.get("tile_grid_range") or {
            "row": tile.meta.get("row_range", [])[:1] + tile.meta.get("row_range", [])[-1:],
            "col": tile.meta.get("col_range", [])[:1] + tile.meta.get("col_range", [])[-1:],
        }
        row_idx = grid_range.get("row") or []
        col_idx = grid_range.get("col") or []
        if not row_idx or not col_idx:
            continue

        data_bbox = tile.meta.get("tile_data_bbox") or tile.bbox
        x0, y0, x1, y1 = (int(v) for v in data_bbox)

        if include_header and row_idx[0] > 0 and grid.row_lines:
            row_lines = [int(v) for v in grid.row_lines]
            median_row_h = _median_step(row_lines)
            top_line = row_lines[0]
            if median_row_h > 0:
                y0_ctx = max(y0 - max_header_rows * median_row_h, top_line)
            else:
                y0_ctx = y0
            y0 = min(y0, y0_ctx)

        if include_label and col_idx[0] > 0 and grid.col_lines:
            col_lines = [int(v) for v in grid.col_lines]
            median_col_w = _median_step(col_lines)
            left_line = col_lines[0]
            if median_col_w > 0:
                x0_ctx = max(x0 - max_label_cols * median_col_w, left_line)
            else:
                x0_ctx = x0
            x0 = min(x0, x0_ctx)

        tile.bbox = (x0, y0, x1, y1)
        tile.meta["tile_vlm_bbox"] = (x0, y0, x1, y1)
        tile.meta["anchor_injected"] = True

    return plan
