"""Table 2D merge strategy: table_html_2d.

Merges table tiles using split-provided ``tile_grid_pos`` (col, row),
``col_range``, and ``row_range``. Horizontal bands use ``col_range`` overlap
for column skip and anchor-column join for row alignment; vertical bands skip
duplicate overlap rows at ``row_range`` boundaries.
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from ..core.base import ChunkPlan, Tile
from ..core.context import RunContext
from ..core.registry import MERGE
from .api_client import VLMClient, _looks_like_vlm_error
from .merge import _read_tile_md, _tile_sort_key
from .table_parse import (
    _is_numeric_label,
    build_gt_style_header,
    extract_prefix_text,
    normalize_cell,
    parse_table,
    to_gt_html,
)

_CAPTION_KEYWORDS = ("周年末", "表", "年度", "期")


def _is_table_tile(tile: Tile) -> bool:
    return bool(tile.meta.get("atomic_table"))


def _get_tile_text(ctx: RunContext, tile: Tile) -> str:
    text = _read_tile_md(tile)
    if text is not None:
        if _looks_like_vlm_error(text):
            text = ""
        return text

    vlm_cfg = ctx.config.get("vlm", {})
    client = VLMClient(
        api_url=vlm_cfg.get("url"),
        user_id=vlm_cfg.get("user_id"),
        api_key=vlm_cfg.get("api_key"),
        max_workers=vlm_cfg.get("max_workers", 2),
    )
    use_vlm = vlm_cfg.get("enabled", False)
    if use_vlm and client.api_key:
        x0, y0, x1, y1 = tile.bbox
        crop = ctx.img.crop((x0, y0, x1, y1))
        file_name = f"tile_{tile.tile_id:03d}.png"
        text = client.parse_image(crop, file_name)
        if _looks_like_vlm_error(text):
            text = ""
        return text

    if tile.elements:
        return "\n\n".join(e.content for e in tile.elements if e.content)
    return f"<!-- tile {tile.tile_id} bbox={tile.bbox} -->"


def _trim_matrix(matrix: list[list[str]]) -> list[list[str]]:
    """Trim empty edge rows/cols; preserve row count for row_range alignment."""
    rows = [[normalize_cell(cell) for cell in row] for row in matrix if row]

    while rows and not any(normalize_cell(c) for c in rows[0]):
        rows.pop(0)
    while rows and not any(normalize_cell(c) for c in rows[-1]):
        rows.pop()

    if not rows:
        return []

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]

    keep_cols = [
        c
        for c in range(width)
        if any(normalize_cell(row[c]) for row in padded)
    ]
    if not keep_cols:
        return []

    return [[row[c] for c in keep_cols] for row in padded]


def _matrix_from_tile(ctx: RunContext, tile: Tile) -> tuple[str, list[list[str]]]:
    raw = _get_tile_text(ctx, tile)
    prefix, table_part = extract_prefix_text(raw)
    matrix = parse_table(table_part or raw)
    matrix = _trim_matrix(matrix)
    matrix = _validate_tile_matrix(tile, matrix)
    return prefix, matrix


def _validate_tile_matrix(
    tile: Tile, matrix: list[list[str]]
) -> list[list[str]]:
    """M5: VLM 输出形态校验——对畸形行 pad/标记，拦截截断行与多读列/行。

    依据 tile 的 col_range / row_range 期望宽度/行数：
    * 行 cell 数 < 期望 col 宽度：VLM 截断（mid-row cut-off），右侧补空到期望宽，
      避免后续 hstack 把右 tile 值顶错位（8ff row48 症状）。
    * 行 cell 数 > 期望 col 宽度：VLM 多读列，截到期望宽（3fa 右 tile 多读男性列）。
    * 行数 > 期望 row 数：VLM 多读行，截到期望行数（不丢真实数据，截多余尾行）。
    * 行数 < 期望 row 数：保留，由 _backfill_matrix 在 band 聚合时补齐。
    期望值缺失时不做强制裁剪，仅做宽度对齐 pad。
    """
    if not matrix:
        return matrix
    col_range = _col_range_of(tile)
    row_range = _row_range_of(tile)
    expected_w = len(col_range) if col_range else 0
    expected_h = len(row_range) if row_range else 0
    out: list[list[str]] = []
    for row in matrix:
        if expected_w > 0:
            if len(row) < expected_w:
                row = list(row) + [""] * (expected_w - len(row))
            elif len(row) > expected_w:
                row = list(row[:expected_w])
        out.append(row)
    if expected_h > 0 and len(out) > expected_h:
        out = out[:expected_h]
    return out


def _same_table_component(a: Tile, b: Tile, margin: int = 64) -> bool:
    ax0, ay0, ax1, ay1 = a.bbox
    bx0, by0, bx1, by1 = b.bbox

    return not (
        ax1 + margin < bx0
        or bx1 + margin < ax0
        or ay1 + margin < by0
        or by1 + margin < ay0
    )


def _group_table_tiles_by_position(tiles: list[Tile]) -> list[list[Tile]]:
    groups: list[list[Tile]] = []
    seen: set[int] = set()

    for tile in sorted(tiles, key=_tile_sort_key):
        if tile.tile_id in seen:
            continue

        seen.add(tile.tile_id)
        stack = [tile]
        group: list[Tile] = []

        while stack:
            cur = stack.pop()
            group.append(cur)

            for other in tiles:
                if other.tile_id in seen:
                    continue
                if any(_same_table_component(other, member) for member in group + stack):
                    seen.add(other.tile_id)
                    stack.append(other)

        groups.append(sorted(group, key=_tile_sort_key))

    return groups


def _tile_grid_pos(tile: Tile) -> tuple[int, int]:
    pos = tile.meta.get("tile_grid_pos") or [0, 0]
    tx = int(pos[0]) if pos else 0
    ty = int(pos[1]) if len(pos) > 1 else 0
    return tx, ty


def _row_range_of(tile: Tile) -> list[int]:
    """Row range accessor: prefer tile_grid_range (full index list), fall back to legacy row_range."""
    grid_range = tile.meta.get("tile_grid_range") or {}
    row_idx = grid_range.get("row")
    if row_idx:
        return [int(v) for v in row_idx]
    return list(tile.meta.get("row_range") or [])


def _col_range_of(tile: Tile) -> list[int]:
    """Col range accessor: prefer tile_grid_range (full index list), fall back to legacy col_range."""
    grid_range = tile.meta.get("tile_grid_range") or {}
    col_idx = grid_range.get("col")
    if col_idx:
        return [int(v) for v in col_idx]
    return list(tile.meta.get("col_range") or [])


def _tile_data_bbox(tile: Tile) -> tuple[int, int, int, int]:
    """Data bbox accessor: prefer tile_data_bbox, fall back to tile.bbox."""
    raw = tile.meta.get("tile_data_bbox") or tile.bbox
    return tuple(int(v) for v in raw)  # type: ignore[return-value]


def _group_tiles_by_grid_row(tiles: list[Tile]) -> list[list[Tile]]:
    """Group table tiles by tile_grid_pos row index; sort each row by col index."""
    by_row: dict[int, list[Tile]] = {}
    for tile in tiles:
        _, ty = _tile_grid_pos(tile)
        by_row.setdefault(ty, []).append(tile)
    return [
        sorted(by_row[ty], key=lambda t: _tile_grid_pos(t)[0])
        for ty in sorted(by_row)
    ]


def _boundary_overlap_index(left: list[int], right: list[int]) -> int | None:
    """Shared logical index at the boundary between adjacent tile ranges."""
    if not left or not right:
        return None
    shared = set(left) & set(right)
    if shared:
        return max(shared)
    if left[-1] == right[0]:
        return left[-1]
    return None


def _col_skip_from_ranges(left_range: list[int], right_range: list[int]) -> int:
    """Leading columns to skip on *right* from shared ``col_range`` indices."""
    shared = set(left_range) & set(right_range)
    if not shared:
        return 0
    skip = 0
    for col in right_range:
        if col in shared:
            skip += 1
        else:
            break
    return skip


def _left_anchor_index(
    left_col_range: list[int],
    overlap_col: int | None,
    left_width: int,
) -> int | None:
    """Local column index on the left tile used as the horizontal join anchor."""
    if left_width <= 0:
        return None
    if overlap_col is not None and overlap_col in left_col_range:
        idx = left_col_range.index(overlap_col)
        if idx < left_width:
            return idx
    return left_width - 1


def _right_anchor_index(right_col_range: list[int], overlap_col: int | None) -> int:
    """Local column index on the right tile holding the anchor value."""
    if overlap_col is not None and overlap_col in right_col_range:
        return right_col_range.index(overlap_col)
    return 0


def _col_signatures(matrix: list[list[str]]) -> list[tuple[str, ...]]:
    """Per-column normalized cell tuples for sequence alignment."""
    if not matrix:
        return []
    width = max(len(row) for row in matrix)
    return [
        tuple(normalize_cell(row[c]) if c < len(row) else "" for row in matrix)
        for c in range(width)
    ]


def _longest_suffix_prefix_match(a: list, b: list) -> int:
    """Longest k where a[-k:] == b[:k]."""
    max_k = min(len(a), len(b))
    for k in range(max_k, 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


def _fuzzy_suffix_prefix_match(a: list, b: list, tol: int = 1) -> int:
    """M3: 严格 suffix-prefix 失败时的容错匹配——允许最多 tol 个元素错位/缺失。

    用于 vstack overlap 签名匹配，吸收 VLM 行数 1 行偏差（如 3fa 末 band
    overlap 17 行 vs 右 tile 16 行）。返回最长 k 使得 a[-k:] 与 b[:k] 长度一致
    且逐元素相等数 >= k-tol（即最多 tol 个不匹配）。hstack 仍用严格匹配。
    """
    max_k = min(len(a), len(b))
    for k in range(max_k, 0, -1):
        a_tail = a[-k:]
        b_head = b[:k]
        mism = sum(1 for x, y in zip(a_tail, b_head) if x != y)
        if mism <= tol:
            return k
    return 0


def _row_anchor_key_prefix(row: list[str], width: int) -> tuple[str, ...]:
    """M2: 取 row 前 width 列计算 anchor-key，使 band 行与 overlap 条带元数对齐。

    overlap 条带只覆盖 band 的左侧若干列，全行 anchor-key 元数 > overlap 元数
    会导致 suffix-prefix 严格逐元素比较永远归零（3fa 重复行根因）。截到 overlap
    宽度后两侧元数一致，匹配恢复。
    """
    if width <= 0 or width >= len(row):
        return _row_anchor_key(row)
    return tuple(
        normalize_cell(c) for c in row[:width] if _is_numeric_label(normalize_cell(c))
    )


def _overlap_strip_bbox(
    tile_a: Tile,
    tile_b: Tile,
    *,
    min_span: int = 4,
) -> tuple[int, int, int, int] | None:
    """Pixel intersection of two adjacent tile bboxes (overlap strip)."""
    ax0, ay0, ax1, ay1 = tile_a.bbox
    bx0, by0, bx1, by1 = tile_b.bbox
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 - x0 < min_span or y1 - y0 < min_span:
        return None
    return x0, y0, x1, y1


def _overlap_strip_bbox_v2(
    tile_a: Tile,
    tile_b: Tile,
    *,
    min_span: int = 4,
) -> tuple[int, int, int, int] | None:
    """v2: 用 tile_data_bbox（不含 anchor 扩展）计算 overlap strip。"""
    ax0, ay0, ax1, ay1 = _tile_data_bbox(tile_a)
    bx0, by0, bx1, by1 = _tile_data_bbox(tile_b)
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 - x0 < min_span or y1 - y0 < min_span:
        return None
    return x0, y0, x1, y1


def _overlap_strip_md_path(tile_a: Tile, tile_b: Tile) -> Path | None:
    """Resolve pre-computed overlap strip markdown from a tile md_path."""
    min_id = min(tile_a.tile_id, tile_b.tile_id)
    max_id = max(tile_a.tile_id, tile_b.tile_id)
    name = f"overlap_{min_id:03d}_{max_id:03d}.md"
    for tile in (tile_a, tile_b):
        md_path = tile.meta.get("md_path")
        if md_path:
            candidate = Path(md_path).parent / name
            if candidate.is_file():
                return candidate
    return None


def _matrix_from_overlap_strip(
    ctx: RunContext,
    tile_a: Tile,
    tile_b: Tile,
) -> list[list[str]] | None:
    """Load overlap strip matrix from split-stage VLM markdown when available."""
    md_path = _overlap_strip_md_path(tile_a, tile_b)
    if md_path is not None:
        raw = md_path.read_text(encoding="utf-8")
        _, table_part = extract_prefix_text(raw)
        matrix = parse_table(table_part or raw)
        trimmed = _trim_matrix(matrix)
        return trimmed or None

    bbox = _overlap_strip_bbox_v2(tile_a, tile_b)
    if bbox is None:
        return None
    col_range = _col_range_of(tile_a) or _col_range_of(tile_b)
    row_range = _row_range_of(tile_a) or _row_range_of(tile_b)
    label_cols = list(tile_a.meta.get("label_cols") or tile_b.meta.get("label_cols") or [])
    sup = Tile(
        tile_id=-(max(tile_a.tile_id, tile_b.tile_id) + 1000),
        bbox=bbox,
        meta={
            "col_range": col_range,
            "row_range": row_range,
            "label_cols": label_cols,
        },
    )
    _, matrix = _matrix_from_tile(ctx, sup)
    return matrix or None


def _vertical_neighbor_tiles(
    prev_row: list[Tile],
    curr_row: list[Tile],
) -> tuple[Tile, Tile] | None:
    """Pick aligned col-neighbor pair for vertical overlap strip OCR."""
    if not prev_row or not curr_row:
        return None
    prev_by_col = {_tile_grid_pos(t)[0]: t for t in prev_row}
    curr_by_col = {_tile_grid_pos(t)[0]: t for t in curr_row}
    shared = set(prev_by_col) & set(curr_by_col)
    if shared:
        col = min(shared)
        return prev_by_col[col], curr_by_col[col]
    return prev_row[0], curr_row[0]


def _hstack_by_col_range_anchor(
    left: list[list[str]] | None,
    right: list[list[str]],
    left_col_range: list[int],
    right_col_range: list[int],
    *,
    overlap_matrix: list[list[str]] | None = None,
) -> list[list[str]]:
    """Horizontally merge two band matrices using col_range skip + anchor join."""
    if not right:
        return left or []
    if not left:
        return right

    skip = _col_skip_from_ranges(left_col_range, right_col_range)
    overlap_col = _boundary_overlap_index(left_col_range, right_col_range)
    left_width = max(len(row) for row in left)
    left_anchor = _left_anchor_index(left_col_range, overlap_col, left_width)
    right_anchor = _right_anchor_index(right_col_range, overlap_col)

    if overlap_matrix:
        left_sigs = _col_signatures(left)
        overlap_sigs = _col_signatures(overlap_matrix)
        right_sigs = _col_signatures(right)
        ov_right = _longest_suffix_prefix_match(overlap_sigs, right_sigs)
        if ov_right > 0:
            skip = max(skip, ov_right)

    # Row join is always positional: the same logical row in two adjacent
    # column tiles sits at the same row index. Anchor-key matching is wrong for
    # hstack because the two tiles carry different columns, so their integer
    # anchor keys never correspond (e.g. left=(产品,年龄), right=(年龄,行号)),
    # and key mismatch silently drops the entire left side. Positional join
    # preserves both sides; row-count mismatch is handled by padding the shorter
    # side with empty cells below.
    # Positional join: align left[i] with right[i]; pad missing sides.
    # M4: 拼接前对短右行 pad 到期望右尾宽度，避免 VLM 截断的短行把后续 tile 值
    # 顶错位（8ff row48：tile_004 末行截断 9 cell 应 13，positional 把右值左移）。
    right_width = max(len(row) for row in right)
    tail_width = right_width - skip if skip else right_width
    n = max(len(left), len(right))
    merged: list[list[str]] = []
    for i in range(n):
        if i < len(left):
            lpart = list(left[i])
        else:
            lpart = [""] * left_width
        if i < len(right):
            rrow = right[i]
            rpart = list(rrow[skip:]) if skip else list(rrow)
            if len(rpart) < tail_width:
                rpart = rpart + [""] * (tail_width - len(rpart))
        else:
            rpart = [""] * tail_width
        merged.append(lpart + rpart)

    return merged


def _row_anchor_key(row: list[str]) -> tuple[str, ...]:
    """Stable row identity from integer cells (age, period, fixed codes).

    Vertical neighbours often re-OCR the same boundary row with slightly
    different decimal values; matching on the full row tuple therefore fails
    to drop the duplicate. Restricting the key to the integer (anchor) cells
    keeps (age, period) alignment while ignoring value drift.
    """
    return tuple(
        normalize_cell(c) for c in row if _is_numeric_label(normalize_cell(c))
    )


def _leading_empty_count(row: list[str]) -> int:
    """Number of consecutive empty (after normalize) leading cells in a row."""
    n = 0
    for cell in row:
        if not normalize_cell(cell):
            n += 1
        else:
            break
    return n


def _is_empty_label_duplicate(row_a: list[str], row_b: list[str]) -> bool:
    """True when *row_a* and *row_b* are the same boundary row, one of them a
    positional backfill copy whose leading label cells are empty.

    Triggers only under strict conditions so normal tables are unaffected:
      * the two rows have *different* leading-empty counts (so one side is the
        "empty-label" copy and the other the "full-label" copy);
      * the empty side's leading-empty count is substantial (>= half the row
        width, or >= 2 and strictly greater than the other side);
      * the full side is itself actually full (its leading-empty count is below
        half the width) -- both-empty pairs never trigger;
      * the data columns aligned by column index from the empty side's first
        non-empty cell match exactly after ``normalize_cell`` (trailing empty
        cells tolerated by padding the shorter slice).

    Both-full pairs (e.g. 8ff15f9a boundary rows whose first column is a row
    number) have equal leading-empty counts and never trigger, so they keep
    going through the normal ``_row_anchor_key`` dedup path.
    """
    width = max(len(row_a), len(row_b))
    if width == 0:
        return False
    a = list(row_a) + [""] * (width - len(row_a))
    b = list(row_b) + [""] * (width - len(row_b))
    a_lead = _leading_empty_count(a)
    b_lead = _leading_empty_count(b)
    if a_lead == b_lead:
        return False

    if a_lead > b_lead:
        empty_row, full_row, lead = a, b, a_lead
    else:
        empty_row, full_row, lead = b, a, b_lead

    half = width / 2
    if not (lead >= half or (lead >= 2 and lead > min(a_lead, b_lead))):
        return False
    # Reject both-empty: the "full" side must actually carry leading labels.
    if _leading_empty_count(full_row) >= half:
        return False

    empty_data = [normalize_cell(c) for c in empty_row[lead:]]
    full_data = [normalize_cell(c) for c in full_row[lead:]]
    m = max(len(empty_data), len(full_data))
    empty_data += [""] * (m - len(empty_data))
    full_data += [""] * (m - len(full_data))
    return empty_data == full_data


def _is_empty_label_row(row: list[str]) -> bool:
    """True when *row* looks like an empty-label backfill copy: a majority of
    its leading cells are empty (so the label columns were lost) but it still
    carries some non-empty data behind them."""
    width = len(row)
    if width < 2:
        return False
    lead = _leading_empty_count(row)
    if lead < 2 or lead * 2 < width:
        return False
    return any(normalize_cell(c) for c in row[lead:])


def _drop_empty_label_boundary(
    top: list[list[str]],
    bottom: list[list[str]],
    start: int,
    *,
    window: int = 6,
) -> tuple[list[list[str]], int]:
    """Drop an empty-label duplicate at the top/bottom boundary.

    First compares ``top[-1]`` with ``bottom[start]`` directly. When the
    boundary pair itself is not a duplicate but one side is an empty-label
    backfill copy, scans a small window across the boundary for the matching
    full-label row (the empty-label copy's data columns match a near-by
    full-label row that the anchor-key dedup missed because of a label-shift).
    Only drops the empty-label copy; never touches a full-label row, so normal
    tables (e.g. 8ff15f9a whose boundary rows all carry a leading row number)
    are unaffected.
    """
    if not top or start >= len(bottom):
        return top, start
    t_row = top[-1]
    b_row = bottom[start]

    if _is_empty_label_duplicate(t_row, b_row):
        if _leading_empty_count(t_row) > _leading_empty_count(b_row):
            top = top[:-1]
        else:
            start += 1
        return top, start

    # top[-1] is an empty-label copy: find its full-label match inside bottom.
    if _is_empty_label_row(t_row):
        for k in range(start, min(len(bottom), start + window)):
            if _is_empty_label_duplicate(t_row, bottom[k]):
                top = top[:-1]
                return top, start

    # bottom[start] is an empty-label copy: find its full-label match in top tail.
    if _is_empty_label_row(b_row):
        for k in range(len(top) - 1, max(-1, len(top) - window - 1), -1):
            if _is_empty_label_duplicate(top[k], b_row):
                start += 1
                return top, start

    return top, start


def _vstack_bands(
    top: list[list[str]] | None,
    bottom: list[list[str]],
    *,
    overlap_row: int | None = None,
    max_overlap_rows: int = 12,
    overlap_matrix: list[list[str]] | None = None,
) -> list[list[str]]:
    """Vertically merge two bands, skipping duplicate boundary rows.

    Duplicate detection uses :func:`_row_anchor_key` so that boundary rows
    re-OCR'd by the lower band with differing decimal values are still
    recognised as duplicates of the upper band's rows and dropped.
    """
    if not bottom:
        return top or []
    if not top:
        return bottom

    if overlap_matrix:
        # M2: overlap 条带只覆盖 band 左侧若干列，band 行 anchor-key 截到 overlap
        # 宽度，使两侧元数一致（3fa overlap 4 列→(3,age) 2-tuple vs band 6 列→3-tuple
        # 归零根因）。
        overlap_width = max((len(r) for r in overlap_matrix), default=0)
        top_sigs = [_row_anchor_key_prefix(row, overlap_width) for row in top]
        overlap_sigs = [_row_anchor_key(row) for row in overlap_matrix]
        bottom_sigs = [_row_anchor_key_prefix(row, overlap_width) for row in bottom]
        top_match = _longest_suffix_prefix_match(top_sigs, overlap_sigs)
        bot_match = _longest_suffix_prefix_match(overlap_sigs, bottom_sigs)
        # M3: 严格匹配归零时用容错匹配吸收 1 行偏差（3fa 末 band 17 vs 16 行）。
        # 容错 k 上限 max_overlap_rows，防止大段 over-skip。
        if bot_match == 0:
            fz = _fuzzy_suffix_prefix_match(overlap_sigs, bottom_sigs, tol=1)
            bot_match = min(fz, max_overlap_rows) if fz > 0 else 0
        if top_match == 0:
            fz = _fuzzy_suffix_prefix_match(top_sigs, overlap_sigs, tol=1)
            top_match = min(fz, max_overlap_rows) if fz > 0 else 0
        start = 0
        if bot_match > 0:
            start = bot_match
        elif top_match > 0:
            recent_keys: set[tuple[str, ...]] = {
                key for key in top_sigs[-top_match:] if key
            }
            while start < len(bottom):
                key = bottom_sigs[start]
                if key and key in recent_keys:
                    start += 1
                else:
                    break
        else:
            # M1: overlap 签名双零容忍回退——不要 start=0 放过，回退到 recent_keys
            # 扫描（无 overlap 那条分支），用 top 末尾 anchor-key 集 dedup bottom
            # 前导重复行（3fa 重复行真因：元数不一致归零→放过→age 重复）。
            recent_keys = {
                _row_anchor_key_prefix(row, overlap_width)
                for row in top[-max_overlap_rows:]
                if any(normalize_cell(c) for c in row)
            }
            limit = max_overlap_rows if overlap_row is not None else 1
            while start < len(bottom) and start < limit:
                key = _row_anchor_key_prefix(bottom[start], overlap_width)
                if key and key in recent_keys:
                    start += 1
                else:
                    break
        top, start = _drop_empty_label_boundary(top, bottom, start)
        return top + bottom[start:]

    recent_keys: set[tuple[str, ...]] = {
        _row_anchor_key(row)
        for row in top[-max_overlap_rows:]
        if any(normalize_cell(c) for c in row)
    }
    limit = max_overlap_rows if overlap_row is not None else 1
    start = 0
    while start < len(bottom) and start < limit:
        key = _row_anchor_key(bottom[start])
        if key and key in recent_keys:
            start += 1
        else:
            break
    top, start = _drop_empty_label_boundary(top, bottom, start)
    return top + bottom[start:]


def _pick_table_caption(ty0_prefixes: list[str]) -> str:
    """从 ty=0 tile 前缀中选取 colspan 表头文案。"""
    lines: list[str] = []
    for prefix in ty0_prefixes:
        for line in prefix.splitlines():
            s = line.strip()
            if s:
                lines.append(s)

    for line in lines:
        if any(kw in line for kw in _CAPTION_KEYWORDS):
            return line

    if lines:
        return lines[-1]
    return ""


def _table_bbox_of(tiles: list[Tile]) -> tuple[int, int, int, int] | None:
    """Extract the full table bbox from the atomic_table tile meta."""
    for tile in tiles:
        bbox = tile.meta.get("table_bbox")
        if bbox and len(bbox) == 4:
            return tuple(int(v) for v in bbox)
    return None


def _supplemental_bottom_band(
    ctx: RunContext,
    last_row_tiles: list[Tile],
    table_bbox: tuple[int, int, int, int],
    pbar: tqdm | None = None,
) -> list[list[str]] | None:
    """Re-VLM the uncovered table tail when the last split band stops short.

    The split step estimates the table row count to size vertical tiles; when
    that estimate is low (e.g. 63 logical rows vs ~92 real), the bottom band's
    bbox ends above the real table bottom and the trailing rows are never sent
    to the VLM. This crops the uncovered strip -- mirroring the last band's
    horizontal (col_range) layout -- and parses it as an extra band.
    """
    if not last_row_tiles or not table_bbox:
        return None

    last_y1 = max(t.bbox[3] for t in last_row_tiles)
    _, ty0, _, ty1 = table_bbox
    if ty1 - last_y1 <= 50:
        return None

    # Small upward overlap so a partially-captured boundary row is re-grabbed;
    # _vstack_bands dedup drops the re-OCR'd duplicate.
    overlap_buffer = 120
    try:
        img_h = ctx.img.height
    except Exception:
        img_h = ty1
    crop_y0 = max(ty0, last_y1 - overlap_buffer)
    crop_y1 = min(ty1, img_h)
    if crop_y1 - crop_y0 <= 30:
        return None

    band: list[list[str]] | None = None
    prev_col_range: list[int] = []
    for tile in sorted(last_row_tiles, key=lambda t: _tile_grid_pos(t)[0]):
        x0, _, x1, _ = _tile_data_bbox(tile)
        col_range = _col_range_of(tile)
        label_cols = list(tile.meta.get("label_cols") or [])
        sup = Tile(
            tile_id=-(tile.tile_id + 1),
            bbox=(x0, crop_y0, x1, crop_y1),
            meta={
                "col_range": col_range,
                "label_cols": label_cols,
                "tile_grid_pos": _tile_grid_pos(tile),
            },
        )
        _, matrix = _matrix_from_tile(ctx, sup)
        if band is None:
            band = matrix
        else:
            band = _hstack_by_col_range_anchor(
                band, matrix, prev_col_range, col_range
            )
        prev_col_range = col_range

        if pbar is not None:
            pbar.set_postfix(pos=f"{x0},{crop_y0}", tile_id="sup")
            pbar.update(1)

    return band or None


def _extract_label_integers(text: str) -> list[int]:
    """从 raw 文本提取整数行标签（行号/年龄/序号），按出现顺序去重保留。"""
    labels: list[int] = []
    seen: set[int] = set()
    for tok in text.replace("<", " ").replace(">", " ").replace("|", " ").split():
        c = normalize_cell(tok)
        if c and _is_numeric_label(c):
            try:
                v = int(c)
            except ValueError:
                continue
            if v not in seen:
                seen.add(v)
                labels.append(v)
    return labels


def _tile_label_integers(ctx: RunContext, tile: Tile) -> list[int]:
    """读 tile raw 文本，提取整数行标签。"""
    raw = _get_tile_text(ctx, tile)
    if not raw:
        return []
    return _extract_label_integers(raw)


def _backfill_matrix(
    matrix: list[list[str]] | None,
    n_rows: int,
    n_cols: int,
    labels: list[int] | None = None,
) -> list[list[str]]:
    """空/过短矩阵补齐到 n_rows × n_cols 空单元格；过长不截断。

    若提供 ``labels`` 且原矩阵为空，把标签依次填入每行第 0 列（保留行身份）。
    """
    if n_rows <= 0:
        return matrix or []
    if not matrix:
        out: list[list[str]] = []
        for i in range(n_rows):
            row = [""] * n_cols
            if labels and i < len(labels):
                row[0] = str(labels[i])
            out.append(row)
        return out
    out = [list(row) + [""] * max(0, n_cols - len(row)) for row in matrix]
    while len(out) < n_rows:
        out.append([""] * n_cols)
    return out


def _merge_table_group_by_content(
    ctx: RunContext,
    tiles: list[Tile],
    pbar: tqdm | None = None,
) -> str:
    ty0_prefixes: list[str] = []
    band_results: list[tuple[list[list[str]], list[int]]] = []

    grid_rows = _group_tiles_by_grid_row(tiles)

    last_label = 0  # 跨 band 累计的最大行标签，用于剥离 inject 上下文重复标签

    for row_tiles in grid_rows:
        row_range = _row_range_of(row_tiles[0])

        # 1) 一次性读取本 band 所有 tile 的 prefix/matrix/col_range
        tile_data: list[tuple[Tile, str, list[list[str]], list[int]]] = []
        for tile in row_tiles:
            _, ty = _tile_grid_pos(tile)
            prefix, matrix = _matrix_from_tile(ctx, tile)
            if prefix and ty == 0 and prefix not in ty0_prefixes:
                ty0_prefixes.append(prefix)
            col_range = _col_range_of(tile)
            tile_data.append((tile, prefix, matrix, col_range))
            if pbar is not None:
                x0, y0, _, _ = tile.bbox
                pbar.set_postfix(pos=f"{x0},{y0}", tile_id=tile.tile_id)
                pbar.update(1)

        # 2) 确定本 band 权威行数 N，优先级：标签列 tile > 非空兄弟最大行数 > row_range 跨度
        n_target = 0
        own_labels: list[int] = []
        label_tile = row_tiles[0] if row_tiles else None
        has_label_col = bool(
            label_tile
            and (label_tile.meta.get("label_cols") or label_tile.meta.get("label_in_tile"))
        )
        if has_label_col and label_tile is not None:
            labels = _tile_label_integers(ctx, label_tile)
            own_labels = [v for v in labels if v > last_label]
            if own_labels:
                n_target = len(own_labels)
                last_label = max(last_label, max(own_labels))
        if n_target == 0:
            for _, _, mx, _ in tile_data:
                if mx:
                    n_target = max(n_target, len(mx))
        if n_target == 0 and row_range:
            n_target = max(1, row_range[-1] - row_range[0] + 1)

        # 3) 回填空/过短 tile 后按位置 hstack
        band: list[list[str]] | None = None
        prev_col_range: list[int] | None = None
        prev_tile: Tile | None = None
        for idx, (tile, _prefix, matrix, col_range) in enumerate(tile_data):
            ncols = max(1, len(col_range)) if col_range else (len(matrix[0]) if matrix else 1)
            if n_target > 0:
                inject_labels = own_labels if (idx == 0 and has_label_col and not matrix) else None
                matrix = _backfill_matrix(matrix, n_target, ncols, labels=inject_labels)
            if band is None:
                band = matrix
            else:
                overlap_matrix = (
                    _matrix_from_overlap_strip(ctx, prev_tile, tile)
                    if prev_tile is not None
                    else None
                )
                band = _hstack_by_col_range_anchor(
                    band,
                    matrix,
                    prev_col_range or [],
                    col_range,
                    overlap_matrix=overlap_matrix,
                )
            prev_col_range = col_range
            prev_tile = tile

        # 4) 永不静默丢 band：N>0 但 band 仍空时合成 N 行空行
        if n_target > 0 and not band:
            total_cols = sum(len(cd[3]) for cd in tile_data if cd[3]) or 1
            band = _backfill_matrix(None, n_target, total_cols, labels=own_labels or None)
        if band:
            band_results.append((band, row_range))

    # Recover table tail missed by the split's row-count estimate: when the
    # last band's tiles don't reach the table's bottom edge, VLM the gap and
    # append it as a final band that shares the boundary row index so the
    # vstack overlap dedup strips the re-OCR'd leading rows.
    if grid_rows and band_results:
        table_bbox = _table_bbox_of(grid_rows[-1])
        if table_bbox:
            sup_band = _supplemental_bottom_band(
                ctx, grid_rows[-1], table_bbox, pbar=pbar
            )
            if sup_band:
                prev_row_range = band_results[-1][1]
                anchor = prev_row_range[-1] if prev_row_range else 0
                sup_row_range = [anchor] + [
                    anchor + 1 + i for i in range(max(0, len(sup_band) - 1))
                ]
                band_results.append((sup_band, sup_row_range))

    if not band_results:
        return ""

    matrix = band_results[0][0]
    prev_row_range = band_results[0][1]
    prev_row_tiles = grid_rows[0] if grid_rows else []
    for band_idx, (band, row_range) in enumerate(band_results[1:], start=1):
        overlap_row = _boundary_overlap_index(prev_row_range, row_range)
        overlap_matrix = None
        if prev_row_tiles and band_idx < len(grid_rows):
            pair = _vertical_neighbor_tiles(prev_row_tiles, grid_rows[band_idx])
            if pair is not None:
                overlap_matrix = _matrix_from_overlap_strip(ctx, pair[0], pair[1])
        matrix = _vstack_bands(
            matrix,
            band,
            overlap_row=overlap_row,
            overlap_matrix=overlap_matrix,
        )
        prev_row_range = row_range
        if band_idx < len(grid_rows):
            prev_row_tiles = grid_rows[band_idx]

    if not matrix:
        return ""

    caption = _pick_table_caption(ty0_prefixes)
    matrix, merges, header_rows = build_gt_style_header(matrix, caption)
    return to_gt_html(matrix, merges=merges, header_rows=header_rows)


def _is_borderless_plan(plan: ChunkPlan) -> bool:
    for tile in plan.tiles:
        if tile.meta.get("borderless_slanet"):
            return True
        for el in tile.elements:
            if el.kind == "table" and el.meta.get("borderless_slanet"):
                return True
    return False


@MERGE.register("table_html_2d")
def merge_table_html_2d(ctx: RunContext, plan: ChunkPlan) -> str:
    text_tiles = [t for t in plan.tiles if not _is_table_tile(t)]
    table_tiles = [t for t in plan.tiles if _is_table_tile(t)]
    borderless = _is_borderless_plan(plan)

    if borderless:
        table_parts: list[str] = []
        text_parts: list[str] = []

        with tqdm(total=len(text_tiles) + len(table_tiles), desc="Merge tiles", unit="tile") as pbar:
            for tiles in _group_table_tiles_by_position(table_tiles):
                html = _merge_table_group_by_content(ctx, tiles, pbar=pbar)
                if html.strip():
                    table_parts.append(html)

            for tile in sorted(text_tiles, key=_tile_sort_key):
                text = _get_tile_text(ctx, tile)
                if text.strip():
                    text_parts.append(text)
                x0, y0, _, _ = tile.bbox
                pbar.set_postfix(pos=f"{x0},{y0}", tile_id=tile.tile_id)
                pbar.update(1)

        return "\n\n".join(table_parts + text_parts)

    segments: list[tuple[int, int, str]] = []

    with tqdm(total=len(text_tiles) + len(table_tiles), desc="Merge tiles", unit="tile") as pbar:
        for tile in sorted(text_tiles, key=_tile_sort_key):
            x0, y0, _, _ = tile.bbox
            text = _get_tile_text(ctx, tile)
            if text.strip():
                segments.append((y0, x0, text))
            pbar.set_postfix(pos=f"{x0},{y0}", tile_id=tile.tile_id)
            pbar.update(1)

        for tiles in _group_table_tiles_by_position(table_tiles):
            x0 = min(t.bbox[0] for t in tiles)
            y0 = min(t.bbox[1] for t in tiles)
            html = _merge_table_group_by_content(ctx, tiles, pbar=pbar)
            if html.strip():
                segments.append((y0, x0, html))

    segments.sort(key=lambda s: (s[0], s[1]))
    return "\n\n".join(content for _, _, content in segments if content.strip())
