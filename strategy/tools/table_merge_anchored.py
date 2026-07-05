"""Content-anchored table merge strategy: ``table_content_anchored``.

Merges table tiles by anchoring every data cell to a ``(row_key, col_key)``
pair derived from the table *content* (label-column prefix carry-forward +
header values or global grid indices) rather than from positional counts.

This neutralises common VLM OCR drift across tile boundaries: missed rows,
missed cells, re-OCR'd overlap columns and decimal value drift. All data
cells are funnelled into a single ``cell_map`` keyed by content anchors and
rendered once per unique ``(row_key, col_key)``.

The five supported table shapes (B/A/E/D/C) are routed from split-provided
``label_cols`` / ``header_rows`` meta:

* ``n_label == 0``                       -> C (row = grid row idx, col = stacked header)
* ``n_label == 1`` + header              -> B (row = single row-no, col = header value)
* ``n_label == 1`` + no header           -> D (row = single row-no, col = grid col idx)
* ``n_label >= 2`` + header              -> A (row = composite prefix, col = th value)
* ``n_label >= 2`` + no header           -> E (row = composite prefix, col = grid col idx)

This module is self-contained: private helpers are re-implemented here rather
than imported from ``table_merge_2d`` to keep the strategies decoupled. Only
public APIs from ``table_parse`` / ``merge`` / ``api_client`` are reused.
"""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Self-contained private helpers (mirrors of table_merge_2d, kept decoupled)
# ---------------------------------------------------------------------------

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
    """Trim empty edge rows/cols; pad ragged rows to equal width."""
    rows = [[normalize_cell(cell) for cell in row] for row in matrix if row]

    while rows and not any(normalize_cell(c) for c in rows[0]):
        rows.pop(0)
    while rows and not any(normalize_cell(c) for c in rows[-1]):
        rows.pop()

    if not rows:
        return []

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]

    keep_cols = [c for c in range(width) if any(normalize_cell(row[c]) for row in padded)]
    if not keep_cols:
        return []

    return [[row[c] for c in keep_cols] for row in padded]


def _matrix_from_tile(ctx: RunContext, tile: Tile) -> tuple[str, list[list[str]]]:
    raw = _get_tile_text(ctx, tile)
    prefix, table_part = extract_prefix_text(raw)
    matrix = parse_table(table_part or raw)
    return prefix, _trim_matrix(matrix)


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
    """Cluster table tiles by bbox adjacency (same table component)."""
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
    grid_range = tile.meta.get("tile_grid_range") or {}
    row_idx = grid_range.get("row")
    if row_idx:
        return [int(v) for v in row_idx]
    return list(tile.meta.get("row_range") or [])


def _col_range_of(tile: Tile) -> list[int]:
    grid_range = tile.meta.get("tile_grid_range") or {}
    col_idx = grid_range.get("col")
    if col_idx:
        return [int(v) for v in col_idx]
    return list(tile.meta.get("col_range") or [])


def _tile_data_bbox(tile: Tile) -> tuple[int, int, int, int]:
    raw = tile.meta.get("tile_data_bbox") or tile.bbox
    return tuple(int(v) for v in raw)  # type: ignore[return-value]


def _table_bbox_of(tiles: list[Tile]) -> tuple[int, int, int, int] | None:
    for tile in tiles:
        bbox = tile.meta.get("table_bbox")
        if bbox and len(bbox) == 4:
            return tuple(int(v) for v in bbox)
    return None


def _pick_caption(prefixes: list[str]) -> str:
    lines: list[str] = []
    for prefix in prefixes:
        for line in prefix.splitlines():
            s = line.strip()
            if s:
                lines.append(s)
    for line in lines:
        if any(kw in line for kw in _CAPTION_KEYWORDS):
            return line
    return lines[-1] if lines else ""


# ---------------------------------------------------------------------------
# Content-anchored assembly
# ---------------------------------------------------------------------------

def _classify_table_type(group: list[Tile]) -> tuple[str, int, bool]:
    """Return ``(table_type, n_label, has_header)``.

    ``n_label`` is the row-key prefix width taken from the widest ``label_cols``
    across the group (left-most tile carries the full prefix). ``has_header``
    is true when any tile carries a non-empty ``header_rows`` / ``header_in_tile``.
    """
    n_label = 0
    has_header = False
    for tile in group:
        label_cols = list(tile.meta.get("label_cols") or [])
        if len(label_cols) > n_label:
            n_label = len(label_cols)
        if tile.meta.get("header_rows") or tile.meta.get("header_in_tile"):
            has_header = True

    if n_label == 0:
        return "C", n_label, has_header
    if n_label == 1:
        return "B" if has_header else "D", n_label, has_header
    return "A" if has_header else "E", n_label, has_header


def _sort_row_keys(row_order: list[tuple]) -> list[tuple]:
    """Integer-tuple keys sort numerically; otherwise stable first-seen order."""
    if not row_order:
        return []

    def _all_int(rk: tuple) -> bool:
        return bool(rk) and all(_is_numeric_label(c) for c in rk)

    if all(_all_int(rk) for rk in row_order):
        try:
            return sorted(row_order, key=lambda rk: tuple(int(c) for c in rk))
        except ValueError:
            pass
    return list(row_order)


def _assemble_cell_map(
    ctx: RunContext,
    group: list[Tile],
    table_type: str,
    n_label: int,
    has_header: bool,
    pbar: tqdm | None = None,
) -> tuple[
    dict[tuple, str],
    list[tuple],
    list,
    list[dict],
    list,
]:
    """Build the content-anchored cell map.

    Returns ``(cell_map, row_keys_sorted, col_keys_sorted, header_slots,
    label_col_keys)`` where:

    * ``cell_map``: ``(row_key, col_key) -> value``
    * ``row_keys_sorted``: ordered list of row keys
    * ``col_keys_sorted``: ordered list of data-column keys (label-col keys
      excluded so they are rendered from the row-key prefix instead)
    * ``header_slots``: list of ``{col_key: cell}`` dicts, one per header row
    * ``label_col_keys``: set of col keys that belong to the label prefix
    """
    sorted_tiles = sorted(
        group, key=lambda t: (_tile_grid_pos(t)[1], _tile_grid_pos(t)[0])
    )

    col_key_by_global: dict[int, object] = {}  # global col idx -> col_key
    col_order: list[int] = []  # global col indices in first-seen order
    header_slots: list[dict] = []  # each: {col_key: cell str}
    cell_map: dict[tuple, str] = {}
    row_first_seen: dict[tuple, int] = {}
    row_order: list[tuple] = []
    last_prefix_by_tx: dict[int, tuple] = {}
    ty0_prefixes: list[str] = []

    for tile in sorted_tiles:
        try:
            prefix, matrix = _matrix_from_tile(ctx, tile)
        except Exception:
            if pbar is not None:
                pbar.update(1)
            continue
        if not matrix:
            if pbar is not None:
                pbar.update(1)
            continue

        _, ty = _tile_grid_pos(tile)
        if prefix and ty == 0:
            ty0_prefixes.append(prefix)

        col_range = _col_range_of(tile)
        row_range = _row_range_of(tile)
        header_in_tile = list(tile.meta.get("header_in_tile") or [])
        width = max(len(r) for r in matrix)

        # 1) build local col keys for this tile, aligned by global col index
        local_colkeys: list = []
        for j in range(width):
            g = col_range[j] if col_range and j < len(col_range) else None
            if has_header and header_in_tile:
                hparts = []
                for hi in header_in_tile:
                    if hi < len(matrix) and j < len(matrix[hi]):
                        v = normalize_cell(matrix[hi][j])
                        if v:
                            hparts.append(v)
                hv = " | ".join(hparts) if hparts else ""
            else:
                hv = ""

            if g is not None:
                if g not in col_key_by_global:
                    col_order.append(g)
                    col_key_by_global[g] = hv if (has_header and hv) else g
                else:
                    ck_existing = col_key_by_global[g]
                    if (
                        has_header
                        and hv
                        and (not isinstance(ck_existing, str) or ck_existing == "" or ck_existing == g)
                    ):
                        col_key_by_global[g] = hv
                ck = col_key_by_global[g]
            else:
                ck = hv if hv else f"col_{j}"
            local_colkeys.append(ck)

        # 2) collect header slot cells (only from ty=0 tiles to avoid duplicates)
        if has_header and header_in_tile and ty == 0:
            for slot_idx, hi in enumerate(header_in_tile):
                while len(header_slots) <= slot_idx:
                    header_slots.append({})
                if hi < len(matrix):
                    for j in range(width):
                        ck = local_colkeys[j]
                        v = normalize_cell(matrix[hi][j]) if j < len(matrix[hi]) else ""
                        if v and ck not in header_slots[slot_idx]:
                            header_slots[slot_idx][ck] = v

        # 3) data rows -> cell_map with carry-forward row keys
        data_start = (max(header_in_tile) + 1) if (has_header and header_in_tile) else 0
        tx = _tile_grid_pos(tile)[0]
        carry = list(last_prefix_by_tx.get(tx, ()))

        for local_i in range(data_start, len(matrix)):
            row = matrix[local_i]
            if not row or not any(normalize_cell(c) for c in row):
                continue

            if table_type == "C":
                base = row_range[0] if row_range else 0
                rk = (base + (local_i - data_start),)
            else:
                prefix_cells: list[str] = []
                for k in range(n_label):
                    v = normalize_cell(row[k]) if k < len(row) else ""
                    if not v and k < len(carry):
                        v = carry[k]
                    prefix_cells.append(v)
                rk = tuple(prefix_cells)
                carry = prefix_cells
                last_prefix_by_tx[tx] = tuple(carry)

            if rk not in row_first_seen:
                row_first_seen[rk] = len(row_order)
                row_order.append(rk)

            for j in range(min(width, len(local_colkeys))):
                ck = local_colkeys[j]
                v = normalize_cell(row[j]) if j < len(row) else ""
                if not v:
                    continue
                key = (rk, ck)
                if key not in cell_map or not cell_map[key]:
                    cell_map[key] = v

        if pbar is not None:
            x0, y0, _, _ = tile.bbox
            pbar.set_postfix(pos=f"{x0},{y0}", tile_id=tile.tile_id)
            pbar.update(1)

    # col keys: order by ascending global col index (left-to-right)
    col_keys_sorted = [col_key_by_global[g] for g in sorted(col_order)]

    # label col keys = col keys for global col 0..n_label-1 (rendered from row-key prefix)
    label_col_keys: set = set()
    if n_label > 0:
        for g in range(n_label):
            if g in col_key_by_global:
                label_col_keys.add(col_key_by_global[g])

    data_col_keys_sorted = [ck for ck in col_keys_sorted if ck not in label_col_keys]

    row_keys_sorted = _sort_row_keys(row_order)

    return (
        cell_map,
        row_keys_sorted,
        data_col_keys_sorted,
        header_slots,
        label_col_keys,
        _pick_caption(ty0_prefixes),
    )


def _ordered_label_keys(header_slots: list[dict], label_col_keys: set) -> list:
    """Order label-column col keys by their first appearance in the top slot."""
    if not header_slots or not label_col_keys:
        return []
    ordered: list = []
    seen: set = set()
    for ck in header_slots[0].keys():
        if ck in label_col_keys and ck not in seen:
            ordered.append(ck)
            seen.add(ck)
    return ordered


def _render_from_cell_map(
    cell_map: dict[tuple, str],
    row_keys_sorted: list[tuple],
    data_col_keys_sorted: list,
    header_slots: list[dict],
    label_col_keys: set,
    n_label: int,
    caption: str,
) -> str:
    """Render the cell map into GT-style HTML."""
    if not row_keys_sorted and not header_slots:
        return ""

    n_data_cols = len(data_col_keys_sorted)
    n_label_render = n_label if n_label > 0 else 0
    total_cols = n_label_render + n_data_cols
    if total_cols == 0:
        return ""

    # Ordered column keys for header rendering: label cols first (in their
    # first-seen order within the top header slot), then data cols.
    ordered_label_keys = _ordered_label_keys(header_slots, label_col_keys)
    ordered_header_keys = ordered_label_keys + data_col_keys_sorted
    # If label keys could not be recovered from a slot (no header), pad with
    # blanks so column count stays consistent.
    if n_label_render > len(ordered_label_keys):
        ordered_label_keys = ordered_label_keys + [""] * (
            n_label_render - len(ordered_label_keys)
        )
        ordered_header_keys = ordered_label_keys + data_col_keys_sorted

    lines = ['<table border="1" cellpadding="8" cellspacing="0">']

    cap = normalize_cell(caption)
    if cap:
        lines.append(f'      <tr><td colspan="{total_cols}">{cap}</td></tr>')

    for slot in header_slots:
        cells = [
            f"<th>{normalize_cell(slot.get(ck, ''))}</th>" for ck in ordered_header_keys
        ]
        lines.append("      <tr>" + "".join(cells) + "</tr>")

    for rk in row_keys_sorted:
        cells = []
        if n_label > 0:
            for c in rk:
                cells.append(f"<td>{normalize_cell(c)}</td>")
        for ck in data_col_keys_sorted:
            v = cell_map.get((rk, ck), "")
            cells.append(f"<td>{normalize_cell(v)}</td>")
        lines.append("      <tr>" + "".join(cells) + "</tr>")

    lines.append("</table>")
    return "\n".join(lines)


def _assemble_table_by_content(
    ctx: RunContext,
    group: list[Tile],
    pbar: tqdm | None = None,
) -> str:
    table_type, n_label, has_header = _classify_table_type(group)
    (
        cell_map,
        row_keys_sorted,
        data_col_keys_sorted,
        header_slots,
        label_col_keys,
        caption,
    ) = _assemble_cell_map(ctx, group, table_type, n_label, has_header, pbar=pbar)

    if not row_keys_sorted and not header_slots:
        # Fallback: let build_gt_style_header / to_gt_html handle an empty-ish
        # matrix by reconstructing from any single-tile matrix so we never
        # silently emit nothing.
        try:
            for tile in sorted(group, key=_tile_sort_key):
                _, matrix = _matrix_from_tile(ctx, tile)
                if matrix:
                    new_matrix, merges, hr = build_gt_style_header(matrix, caption)
                    return to_gt_html(new_matrix, merges=merges, header_rows=hr)
        except Exception:
            return ""
        return ""

    return _render_from_cell_map(
        cell_map,
        row_keys_sorted,
        data_col_keys_sorted,
        header_slots,
        label_col_keys,
        n_label,
        caption,
    )


# ---------------------------------------------------------------------------
# Registered merge strategy
# ---------------------------------------------------------------------------

@MERGE.register("table_content_anchored")
def merge_table_content_anchored(ctx: RunContext, plan: ChunkPlan) -> str:
    """Content-anchored table merge.

    Text tiles are emitted in reading order; each table-tile cluster is
    assembled into a single HTML table keyed by content anchors.
    """
    text_tiles = [t for t in plan.tiles if not _is_table_tile(t)]
    table_tiles = [t for t in plan.tiles if _is_table_tile(t)]

    table_parts: list[str] = []
    text_parts: list[str] = []

    with tqdm(
        total=len(text_tiles) + len(table_tiles),
        desc="Merge tiles (anchored)",
        unit="tile",
    ) as pbar:
        for group in _group_table_tiles_by_position(table_tiles):
            html = _assemble_table_by_content(ctx, group, pbar=pbar)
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
