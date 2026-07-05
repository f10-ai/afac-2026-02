"""Render canonical cell matrices as HTML."""

from __future__ import annotations

from html import escape
from typing import Iterable, Sequence


def render_html_table(
    matrix: Sequence[Sequence[object]],
    *,
    header_rows: Iterable[int] | None = None,
    caption: str = "",
    table_attrs: str = 'border="1" cellpadding="8" cellspacing="0"',
    trim_empty_edges: bool = False,
) -> str:
    """Render a rectangular-ish cell matrix to simple HTML.

    This renderer deliberately does not infer rowspan/colspan.  The experiment
    keeps structure in the canonical grid and emits one global cell per matrix
    slot so tile-level merge drift cannot create hidden spans.
    """

    rows = _to_rectangular_matrix(matrix)
    if trim_empty_edges:
        rows = _trim_empty_edges(rows)
    if not rows:
        return ""

    header_set = {int(i) for i in (header_rows or [])}
    lines = [f"<table {table_attrs}>"]
    if caption.strip():
        lines.append(f'  <caption>{escape(caption.strip())}</caption>')

    for row_idx, row in enumerate(rows):
        tag = "th" if row_idx in header_set else "td"
        rendered_cells = "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in row)
        lines.append(f"  <tr>{rendered_cells}</tr>")

    lines.append("</table>")
    return "\n".join(lines)


def _to_rectangular_matrix(matrix: Sequence[Sequence[object]]) -> list[list[str]]:
    rows = [["" if cell is None else str(cell) for cell in row] for row in matrix]
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return []
    return [row + [""] * (width - len(row)) for row in rows]


def _trim_empty_edges(matrix: list[list[str]]) -> list[list[str]]:
    rows = [list(row) for row in matrix]
    while rows and not any(cell.strip() for cell in rows[0]):
        rows.pop(0)
    while rows and not any(cell.strip() for cell in rows[-1]):
        rows.pop()
    if not rows:
        return []

    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    keep_cols = [
        col
        for col in range(width)
        if any(row[col].strip() for row in padded)
    ]
    if not keep_cols:
        return []
    return [[row[col] for col in keep_cols] for row in padded]
