"""Canonical grid primitives for huge-table experiments.

The existing huge-table pipeline merges tile-level HTML.  This module models
the alternative first step: construct one global row/column line system for
the whole table, then let downstream OCR/VLM text land in those global cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Iterable, Literal

BBox = tuple[float, float, float, float]
AxisName = Literal["row", "col"]


@dataclass(frozen=True)
class AxisCheck:
    """Sanity result for one grid axis."""

    axis: AxisName
    ok: bool
    cells: int
    line_count: int
    min_gap: float
    max_gap: float
    median_gap: float
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CanonicalGrid:
    """Whole-table canonical grid in absolute image coordinates."""

    row_lines: tuple[float, ...]
    col_lines: tuple[float, ...]
    table_bbox: BBox
    source: str = "experimental"
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return max(0, len(self.row_lines) - 1)

    @property
    def cols(self) -> int:
        return max(0, len(self.col_lines) - 1)

    def cell_bbox(self, row: int, col: int) -> BBox:
        """Return the absolute bbox for a logical cell."""

        if row < 0 or row >= self.rows:
            raise IndexError(f"row index out of range: {row}")
        if col < 0 or col >= self.cols:
            raise IndexError(f"col index out of range: {col}")
        return (
            self.col_lines[col],
            self.row_lines[row],
            self.col_lines[col + 1],
            self.row_lines[row + 1],
        )

    def locate_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """Map a point to ``(row, col)`` or ``None`` when outside the grid."""

        row = axis_index_for_coord(self.row_lines, y)
        col = axis_index_for_coord(self.col_lines, x)
        if row is None or col is None:
            return None
        return row, col


def normalize_lines(
    lines: Iterable[float],
    *,
    start: float,
    end: float,
    min_gap: float = 2.0,
) -> tuple[float, ...]:
    """Sort, clamp, deduplicate, and force table edges into an axis line list."""

    if end <= start:
        raise ValueError(f"invalid axis extent: start={start}, end={end}")
    values = [float(start), float(end)]
    values.extend(float(v) for v in lines if start <= float(v) <= end)
    values = sorted(values)

    merged: list[float] = []
    for value in values:
        if not merged:
            merged.append(value)
            continue
        if value - merged[-1] < min_gap:
            # Preserve hard table edges; otherwise average close duplicate lines.
            if value == end or merged[-1] == start:
                merged[-1] = value if value == end else merged[-1]
            else:
                merged[-1] = (merged[-1] + value) / 2.0
        else:
            merged.append(value)

    if merged[0] != start:
        merged.insert(0, float(start))
    if merged[-1] != end:
        merged.append(float(end))
    return tuple(merged)


def build_uniform_lines(cells: int, start: float, end: float) -> tuple[float, ...]:
    """Build a uniform fallback axis with ``cells`` logical cells."""

    if cells < 1:
        raise ValueError(f"cells must be >= 1, got {cells}")
    if end <= start:
        raise ValueError(f"invalid axis extent: start={start}, end={end}")
    return tuple(start + (end - start) * i / cells for i in range(cells + 1))


def build_canonical_grid(
    table_bbox: BBox,
    row_lines: Iterable[float] | None = None,
    col_lines: Iterable[float] | None = None,
    *,
    row_count_hint: int | None = None,
    col_count_hint: int | None = None,
    min_gap: float = 2.0,
    source: str = "experimental",
    meta: dict[str, object] | None = None,
) -> CanonicalGrid:
    """Create a canonical grid from candidate row/column lines.

    Candidate lines are absolute image coordinates.  When one axis has no
    usable internal lines, an optional count hint creates a uniform fallback.
    """

    x0, y0, x1, y1 = _normalize_bbox(table_bbox)
    if row_lines is None:
        row_values = build_uniform_lines(row_count_hint or 1, y0, y1)
    else:
        row_values = normalize_lines(row_lines, start=y0, end=y1, min_gap=min_gap)
        if len(row_values) <= 2 and row_count_hint and row_count_hint > 1:
            row_values = build_uniform_lines(row_count_hint, y0, y1)

    if col_lines is None:
        col_values = build_uniform_lines(col_count_hint or 1, x0, x1)
    else:
        col_values = normalize_lines(col_lines, start=x0, end=x1, min_gap=min_gap)
        if len(col_values) <= 2 and col_count_hint and col_count_hint > 1:
            col_values = build_uniform_lines(col_count_hint, x0, x1)

    return CanonicalGrid(
        row_lines=row_values,
        col_lines=col_values,
        table_bbox=(x0, y0, x1, y1),
        source=source,
        meta=dict(meta or {}),
    )


def sanity_check_axis(
    lines: Iterable[float],
    *,
    axis: AxisName,
    min_cells: int = 1,
    min_gap: float = 2.0,
    max_gap_ratio: float = 8.0,
) -> AxisCheck:
    """Check monotonicity, gap size, and suspiciously large holes on one axis."""

    values = tuple(float(v) for v in lines)
    warnings: list[str] = []
    if len(values) < 2:
        return AxisCheck(axis, False, 0, len(values), 0.0, 0.0, 0.0, ["not enough lines"])

    gaps = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    positive_gaps = [gap for gap in gaps if gap > 0]
    if len(positive_gaps) != len(gaps):
        warnings.append("lines are not strictly increasing")
    if any(gap < min_gap for gap in positive_gaps):
        warnings.append(f"gap smaller than min_gap={min_gap:g}")

    med = float(median(positive_gaps)) if positive_gaps else 0.0
    max_gap = max(positive_gaps) if positive_gaps else 0.0
    if med > 0 and max_gap > med * max_gap_ratio:
        warnings.append(f"large gap detected: max_gap > {max_gap_ratio:g} * median_gap")

    cells = max(0, len(values) - 1)
    if cells < min_cells:
        warnings.append(f"too few cells: {cells} < {min_cells}")

    return AxisCheck(
        axis=axis,
        ok=not warnings,
        cells=cells,
        line_count=len(values),
        min_gap=min(positive_gaps) if positive_gaps else 0.0,
        max_gap=max_gap,
        median_gap=med,
        warnings=warnings,
    )


def sanity_check_grid(
    grid: CanonicalGrid,
    *,
    min_rows: int = 1,
    min_cols: int = 1,
    min_gap: float = 2.0,
) -> tuple[AxisCheck, AxisCheck]:
    """Run row/column sanity checks for a canonical grid."""

    return (
        sanity_check_axis(grid.row_lines, axis="row", min_cells=min_rows, min_gap=min_gap),
        sanity_check_axis(grid.col_lines, axis="col", min_cells=min_cols, min_gap=min_gap),
    )


def axis_index_for_coord(lines: tuple[float, ...], coord: float) -> int | None:
    """Return the cell index containing ``coord`` on one axis."""

    if len(lines) < 2 or coord < lines[0] or coord > lines[-1]:
        return None
    if coord == lines[-1]:
        return len(lines) - 2
    lo, hi = 0, len(lines) - 1
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if coord < lines[mid]:
            hi = mid
        else:
            lo = mid
    return lo


def _normalize_bbox(bbox: BBox) -> BBox:
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"invalid table bbox: {bbox}")
    return x0, y0, x1, y1
