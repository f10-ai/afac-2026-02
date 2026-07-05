"""Assign OCR/VLM text candidates to a canonical table grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Literal

from .grid import BBox, CanonicalGrid

TieBreak = Literal["confidence", "longer", "first"]


@dataclass(frozen=True)
class TextCandidate:
    """Text observation produced by OCR, VLM, or a tile-local parser."""

    text: str
    bbox: BBox
    confidence: float = 1.0
    source: str = "unknown"
    meta: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CellCandidate:
    """A text candidate after projection into a global cell."""

    row: int
    col: int
    text: str
    bbox: BBox
    confidence: float = 1.0
    source: str = "unknown"
    meta: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class AssignmentResult:
    """Assignment output with explicit rejected candidates for debugging."""

    cells: list[CellCandidate]
    rejected: list[TextCandidate]
    grid_rows: int
    grid_cols: int


def assign_text_candidates(
    grid: CanonicalGrid,
    candidates: Iterable[TextCandidate],
    *,
    min_center_margin: float = 0.0,
) -> AssignmentResult:
    """Project each candidate bbox center into a canonical grid cell.

    ``min_center_margin`` can reject centers too close to a cell boundary.  A
    value of 0 keeps all centers that fall inside the table bbox.
    """

    assigned: list[CellCandidate] = []
    rejected: list[TextCandidate] = []
    for candidate in candidates:
        cx, cy = bbox_center(candidate.bbox)
        located = grid.locate_cell(cx, cy)
        if located is None:
            rejected.append(candidate)
            continue
        row, col = located
        if min_center_margin > 0 and not _center_has_margin(grid, row, col, cx, cy, min_center_margin):
            rejected.append(candidate)
            continue
        assigned.append(
            CellCandidate(
                row=row,
                col=col,
                text=candidate.text,
                bbox=candidate.bbox,
                confidence=candidate.confidence,
                source=candidate.source,
                meta=dict(candidate.meta),
            )
        )
    return AssignmentResult(
        cells=assigned,
        rejected=rejected,
        grid_rows=grid.rows,
        grid_cols=grid.cols,
    )


def vote_cell_candidates(
    candidates: Iterable[CellCandidate],
    *,
    tie_break: TieBreak = "confidence",
    join_fragments: bool = True,
) -> dict[tuple[int, int], str]:
    """Resolve multiple observations per cell into one text value.

    Exact duplicate normalized strings vote by frequency first.  Ties are
    resolved by confidence, string length, or first-seen order.
    """

    grouped: dict[tuple[int, int], list[CellCandidate]] = defaultdict(list)
    for candidate in candidates:
        if normalize_text(candidate.text):
            grouped[(candidate.row, candidate.col)].append(candidate)

    resolved: dict[tuple[int, int], str] = {}
    for key, items in grouped.items():
        if join_fragments and _looks_like_fragments(items):
            resolved[key] = " ".join(normalize_text(item.text) for item in _reading_order(items))
            continue
        resolved[key] = _pick_cell_text(items, tie_break=tie_break)
    return resolved


def assignments_to_matrix(
    assignment: AssignmentResult,
    *,
    tie_break: TieBreak = "confidence",
    join_fragments: bool = True,
) -> list[list[str]]:
    """Convert assigned cell candidates into a rectangular matrix."""

    voted = vote_cell_candidates(
        assignment.cells,
        tie_break=tie_break,
        join_fragments=join_fragments,
    )
    matrix = [["" for _ in range(assignment.grid_cols)] for _ in range(assignment.grid_rows)]
    for (row, col), value in voted.items():
        if 0 <= row < assignment.grid_rows and 0 <= col < assignment.grid_cols:
            matrix[row][col] = value
    return matrix


def bbox_center(bbox: BBox) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return (float(x0) + float(x1)) / 2.0, (float(y0) + float(y1)) / 2.0


def normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def _pick_cell_text(items: list[CellCandidate], *, tie_break: TieBreak) -> str:
    by_text: dict[str, list[CellCandidate]] = defaultdict(list)
    first_seen: dict[str, int] = {}
    for idx, item in enumerate(items):
        text = normalize_text(item.text)
        if not text:
            continue
        by_text[text].append(item)
        first_seen.setdefault(text, idx)

    def score(text: str) -> tuple[float, float, float]:
        votes = len(by_text[text])
        avg_conf = sum(item.confidence for item in by_text[text]) / max(1, votes)
        if tie_break == "longer":
            secondary = len(text)
        elif tie_break == "first":
            secondary = -first_seen[text]
        else:
            secondary = avg_conf
        return float(votes), float(secondary), avg_conf

    if not by_text:
        return ""
    return max(by_text, key=score)


def _looks_like_fragments(items: list[CellCandidate]) -> bool:
    if len(items) <= 1:
        return False
    unique_texts = {normalize_text(item.text) for item in items if normalize_text(item.text)}
    if len(unique_texts) != len(items):
        return False
    centers = [bbox_center(item.bbox) for item in items]
    xs = [x for x, _ in centers]
    ys = [y for _, y in centers]
    return (max(xs) - min(xs)) >= (max(ys) - min(ys))


def _reading_order(items: list[CellCandidate]) -> list[CellCandidate]:
    return sorted(items, key=lambda item: (item.bbox[1], item.bbox[0]))


def _center_has_margin(
    grid: CanonicalGrid,
    row: int,
    col: int,
    cx: float,
    cy: float,
    margin: float,
) -> bool:
    x0, y0, x1, y1 = grid.cell_bbox(row, col)
    return (x0 + margin) <= cx <= (x1 - margin) and (y0 + margin) <= cy <= (y1 - margin)
