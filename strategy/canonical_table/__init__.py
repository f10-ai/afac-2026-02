"""Experimental canonical-grid table assembly helpers.

This package is intentionally not registered into the existing strategy
registry.  It exposes pure helpers for prototyping a huge-table flow:

1. build a whole-table canonical grid;
2. project OCR/VLM text candidates into global cells;
3. render the resulting cell matrix as HTML.
"""

from .assign import (
    AssignmentResult,
    CellCandidate,
    TextCandidate,
    assign_text_candidates,
    assignments_to_matrix,
)
from .grid import (
    AxisCheck,
    CanonicalGrid,
    build_canonical_grid,
    build_uniform_lines,
    normalize_lines,
    sanity_check_grid,
)
from .html import render_html_table

__all__ = [
    "AssignmentResult",
    "AxisCheck",
    "CanonicalGrid",
    "CellCandidate",
    "TextCandidate",
    "assign_text_candidates",
    "assignments_to_matrix",
    "build_canonical_grid",
    "build_uniform_lines",
    "normalize_lines",
    "render_html_table",
    "sanity_check_grid",
]
