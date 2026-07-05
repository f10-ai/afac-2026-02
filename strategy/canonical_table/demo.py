"""Read-only demo CLI for canonical-grid table assembly.

Example:
    python -m strategy.canonical_table.demo image.png \
        --table-bbox 0,0,1200,800 \
        --row-lines 0,40,80,120,800 \
        --col-lines 0,200,500,1200 \
        --candidates-json candidates.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # Package execution: python -m strategy.canonical_table.demo
    from .assign import TextCandidate, assign_text_candidates, assignments_to_matrix
    from .grid import BBox, build_canonical_grid, sanity_check_grid
    from .html import render_html_table
except ImportError:  # Direct execution: python strategy/canonical_table/demo.py
    from assign import TextCandidate, assign_text_candidates, assignments_to_matrix  # type: ignore
    from grid import BBox, build_canonical_grid, sanity_check_grid  # type: ignore
    from html import render_html_table  # type: ignore


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a canonical table grid, assign text candidates, and print HTML."
    )
    parser.add_argument("image", help="Input image path. Only dimensions are read when needed.")
    parser.add_argument("--table-bbox", help="x0,y0,x1,y1. Defaults to full image size.")
    parser.add_argument("--row-lines", help="Comma-separated absolute row line coordinates.")
    parser.add_argument("--col-lines", help="Comma-separated absolute column line coordinates.")
    parser.add_argument("--row-count", type=int, help="Uniform row fallback count.")
    parser.add_argument("--col-count", type=int, help="Uniform column fallback count.")
    parser.add_argument(
        "--candidates-json",
        help=(
            "Optional JSON list of candidates. Each item: "
            '{"text": "...", "bbox": [x0,y0,x1,y1], "confidence": 0.9, "source": "ocr"}'
        ),
    )
    parser.add_argument("--caption", default="", help="Optional HTML caption.")
    parser.add_argument(
        "--header-rows",
        default="",
        help="Comma-separated zero-based header row indices rendered as <th>.",
    )
    parser.add_argument(
        "--trim-empty-edges",
        action="store_true",
        help="Trim empty outer rows/columns before rendering.",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    table_bbox = _parse_bbox(args.table_bbox) if args.table_bbox else _image_bbox(image_path)
    row_lines = _parse_float_list(args.row_lines)
    col_lines = _parse_float_list(args.col_lines)

    grid = build_canonical_grid(
        table_bbox,
        row_lines=row_lines,
        col_lines=col_lines,
        row_count_hint=args.row_count,
        col_count_hint=args.col_count,
        source="demo-cli",
    )
    row_check, col_check = sanity_check_grid(grid)
    candidates = _load_candidates(args.candidates_json) if args.candidates_json else []
    assignment = assign_text_candidates(grid, candidates)
    matrix = assignments_to_matrix(assignment)
    html = render_html_table(
        matrix,
        header_rows=_parse_int_list(args.header_rows),
        caption=args.caption,
        trim_empty_edges=args.trim_empty_edges,
    )

    print(f"grid: rows={grid.rows}, cols={grid.cols}, source={grid.source}")
    print(f"row_check: ok={row_check.ok}, warnings={row_check.warnings}")
    print(f"col_check: ok={col_check.ok}, warnings={col_check.warnings}")
    print(f"assigned={len(assignment.cells)}, rejected={len(assignment.rejected)}")
    print()
    print(html or "<!-- empty table -->")
    return 0


def _parse_float_list(value: str | None) -> list[float] | None:
    if not value:
        return None
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _parse_int_list(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_bbox(value: str) -> BBox:
    parts = _parse_float_list(value)
    if parts is None or len(parts) != 4:
        raise ValueError(f"bbox must contain four numbers, got: {value}")
    return parts[0], parts[1], parts[2], parts[3]


def _image_bbox(image_path: Path) -> BBox:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "PIL is required to infer image size. Install pillow or pass --table-bbox."
        ) from exc

    with Image.open(image_path) as image:
        width, height = image.size
    return 0.0, 0.0, float(width), float(height)


def _load_candidates(path_value: str) -> list[TextCandidate]:
    raw = json.loads(Path(path_value).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("candidates JSON must be a list")
    return [_candidate_from_json(item) for item in raw]


def _candidate_from_json(item: Any) -> TextCandidate:
    if not isinstance(item, dict):
        raise ValueError(f"candidate must be an object, got: {item!r}")
    bbox = item.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"candidate bbox must be [x0,y0,x1,y1], got: {bbox!r}")
    return TextCandidate(
        text=str(item.get("text", "")),
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        confidence=float(item.get("confidence", 1.0)),
        source=str(item.get("source", "json")),
        meta=dict(item.get("meta") or {}),
    )


if __name__ == "__main__":
    raise SystemExit(main())
