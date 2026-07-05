# Canonical Table Experiment

This directory is an isolated experiment for robust huge-table reconstruction.
It is not registered in the existing strategy registry and does not change the
current pipeline.

## Goal

The current huge-table path can become unstable when each tile is converted to
HTML and those tile-level HTML fragments are merged afterward.  This experiment
models a different contract:

1. Build one canonical grid for the whole table in absolute image coordinates.
2. Project OCR/VLM text candidates into global row/column cells.
3. Resolve multiple candidates in the same cell by simple voting.
4. Render the final global cell matrix as HTML.

The important shift is that tile boundaries are not HTML merge boundaries.  A
tile may provide text observations, but the final table shape is owned by the
whole-table grid.

## Files

- `grid.py`: canonical grid dataclasses, line normalization, uniform fallback,
  point-to-cell lookup, and row/column sanity checks.
- `assign.py`: `TextCandidate` and `CellCandidate` dataclasses, bbox-center
  projection into cells, duplicate voting, fragment joining, and matrix output.
- `html.py`: simple matrix-to-HTML renderer. It emits one matrix slot per cell
  and intentionally does not infer `rowspan` or `colspan`.
- `demo.py`: read-only CLI that accepts an image path, optional table bbox,
  optional row/column line candidates, optional JSON text candidates, and prints
  a draft HTML table.
- `__init__.py`: convenience exports for interactive experiments.

## Candidate JSON Format

`demo.py` accepts a JSON list like this:

```json
[
  {
    "text": "产品A",
    "bbox": [12, 18, 88, 38],
    "confidence": 0.96,
    "source": "ocr"
  },
  {
    "text": "100",
    "bbox": [220, 55, 270, 75],
    "confidence": 0.91,
    "source": "vlm_tile_003"
  }
]
```

Coordinates are absolute image coordinates.  The bbox center determines the
target canonical cell.

## Manual Testing

Do not need network access.  Run from the repository root.

Minimal uniform-grid smoke check, using the input image dimensions as the table
bbox:

```bash
python -m strategy.canonical_table.demo /path/to/table.png --row-count 3 --col-count 4
```

With explicit full-table bbox and candidate lines:

```bash
python -m strategy.canonical_table.demo /path/to/table.png \
  --table-bbox 0,0,1200,800 \
  --row-lines 0,80,160,240,800 \
  --col-lines 0,180,420,900,1200
```

With text candidates:

```bash
python -m strategy.canonical_table.demo /path/to/table.png \
  --table-bbox 0,0,1200,800 \
  --row-lines 0,80,160,240,800 \
  --col-lines 0,180,420,900,1200 \
  --candidates-json /path/to/candidates.json \
  --header-rows 0 \
  --caption "demo table"
```

Expected output:

- grid dimensions and sanity warnings;
- number of assigned and rejected candidates;
- draft HTML built from the global cell matrix.

## Future Pipeline Integration Sketch

This experiment intentionally avoids importing existing OCR/VLM clients or
strategy registry code.  A future integration can keep the same boundaries:

1. Table structure stage emits a full-table bbox plus row/column line candidates
   from CV, projection, OCR detection boxes, or model structure output.
2. Split/tile stage may still run OCR/VLM per tile, but returns text candidates
   with absolute bboxes instead of final tile HTML.
3. Merge stage builds `CanonicalGrid`, assigns all candidates with
   `assign_text_candidates`, resolves conflicts with `assignments_to_matrix`,
   then renders with `render_html_table`.
4. Diagnostics should persist rejected candidates and axis sanity warnings so
   grid failures are visible instead of silently becoming HTML merge drift.

This is not a complete replacement for the shipped pipeline.  It is a small,
pure-Python architecture slice for validating the canonical-grid contract.
