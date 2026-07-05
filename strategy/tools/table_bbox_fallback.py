"""CV/heuristic table bbox fallback when DocLayout misses tables."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .structure import _detect_table_like
from .table_grid import _detect_cv_lines, _lines_from_projection


@dataclass(frozen=True)
class TableFallbackResult:
    table_bbox: tuple[int, int, int, int]
    header_bbox: tuple[int, int, int, int] | None = None


def _to_ink(img: Image.Image) -> np.ndarray:
    gray = np.asarray(img.convert("L"))
    return 255 - gray


def _smooth_1d(values: np.ndarray, kernel: int = 7) -> np.ndarray:
    if len(values) <= 1:
        return values.astype(float)
    k = max(3, kernel | 1)
    pad = k // 2
    padded = np.pad(values.astype(float), (pad, pad), mode="edge")
    kernel_arr = np.ones(k, dtype=float) / k
    return np.convolve(padded, kernel_arr, mode="valid")


def _ink_x_bounds(v_proj: np.ndarray, *, low_ratio: float = 0.05) -> tuple[int, int] | None:
    if v_proj.max() <= 0:
        return None
    thresh = float(v_proj.max()) * low_ratio
    xs = np.where(v_proj > thresh)[0]
    if len(xs) == 0:
        return None
    return int(xs[0]), int(xs[-1]) + 1


def _ink_y_bounds(h_proj: np.ndarray, *, low_ratio: float = 0.05) -> tuple[int, int] | None:
    if h_proj.max() <= 0:
        return None
    thresh = float(h_proj.max()) * low_ratio
    ys = np.where(h_proj > thresh)[0]
    if len(ys) == 0:
        return None
    return int(ys[0]), int(ys[-1]) + 1


def _projection_ink_bbox(inv: np.ndarray) -> tuple[int, int, int, int] | None:
    h_proj = inv.mean(axis=1)
    v_proj = inv.mean(axis=0)
    x_bounds = _ink_x_bounds(v_proj)
    y_bounds = _ink_y_bounds(h_proj)
    if x_bounds is None or y_bounds is None:
        return None
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    return x0, y0, x1, y1


def _detect_cv_lines_adaptive(
    region: np.ndarray,
    *,
    min_line_len_ratios: tuple[float, ...] = (0.35, 0.20, 0.12, 0.08),
) -> tuple[list[int], list[int]]:
    """Reuse table_grid CV line logic with progressively shorter line kernels."""
    best_rows = [0, region.shape[0] if region.ndim == 2 else region.shape[0]]
    best_cols = [0, region.shape[1] if region.ndim == 2 else region.shape[1]]
    best_score = -1

    if region.ndim == 3:
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    else:
        gray = region
    h, w = gray.shape
    if h < 8 or w < 8:
        return best_rows, best_cols

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for ratio in min_line_len_ratios:
        min_h_len = max(8, int(w * ratio))
        min_v_len = max(8, int(h * ratio))
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        row_lines = _lines_from_projection(h_lines.mean(axis=1), h, min_gap=4)
        col_lines = _lines_from_projection(v_lines.mean(axis=0), w, min_gap=4)
        rows = max(0, len(row_lines) - 1)
        cols = max(0, len(col_lines) - 1)
        score = rows + cols
        if score > best_score:
            best_score = score
            best_rows, best_cols = row_lines, col_lines
        if rows >= 2 and cols >= 2:
            return row_lines, col_lines

    return best_rows, best_cols


def _grid_meets_min(
    region: np.ndarray,
    *,
    min_rows: int,
    min_cols: int,
) -> tuple[bool, int, int]:
    row_lines, col_lines = _detect_cv_lines_adaptive(region)
    rows = max(0, len(row_lines) - 1)
    cols = max(0, len(col_lines) - 1)
    return rows >= min_rows and cols >= min_cols, rows, cols


def _validate_table_region(
    region: np.ndarray,
    *,
    min_rows: int,
    min_cols: int,
    min_area_ratio: float,
    canvas_area: int,
) -> bool:
    grid_ok, rows, cols = _grid_meets_min(region, min_rows=min_rows, min_cols=min_cols)
    if grid_ok:
        return True

    area_ratio = (region.shape[0] * region.shape[1]) / canvas_area
    if area_ratio < min_area_ratio:
        return False

    if rows >= min_rows and cols >= min_cols:
        return True

    if _detect_table_like(region) and rows >= min_rows:
        return True

    # Near full-page grid: verify with default CV lines on ink crop.
    default_rows, default_cols = _detect_cv_lines(region)
    if len(default_rows) - 1 >= min_rows and len(default_cols) - 1 >= min_cols:
        return True

    return _detect_table_like(region) and area_ratio >= min_area_ratio


def _find_table_start_y(h_proj: np.ndarray, canvas_h: int) -> int:
    """Find y where sparse top text transitions into dense table ink."""
    positive = h_proj[h_proj > 0]
    if len(positive) == 0:
        return 0

    baseline = float(np.percentile(positive, 75))
    sparse = max(baseline * 0.12, 1.0)
    dense = max(baseline * 0.35, sparse * 2.0)
    smoothed = _smooth_1d(h_proj, kernel=31)

    search_end = min(canvas_h, max(int(canvas_h * 0.35), 120))
    best_y = 0
    best_jump = 0.0
    for i in range(16, search_end):
        before = float(smoothed[max(0, i - 24):i].mean()) if i > 0 else 0.0
        after = float(smoothed[i : min(canvas_h, i + 96)].mean())
        if before > sparse * 1.5 and after < dense * 0.5:
            continue
        jump = after - before
        if jump > best_jump and after >= dense * 0.45:
            best_jump = jump
            best_y = i

    if best_jump > 0:
        return best_y

    min_run = max(24, canvas_h // 40)
    run = 0
    for i, value in enumerate(smoothed[:search_end]):
        if value >= dense * 0.45:
            run += 1
            if run >= min_run:
                return max(0, i - run + 1)
        else:
            run = 0

    return 0


def _find_header_start_y(h_proj: np.ndarray, table_y0: int) -> int | None:
    if table_y0 <= 0:
        return None
    positive = h_proj[:table_y0]
    positive = positive[positive > 0]
    if len(positive) == 0:
        return None
    sparse = float(np.percentile(positive, 50)) * 0.35
    sparse = max(sparse, 0.5)
    for y in range(table_y0):
        if h_proj[y] >= sparse:
            return y
    return 0


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0)


def _pad_bbox(
    bbox: tuple[int, int, int, int],
    canvas_w: int,
    canvas_h: int,
    pad: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(canvas_w, x1 + pad),
        min(canvas_h, y1 + pad),
    )


def detect_table_ink_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    """Return ink region bbox via projection, without grid validation."""
    w, h = img.size
    if w < 32 or h < 32:
        return None
    inv = _to_ink(img)
    return _projection_ink_bbox(inv)


def detect_table_fallback(
    img: Image.Image,
    *,
    min_grid_rows: int = 2,
    min_grid_cols: int = 2,
    min_area_ratio: float = 0.30,
    margin_pad: int = 8,
    header_min_height: int = 24,
) -> TableFallbackResult | None:
    """CV + projection heuristics when DocLayout misses table."""
    w, h = img.size
    if w < 32 or h < 32:
        return None

    inv = _to_ink(img)
    canvas_area = w * h
    h_proj = inv.mean(axis=1)
    v_proj = inv.mean(axis=0)

    x_bounds = _ink_x_bounds(v_proj)
    y_bounds = _ink_y_bounds(h_proj)
    if x_bounds is None or y_bounds is None:
        return None
    ix0, ix1 = x_bounds
    _, iy1 = y_bounds

    table_y0 = _find_table_start_y(h_proj, h)
    candidate = (ix0, table_y0, ix1, iy1)
    region = inv[candidate[1] : candidate[3], candidate[0] : candidate[2]]
    if region.size == 0:
        return None

    if not _validate_table_region(
        region,
        min_rows=min_grid_rows,
        min_cols=min_grid_cols,
        min_area_ratio=min_area_ratio,
        canvas_area=canvas_area,
    ):
        ink_bbox = _projection_ink_bbox(inv)
        if ink_bbox is None:
            return None
        ix0, iy0, ix1, iy1 = ink_bbox
        region = inv[iy0:iy1, ix0:ix1]
        candidate = ink_bbox
        table_y0 = iy0
        if not _validate_table_region(
            region,
            min_rows=min_grid_rows,
            min_cols=min_grid_cols,
            min_area_ratio=min_area_ratio,
            canvas_area=canvas_area,
        ):
            return None

    table_bbox = _pad_bbox(candidate, w, h, margin_pad)
    header_bbox: tuple[int, int, int, int] | None = None
    header_y0 = _find_header_start_y(h_proj, table_y0)
    if header_y0 is not None and table_y0 - header_y0 >= header_min_height:
        header_bbox = (ix0, header_y0, ix1, table_y0)

    return TableFallbackResult(table_bbox=table_bbox, header_bbox=header_bbox)


def detect_table_bbox_fallback(
    img: Image.Image,
    *,
    min_grid_rows: int = 2,
    min_grid_cols: int = 2,
    min_area_ratio: float = 0.30,
    margin_pad: int = 8,
) -> tuple[int, int, int, int] | None:
    """CV + projection heuristics when DocLayout misses table."""
    result = detect_table_fallback(
        img,
        min_grid_rows=min_grid_rows,
        min_grid_cols=min_grid_cols,
        min_area_ratio=min_area_ratio,
        margin_pad=margin_pad,
    )
    return result.table_bbox if result else None
