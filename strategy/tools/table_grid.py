"""表格 GridSpec 构建：CV 形态学线 + SLANet 无框表全图 / 有框表头校验。"""

from __future__ import annotations

import re
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from ..core.base import GridSpec

_TABLE_MODEL: Any | None = None
_TABLE_MODEL_DIR: str | None = None

DEFAULT_SLANET_DIR = "/data/fsz/SLANet_plus"
DEFAULT_SLANET_NAME = "SLANet_plus"


def _get_table_structure_model(model_dir: str, model_name: str, device: str = "cpu") -> Any:
    global _TABLE_MODEL, _TABLE_MODEL_DIR
    if _TABLE_MODEL is None or _TABLE_MODEL_DIR != model_dir:
        from paddleocr import TableStructureRecognition

        _TABLE_MODEL = TableStructureRecognition(
            model_name=model_name,
            model_dir=model_dir,
            device=device,
        )
        _TABLE_MODEL_DIR = model_dir
    return _TABLE_MODEL


def _strip_edge_noise(lines: list[int], extent: int, margin: int = 20) -> list[int]:
    """剔除距 0 或 extent <margin 的内部假线（边缘形态学噪声），保留首尾 0/extent。"""
    if len(lines) <= 2:
        return lines
    interior = [v for v in lines if margin <= v <= extent - margin]
    cleaned = [0] + interior + [extent]
    cleaned = sorted(set(cleaned))
    if cleaned[0] != 0:
        cleaned = [0] + cleaned
    if cleaned[-1] != extent:
        cleaned = cleaned + [extent]
    return sorted(set(cleaned))


def _detect_cv_lines(region: np.ndarray, min_line_len_ratio: float = 0.35) -> tuple[list[int], list[int]]:
    """形态学检测表格行/列线（局部坐标）。"""
    if region.ndim == 3:
        gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    else:
        gray = region
    h, w = gray.shape
    if h < 8 or w < 8:
        return [0, h], [0, w]

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    min_h_len = max(8, int(w * min_line_len_ratio))
    min_v_len = max(8, int(h * min_line_len_ratio))

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    row_lines = _lines_from_projection(h_lines.mean(axis=1), h, min_gap=4)
    col_lines = _lines_from_projection(v_lines.mean(axis=0), w, min_gap=4)

    if len(row_lines) < 2:
        row_lines = [0, h]
    if len(col_lines) < 2:
        col_lines = [0, w]
    row_lines = _strip_edge_noise(row_lines, h)
    col_lines = _strip_edge_noise(col_lines, w)
    return row_lines, col_lines


def _lines_from_projection(proj: np.ndarray, length: int, min_gap: int = 4) -> list[int]:
    if len(proj) == 0:
        return [0, length]
    thresh = max(float(proj.max()) * 0.25, 1.0)
    peaks: list[int] = []
    for i, v in enumerate(proj):
        if v >= thresh:
            if not peaks or i - peaks[-1] > min_gap:
                peaks.append(i)
            else:
                peaks[-1] = (peaks[-1] + i) // 2
    lines = [0] + sorted(set(peaks)) + [length]
    merged = [lines[0]]
    for x in lines[1:]:
        if x - merged[-1] >= min_gap:
            merged.append(x)
        else:
            merged[-1] = x
    if merged[-1] != length:
        merged.append(length)
    return merged


def _parse_slanet_merges(structure: list[str]) -> tuple[list[int], list[int], list[tuple[int, int, int, int]]]:
    """从 SLANet HTML structure 标签解析 header/label 与 colspan/rowspan 合并。"""
    header_rows: list[int] = []
    label_cols: list[int] = []
    merges: list[tuple[int, int, int, int]] = []

    row_idx = -1
    col_idx = 0
    in_header = False
    tag_re = re.compile(r"<\s*(/?)\s*(tr|td|th)\s*([^>]*)>", re.I)

    for token in structure:
        if not token.startswith("<"):
            continue
        m = tag_re.match(token)
        if not m:
            continue
        closing, tag, attrs = m.group(1), m.group(2).lower(), m.group(3) or ""
        if closing:
            if tag == "tr":
                row_idx += 1
                col_idx = 0
                in_header = False
            continue
        if tag == "tr":
            row_idx += 1
            col_idx = 0
            in_header = False
            continue
        if tag not in ("td", "th"):
            continue
        if tag == "th":
            in_header = True
            if row_idx >= 0 and row_idx not in header_rows:
                header_rows.append(row_idx)
        colspan = _attr_int(attrs, "colspan", 1)
        rowspan = _attr_int(attrs, "rowspan", 1)
        if col_idx == 0 and row_idx >= 0 and row_idx not in label_cols:
            label_cols.append(col_idx)
        if colspan > 1 or rowspan > 1:
            r1 = row_idx + rowspan - 1
            c1 = col_idx + colspan - 1
            merges.append((row_idx, col_idx, r1, c1))
        col_idx += colspan
        if in_header and row_idx >= 0 and row_idx not in header_rows:
            header_rows.append(row_idx)

    return header_rows, label_cols, merges


def _attr_int(attrs: str, name: str, default: int) -> int:
    m = re.search(rf"{name}\s*=\s*['\"]?(\d+)", attrs, re.I)
    return int(m.group(1)) if m else default


def _is_borderless_cv_grid(row_lines: list[int], col_lines: list[int]) -> bool:
    """CV 形态学未检出内部网格线（退化为 1×1，仅外框 0/extent 两条线）。"""
    return len(row_lines) <= 2 and len(col_lines) <= 2


_MIN_TABLE_AXIS_SPAN = 400
LINE_SPACING_CV = 0.15


def _needs_slanet_full_grid(
    row_lines: list[int],
    col_lines: list[int],
    table_h: int,
    table_w: int,
    *,
    min_span: int = _MIN_TABLE_AXIS_SPAN,
) -> bool:
    """CV 网格不完整时触发 SLANet 全图建网（含仅缺行线或仅缺列线）。"""
    if _is_borderless_cv_grid(row_lines, col_lines):
        return True
    if len(row_lines) <= 2 and table_h > min_span:
        return True
    if len(col_lines) <= 2 and table_w > min_span:
        return True
    return False


def _axis_reliable(
    lines: list[int],
    extent: int,
    expected_cells_hint: int | None = None,
    *,
    line_spacing_cv: float = LINE_SPACING_CV,
) -> bool:
    """单轴网格线可靠性：线数、间距 CV、大空洞、单元格数四项校验。"""
    if len(lines) < 3:
        return False
    gaps = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
    gaps = [g for g in gaps if g > 0]
    if not gaps:
        return False
    mean_g = sum(gaps) / len(gaps)
    if mean_g <= 0:
        return False
    std_g = (sum((g - mean_g) ** 2 for g in gaps) / len(gaps)) ** 0.5
    # 抗异常值：用 median 与 p75 替代 mean 判大空洞，避免单个 297px 异常格把
    # mean 拉大骗过 >3*mean 检测（误判 reliable=True → 切层走可靠分支原子保留）。
    sorted_g = sorted(gaps)
    median_g = sorted_g[len(sorted_g) // 2]
    p75_g = sorted_g[(len(sorted_g) * 3) // 4]
    has_big_gap = any(g > 3 * median_g or g > 2.5 * p75_g for g in gaps)
    cells = len(lines) - 1
    hint = expected_cells_hint if expected_cells_hint else cells
    count_ok = cells >= max(3, int(0.8 * hint))
    # 有框 + 列宽不齐的表（如 3fa0851c）CV 检全但间距 CV>0.15，cv_ok 会误杀。
    # 只要线数达标且无大段漏检（无 >3×mean 的大空洞）就判 reliable，允许宽度不齐。
    return count_ok and (not has_big_gap)


def _complete_axis_by_projection(
    cv_lines: list[int],
    proj: np.ndarray,
    extent: int,
    mode: str,
) -> list[int]:
    """CV 种子线 + 投影空白谷补齐：在过宽 gap 内插入最近的中点谷值。"""
    seeds = [int(v) for v in cv_lines if 0 <= int(v) <= extent]
    lines = sorted(set([0, extent, *seeds]))
    if len(lines) < 2:
        lines = [0, extent]
    min_gap = max(4, extent // 80)
    try:
        from .split_blank_greedy import _all_blank_valleys
    except Exception:  # pragma: no cover - defensive
        _all_blank_valleys = None  # type: ignore[assignment]
    valleys: list[int] = []
    if _all_blank_valleys is not None and len(proj):
        valleys = _all_blank_valleys(proj, min_gap=min_gap, thresh_ratio=0.10)
    if not valleys:
        return _merge_close_lines(lines, min_gap)
    for _ in range(128):
        spans = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
        if not spans:
            break
        median_gap = sorted(spans)[len(spans) // 2]
        big_threshold = max(min_gap * 2, int(1.5 * median_gap))
        filled = False
        for i in range(len(lines) - 1):
            a, b = lines[i], lines[i + 1]
            if b - a > big_threshold:
                in_gap = [v for v in valleys if a < v < b]
                if in_gap:
                    mid = (a + b) // 2
                    best = min(in_gap, key=lambda v: abs(v - mid))
                    lines.append(int(best))
                    lines = sorted(set(lines))
                    filled = True
                    break
        if not filled:
            break
    return _merge_close_lines(lines, min_gap)


def _projection_axis_lines(
    proj: np.ndarray,
    extent: int,
    mode: str,
    expected_cells: int | None = None,
) -> list[int]:
    """投影空白谷 → 网格线；不足返回 [0, extent] 由调用方走 uniform 兜底。"""
    min_gap = max(8, extent // 100)
    try:
        from .split_blank_greedy import _all_blank_valleys
    except Exception:  # pragma: no cover
        _all_blank_valleys = None  # type: ignore[assignment]
    valleys: list[int] = []
    if _all_blank_valleys is not None and len(proj):
        valleys = _all_blank_valleys(proj, min_gap=min_gap, thresh_ratio=0.10)
    valleys = sorted(set(int(v) for v in valleys))
    if valleys:
        lines = [0, *valleys, extent]
        return _merge_close_lines(lines, min_gap)
    return [0, extent]


def _slanet_axis_valid(cells: int, extent: int, *, min_span: int = _MIN_TABLE_AXIS_SPAN) -> bool:
    """SLANet 单轴结果无效：大表却只有 1 行/列。"""
    return not (cells <= 1 and extent > min_span)


def _slanet_bbox_to_rect(bbox: list[int]) -> tuple[int, int, int, int]:
    xs = bbox[0::2]
    ys = bbox[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def _merge_close_lines(lines: list[int], min_gap: int) -> list[int]:
    if not lines:
        return lines
    merged = [lines[0]]
    for value in lines[1:]:
        if value - merged[-1] >= min_gap:
            merged.append(value)
        else:
            merged[-1] = value
    return merged


def _grid_lines_from_cell_rects(
    rects: list[tuple[int, int, int, int]],
    axis: str,
    extent: int,
) -> list[int]:
    """按单元格 bbox 中心聚类，在相邻行/列带之间取分界坐标。"""
    if not rects:
        return [0, extent]
    if axis == "row":
        spans = [rect[3] - rect[1] for rect in rects]
        keyed = sorted((((rect[1] + rect[3]) / 2, rect) for rect in rects), key=lambda item: item[0])
        bounds = lambda rect: (rect[1], rect[3])
    else:
        spans = [rect[2] - rect[0] for rect in rects]
        keyed = sorted((((rect[0] + rect[2]) / 2, rect) for rect in rects), key=lambda item: item[0])
        bounds = lambda rect: (rect[0], rect[2])
    spans = [s for s in spans if s > 0]
    if spans:
        spans.sort()
        median_span = spans[len(spans) // 2]
        tol = max(4, int(median_span * 0.5))
    else:
        tol = max(4, extent // 80)

    groups: list[list[tuple[int, int, int, int]]] = []
    for center, rect in keyed:
        if not groups:
            groups.append([rect])
            continue
        prev_rects = groups[-1]
        prev_center = sum((bounds(r)[0] + bounds(r)[1]) / 2 for r in prev_rects) / len(prev_rects)
        if abs(center - prev_center) <= tol:
            groups[-1].append(rect)
        else:
            groups.append([rect])

    line_positions = [0]
    for group_idx in range(1, len(groups)):
        prev_bottom = max(bounds(rect)[1] for rect in groups[group_idx - 1])
        curr_top = min(bounds(rect)[0] for rect in groups[group_idx])
        line_positions.append((prev_bottom + curr_top) // 2)
    line_positions.append(extent)
    return _merge_close_lines(line_positions, max(2, tol // 2))


def _grid_lines_from_coord_cluster(
    coords: list[int],
    extent: int,
    min_gap: int,
) -> list[int]:
    """合并单元格 top/bottom 或 left/right 坐标得到网格线。"""
    if not coords:
        return [0, extent]
    values = sorted(set(int(c) for c in coords))
    merged = [values[0]]
    for value in values[1:]:
        if value - merged[-1] >= min_gap:
            merged.append(value)
        else:
            merged[-1] = (merged[-1] + value) // 2
    lines = [0] + merged + [extent]
    return _merge_close_lines(lines, min_gap)


def _median_band_gap(lines: list[int]) -> int:
    if len(lines) < 2:
        return 4
    bands = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
    bands = [b for b in bands if b > 0]
    if not bands:
        return 4
    bands.sort()
    median = bands[len(bands) // 2]
    return max(4, median // 2)


def _merge_lines_by_median_band(lines: list[int], extent: int) -> list[int]:
    if len(lines) <= 2:
        return lines
    gap = _median_band_gap(lines)
    merged = _merge_close_lines(lines, gap)
    if merged[-1] != extent:
        merged.append(extent)
    if merged[0] != 0:
        merged = [0] + merged
    return merged


def _row_whitespace_valleys(proj: np.ndarray, min_gap: int = 20) -> list[int]:
    """Detect horizontal whitespace valleys (low-ink bands) in a row projection.

    Local reimplementation (kept here so table_grid.py stays self-contained and
    split_plan.py is not touched).
    """
    if len(proj) == 0:
        return []
    p = proj.astype(np.float32)
    kernel = max(3, min_gap // 4)
    if kernel % 2 == 0:
        kernel += 1
    if kernel > 1:
        p = cv2.boxFilter(p, ddepth=-1, ksize=(kernel, 1))
    lo = float(p.min())
    hi = float(p.max())
    thresh = lo + (hi - lo) * 0.25
    valleys: list[int] = []
    in_valley = False
    start = 0
    for i, v in enumerate(p):
        if v <= thresh:
            if not in_valley:
                in_valley = True
                start = i
        else:
            if in_valley:
                end = i
                if end - start >= 1:
                    valleys.append((start + end) // 2)
                in_valley = False
    if in_valley:
        valleys.append((start + len(p) - 1) // 2)
    merged: list[int] = []
    for v in valleys:
        iv = int(v)
        if not merged or iv - merged[-1] >= min_gap:
            merged.append(iv)
    return merged


def _snap_lines_to_valleys(
    lines: list[int],
    proj: np.ndarray,
    radius: int = 15,
    min_gap: int = 20,
) -> list[int]:
    """Snap interior grid lines to the nearest horizontal whitespace valley.

    The first (0) and last (extent) lines are kept unchanged.
    """
    if len(lines) <= 2:
        return lines
    valleys = _row_whitespace_valleys(proj, min_gap=min_gap)
    if not valleys:
        return lines
    extent = lines[-1]
    snapped = [lines[0]]
    for y in lines[1:-1]:
        best = int(y)
        best_dist = None
        for v in valleys:
            d = abs(v - int(y))
            if d <= radius and (best_dist is None or d < best_dist):
                best_dist = d
                best = int(v)
        snapped.append(best)
    snapped.append(extent)
    return sorted(set(snapped))


def _outer_bbox_from_slanet_bboxes(
    bboxes: list[list[int]],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    rects = [_slanet_bbox_to_rect(bbox) for bbox in bboxes if bbox and len(bbox) >= 8]
    if not rects:
        return None
    x0 = max(0, min(r[0] for r in rects))
    y0 = max(0, min(r[1] for r in rects))
    x1 = min(width, max(r[2] for r in rects))
    y1 = min(height, max(r[3] for r in rects))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _grid_lines_from_slanet_bboxes(
    bboxes: list[list[int]],
    height: int,
    width: int,
    *,
    median_merge: bool = False,
) -> tuple[list[int], list[int]] | None:
    rects = [_slanet_bbox_to_rect(bbox) for bbox in bboxes if bbox and len(bbox) >= 8]
    if not rects:
        return None

    row_coords: list[int] = []
    col_coords: list[int] = []
    for x0, y0, x1, y1 in rects:
        row_coords.extend([y0, y1])
        col_coords.extend([x0, x1])

    row_gap = max(4, height // max(len(rects), 8))
    col_gap = max(4, width // max(len(rects), 8))

    # Row axis: cell-rect center clustering (row midpoints) as primary source,
    # so lines fall between row groups instead of cutting through character
    # tops/bottoms; fall back to coord cluster if too few lines.
    row_lines = _grid_lines_from_cell_rects(rects, "row", height)
    row_from_cell_rects = len(row_lines) > 2
    if not row_from_cell_rects:
        row_lines = _grid_lines_from_coord_cluster(row_coords, height, row_gap)

    # Col axis: cell-rect center clustering (col midpoints) as primary source,
    # symmetric to row axis; fall back to coord cluster if too few lines.
    col_lines = _grid_lines_from_cell_rects(rects, "col", width)
    col_from_cell_rects = len(col_lines) > 2
    if not col_from_cell_rects:
        col_lines = _grid_lines_from_coord_cluster(col_coords, width, col_gap)

    if median_merge:
        # Skip median-band merge on row/col midpoints from cell_rects: merging by
        # median band can collapse distinct row/col separators and re-introduce
        # lines cutting through character rows/cols.
        if not row_from_cell_rects:
            row_lines = _merge_lines_by_median_band(row_lines, height)
        if not col_from_cell_rects:
            col_lines = _merge_lines_by_median_band(col_lines, width)

    rows = max(1, len(row_lines) - 1)
    cols = max(1, len(col_lines) - 1)
    if rows <= 1 and cols <= 1:
        return None
    return row_lines, col_lines


def _grid_dims_from_slanet_structure(structure: list[str]) -> tuple[int, int]:
    """从 SLANet HTML structure 统计逻辑行/列数。"""
    rows = 0
    max_cols = 0
    col_idx = 0
    tag_re = re.compile(r"<\s*(/?)\s*(tr|td|th)\s*([^>]*)>", re.I)

    for token in structure:
        if not token.startswith("<"):
            continue
        match = tag_re.match(token)
        if not match:
            continue
        closing, tag, attrs = match.group(1), match.group(2).lower(), match.group(3) or ""
        if closing:
            if tag == "tr":
                col_idx = 0
            continue
        if tag == "tr":
            rows += 1
            col_idx = 0
            continue
        if tag not in ("td", "th"):
            continue
        col_idx += _attr_int(attrs, "colspan", 1)
        max_cols = max(max_cols, col_idx)

    return max(rows, 1), max(max_cols, 1)


def _grid_lines_uniform(cells: int, extent: int) -> list[int]:
    cells = max(1, cells)
    if cells == 1:
        return [0, extent]
    return [int(round(i * extent / cells)) for i in range(cells + 1)]


def _build_slanet_grid(
    slanet_res: dict[str, Any],
    height: int,
    width: int,
    *,
    prefer_structure: bool = False,
) -> tuple[list[int], list[int], list[int], list[int], list[tuple[int, int, int, int]]] | None:
    """将 SLANet 全图输出转为局部坐标 GridSpec 线网；失败返回 None。"""
    structure = slanet_res.get("structure") or []
    if not isinstance(structure, list):
        structure = []

    header_rows: list[int] = []
    label_cols: list[int] = []
    merges: list[tuple[int, int, int, int]] = []
    if structure:
        header_rows, label_cols, merges = _parse_slanet_merges(structure)
        header_rows = sorted(set(header_rows))
        label_cols = sorted(set(label_cols))

    bboxes = slanet_res.get("bbox") or []
    line_result = _grid_lines_from_slanet_bboxes(
        bboxes,
        height,
        width,
        median_merge=prefer_structure,
    )

    if prefer_structure and structure:
        struct_rows, struct_cols = _grid_dims_from_slanet_structure(structure)
        if line_result is None and (struct_rows > 1 or struct_cols > 1):
            line_result = (
                _grid_lines_uniform(struct_rows, height),
                _grid_lines_uniform(struct_cols, width),
            )

    if line_result is None:
        return None

    row_lines, col_lines = line_result
    rows = max(1, len(row_lines) - 1)
    cols = max(1, len(col_lines) - 1)
    if rows <= 1 and cols <= 1:
        return None

    if not header_rows and rows > 1:
        header_rows = [0]
    if not label_cols and cols > 1:
        label_cols = [0]
    return row_lines, col_lines, header_rows, label_cols, merges


def _run_slanet_on_crop(
    crop: Image.Image,
    model_dir: str,
    model_name: str,
    device: str,
) -> Optional[dict[str, Any]]:
    try:
        model = _get_table_structure_model(model_dir, model_name, device)
        arr = np.asarray(crop.convert("RGB"))
        raw = model.predict(arr)
        if not raw:
            return None
        batch = raw[0]
        if isinstance(batch, dict):
            res = batch.get("res") or batch
        else:
            res = getattr(batch, "res", None) or {}
        if hasattr(res, "keys"):
            return dict(res)
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# PP-OCRv5_mobile_det 接入：为无框表提供文本行/列检测结果作为网格线索。
# 全程 try-except，任何异常都回退到投影，绝不中断 pipeline。
# ---------------------------------------------------------------------------

_PPOCR_DET: Any | None = None
_PPOCR_DET_DEVICE: str | None = None
_PPOCR_DET_LIMIT: int | None = None


def _get_ppocr_det(device: str = "cpu", limit_side_len: int = 4096) -> Any:
    """全局懒加载 PP-OCRv5_mobile_det 检测单例（det-only，limit_side_len 与滑窗一致，
    保证每个 ≤window 的子块不被缩小到 736）。失败返回 None。"""
    global _PPOCR_DET, _PPOCR_DET_DEVICE, _PPOCR_DET_LIMIT
    if (
        _PPOCR_DET is None
        or _PPOCR_DET_DEVICE != device
        or _PPOCR_DET_LIMIT != limit_side_len
    ):
        try:
            from paddleocr import TextDetection

            _PPOCR_DET = TextDetection(
                model_name="PP-OCRv5_mobile_det",
                device=device,
                limit_side_len=limit_side_len,
                limit_type="min",
            )
            _PPOCR_DET_DEVICE = device
            _PPOCR_DET_LIMIT = limit_side_len
        except Exception:
            _PPOCR_DET = None
    return _PPOCR_DET


def _ppocr_predict_window(det: Any, arr: np.ndarray, ox: int, oy: int) -> list[list[int]] | None:
    """对单个窗口跑 det.predict，把返回 polys 偏移回原图坐标。失败返回 None。"""
    try:
        res = det.predict(arr)
        if not res:
            return None
        batch = res[0]
        # 注意：dt_polys 可能是 numpy 数组（shape (N,4,2)），不能用 `or` 链接，
        # 否则 `None or np.array(...) or []` 会对多元素数组求真值抛 ValueError，
        # 被外层 try/except 吞成 None，导致 PP-OCR 永远回退投影。改用显式 None 检查。
        if isinstance(batch, dict):
            polys = batch.get("rec_polys")
            if polys is None:
                polys = batch.get("dt_polys")
        else:
            polys = getattr(batch, "rec_polys", None)
            if polys is None:
                polys = getattr(batch, "dt_polys", None)
        if polys is None:
            polys = []
        out: list[list[int]] = []
        for p in polys:
            if p is None:
                continue
            a = np.asarray(p).reshape(-1, 2).astype(int) + np.array([ox, oy])
            out.append(a.flatten().tolist())
        return out
    except Exception:
        return None


def _ppocr_nms_polys(polys: list[list[int]]) -> list[list[int]]:
    """滑窗重叠区重复框去重：IoU>0.5 或中心点距离<median_h/2 抑制，保留面积大的。"""
    if len(polys) <= 1:
        return polys
    rects: list[tuple[int, int, int, int, int]] = []
    for p in polys:
        a = np.asarray(p).reshape(-1, 2)
        x0, y0 = int(a[:, 0].min()), int(a[:, 1].min())
        x1, y1 = int(a[:, 0].max()), int(a[:, 1].max())
        rects.append((x0, y0, x1, y1, max(1, (x1 - x0) * (y1 - y0))))
    order = sorted(range(len(rects)), key=lambda i: -rects[i][4])
    heights = sorted(r[3] - r[1] for r in rects)
    median_h = heights[len(heights) // 2] if heights else 4
    processed = [False] * len(rects)
    keep_idx: list[int] = []
    for i in order:
        if processed[i]:
            continue
        processed[i] = True
        keep_idx.append(i)
        rx0, ry0, rx1, ry1, _ = rects[i]
        rcx, rcy = (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0
        for j in order:
            if processed[j]:
                continue
            jx0, jy0, jx1, jy1, _ = rects[j]
            ix0, iy0 = max(rx0, jx0), max(ry0, jy0)
            ix1, iy1 = min(rx1, jx1), min(ry1, jy1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = rects[i][4] + rects[j][4] - inter
            iou = inter / union if union > 0 else 0
            jcx, jcy = (jx0 + jx1) / 2.0, (jy0 + jy1) / 2.0
            dist = ((rcx - jcx) ** 2 + (rcy - jcy) ** 2) ** 0.5
            if iou > 0.5 or dist < median_h / 2.0:
                processed[j] = True
    return [polys[i] for i in keep_idx]


_PPOCR_MAX_SIDE_LIMIT = 4000
# 整图直送上限：超过此值时 DBNet 在高图顶部存在检测盲区，必须滑窗分块。
_PPOCR_DIRECT_MAX_SIDE = 1800


def _ppocr_polys(
    crop: Image.Image,
    device: str = "cpu",
    window: int = 4096,
    overlap: int = 1024,
) -> list[list[int]] | None:
    """PP-OCR det：crop 超过 _PPOCR_DIRECT_MAX_SIDE 时按滑窗分块检测，偏移回原图坐标后 NMS 去重。

    TextDetection 内部有两道缩放闸：limit_side_len（min 边）与 max_side_limit（max 边，
    默认 4000）。DBNet 在高图直送时存在顶部检测盲区（约顶部 700px 漏检），故只有整图
    最大边 ≤ _PPOCR_DIRECT_MAX_SIDE 才单次直送；否则一律滑窗，且每块最大边 ≤ eff_window
    （≤ _PPOCR_DIRECT_MAX_SIDE），min/max 边闸都不触发，DBNet 在原始尺度跑。
    单窗口 predict 异常跳过，不中断整体；全程失败返回 None。
    """
    eff_window = min(window, _PPOCR_DIRECT_MAX_SIDE)
    eff_overlap = min(overlap, eff_window // 3)
    step = max(1, eff_window - eff_overlap)
    det = _get_ppocr_det(device, limit_side_len=eff_window)
    if det is None:
        return None
    try:
        arr = np.asarray(crop.convert("RGB"))
        h, w = arr.shape[:2]
        # 只有最大边 ≤ 直送上限才直送（避开 DBNet 高图顶部盲区）
        if max(w, h) <= _PPOCR_DIRECT_MAX_SIDE:
            return _ppocr_predict_window(det, arr, 0, 0)
        all_polys: list[list[int]] = []
        y = 0
        while y < h:
            y0w = y
            y1w = min(h, y0w + eff_window)
            x = 0
            while x < w:
                x0w = x
                x1w = min(w, x0w + eff_window)
                sub = arr[y0w:y1w, x0w:x1w]
                win_polys = _ppocr_predict_window(det, sub, x0w, y0w)
                if win_polys:
                    all_polys.extend(win_polys)
                if x1w >= w:
                    break
                x += step
            if y1w >= h:
                break
            y += step
        if not all_polys:
            return None
        return _ppocr_nms_polys(all_polys)
    except Exception:
        return None


def _poly_to_rect(poly: list[int]) -> tuple[int, int, int, int]:
    arr = np.asarray(poly).reshape(-1, 2)
    return int(arr[:, 0].min()), int(arr[:, 1].min()), int(arr[:, 0].max()), int(arr[:, 1].max())


def _row_divider_pierces_text(y: int, rects: list[tuple[int, int, int, int]]) -> bool:
    """切线 y 是否穿过任一 OCR 框内部（边界 y0/y1 不算穿字）。"""
    for x0, y0, x1, y1 in rects:
        if y0 < y < y1:
            return True
    return False


def _row_group_centers(rects: list[tuple[int, int, int, int]], tol: int) -> list[int]:
    """OCR 框按 y0 聚类，返回各行簇的 y 中心。"""
    if not rects:
        return []
    sorted_rects = sorted(rects, key=lambda r: r[1])
    groups: list[list[tuple[int, int, int, int]]] = [[sorted_rects[0]]]
    for r in sorted_rects[1:]:
        prev_y0 = sum(pr[1] for pr in groups[-1]) / len(groups[-1])
        if abs(r[1] - prev_y0) <= tol:
            groups[-1].append(r)
        else:
            groups.append([r])
    centers: list[int] = []
    for grp in groups:
        ys = [(r[1] + r[3]) / 2 for r in grp]
        centers.append(int(sum(ys) / len(ys)))
    return centers


def _estimate_uniform_row_pitch(
    lines: list[int],
    rects: list[tuple[int, int, int, int]],
    tol: int,
) -> int | None:
    """从可信行间距（排除僵尸段/表头大 gap）估计标准行距 x。"""
    candidates: list[int] = []
    line_gaps = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
    candidates.extend(g for g in line_gaps if 5 <= g <= 50)
    centers = _row_group_centers(rects, tol)
    center_gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    candidates.extend(g for g in center_gaps if 5 <= g <= 50)
    if len(candidates) < 2:
        heights = sorted(r[3] - r[1] for r in rects if r[3] > r[1])
        if heights:
            return max(4, heights[len(heights) // 2])
        return None
    candidates.sort()
    return max(4, candidates[len(candidates) // 2])


def _snap_row_divider(
    y: int,
    rects: list[tuple[int, int, int, int]],
    h_proj: np.ndarray,
    h: int,
    window: int,
) -> int:
    """在 y 附近找不穿字的局部空白谷作为行线位置。"""
    lo = max(1, int(y - window))
    hi = min(h - 1, int(y + window))
    best_y = int(y)
    best_score = float("-inf")
    for y_try in range(lo, hi + 1):
        if _row_divider_pierces_text(y_try, rects):
            continue
        proj_val = float(h_proj[y_try]) if 0 <= y_try < len(h_proj) else 0.0
        dist_penalty = abs(y_try - y) / max(window, 1)
        score = -proj_val - 0.05 * dist_penalty
        if score > best_score:
            best_score = score
            best_y = y_try
    if best_score > float("-inf"):
        return best_y
    for x0, y0, x1, y1 in rects:
        for y_try in (y0, y1):
            if lo <= y_try <= hi and not _row_divider_pierces_text(y_try, rects):
                return y_try
    return int(max(1, min(h - 1, y)))


def _refine_row_lines_uniform_pitch(
    lines: list[int],
    rects: list[tuple[int, int, int, int]],
    h: int,
    h_proj: np.ndarray,
    *,
    tol: int,
    alpha: float = 2.5,
    zombie_min_ratio: float = 8.0,
) -> list[int]:
    """僵尸段均匀行距补线：gap 远大于标准行距 x 时按 x 插线，snap 到不穿字空白。"""
    if len(lines) < 2 or not rects:
        return lines
    pitch = _estimate_uniform_row_pitch(lines, rects, tol)
    if pitch is None or pitch <= 0:
        return lines
    zombie_threshold = max(int(alpha * pitch), pitch + 4)
    inserted: list[int] = []
    for i in range(len(lines) - 1):
        ya, yb = lines[i], lines[i + 1]
        gap = yb - ya
        if gap <= zombie_threshold or gap < zombie_min_ratio * pitch:
            continue
        n = max(2, int(round(gap / pitch)))
        for k in range(1, n):
            y_candidate = ya + k * gap // n
            snap_win = max(4, pitch // 2)
            y_snap = _snap_row_divider(y_candidate, rects, h_proj, h, snap_win)
            if ya + 2 <= y_snap <= yb - 2:
                inserted.append(y_snap)
    if not inserted:
        return lines
    merged = sorted(set(lines + inserted))
    return _merge_close_lines(merged, max(3, pitch // 2))


def _ppocr_row_lines(
    crop: Image.Image, device: str = "cpu", window: int = 4096, overlap: int = 1024
) -> list[int] | None:
    """PP-OCR 行线：检测框按 y0 1D 聚类成行组，行组分界中点作为行线。

    两道防桥接保护（仅 row 轴，col 轴走 _ppocr_col_lines 不受影响）：
    1) 过滤异常高瘦检测框（h>4*median_h 且 w<2*median_h）——PP-OCR 偶尔把竖向
       边框/装饰误检为细长文本框，单框横跨多行，会把多行桥接成 297/928px 怪兽行。
    2) 行组高度兜底（max_y1-min_y0 <= 3*median_h）——即便有残余桥接，单组高度
       不超过 3 倍中位框高，阻止 running-average 单链漂移把多行串成一组。
    3) 僵尸段均匀行距补线：用密集区 median 行距 x 对 gap>>x 的段按 x 插线，
       局部投影 snap 到空白且不穿 OCR 框（同表行距基本相等假设）。
    """
    polys = _ppocr_polys(crop, device, window=window, overlap=overlap)
    if polys is None or len(polys) < 2:
        return None
    rects = [_poly_to_rect(p) for p in polys]
    rects = [r for r in rects if r[3] > r[1] and r[2] > r[0]]
    if len(rects) < 2:
        return None
    h = crop.height
    heights = sorted(r[3] - r[1] for r in rects)
    median_h = heights[len(heights) // 2]
    # 过滤异常高瘦框（竖向边框/装饰误检），保留正常宽文本框
    narrow_threshold = max(8, int(median_h * 2))
    tall_threshold = max(40, int(median_h * 4))
    filtered = [
        r for r in rects
        if (r[3] - r[1]) <= tall_threshold or (r[2] - r[0]) >= narrow_threshold
    ]
    if len(filtered) < 2:
        filtered = rects
    filtered.sort(key=lambda r: r[1])
    tol = max(4, int(median_h * 0.5))
    group_height_cap = max(int(median_h * 3), tol * 2)
    groups: list[list[tuple[int, int, int, int]]] = []
    for r in filtered:
        if not groups:
            groups.append([r])
            continue
        prev_y0 = sum(pr[1] for pr in groups[-1]) / len(groups[-1])
        new_height = max(r[3], max(pr[3] for pr in groups[-1])) - min(pr[1] for pr in groups[-1])
        if abs(r[1] - prev_y0) <= tol and new_height <= group_height_cap:
            groups[-1].append(r)
        else:
            groups.append([r])
    if len(groups) < 2:
        return None
    dividers: list[int] = []
    for i in range(1, len(groups)):
        prev_bottom = max(r[3] for r in groups[i - 1])
        curr_top = min(r[1] for r in groups[i])
        dividers.append((prev_bottom + curr_top) // 2)
    lines = [0, *sorted(set(dividers)), h]
    lines = _merge_close_lines(lines, max(4, tol // 2))
    arr = np.asarray(crop.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    h_proj = (255 - gray).mean(axis=1)
    return _refine_row_lines_uniform_pitch(lines, filtered, h, h_proj, tol=tol)


def _col_divider_pierces_text(x: int, rects: list[tuple[int, int, int, int]]) -> bool:
    """切线 x 是否穿过任一 OCR 框内部（边界 x0/x1 不算穿字）。"""
    for x0, y0, x1, y1 in rects:
        if x0 < x < x1:
            return True
    return False


def _cluster_rects_by_x_center(
    rects: list[tuple[int, int, int, int]],
    tol: int,
) -> list[list[tuple[int, int, int, int]]]:
    """OCR 框按 x 中心 1D 聚类成列组。"""
    if not rects:
        return []
    sorted_rects = sorted(rects, key=lambda r: (r[0] + r[2]) / 2)
    groups: list[list[tuple[int, int, int, int]]] = [[sorted_rects[0]]]
    for r in sorted_rects[1:]:
        prev_cx = sum((pr[0] + pr[2]) / 2 for pr in groups[-1]) / len(groups[-1])
        cx = (r[0] + r[2]) / 2
        if abs(cx - prev_cx) <= tol:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def _snap_col_divider(
    x: int,
    rects: list[tuple[int, int, int, int]],
    v_proj: np.ndarray,
    w: int,
    window: int,
) -> int:
    """在 x 附近找不穿字的局部空白谷作为列线位置。"""
    lo = max(1, int(x - window))
    hi = min(w - 1, int(x + window))
    best_x = int(x)
    best_score = float("-inf")
    for x_try in range(lo, hi + 1):
        if _col_divider_pierces_text(x_try, rects):
            continue
        proj_val = float(v_proj[x_try]) if 0 <= x_try < len(v_proj) else 0.0
        dist_penalty = abs(x_try - x) / max(window, 1)
        score = -proj_val - 0.05 * dist_penalty
        if score > best_score:
            best_score = score
            best_x = x_try
    if best_score > float("-inf"):
        return best_x
    for x0, y0, x1, y1 in rects:
        for x_try in (x0, x1):
            if lo <= x_try <= hi and not _col_divider_pierces_text(x_try, rects):
                return x_try
    return int(max(1, min(w - 1, x)))


def _ppocr_col_lines(
    crop: Image.Image, device: str = "cpu", window: int = 4096, overlap: int = 1024
) -> list[int] | None:
    """PP-OCR 列线：框按 x 中心聚类成列组，列界取 (本列 x1 + 下一列 x0) / 2。

    右对齐数值列 x0 随字数变化、x1 对齐；列间空白由相邻列右/左边缘界定，
    比仅用 x0 聚类取中点更不易穿字。重叠或落字时用垂直投影 snap 到空白。
    """
    polys = _ppocr_polys(crop, device, window=window, overlap=overlap)
    if polys is None or len(polys) < 2:
        return None
    rects = [_poly_to_rect(p) for p in polys]
    rects = [r for r in rects if r[2] > r[0]]
    if len(rects) < 2:
        return None
    w = crop.width
    widths = sorted(r[2] - r[0] for r in rects)
    median_w = widths[len(widths) // 2]
    median_char_w = max(1, median_w // 4)
    tol = max(8, median_char_w * 2)
    groups = _cluster_rects_by_x_center(rects, tol)
    if len(groups) < 2:
        return None
    col_bounds = [(min(r[0] for r in grp), max(r[2] for r in grp)) for grp in groups]
    arr = np.asarray(crop.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    v_proj = (255 - gray).mean(axis=0)
    snap_win = max(32, median_char_w * 4)
    dividers: list[int] = []
    for i in range(len(col_bounds) - 1):
        x1_left, x0_right = col_bounds[i][1], col_bounds[i + 1][0]
        x_candidate = (x1_left + x0_right) // 2
        dividers.append(_snap_col_divider(x_candidate, rects, v_proj, w, snap_win))
    lines = [0, *sorted(set(dividers)), w]
    return _merge_close_lines(lines, 8)


def _decide_axis(
    cv_lines: list[int],
    proj: np.ndarray,
    extent: int,
    mode: str,
    hint: int | None,
    *,
    ppocr_fn: Any | None = None,
    structure_cfg: dict | None = None,
    prefer_projection: bool = False,
) -> tuple[list[int], str, bool, bool]:
    """单轴三态决策：CV → CV+proj → (PP-OCR → PP-OCR+proj) → projection → uniform → single。

    返回 (lines, source, reliable, uniform_flag)。
    prefer_projection=True 时，CV 不可靠先试投影，proj_interior>=3 直接返回投影，
    跳过 PP-OCR（用于 col 方向，避免列切分退化）。
    """
    cfg = structure_cfg or {}
    line_spacing_cv = float(cfg.get("line_spacing_cv", LINE_SPACING_CV))
    cv_seed_min_ratio = float(cfg.get("cv_seed_min_ratio", 0.3))

    # 1) CV 可靠
    if _axis_reliable(cv_lines, extent, expected_cells_hint=hint, line_spacing_cv=line_spacing_cv):
        return list(cv_lines), "cv", True, False

    # 2) CV 种子 + 投影补齐
    cv_seeds = [int(v) for v in cv_lines if 0 < int(v) < extent]
    seed_threshold = max(1, int(cv_seed_min_ratio * max(1, (hint or 0) + 1)))
    if cv_seeds and len(cv_seeds) >= seed_threshold:
        completed = _complete_axis_by_projection(cv_lines, proj, extent, mode)
        if _axis_reliable(completed, extent, expected_cells_hint=hint, line_spacing_cv=line_spacing_cv):
            return completed, "cv+proj", True, False

    # 3) prefer_projection：CV 不可靠时先试投影（col 方向，避免走 PP-OCR 退化）
    if prefer_projection:
        proj_lines = _projection_axis_lines(proj, extent, mode, expected_cells=hint)
        proj_interior = len(proj_lines) - 2
        if proj_interior >= 3:
            return proj_lines, "projection", True, False

    # 4) borderless：PP-OCR → 投影 → uniform → single
    if ppocr_fn is not None:
        try:
            ppocr_lines = ppocr_fn()
        except Exception:
            ppocr_lines = None
        if ppocr_lines and len(ppocr_lines) >= 2:
            interior = len(ppocr_lines) - 2
            if interior >= 2:
                return list(ppocr_lines), "ppocr", True, False
            completed = _complete_axis_by_projection(ppocr_lines, proj, extent, mode)
            if len(completed) >= 3:
                return completed, "ppocr+proj", True, False

    proj_lines = _projection_axis_lines(proj, extent, mode, expected_cells=hint)
    proj_interior = len(proj_lines) - 2
    if proj_interior >= 3:
        return proj_lines, "projection", True, False
    if proj_interior >= 1:
        return proj_lines, "projection", False, False

    if hint and hint >= 2:
        return _grid_lines_uniform(hint, extent), "uniform", False, True
    return [0, extent], "single", False, True


def build_grid(
    table_img: Image.Image,
    table_bbox: tuple[int, int, int, int],
    *,
    slanet_dir: str = DEFAULT_SLANET_DIR,
    slanet_name: str = DEFAULT_SLANET_NAME,
    device: str = "cpu",
    header_ratio: float = 0.25,
    use_slanet: bool = True,
    borderless_slanet_full: bool = False,
    structure_cfg: dict | None = None,
) -> GridSpec:
    """分轴三态决策建网：CV → CV+proj → PP-OCR → 投影 → uniform → single。

    SLANet 仅用于解析 header/label/merges + 提供 struct_rows/struct_cols hint，
    不再把其 bbox grid 作为全图主网格（阶段 E 降级）。
    """
    arr = np.asarray(table_img.convert("RGB"))
    h, w = arr.shape[:2]
    cv_row_lines, cv_col_lines = _detect_cv_lines(arr)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    inv = 255 - gray
    h_proj = inv.mean(axis=1)
    v_proj = inv.mean(axis=0)

    # SLANet：仅拿 structure + outer bbox + merges + hint（不再作为主网格）。
    header_rows: list[int] = []
    label_cols: list[int] = []
    merges: list[tuple[int, int, int, int]] = []
    struct_row_hint: int | None = None
    struct_col_hint: int | None = None

    if use_slanet:
        pass1_res = _run_slanet_on_crop(table_img, slanet_dir, slanet_name, device)
        slanet_res = pass1_res
        if pass1_res:
            outer = _outer_bbox_from_slanet_bboxes(pass1_res.get("bbox") or [], w, h)
            if outer is not None:
                ox0, oy0, ox1, oy1 = outer
                pass2_res = _run_slanet_on_crop(
                    table_img.crop((ox0, oy0, ox1, oy1)),
                    slanet_dir,
                    slanet_name,
                    device,
                )
                if pass2_res:
                    slanet_res = pass2_res
        if slanet_res:
            structure = slanet_res.get("structure") or []
            if isinstance(structure, list) and structure:
                h_rows, l_cols, sl_merges = _parse_slanet_merges(structure)
                header_rows = sorted(set(h_rows))
                label_cols = sorted(set(l_cols))
                merges = sl_merges
                struct_row_hint, struct_col_hint = _grid_dims_from_slanet_structure(structure)

    cfg = structure_cfg or {}
    ppocr_enabled = bool(cfg.get("ppocr_det_enabled", True))
    ppocr_device = str(cfg.get("ppocr_det_device", "cpu"))
    ws = int(cfg.get("ppocr_slide_window", 4096))
    ov = int(cfg.get("ppocr_slide_overlap", 1024))

    def _row_ppocr() -> list[int] | None:
        return (
            _ppocr_row_lines(table_img, device=ppocr_device, window=ws, overlap=ov)
            if ppocr_enabled else None
        )

    def _col_ppocr() -> list[int] | None:
        return (
            _ppocr_col_lines(table_img, device=ppocr_device, window=ws, overlap=ov)
            if ppocr_enabled else None
        )

    row_lines, row_source, row_reliable, row_uniform = _decide_axis(
        cv_row_lines, h_proj, h, "row", struct_row_hint,
        ppocr_fn=_row_ppocr, structure_cfg=cfg, prefer_projection=False,
    )
    col_lines, col_source, col_reliable, col_uniform = _decide_axis(
        cv_col_lines, v_proj, w, "col", struct_col_hint,
        ppocr_fn=_col_ppocr, structure_cfg=cfg, prefer_projection=True,
    )

    rows = max(1, len(row_lines) - 1)
    cols = max(1, len(col_lines) - 1)

    if not header_rows and rows > 1:
        header_rows = [0]
    if not label_cols and cols > 1:
        label_cols = [0]

    borderless_sources = {"ppocr", "ppocr+proj", "projection", "uniform", "single"}
    borderless_slanet_used = row_source in borderless_sources or col_source in borderless_sources

    x0, y0, _, _ = table_bbox
    abs_row_lines = [y0 + y for y in row_lines]
    abs_col_lines = [x0 + x for x in col_lines]

    return GridSpec(
        rows=rows,
        cols=cols,
        row_lines=abs_row_lines,
        col_lines=abs_col_lines,
        merges=merges,
        header_rows=header_rows,
        label_cols=label_cols,
        borderless_slanet=borderless_slanet_used,
        axis_reliable={"row": row_reliable, "col": col_reliable},
        axis_source={"row": row_source, "col": col_source},
        axis_uniform={"row": row_uniform, "col": col_uniform},
    )
