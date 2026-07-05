"""折叠大表检测与切分可视化（仅新建输出，不修改现有文件）。

用法:
    python test/visualize_folded_split.py

输出三套切分可视化（互不覆盖）:
  - ``{file_id}/``                     valley 空白谷（strategy/folded/detect）
  - ``{file_id}/ocr_rowcount/``        OCR 自聚行 + 行间中点（旧实验）
  - ``{file_id}/grid_rowcount/``       plan.json table_bbox 或 structure bbox 上
                                       build_grid（与 blank_greedy 同款参数）→
                                       逐行 OCR 非空「少→多」→ 切在 row_lines[i+1]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import strategy.folded.register  # noqa: F401
import strategy.tools  # noqa: F401  — 注册 PREPROCESS / STRUCTURE

from strategy.core.base import Element, GridSpec
from strategy.core.context import RunContext
from strategy.core.registry import PREPROCESS, STRUCTURE
from strategy.folded.detect import detect_folded_table
from strategy.folded.pipeline import route_table_split_strategy
from strategy.folded.split import _hard_segment_table, split_folded_table
from strategy.tools.table_grid import _poly_to_rect, _ppocr_polys, build_grid

FOLDED_IMAGE = ROOT / "data/finixdocbench_huge_table_100/images/e8b578eb-d776-48d8-8cc7-01090d0ee8b3.jpg"
SIMPLE_IMAGE = ROOT / "data/finixdocbench_huge_table_100/images/a1aaef73-ebc9-404b-a72f-29f2b39125bc.jpg"
OUT_ROOT = ROOT / "test/logs/folded_viz"
LOG_ROOT = ROOT / "test/logs"
BLANK_GREEDY_YAML = ROOT / "strategy/configs/blank_greedy_map.yaml"

# grid 行切分：优先 plan.json table_bbox，否则跑 structure（与 pipeline 一致）
PREFER_PLAN_JSON = True

SPLIT_PARAMS = {
    "max_tile_w": 1500,
    "max_tile_h": 1200,
    "min_segment": 800,
    "fold_min_valley_width": 25,
    "fold_min_valley_count": 2,
}

TILE_COLORS = [
    (255, 0, 0),
    (0, 128, 255),
    (0, 180, 0),
    (255, 128, 0),
    (180, 0, 255),
    (0, 200, 200),
]

OCR_SUBDIR = "ocr_rowcount"
GRID_SUBDIR = "grid_rowcount"

# 与 strategy/configs/blank_greedy_map.yaml structure 段对齐（build_grid 用）
STRUCTURE_PARAMS = {
    "slanet_model_dir": "/data/fsz/SLANet_plus",
    "slanet_model_name": "SLANet_plus",
    "device": "cpu",
    "use_slanet": True,
    "ppocr_det_enabled": True,
    "ppocr_det_device": "cpu",
    "ppocr_slide_window": 4096,
    "ppocr_slide_overlap": 1024,
    "ppocr_row_cluster_tol_ratio": 0.5,
    "projection_min_gap": 8,
    "projection_thresh_ratio": 0.10,
}

# grid 行「稀疏→密集」硬切阈值（可在测试时调整）
GRID_ROWCOUNT_PARAMS = {
    "min_jump": 5,       # count[r+1] - count[r] 至少多少才切
    "min_dense": 8,      # 下一行非空数下限（如 3→10 中的 10）
    "max_sparse": 6,     # 当前行非空数上限（如 3→10 中的 3）
    "skip_header_rows": 1,  # 跳过前 N 个 grid 逻辑行，避免主表头误触
}


@dataclass
class GridRowSplitResult:
    """build_grid 行线上逐行 OCR 非空数「稀疏→密集」切分结果。"""

    cut_lines_abs: list[int]
    row_counts: list[int]
    split_pairs: list[tuple[int, int, int]]  # (grid_row_i, count_i, count_i+1)
    row_lines_rel: list[int]
    row_lines_abs: list[int]
    grid_rows: int
    grid_cols: int
    table_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    table_source: str = ""
    grid_build: str = ""
    reason: str = ""


@dataclass
class OcrRowSplitResult:
    """OCR 行元素数稀疏→密集切分结果。"""

    cut_lines_abs: list[int]
    row_counts: list[int]
    split_pairs: list[tuple[int, int, int]]  # (row_i, count_i, count_i+1)
    row_groups: list[list[tuple[int, int, int, int]]]
    reason: str = ""


def _cluster_ocr_rects_into_rows(
    rects: list[tuple[int, int, int, int]],
) -> list[list[tuple[int, int, int, int]]]:
    """OCR 框按 y0 聚类成行组（逻辑与 table_grid._ppocr_row_lines 一致）。"""
    if not rects:
        return []
    heights = sorted(r[3] - r[1] for r in rects)
    median_h = heights[len(heights) // 2] if heights else 8
    narrow_threshold = max(8, int(median_h * 2))
    tall_threshold = max(40, int(median_h * 4))
    filtered = [
        r
        for r in rects
        if (r[3] - r[1]) <= tall_threshold or (r[2] - r[0]) >= narrow_threshold
    ]
    if len(filtered) < 1:
        filtered = list(rects)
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
    return groups


def load_blank_greedy_config() -> dict:
    """加载 blank_greedy_map.yaml（与正式 pipeline 参数一致）。"""
    if not BLANK_GREEDY_YAML.is_file():
        return {"strategies": {}, "params": {"structure": STRUCTURE_PARAMS}, "tricks": {}}
    with open(BLANK_GREEDY_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_latest_plan(file_id: str) -> Path | None:
    """查找 test/logs/split/{file_id}/**/plan.json 中最新一份。"""
    split_root = LOG_ROOT / "split" / file_id
    if not split_root.is_dir():
        return None
    plans = list(split_root.rglob("plan.json"))
    if not plans:
        return None
    return max(plans, key=lambda p: p.stat().st_mtime)


def table_element_from_plan(plan_path: Path) -> tuple[Element, str]:
    """从 split plan.json 提取 table_bbox（plan 内不含 row_lines，需后续 build_grid）。"""
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    for tile in data.get("tiles") or []:
        meta = tile.get("meta") or {}
        if not meta.get("atomic_table"):
            continue
        bbox = meta.get("table_bbox")
        elems = tile.get("elements") or []
        if not bbox and elems:
            bbox = elems[0].get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        grid_hint = (elems[0].get("grid") if elems else None) or {}
        rows = int(grid_hint.get("rows") or 1)
        cols = int(grid_hint.get("cols") or 1)
        el = Element(
            kind="table",
            bbox=tuple(int(v) for v in bbox),
            grid=GridSpec(rows=rows, cols=cols),
            meta={"plan_path": str(plan_path), "grid_hint_rows": rows, "grid_hint_cols": cols},
        )
        return el, f"plan.json ({plan_path.relative_to(ROOT)})"
    raise ValueError(f"plan 中未找到 atomic_table: {plan_path}")


def table_element_from_structure(ctx: RunContext) -> tuple[Element, str]:
    """跑 preprocess + hybrid_model structure，取最大 table 元素（含 grid.row_lines）。"""
    pre_fn = PREPROCESS.get(ctx.get_strategy_name("preprocess"))
    if pre_fn is None:
        raise RuntimeError("preprocess 策略未注册")
    ctx = pre_fn(ctx, ctx)

    struct_fn = STRUCTURE.get(ctx.get_strategy_name("structure"))
    if struct_fn is None:
        raise RuntimeError("structure 策略未注册")
    elements = struct_fn(ctx, [])
    tables = [e for e in elements if e.kind == "table"]
    if not tables:
        raise ValueError("structure 未检出 table")
    table = max(
        tables,
        key=lambda e: (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]),
    )
    has_lines = bool(table.grid and table.grid.row_lines and len(table.grid.row_lines) >= 2)
    src = f"structure ({ctx.get_strategy_name('structure')}, grid_lines={'yes' if has_lines else 'no'})"
    return table, src


def resolve_table_for_grid(
    img_path: Path,
    ctx: RunContext,
    *,
    prefer_plan: bool = PREFER_PLAN_JSON,
) -> tuple[Element, str]:
    """grid 切分用 table：优先 plan.json table_bbox，否则 structure。"""
    if prefer_plan:
        plan_path = find_latest_plan(img_path.stem)
        if plan_path is not None:
            try:
                return table_element_from_plan(plan_path)
            except ValueError as exc:
                print(f"  [warn] plan 解析失败，回退 structure: {exc}")
    return table_element_from_structure(ctx)


def _resolve_grid_for_table(
    table: Element,
    crop: Image.Image,
    structure_params: dict,
) -> tuple[GridSpec, str]:
    """优先复用 structure 附带的 row_lines；plan 路径则在 table crop 上 build_grid。"""
    if table.grid and table.grid.row_lines and len(table.grid.row_lines) >= 2:
        return table.grid, "reuse_structure_grid"
    grid = build_grid(
        crop,
        table.bbox,
        slanet_dir=str(structure_params.get("slanet_model_dir", "/data/fsz/SLANet_plus")),
        slanet_name=str(structure_params.get("slanet_model_name", "SLANet_plus")),
        device=str(structure_params.get("device", "cpu")),
        use_slanet=bool(structure_params.get("use_slanet", True)),
        structure_cfg=structure_params,
    )
    return grid, "build_grid_on_table_crop"


def _assign_rects_to_grid_rows(
    rects: list[tuple[int, int, int, int]],
    row_lines_rel: list[int],
) -> list[int]:
    """将 OCR 框按中心 y 落入的 grid 行带计数。"""
    n_rows = max(0, len(row_lines_rel) - 1)
    counts = [0] * n_rows
    if n_rows == 0:
        return counts
    for x0, y0, x1, y1 in rects:
        cy = (y0 + y1) // 2
        for i in range(n_rows):
            lo, hi = row_lines_rel[i], row_lines_rel[i + 1]
            if lo <= cy < hi or (i == n_rows - 1 and cy >= lo):
                counts[i] += 1
                break
    return counts


def detect_grid_sparse_to_dense_splits(
    table: Element,
    image: Image.Image,
    *,
    structure_params: dict | None = None,
    cut_params: dict | None = None,
) -> GridRowSplitResult:
    """blank_greedy 同款 build_grid 行线 + 逐行 OCR 非空数。

    当 grid 逻辑行 r 的非空 OCR 框数 < 行 r+1，且满足跳变阈值时，
    硬切线取两行之间的 grid 行线 ``row_lines[r+1]``（非 OCR 中点）。
    """
    structure_params = structure_params or STRUCTURE_PARAMS
    cut_params = {**GRID_ROWCOUNT_PARAMS, **(cut_params or {})}
    min_jump = int(cut_params["min_jump"])
    min_dense = int(cut_params["min_dense"])
    max_sparse = int(cut_params["max_sparse"])
    skip_header = int(cut_params.get("skip_header_rows", 0))

    x0, y0, x1, y1 = table.bbox
    if x1 <= x0 or y1 <= y0:
        return GridRowSplitResult(
            [], [], [], [], [], 0, 0, table.bbox, "", "", reason="invalid_bbox"
        )

    crop = image.crop((x0, y0, x1, y1))
    grid, grid_build = _resolve_grid_for_table(table, crop, structure_params)
    if not grid or not grid.row_lines or len(grid.row_lines) < 2:
        return GridRowSplitResult(
            [], [], [], [], [], 0, 0, table.bbox, "", grid_build, reason="grid_failed"
        )

    # grid.row_lines 为绝对坐标；转 crop 相对坐标便于与 OCR 框对齐
    row_lines_abs = [int(v) for v in grid.row_lines]
    row_lines_rel = [v - y0 for v in row_lines_abs]
    n_rows = len(row_lines_rel) - 1

    polys = _ppocr_polys(
        crop,
        device=str(structure_params.get("ppocr_det_device", "cpu")),
        window=int(structure_params.get("ppocr_slide_window", 4096)),
        overlap=int(structure_params.get("ppocr_slide_overlap", 1024)),
    )
    rects = [_poly_to_rect(p) for p in (polys or [])]
    rects = [r for r in rects if r[3] > r[1] and r[2] > r[0]]

    row_counts = _assign_rects_to_grid_rows(rects, row_lines_rel)

    cut_lines_abs: list[int] = []
    split_pairs: list[tuple[int, int, int]] = []
    start_i = max(0, skip_header)
    for i in range(start_i, n_rows - 1):
        ci, cj = row_counts[i], row_counts[i + 1]
        if ci >= cj:
            continue
        if cj - ci < min_jump:
            continue
        if cj < min_dense:
            continue
        if ci > max_sparse:
            continue
        cut_y = row_lines_abs[i + 1]
        cut_lines_abs.append(cut_y)
        split_pairs.append((i, ci, cj))

    cut_lines_abs = sorted(set(cut_lines_abs))
    reason = (
        f"grid_rows={n_rows} cols={max(0, len(grid.col_lines) - 1)} "
        f"sparse_to_dense={len(cut_lines_abs)} build={grid_build}"
    )
    return GridRowSplitResult(
        cut_lines_abs=cut_lines_abs,
        row_counts=row_counts,
        split_pairs=split_pairs,
        row_lines_rel=row_lines_rel,
        row_lines_abs=row_lines_abs,
        grid_rows=n_rows,
        grid_cols=max(0, len(grid.col_lines) - 1),
        table_bbox=table.bbox,
        grid_build=grid_build,
        reason=reason,
    )


def _draw_grid_row_overlay(
    img: Image.Image,
    table: Element,
    grid: GridRowSplitResult,
) -> Image.Image:
    """绘制 grid 行界（绿细线）、逐行非空数标注、稀疏→密集硬切线（红粗线）。"""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    x0, x1 = table.bbox[0], table.bbox[2]

    x0, y0, x1, y1 = table.bbox
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 100, 255), width=2)
    draw.text((x0 + 4, max(0, y0 - 16)), "table bbox", fill=(0, 100, 255))

    n_rows = len(grid.row_counts)
    for i in range(len(grid.row_lines_abs) - 1):
        y_top = grid.row_lines_abs[i]
        y_bot = grid.row_lines_abs[i + 1]
        if i % 20 == 0 or i < 3 or i >= n_rows - 3:
            draw.line([(x0, y_top), (x1 - 1, y_top)], fill=(0, 160, 0), width=1)
        if i < n_rows:
            cy = (y_top + y_bot) // 2
            cnt = grid.row_counts[i] if i < len(grid.row_counts) else 0
            draw.text((x0 + 4, max(0, cy - 6)), f"g{i} n={cnt}", fill=(0, 120, 0))

    for i, y in enumerate(grid.cut_lines_abs):
        y = max(0, min(h - 1, int(y)))
        draw.line([(0, y), (w - 1, y)], fill=(255, 0, 0), width=4)
        draw.text((8, max(0, y - 18)), f"grid cut {i:02d} y={y}", fill=(255, 0, 0))
    return out


def detect_ocr_sparse_to_dense_splits(
    table: Element,
    image: Image.Image,
) -> OcrRowSplitResult:
    """OCR 行检测：当 row i 元素数 < row i+1 时，在两行间中点切分。"""
    x0, y0, x1, y1 = table.bbox
    if x1 <= x0 or y1 <= y0:
        return OcrRowSplitResult([], [], [], [], reason="invalid_bbox")

    crop = image.crop((x0, y0, x1, y1))
    polys = _ppocr_polys(crop, device="cpu", window=4096, overlap=1024)
    if not polys:
        return OcrRowSplitResult([], [], [], [], reason="ppocr_failed")

    rects = [_poly_to_rect(p) for p in polys]
    rects = [r for r in rects if r[3] > r[1] and r[2] > r[0]]
    groups = _cluster_ocr_rects_into_rows(rects)
    if len(groups) < 2:
        return OcrRowSplitResult([], [len(g) for g in groups], [], groups, reason="too_few_rows")

    row_counts = [len(g) for g in groups]
    cut_lines_rel: list[int] = []
    split_pairs: list[tuple[int, int, int]] = []
    for i in range(len(groups) - 1):
        if row_counts[i] < row_counts[i + 1]:
            prev_bottom = max(r[3] for r in groups[i])
            curr_top = min(r[1] for r in groups[i + 1])
            cut_y = (prev_bottom + curr_top) // 2
            cut_lines_rel.append(cut_y)
            split_pairs.append((i, row_counts[i], row_counts[i + 1]))

    cut_lines_abs = sorted({y0 + c for c in cut_lines_rel})
    reason = f"rows={len(groups)} sparse_to_dense={len(cut_lines_abs)}"
    return OcrRowSplitResult(cut_lines_abs, row_counts, split_pairs, groups, reason=reason)


def _crop_segments_from_cuts(
    img: Image.Image,
    table: Element,
    cut_lines_abs: list[int],
    out_dir: Path,
) -> list[Path]:
    """按切分线硬切 crop，保存 segment_XX.jpg。"""
    x0, y0, x1, y1 = table.bbox
    boundaries = [y0, *sorted(cut_lines_abs), y1]
    segment_paths: list[Path] = []
    for idx in range(len(boundaries) - 1):
        seg_y0, seg_y1 = boundaries[idx], boundaries[idx + 1]
        if seg_y1 <= seg_y0:
            continue
        crop = img.crop((x0, seg_y0, x1, seg_y1))
        p_seg = out_dir / f"segment_{idx:02d}.jpg"
        crop.save(p_seg, quality=92)
        segment_paths.append(p_seg)
    return segment_paths


def _draw_ocr_row_overlay(
    img: Image.Image,
    table: Element,
    ocr: OcrRowSplitResult,
) -> Image.Image:
    """绘制 OCR 行组边界（细线）与稀疏→密集切分线（粗红线）。"""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    x0, y0, x1, y1 = table.bbox

    for i, grp in enumerate(ocr.row_groups):
        gy0 = min(r[1] for r in grp) + y0
        gy1 = max(r[3] for r in grp) + y0
        draw.line([(x0, gy0), (x1 - 1, gy0)], fill=(0, 180, 255), width=1)
        draw.line([(x0, gy1), (x1 - 1, gy1)], fill=(0, 180, 255), width=1)
        cx = x0 + 6
        cy = max(y0, (gy0 + gy1) // 2 - 8)
        draw.text((cx, cy), f"r{i} n={len(grp)}", fill=(0, 120, 200))

    for i, y in enumerate(ocr.cut_lines_abs):
        y = max(0, min(h - 1, int(y)))
        draw.line([(0, y), (w - 1, y)], fill=(255, 0, 0), width=4)
        draw.text((8, max(0, y - 18)), f"ocr cut {i:02d} y={y}", fill=(255, 0, 0))
    return out


def _full_table_element(img: Image.Image) -> Element:
    w, h = img.size
    return Element(
        kind="table",
        bbox=(0, 0, w, h),
        grid=GridSpec(rows=1, cols=1, row_lines=[0, h], col_lines=[0, w]),
    )


def _make_pipeline_ctx(img_path: Path) -> RunContext:
    """与 blank_greedy_map pipeline 一致的 RunContext。"""
    config = load_blank_greedy_config()
    log_root = resolve_log_root(config)
    return RunContext(
        config=config,
        file_id=img_path.stem,
        img_path=img_path,
        log_root=log_root,
    )


def resolve_log_root(config: dict) -> Path:
    p = config.get("paths", {}).get("log_root", "test/logs")
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _make_ctx(img_path: Path) -> RunContext:
    config = {
        "strategies": {"split": "folded_table_split", "merge": "table_html_2d_folded"},
        "params": {"split": dict(SPLIT_PARAMS), "merge": {"header_row_count": 1}},
        "tricks": {},
    }
    return RunContext(
        config=config,
        file_id=img_path.stem,
        img_path=img_path,
        log_root=ROOT / "test/logs",
    )


def _draw_cut_lines(img: Image.Image, cut_lines: list[int], label_prefix: str = "") -> Image.Image:
    """在全图上绘制水平切分线。"""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for i, y in enumerate(cut_lines):
        y = max(0, min(h - 1, int(y)))
        draw.line([(0, y), (w - 1, y)], fill=(255, 0, 0), width=4)
        draw.text((8, max(0, y - 18)), f"{label_prefix}cut {i:02d} y={y}", fill=(255, 0, 0))
    return out


def _draw_tile_bboxes(img: Image.Image, tiles: list, folded_only: bool = True) -> Image.Image:
    """在全图上绘制 tile 边界框。"""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    shown = []
    for tile in tiles:
        if folded_only and not tile.meta.get("folded_table"):
            continue
        shown.append(tile)
    for i, tile in enumerate(shown):
        x0, y0, x1, y1 = tile.bbox
        color = TILE_COLORS[i % len(TILE_COLORS)]
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=3)
        seg_idx = tile.meta.get("fold_segment_idx", "?")
        draw.text((x0 + 4, y0 + 4), f"tile{tile.tile_id} seg{seg_idx}", fill=color)
    return out


def visualize_one(img_path: Path, label: str) -> dict:
    """对单张图运行检测+切分并保存可视化产物。"""
    if not img_path.is_file():
        print(f"[跳过] {label}: 找不到图片 {img_path}")
        return {"label": label, "skipped": True}

    img = Image.open(img_path).convert("RGB")
    table = _full_table_element(img)
    ctx = _make_ctx(img_path)

    det = detect_folded_table(table, img, SPLIT_PARAMS)
    route = route_table_split_strategy(table, img, SPLIT_PARAMS)

    out_dir = OUT_ROOT / img_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1) 切分线 overlay
    segments_overlay = _draw_cut_lines(img, det.cut_lines_abs)
    p_segments_overlay = out_dir / "segments_overlay.jpg"
    segments_overlay.save(p_segments_overlay, quality=92)
    saved.append(p_segments_overlay)

    # 2) 硬切段 crop
    segment_paths: list[Path] = []
    if det.is_folded and det.cut_lines_abs:
        segments = _hard_segment_table(table, det.cut_lines_abs)
        for seg in segments:
            idx = int(seg.meta.get("fold_segment_idx", len(segment_paths)))
            x0, y0, x1, y1 = seg.bbox
            crop = img.crop((x0, y0, x1, y1))
            p_seg = out_dir / f"segment_{idx:02d}.jpg"
            crop.save(p_seg, quality=92)
            segment_paths.append(p_seg)
            saved.append(p_seg)
    else:
        p_seg = out_dir / "segment_00.jpg"
        img.save(p_seg, quality=92)
        segment_paths.append(p_seg)
        saved.append(p_seg)

    # 3) 完整 tile 切分 + overlay
    plan = split_folded_table(ctx, [table])
    fold_tiles = [t for t in plan.tiles if t.meta.get("folded_table")]
    tiles_overlay_path: Path | None = None
    if fold_tiles:
        tiles_overlay = _draw_tile_bboxes(img, plan.tiles, folded_only=True)
        tiles_overlay_path = out_dir / "tiles_overlay.jpg"
        tiles_overlay.save(tiles_overlay_path, quality=92)
        saved.append(tiles_overlay_path)

    # 控制台摘要（中文友好）
    print()
    print(f"=== [{label}] {img_path.name} ===")
    print(f"  折叠判定: {'是' if det.is_folded else '否'}  ({det.reason})")
    print(f"  切分线数量: {len(det.cut_lines_abs)}  →  硬切段数: {len(segment_paths)}")
    print(f"  路由策略: {route}")
    print(f"  折叠 tile 数: {len(fold_tiles)} / 总 tile 数: {len(plan.tiles)}")
    if det.cut_lines_abs:
        ys = ", ".join(str(y) for y in det.cut_lines_abs)
        print(f"  切分线 y 坐标: [{ys}]")
    print(f"  输出目录: {out_dir}")
    print("  已保存:")
    for p in saved:
        print(f"    - {p}")

    return {
        "label": label,
        "skipped": False,
        "det": det,
        "route": route,
        "segment_count": len(segment_paths),
        "fold_tile_count": len(fold_tiles),
        "total_tile_count": len(plan.tiles),
        "out_dir": out_dir,
        "saved": saved,
        "tiles_overlay": tiles_overlay_path,
    }


def visualize_grid_rowcount_one(img_path: Path, label: str) -> dict:
    """build_grid 行线 + 逐行 OCR 非空「稀疏→密集」切分，输出到 grid_rowcount/。"""
    if not img_path.is_file():
        print(f"[跳过] {label} grid: 找不到图片 {img_path}")
        return {"label": label, "skipped": True, "mode": "grid_rowcount"}

    img = Image.open(img_path).convert("RGB")
    ctx = _make_pipeline_ctx(img_path)
    structure_params = ctx.get_stage_params("structure") or STRUCTURE_PARAMS

    try:
        table, table_source = resolve_table_for_grid(img_path, ctx)
    except Exception as exc:
        print(f"[跳过] {label} grid: 无法解析 table ({exc})")
        return {"label": label, "skipped": True, "mode": "grid_rowcount", "error": str(exc)}

    grid_res = detect_grid_sparse_to_dense_splits(
        table, img, structure_params=structure_params
    )
    grid_res.table_source = table_source

    out_dir = OUT_ROOT / img_path.stem / GRID_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    segments_overlay = _draw_grid_row_overlay(img, table, grid_res)
    p_segments_overlay = out_dir / "segments_overlay.jpg"
    segments_overlay.save(p_segments_overlay, quality=92)
    saved.append(p_segments_overlay)

    if grid_res.cut_lines_abs:
        segment_paths = _crop_segments_from_cuts(img, table, grid_res.cut_lines_abs, out_dir)
    else:
        p_seg = out_dir / "segment_00.jpg"
        x0, y0, x1, y1 = table.bbox
        img.crop((x0, y0, x1, y1)).save(p_seg, quality=92)
        segment_paths = [p_seg]
    saved.extend(segment_paths)

    print()
    print(f"=== [{label}] grid 行非空 稀疏→密集 {img_path.name} ===")
    print(f"  table 来源: {table_source}")
    print(f"  table_bbox: {list(table.bbox)}")
    print(f"  grid 构建: {grid_res.grid_build}")
    print(f"  原因: {grid_res.reason}")
    print(f"  grid 逻辑行数: {grid_res.grid_rows}  列数: {grid_res.grid_cols}")
    print(f"  阈值: min_jump={GRID_ROWCOUNT_PARAMS['min_jump']} "
          f"min_dense={GRID_ROWCOUNT_PARAMS['min_dense']} "
          f"max_sparse={GRID_ROWCOUNT_PARAMS['max_sparse']}")
    print(f"  切分线数量: {len(grid_res.cut_lines_abs)}  →  硬切段数: {len(segment_paths)}")
    if grid_res.split_pairs:
        print("  触发切分的 grid 行对 (行i count_i → 行i+1 count_j，切线在 row_lines[i+1]):")
        for row_i, ci, cj in grid_res.split_pairs:
            cut_y = grid_res.row_lines_abs[row_i + 1] if row_i + 1 < len(grid_res.row_lines_abs) else "?"
            print(f"    grid row {row_i} ({ci}) → row {row_i + 1} ({cj})  cut_y={cut_y}")
    if grid_res.cut_lines_abs:
        ys = ", ".join(str(y) for y in grid_res.cut_lines_abs)
        print(f"  切分线 y 坐标: [{ys}]")
    print(f"  输出目录: {out_dir}")
    print("  已保存:")
    for p in saved:
        print(f"    - {p}")

    return {
        "label": label,
        "skipped": False,
        "mode": "grid_rowcount",
        "grid": grid_res,
        "table_source": table_source,
        "table_bbox": table.bbox,
        "segment_count": len(segment_paths),
        "out_dir": out_dir,
        "saved": saved,
    }


def visualize_ocr_rowcount_one(img_path: Path, label: str) -> dict:
    """OCR 稀疏→密集行切分可视化，输出到 {file_id}/ocr_rowcount/。"""
    if not img_path.is_file():
        print(f"[跳过] {label} OCR: 找不到图片 {img_path}")
        return {"label": label, "skipped": True, "mode": "ocr_rowcount"}

    img = Image.open(img_path).convert("RGB")
    table = _full_table_element(img)
    ocr = detect_ocr_sparse_to_dense_splits(table, img)

    out_dir = OUT_ROOT / img_path.stem / OCR_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    segments_overlay = _draw_ocr_row_overlay(img, table, ocr)
    p_segments_overlay = out_dir / "segments_overlay.jpg"
    segments_overlay.save(p_segments_overlay, quality=92)
    saved.append(p_segments_overlay)

    if ocr.cut_lines_abs:
        segment_paths = _crop_segments_from_cuts(img, table, ocr.cut_lines_abs, out_dir)
    else:
        p_seg = out_dir / "segment_00.jpg"
        x0, y0, x1, y1 = table.bbox
        img.crop((x0, y0, x1, y1)).save(p_seg, quality=92)
        segment_paths = [p_seg]
    saved.extend(segment_paths)

    print()
    print(f"=== [{label}] OCR 稀疏→密集 {img_path.name} ===")
    print(f"  原因: {ocr.reason}")
    print(f"  OCR 行数: {len(ocr.row_groups)}")
    if ocr.row_counts:
        counts_str = ", ".join(str(c) for c in ocr.row_counts)
        print(f"  每行元素数: [{counts_str}]")
    print(f"  切分线数量: {len(ocr.cut_lines_abs)}  →  硬切段数: {len(segment_paths)}")
    if ocr.split_pairs:
        for row_i, ci, cj in ocr.split_pairs:
            print(f"    row {row_i} ({ci}) → row {row_i + 1} ({cj})")
    if ocr.cut_lines_abs:
        ys = ", ".join(str(y) for y in ocr.cut_lines_abs)
        print(f"  切分线 y 坐标: [{ys}]")
    print(f"  输出目录: {out_dir}")
    print("  已保存:")
    for p in saved:
        print(f"    - {p}")

    return {
        "label": label,
        "skipped": False,
        "mode": "ocr_rowcount",
        "ocr": ocr,
        "segment_count": len(segment_paths),
        "out_dir": out_dir,
        "saved": saved,
    }


def main() -> None:
    print("折叠大表切分可视化")
    print(f"参数: {SPLIT_PARAMS}")
    print(f"grid 切分: blank_greedy_map.yaml + plan.json 优先={PREFER_PLAN_JSON}")
    print(f"输出根目录: {OUT_ROOT}")

    results = []
    ocr_results = []
    grid_results = []
    for path, label in [(FOLDED_IMAGE, "folded"), (SIMPLE_IMAGE, "simple")]:
        results.append(visualize_one(path, label))
        ocr_results.append(visualize_ocr_rowcount_one(path, label))
        grid_results.append(visualize_grid_rowcount_one(path, label))

    print()
    print("=" * 60)
    print("完成。重新运行:")
    print("  python test/visualize_folded_split.py")
    print()
    print("生成文件汇总 (valley 谷检测):")
    for r in results:
        if r.get("skipped"):
            continue
        print(f"  [{r['label']}] {r['out_dir']}/")
        for p in r["saved"]:
            print(f"    {p.name}")
    print()
    print("生成文件汇总 (OCR 自聚行 稀疏→密集):")
    for r in ocr_results:
        if r.get("skipped"):
            continue
        print(f"  [{r['label']}] {r['out_dir']}/")
        for p in r["saved"]:
            print(f"    {p.name}")
    print()
    print("生成文件汇总 (grid 行线 + OCR 非空 稀疏→密集) ← 推荐查看:")
    for r in grid_results:
        if r.get("skipped"):
            continue
        print(f"  [{r['label']}] {r['out_dir']}/")
        for p in r["saved"]:
            print(f"    {p.name}")


if __name__ == "__main__":
    main()
