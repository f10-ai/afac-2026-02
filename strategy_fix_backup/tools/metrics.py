"""评估指标：NED、TEDS、切分/合并指标。"""

from __future__ import annotations

from typing import Any, Optional

from tqdm import tqdm

from ..core.base import ChunkPlan
from ..core.context import RunContext


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    row_iter: range | tqdm = range(len(a))
    if len(a) > 10000:
        row_iter = tqdm(row_iter, total=len(a), desc="NED levenshtein", leave=False, unit="char")
    for idx in row_iter:
        i = idx + 1
        ca = a[idx]
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def ned(pred: str, ref: str) -> float:
    """Normalized Edit Distance (0=完全相同, 1=完全不同)。"""
    if not ref and not pred:
        return 0.0
    dist = _levenshtein(pred, ref)
    return dist / max(len(ref), len(pred), 1)


def _parse_md_table(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for ln in text.splitlines():
        if "|" in ln and not ln.strip().startswith("<!--"):
            if set(ln.replace("|", "").strip()) <= set("-:"):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            rows.append(cells)
    return rows


def table_teds(pred: str, ref: str) -> float:
    """简化版 TEDS：基于网格 cell 匹配的 F1（0~1，越高越好）。"""
    pred_rows = _parse_md_table(pred)
    ref_rows = _parse_md_table(ref)
    if not ref_rows:
        return 1.0 if not pred_rows else 0.0
    pred_flat = [c for row in pred_rows for c in row]
    ref_flat = [c for row in ref_rows for c in row]
    if not ref_flat:
        return 1.0
    # 贪心匹配
    matched = sum(1 for i, c in enumerate(ref_flat) if i < len(pred_flat) and pred_flat[i] == c)
    precision = matched / max(len(pred_flat), 1)
    recall = matched / len(ref_flat)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_split_metrics(ctx: RunContext, plan: ChunkPlan) -> dict[str, Any]:
    """切分阶段指标。"""
    w, h = plan.canvas_size
    areas = [(t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]) for t in plan.tiles]
    heights = [t.bbox[3] - t.bbox[1] for t in plan.tiles]
    widths = [t.bbox[2] - t.bbox[0] for t in plan.tiles]
    total_area = sum(areas) or 1
    return {
        "num_tiles": len(plan.tiles),
        "canvas_w": w,
        "canvas_h": h,
        "coverage_ratio": total_area / (w * h),
        "avg_tile_area": total_area / len(plan.tiles) if plan.tiles else 0,
        "min_tile_h": min(heights) if heights else 0,
        "max_tile_h": max(heights) if heights else 0,
        "avg_tile_h": sum(heights) / len(heights) if heights else 0,
        "min_tile_w": min(widths) if widths else 0,
        "max_tile_w": max(widths) if widths else 0,
        "num_table_tiles": sum(1 for t in plan.tiles if any(e.kind == "table" for e in t.elements)),
        "strategy": plan.strategy,
    }


def compute_merge_metrics(ctx: RunContext, merged: str) -> dict[str, Any]:
    """合并阶段指标（若有 GT 则计算 NED/TEDS）。"""
    metrics: dict[str, Any] = {
        "char_count": len(merged),
        "line_count": len(merged.splitlines()),
    }
    if ctx.gt_path and ctx.gt_path.exists():
        gt = ctx.gt_path.read_text(encoding="utf-8")
        metrics["ned"] = ned(merged, gt)
        metrics["table_teds"] = table_teds(merged, gt)
    return metrics
