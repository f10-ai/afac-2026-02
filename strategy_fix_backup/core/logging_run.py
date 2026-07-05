"""实验运行目录创建与阶段日志持久化。"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml
from PIL import Image

from ..tools.api_client import VLMClient
from ..tools.table_merge_2d import _overlap_strip_bbox
from .base import ChunkPlan, Element, Tile

_run_counter = 0

# structure 策略名：使用 layout/table 模型时才会在 overlay 上绘制元素框
STRUCTURE_MODEL_STRATEGIES = frozenset({"hybrid_model"})

_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "text": (220, 20, 60),
    "table": (30, 144, 255),
    "figure": (34, 139, 34),
    "header": (255, 140, 0),
    "footer": (148, 0, 211),
    "unknown": (128, 128, 128),
}
_LAYOUT_LABEL_CN: dict[str, str] = {
    "text": "正文",
    "title": "标题",
    "doc_title": "文档标题",
    "paragraph_title": "段落标题",
    "header": "页眉",
    "footer": "页脚",
    "table": "表格",
    "figure": "图表",
    "image": "图表",
    "figure_title": "图题",
    "table_title": "表题",
    "figure_caption": "说明",
    "table_caption": "说明",
}
_KIND_CN: dict[str, str] = {
    "text": "正文",
    "table": "表格",
    "figure": "图表",
    "header": "页眉",
    "footer": "页脚",
    "unknown": "未知",
}
_OVERLAY_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
)
_GRID_LINE_COLOR = (200, 200, 0)
_overlay_font: Any = None


def _next_run_idx() -> int:
    global _run_counter
    _run_counter += 1
    return _run_counter


def make_run_dir(
    log_root: Path,
    stage: str,
    file_id: str,
    strategy: str,
    tricks: list[str],
) -> Path:
    """创建 run_{idx}__{strategy}__{tricks}__{timestamp} 目录。"""
    idx = _next_run_idx()
    trick_str = "+".join(tricks) if tricks else "none"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"run_{idx:04d}__{strategy}__{trick_str}__{ts}"
    run_dir = log_root / stage / file_id / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_config_snapshot(run_dir: Path, config: dict[str, Any]) -> Path:
    path = run_dir / "config_snapshot.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
    return path


def save_json(run_dir: Path, filename: str, data: dict[str, Any]) -> Path:
    path = run_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def save_plan(run_dir: Path, plan: ChunkPlan) -> Path:
    """保存切分计划 plan.json。"""
    payload = {
        "strategy": plan.strategy,
        "canvas_size": list(plan.canvas_size),
        "meta": plan.meta,
        "tiles": [
            {
                "tile_id": t.tile_id,
                "bbox": list(t.bbox),
                "image_path": t.image_path,
                "md_path": t.meta.get("md_path"),
                "elements": [
                    {
                        "kind": e.kind,
                        "bbox": list(e.bbox),
                        "content": e.content,
                        "confidence": e.confidence,
                        "grid": {"rows": e.grid.rows, "cols": e.grid.cols}
                        if e.grid
                        else None,
                    }
                    for e in t.elements
                ],
                "meta": t.meta,
            }
            for t in plan.tiles
        ],
    }
    return save_json(run_dir, "plan.json", payload)


def _crop_and_save(img: Image.Image, bbox: tuple[int, int, int, int], path: Path) -> None:
    x0, y0, x1, y1 = bbox
    crop = img.crop((x0, y0, x1, y1))
    path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(path)


def _structure_used_models(ctx: Any) -> bool:
    return ctx.get_strategy_name("structure") in STRUCTURE_MODEL_STRATEGIES


def _kind_color(kind: str) -> tuple[int, int, int]:
    return _KIND_COLORS.get(kind, _KIND_COLORS["unknown"])


def _element_overlay_label(elem: Element) -> str:
    key = str(elem.meta.get("layout_label", "")).lower() if elem.meta else ""
    if key in _LAYOUT_LABEL_CN:
        return _LAYOUT_LABEL_CN[key]
    return _KIND_CN.get(elem.kind, "未知")


def _get_overlay_font() -> Any:
    global _overlay_font
    if _overlay_font is not None:
        return _overlay_font
    from PIL import ImageFont

    for path in _OVERLAY_FONT_CANDIDATES:
        if Path(path).exists():
            _overlay_font = ImageFont.truetype(path, size=14)
            return _overlay_font
    _overlay_font = ImageFont.load_default()
    return _overlay_font


def _draw_element_label(
    draw: Any,
    x: int,
    y0: int,
    text: str,
    color: tuple[int, int, int],
) -> None:
    font = _get_overlay_font()
    text_bbox = draw.textbbox((x, y0), text, font=font)
    text_h = text_bbox[3] - text_bbox[1]
    text_y = max(0, y0 - text_h - 2)
    text_bbox = draw.textbbox((x, text_y), text, font=font)
    pad = 2
    draw.rectangle(
        [
            text_bbox[0] - pad,
            text_bbox[1] - pad,
            text_bbox[2] + pad,
            text_bbox[3] + pad,
        ],
        fill=(255, 255, 255),
    )
    draw.text((x, text_y), text, fill=color, font=font)


def _draw_tile_element_overlay(crop: Image.Image, tile: Tile) -> Image.Image:
    """在 tile 局部坐标系上绘制元素 bbox 与表格网格线。"""
    from PIL import ImageDraw

    annotated = crop.copy()
    draw = ImageDraw.Draw(annotated)
    tx0, ty0, _, _ = tile.bbox
    tw, th = annotated.size

    for elem in tile.elements:
        ex0, ey0, ex1, ey1 = elem.bbox
        lx0, ly0 = ex0 - tx0, ey0 - ty0
        lx1, ly1 = ex1 - tx0, ey1 - ty0
        color = _kind_color(elem.kind)
        draw.rectangle([lx0, ly0, lx1, ly1], outline=color, width=2)
        _draw_element_label(draw, lx0, ly0, _element_overlay_label(elem), color)
        _draw_grid_lines(draw, elem, tx0, ty0, tw, th)

    return annotated


def _draw_grid_lines(
    draw: Any,
    elem: Element,
    tile_x0: int,
    tile_y0: int,
    tile_w: int,
    tile_h: int,
) -> None:
    if not elem.grid:
        return
    for y in elem.grid.row_lines:
        ly = y - tile_y0
        if 0 <= ly < tile_h:
            draw.line([(0, ly), (tile_w - 1, ly)], fill=_GRID_LINE_COLOR, width=1)
    for x in elem.grid.col_lines:
        lx = x - tile_x0
        if 0 <= lx < tile_w:
            draw.line([(lx, 0), (lx, tile_h - 1)], fill=_GRID_LINE_COLOR, width=1)


def _tile_separator(left_id: int, right_id: int, width: int = 80) -> str:
    prefix = f"{left_id:03d}-{right_id:03d}"
    return prefix + "-" * max(0, width - len(prefix))


def _collect_table_tile_neighbor_pairs(plan: ChunkPlan) -> list[tuple[Tile, Tile]]:
    """Enumerate adjacent atomic_table tile pairs by tile_grid_pos."""
    table_tiles = [
        t
        for t in plan.tiles
        if t.meta.get("atomic_table") and t.meta.get("tile_grid_pos") is not None
    ]
    by_pos: dict[tuple[int, int], Tile] = {}
    for tile in table_tiles:
        pos = tile.meta.get("tile_grid_pos") or [0, 0]
        tx = int(pos[0]) if pos else 0
        ty = int(pos[1]) if len(pos) > 1 else 0
        by_pos[(tx, ty)] = tile

    pairs: list[tuple[Tile, Tile]] = []
    seen: set[tuple[int, int]] = set()
    for (tx, ty), tile in by_pos.items():
        for dx, dy in ((1, 0), (0, 1)):
            neighbor = by_pos.get((tx + dx, ty + dy))
            if neighbor is None:
                continue
            key = tuple(sorted((tile.tile_id, neighbor.tile_id)))
            if key in seen:
                continue
            seen.add(key)
            if tile.tile_id <= neighbor.tile_id:
                pairs.append((tile, neighbor))
            else:
                pairs.append((neighbor, tile))
    return pairs


def _combine_chunks_md(parts: list[str], tile_ids: list[int]) -> str:
    if not parts:
        return ""
    combined = [parts[0]]
    for idx in range(1, len(parts)):
        combined.append(_tile_separator(tile_ids[idx - 1], tile_ids[idx]))
        combined.append(parts[idx])
    return "\n\n".join(combined)


def log_split(
    run_dir: Path,
    ctx: Any,
    plan: ChunkPlan,
    metrics: dict[str, Any],
    overlay: bool = True,
) -> None:
    """保存 split 阶段产物：chunks 图像、md 占位、overlay、metrics。"""
    chunks_img = run_dir / "chunks_images"
    chunks_md = run_dir / "chunks_md"
    chunks_img.mkdir(exist_ok=True)
    chunks_md.mkdir(exist_ok=True)

    img = ctx.img
    vlm_cfg = ctx.config.get("vlm", {})
    use_vlm = vlm_cfg.get("enabled", False) and vlm_cfg.get("api_key")

    tile_rows: list[tuple[Tile, Path, Path]] = []
    for tile in plan.tiles:
        img_name = f"tile_{tile.tile_id:03d}.png"
        img_path = chunks_img / img_name
        _crop_and_save(img, tile.bbox, img_path)
        tile.image_path = str(img_path)

        md_path = chunks_md / f"tile_{tile.tile_id:03d}.md"
        tile.meta["md_path"] = str(md_path)
        tile_rows.append((tile, md_path, img_path))

    overlap_rows: list[tuple[tuple[int, int], Path, Path]] = []
    overlap_strips: list[dict[str, Any]] = []
    for tile_a, tile_b in _collect_table_tile_neighbor_pairs(plan):
        bbox = _overlap_strip_bbox(tile_a, tile_b)
        if bbox is None:
            continue
        min_id = min(tile_a.tile_id, tile_b.tile_id)
        max_id = max(tile_a.tile_id, tile_b.tile_id)
        img_path = chunks_img / f"overlap_{min_id:03d}_{max_id:03d}.png"
        _crop_and_save(img, bbox, img_path)
        md_path = chunks_md / f"overlap_{min_id:03d}_{max_id:03d}.md"
        overlap_rows.append(((min_id, max_id), md_path, img_path))
        overlap_strips.append(
            {
                "tile_ids": [min_id, max_id],
                "md_path": str(md_path),
                "image_path": str(img_path),
            }
        )
    if overlap_strips:
        plan.meta["overlap_strips"] = overlap_strips

    vlm_texts: dict[int, str] = {}
    overlap_texts: dict[tuple[int, int], str] = {}
    if use_vlm:
        client = VLMClient(
            api_url=vlm_cfg.get("url"),
            user_id=vlm_cfg.get("user_id"),
            api_key=vlm_cfg.get("api_key"),
            max_workers=vlm_cfg.get("max_workers", 2),
            cache_dir=run_dir / ".cache/vlm",
        )
        batch_items = [
            (f"tile_{tile.tile_id:03d}.png", img_path)
            for tile, _, img_path in tile_rows
        ]
        batch_items.extend(
            (f"overlap_{min_id:03d}_{max_id:03d}.png", img_path)
            for (min_id, max_id), _, img_path in overlap_rows
        )
        texts = client.batch_parse(batch_items)
        n_tiles = len(tile_rows)
        for (tile, _, _), text in zip(tile_rows, texts[:n_tiles]):
            vlm_texts[tile.tile_id] = text
        for ((min_id, max_id), _, _), text in zip(overlap_rows, texts[n_tiles:]):
            overlap_texts[(min_id, max_id)] = text

    md_parts: list[str] = []
    for tile, md_path, _ in tile_rows:
        if use_vlm:
            md_content = vlm_texts[tile.tile_id]
        else:
            md_content = f"<!-- tile {tile.tile_id}: VLM disabled -->"
        md_path.write_text(md_content, encoding="utf-8")
        md_parts.append(md_content)

    for (min_id, max_id), md_path, _ in overlap_rows:
        if use_vlm:
            md_content = overlap_texts.get((min_id, max_id), "")
        else:
            md_content = f"<!-- overlap {min_id}-{max_id}: VLM disabled -->"
        md_path.write_text(md_content, encoding="utf-8")

    run_cfg = ctx.config.get("run", {})
    save_overlay = run_cfg.get("save_overlay", overlay)
    save_element_overlay = run_cfg.get("save_element_overlay", True)
    draw_elements = _structure_used_models(ctx) and save_element_overlay

    if save_overlay:
        _save_split_overlays(run_dir, img, plan, tile_rows, draw_elements)

    save_plan(run_dir, plan)
    save_json(run_dir, "metrics.json", metrics)

    tile_ids = [tile.tile_id for tile, _, _ in tile_rows]
    (run_dir / "chunks_combined.md").write_text(
        _combine_chunks_md(md_parts, tile_ids), encoding="utf-8"
    )


def _save_split_overlays(
    run_dir: Path,
    img: Image.Image,
    plan: ChunkPlan,
    tile_rows: list[tuple[Tile, Path, Path]],
    draw_elements: bool,
) -> None:
    """保存 split overlay：全画布 tile 预览 +（模型结构时）带元素框的 tile 副本。"""
    from PIL import ImageDraw

    overlay_dir = run_dir / "overlay"
    overlay_dir.mkdir(exist_ok=True)

    if draw_elements:
        overlay_img_dir = overlay_dir / "chunks_images"
        overlay_img_dir.mkdir(exist_ok=True)
        for tile, _, _ in tile_rows:
            x0, y0, x1, y1 = tile.bbox
            crop = img.crop((x0, y0, x1, y1))
            annotated = _draw_tile_element_overlay(crop, tile)
            annotated.save(overlay_img_dir / f"tile_{tile.tile_id:03d}.png")

    w, h = plan.canvas_size
    canvas = Image.new("RGB", (min(w, 2000), min(h, 2000)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    scale_x = canvas.width / max(w, 1)
    scale_y = canvas.height / max(h, 1)
    tile_colors = [(255, 0, 0), (0, 128, 255), (0, 180, 0), (255, 128, 0)]
    for i, tile in enumerate(plan.tiles):
        x0, y0, x1, y1 = tile.bbox
        draw.rectangle(
            [
                x0 * scale_x,
                y0 * scale_y,
                x1 * scale_x,
                y1 * scale_y,
            ],
            outline=tile_colors[i % len(tile_colors)],
            width=2,
        )
        if draw_elements:
            tx0, ty0 = tile.bbox[:2]
            for elem in tile.elements:
                ex0, ey0, ex1, ey1 = elem.bbox
                draw.rectangle(
                    [
                        ex0 * scale_x,
                        ey0 * scale_y,
                        ex1 * scale_x,
                        ey1 * scale_y,
                    ],
                    outline=_kind_color(elem.kind),
                    width=1,
                )
                if elem.grid:
                    for y in elem.grid.row_lines:
                        draw.line(
                            [
                                (tx0 * scale_x, y * scale_y),
                                ((tile.bbox[2]) * scale_x, y * scale_y),
                            ],
                            fill=_GRID_LINE_COLOR,
                            width=1,
                        )
                    for x in elem.grid.col_lines:
                        draw.line(
                            [
                                (x * scale_x, ty0 * scale_y),
                                (x * scale_x, (tile.bbox[3]) * scale_y),
                            ],
                            fill=_GRID_LINE_COLOR,
                            width=1,
                        )
    canvas.save(overlay_dir / "tiles_overlay.png")


def log_merge(
    run_dir: Path,
    steps: list[dict[str, Any]],
    result_md: str,
    metrics: dict[str, Any],
) -> None:
    """保存 merge 阶段中间步骤与最终结果。"""
    steps_dir = run_dir / "steps"
    steps_dir.mkdir(exist_ok=True)
    for i, step in enumerate(steps):
        name = step.get("name", f"step_{i}")
        content = step.get("content", "")
        (steps_dir / f"{i:02d}_{name}.md").write_text(content, encoding="utf-8")

    (run_dir / "result.md").write_text(result_md, encoding="utf-8")
    save_json(run_dir, "metrics.json", metrics)


def find_latest_split_run(log_root: Path, file_id: str) -> Path | None:
    """Return the most recent logged split run dir for *file_id*, if any."""
    split_root = log_root / "split" / file_id
    if not split_root.is_dir():
        return None
    candidates = [
        p
        for p in split_root.iterdir()
        if p.is_dir() and (p / "plan.json").is_file() and (p / "chunks_md").is_dir()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def attach_split_artifacts(plan: ChunkPlan, split_run_dir: Path) -> ChunkPlan:
    """Attach ``md_path`` / ``image_path`` from a logged split run onto *plan* tiles."""
    payload = json.loads((split_run_dir / "plan.json").read_text(encoding="utf-8"))
    md_by_id: dict[int, str] = {}
    img_by_id: dict[int, str] = {}
    for tile_row in payload.get("tiles", []):
        tile_id = int(tile_row["tile_id"])
        md_path = tile_row.get("md_path") or (tile_row.get("meta") or {}).get("md_path")
        if md_path:
            md_by_id[tile_id] = md_path
        image_path = tile_row.get("image_path")
        if image_path:
            img_by_id[tile_id] = image_path

    meta = payload.get("meta") or {}
    overlap_strips = meta.get("overlap_strips")
    if overlap_strips:
        plan.meta["overlap_strips"] = overlap_strips

    for tile in plan.tiles:
        if tile.tile_id in md_by_id:
            tile.meta["md_path"] = md_by_id[tile.tile_id]
        if tile.tile_id in img_by_id:
            tile.image_path = img_by_id[tile.tile_id]
    return plan


def copy_input_artifacts(run_dir: Path, img_path: Path, gt_path: Optional[Path] = None) -> None:
    """复制输入图像与 GT 到 run 目录便于复现。"""
    inputs = run_dir / "inputs"
    inputs.mkdir(exist_ok=True)
    if img_path.exists():
        shutil.copy2(img_path, inputs / img_path.name)
    if gt_path and gt_path.exists():
        shutil.copy2(gt_path, inputs / gt_path.name)
