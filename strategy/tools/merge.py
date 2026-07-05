"""合并策略：sequential baseline 与 anchor_2d 表格骨架。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..core.base import ChunkPlan, Element, Tile
from ..core.context import RunContext
from ..core.registry import MERGE
from ..core.trick import register_trick
from .api_client import VLMClient


def _tile_sort_key(tile: Tile) -> tuple[int, int]:
    x0, y0, _, _ = tile.bbox
    return (y0, x0)


def _read_tile_md(tile: Tile) -> str | None:
    """读取 tile 对应的 VLM markdown；优先 meta.md_path，否则由 image_path 推断。"""
    candidates: list[Path] = []
    if tile.meta.get("md_path"):
        candidates.append(Path(tile.meta["md_path"]))
    if tile.image_path:
        img_path = Path(tile.image_path)
        candidates.append(
            img_path.parent.parent / "chunks_md" / f"{img_path.stem}.md"
        )
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return None


def _element_to_md(elem: Element, tile_id: int) -> str:
    kind = elem.kind
    if kind == "table":
        rows = elem.grid.rows if elem.grid else 2
        cols = elem.grid.cols if elem.grid else 2
        header = "| " + " | ".join([f"列{i+1}" for i in range(cols)]) + " |"
        sep = "| " + " | ".join(["---"] * cols) + " |"
        body = "\n".join(
            "| " + " | ".join([f"R{r+1}C{c+1}" for c in range(cols)]) + " |"
            for r in range(rows)
        )
        return f"<!-- table tile={tile_id} -->\n{header}\n{sep}\n{body}"
    if kind == "figure":
        return f"![figure](tile_{tile_id:03d}.png)"
    return elem.content or f"<!-- {kind} tile={tile_id} -->"


@MERGE.register("sequential")
def merge_sequential(ctx: RunContext, plan: ChunkPlan) -> str:
    """按阅读顺序拼接各 tile 文本（VLM 或占位）。"""
    vlm_cfg = ctx.config.get("vlm", {})
    client = VLMClient(
        api_url=vlm_cfg.get("url"),
        user_id=vlm_cfg.get("user_id"),
        api_key=vlm_cfg.get("api_key"),
        max_workers=vlm_cfg.get("max_workers", 2),
    )
    use_vlm = vlm_cfg.get("enabled", False)

    parts: list[str] = []
    tiles = sorted(plan.tiles, key=_tile_sort_key)
    with tqdm(total=len(tiles), desc="Merge tiles", unit="tile") as pbar:
        for tile in tiles:
            text = _read_tile_md(tile)
            if text is None:
                if use_vlm and client.api_key:
                    x0, y0, x1, y1 = tile.bbox
                    crop = ctx.img.crop((x0, y0, x1, y1))
                    file_name = f"tile_{tile.tile_id:03d}.png"
                    text = client.parse_image(crop, file_name)
                elif tile.elements:
                    text = "\n\n".join(
                        _element_to_md(e, tile.tile_id) for e in tile.elements
                    )
                else:
                    text = f"<!-- tile {tile.tile_id} bbox={tile.bbox} -->"

            parts.append(text)
            pbar.set_postfix(tile_id=tile.tile_id)
            pbar.update(1)

    return "\n\n".join(parts)


@MERGE.register("anchor_2d")
def merge_anchor_2d(ctx: RunContext, plan: ChunkPlan) -> str:
    """表格 2D anchor 合并骨架：表格用 grid anchor，其余 sequential。"""
    table_tiles = [t for t in plan.tiles if any(e.kind == "table" for e in t.elements)]
    text_tiles = [t for t in plan.tiles if t not in table_tiles]

    sections: list[str] = ["# 文档合并 (anchor_2d)\n"]

    for tile in sorted(text_tiles, key=_tile_sort_key):
        content = merge_sequential(ctx, ChunkPlan(tiles=[tile], canvas_size=plan.canvas_size))
        sections.append(content)

    if table_tiles:
        sections.append("\n## 表格区域 (2D anchors)\n")
        for tile in sorted(table_tiles, key=_tile_sort_key):
            for elem in tile.elements:
                if elem.kind == "table" and elem.grid:
                    rows, cols = elem.grid.rows, elem.grid.cols
                    grid_md = []
                    for r in range(rows):
                        row_cells = [f"anchor_r{r}c{c}" for c in range(cols)]
                        grid_md.append("| " + " | ".join(row_cells) + " |")
                    sections.append("\n".join(grid_md))

    return "\n\n".join(sections)


@register_trick("merge", "pre", "dedupe_overlap")
def trick_dedupe_overlap(plan: ChunkPlan, ctx: RunContext, params: dict) -> ChunkPlan:
    """占位：去重重叠 tile。"""
    return plan


@register_trick("merge", "post", "strip_comments")
def trick_strip_comments(text: str, ctx: RunContext, params: dict) -> str:
    """移除 HTML 注释行。"""
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("<!--")]
    return "\n".join(lines)


@register_trick("merge", "post", "normalize_whitespace")
def trick_normalize_whitespace(text: str, ctx: RunContext, params: dict) -> str:
    """压缩多余空行。"""
    import re
    return re.sub(r"\n{3,}", "\n\n", text.strip())
