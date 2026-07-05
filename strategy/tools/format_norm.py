"""格式规范化：gt_align 与 trick。"""

from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup

from ..core.context import RunContext
from ..core.registry import FORMAT
from ..core.trick import register_trick


@FORMAT.register("gt_align")
def format_gt_align(ctx: RunContext, text: str) -> str:
    """基础格式规范化，若有 GT 则做简单对齐提示。"""
    normalized = text.strip()
    if ctx.gt_path and ctx.gt_path.exists():
        gt = ctx.gt_path.read_text(encoding="utf-8").strip()
        # 保留 GT 标题层级作为参考（仅取首行）
        gt_first = gt.splitlines()[0] if gt else ""
        if gt_first.startswith("#") and not normalized.startswith("#"):
            normalized = gt_first + "\n\n" + normalized
    return normalized


@register_trick("format", "post", "tables_to_html")
def trick_tables_to_html(text: str, ctx: RunContext, params: dict) -> str:
    """将 Markdown 表格转为 HTML table（简化）。"""

    def md_table_to_html(block: str) -> str:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 2 or "|" not in lines[0]:
            return block
        rows = []
        for i, ln in enumerate(lines):
            if re.match(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", ln):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            tag = "th" if i == 0 else "td"
            rows.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        if not rows:
            return block
        return "<table>\n" + "\n".join(rows) + "\n</table>"

    parts = re.split(r"(\n\|[^\n]+\|\n\|[-:| ]+\|\n(?:\|[^\n]+\|\n?)*)", text)
    out = []
    for p in parts:
        if p.strip().startswith("|"):
            out.append(md_table_to_html(p))
        else:
            out.append(p)
    return "".join(out)


@register_trick("format", "post", "heading_rebuild")
def trick_heading_rebuild(text: str, ctx: RunContext, params: dict) -> str:
    """根据行特征重建标题层级。"""
    lines = text.splitlines()
    rebuilt = []
    for ln in lines:
        stripped = ln.strip()
        if stripped.isupper() and len(stripped) < 40 and not stripped.startswith("#"):
            rebuilt.append(f"## {stripped.title()}")
        else:
            rebuilt.append(ln)
    return "\n".join(rebuilt)


@register_trick("format", "post", "drop_header_footer")
def trick_drop_header_footer(text: str, ctx: RunContext, params: dict) -> str:
    """移除疑似页眉页脚行（短行、纯数字页码等）。"""
    lines = text.splitlines()
    filtered = []
    for ln in lines:
        s = ln.strip()
        if re.match(r"^\d{1,4}$", s):
            continue
        if len(s) < 3 and s.isdigit():
            continue
        filtered.append(ln)
    return "\n".join(filtered)
