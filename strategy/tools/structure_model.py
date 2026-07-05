"""模型驱动结构分析：PP-DocLayout-S + 表格 GridSpec。"""

from __future__ import annotations

from typing import Any

from ..core.base import Element
from ..core.context import RunContext
from ..core.registry import STRUCTURE
from .layout_scan import layout_label_to_kind, scan_layout
from .table_bbox_fallback import detect_table_fallback, detect_table_ink_bbox
from .table_grid import build_grid


def _conservative_expand_bbox(
    bbox: tuple[int, int, int, int],
    canvas_w: int,
    canvas_h: int,
    pad: int = 12,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(canvas_w, x1 + pad),
        min(canvas_h, y1 + pad),
    )


@STRUCTURE.register("hybrid_model")
def structure_hybrid_model(ctx: RunContext, elements: list[Element]) -> list[Element]:
    """PP-DocLayout-S 滑动窗口 → Element 列表；表格附加 GridSpec。"""
    params = ctx.get_stage_params("structure")
    model_dir = str(params.get("layout_model_dir", "/data/fsz/PP-DocLayout-S"))
    model_name = str(params.get("layout_model_name", "PP-DocLayout-S"))
    slanet_dir = str(params.get("slanet_model_dir", "/data/fsz/SLANet_plus"))
    slanet_name = str(params.get("slanet_model_name", "SLANet_plus"))
    device = str(params.get("device", "cpu"))
    pad = int(params.get("bbox_pad_px", 12))
    window_height = int(params.get("layout_window_height", 4096))
    window_overlap = int(params.get("layout_window_overlap", 1024))
    nms_iou = float(params.get("layout_nms_iou", 0.5))
    conf_threshold = float(params.get("layout_conf_threshold", 0.3))
    use_slanet = bool(params.get("use_slanet", True))
    table_fallback_enabled = bool(params.get("table_fallback_enabled", True))
    table_fallback_min_rows = int(params.get("table_fallback_min_grid_rows", 2))
    table_fallback_min_cols = int(params.get("table_fallback_min_grid_cols", 2))

    w, h = ctx.img.size
    layout_elems = scan_layout(
        ctx.img,
        model_dir=model_dir,
        model_name=model_name,
        device=device,
        window_height=window_height,
        overlap=window_overlap,
        nms_iou=nms_iou,
        conf_threshold=conf_threshold,
    )

    result: list[Element] = []
    for le in layout_elems:
        kind = layout_label_to_kind(le.label)
        bbox = _conservative_expand_bbox((le.x1, le.y1, le.x2, le.y2), w, h, pad)
        grid = None
        meta: dict[str, Any] = {
            "layout_label": le.label,
            "layout_score": le.score,
            "window_id": le.window_id,
        }

        if kind == "table":
            x0, y0, x1, y1 = bbox
            table_crop = ctx.img.crop((x0, y0, x1, y1))
            grid = build_grid(
                table_crop,
                bbox,
                slanet_dir=slanet_dir,
                slanet_name=slanet_name,
                device=device,
                use_slanet=use_slanet,
                structure_cfg=params,
            )
            meta["grid_source"] = "cv+slanet" if use_slanet else "cv"
            if grid and grid.borderless_slanet:
                meta["borderless_slanet"] = True

        result.append(
            Element(
                kind=kind,
                bbox=bbox,
                content="",
                confidence=le.score,
                grid=grid,
                meta=meta,
            )
        )

    is_table_pipeline = ctx.config.get("experiment", {}).get("name") == "table_pipeline"
    force_table_slanet = bool(params.get("force_table_slanet", False))

    if not any(e.kind == "table" for e in result):
        if is_table_pipeline or force_table_slanet:
            fb = detect_table_fallback(
                ctx.img,
                min_grid_rows=table_fallback_min_rows,
                min_grid_cols=table_fallback_min_cols,
                margin_pad=0,
            )
            if fb is not None:
                table_bbox = _conservative_expand_bbox(fb.table_bbox, w, h, pad)
                grid_source = "cv+slanet" if use_slanet else "cv"
                if fb.header_bbox is not None:
                    hx0, hy0, hx1, hy1 = _conservative_expand_bbox(fb.header_bbox, w, h, pad)
                    tx0, ty0, tx1, ty1 = table_bbox
                    table_bbox = (tx0, max(ty0, hy1), tx1, ty1)
                    result.append(
                        Element(
                            kind="text",
                            bbox=(hx0, hy0, hx1, hy1),
                            content="",
                            confidence=0.45,
                            meta={"source": "cv_fallback_header"},
                        )
                    )
            else:
                ink_bbox = detect_table_ink_bbox(ctx.img)
                if ink_bbox is not None:
                    table_bbox = _conservative_expand_bbox(ink_bbox, w, h, pad)
                else:
                    table_bbox = (0, 0, w, h)
                grid_source = "slanet_forced" if use_slanet else "cv"

            x0, y0, x1, y1 = table_bbox
            table_crop = ctx.img.crop((x0, y0, x1, y1))
            grid = build_grid(
                table_crop,
                table_bbox,
                slanet_dir=slanet_dir,
                slanet_name=slanet_name,
                device=device,
                use_slanet=use_slanet,
                structure_cfg=params,
            )
            result.append(
                Element(
                    kind="table",
                    bbox=table_bbox,
                    content="",
                    confidence=0.5,
                    grid=grid,
                    meta={
                        "grid_source": grid_source,
                        "layout_label": "table",
                        "fallback": True,
                        **({"borderless_slanet": True} if grid and grid.borderless_slanet else {}),
                    },
                )
            )
        elif table_fallback_enabled:
            fb = detect_table_fallback(
                ctx.img,
                min_grid_rows=table_fallback_min_rows,
                min_grid_cols=table_fallback_min_cols,
                margin_pad=0,
            )
            if fb is not None:
                table_bbox = _conservative_expand_bbox(fb.table_bbox, w, h, pad)
                if fb.header_bbox is not None:
                    hx0, hy0, hx1, hy1 = _conservative_expand_bbox(fb.header_bbox, w, h, pad)
                    tx0, ty0, tx1, ty1 = table_bbox
                    table_bbox = (tx0, max(ty0, hy1), tx1, ty1)
                    result.append(
                        Element(
                            kind="text",
                            bbox=(hx0, hy0, hx1, hy1),
                            content="",
                            confidence=0.45,
                            meta={"source": "cv_fallback_header"},
                        )
                    )
                x0, y0, x1, y1 = table_bbox
                table_crop = ctx.img.crop((x0, y0, x1, y1))
                grid = build_grid(
                    table_crop,
                    table_bbox,
                    slanet_dir=slanet_dir,
                    slanet_name=slanet_name,
                    device=device,
                    use_slanet=use_slanet,
                    structure_cfg=params,
                )
                result.append(
                    Element(
                        kind="table",
                        bbox=table_bbox,
                        content="",
                        confidence=0.5,
                        grid=grid,
                        meta={
                            "grid_source": "cv_fallback",
                            "layout_label": "table",
                            "fallback": True,
                            **({"borderless_slanet": True} if grid and grid.borderless_slanet else {}),
                        },
                    )
                )

    if not result:
        result.append(Element(kind="text", bbox=(0, 0, w, h), content="", confidence=0.3))

    return result
