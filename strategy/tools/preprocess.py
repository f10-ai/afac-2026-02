"""图像预处理策略与 trick。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ..core.context import RunContext
from ..core.registry import PREPROCESS
from ..core.trick import register_trick


@PREPROCESS.register("default")
def preprocess_default(ctx: RunContext, value: Any) -> RunContext:
    """默认预处理：确保 RGB PNG 就绪。"""
    img = ctx.img.copy()
    ctx.set_img(img)
    return ctx


@register_trick("preprocess", "pre", "crop_margin")
def trick_crop_margin(value: Any, ctx: RunContext, params: dict) -> Any:
    """裁剪边缘空白。"""
    margin = int(params.get("crop_margin_px", 8))
    img = ctx.img
    arr = np.array(img)
    if arr.ndim == 3:
        mask = arr.max(axis=2) < 250
    else:
        mask = arr < 250
    ys, xs = np.where(~mask)
    if len(xs) == 0:
        return value
    x0, x1 = max(0, xs.min() - margin), min(img.width, xs.max() + margin)
    y0, y1 = max(0, ys.min() - margin), min(img.height, ys.max() + margin)
    ctx.set_img(img.crop((x0, y0, x1, y1)))
    return value


@register_trick("preprocess", "pre", "deskew")
def trick_deskew(value: Any, ctx: RunContext, params: dict) -> Any:
    """简单 deskew：基于投影估计小角度旋转。"""
    max_angle = float(params.get("deskew_max_deg", 2.0))
    img = ctx.img.convert("L")
    arr = np.array(img)
    best_angle, best_score = 0.0, -1.0
    for angle in np.linspace(-max_angle, max_angle, 9):
        rotated = img.rotate(angle, expand=True, fillcolor=255)
        proj = np.array(rotated).sum(axis=1)
        score = float(proj.std())
        if score > best_score:
            best_score, best_angle = score, angle
    if abs(best_angle) > 0.1:
        ctx.set_img(ctx.img.rotate(best_angle, expand=True, fillcolor=(255, 255, 255)))
    return value


@register_trick("preprocess", "post", "to_png")
def trick_to_png(value: RunContext, ctx: RunContext, params: dict) -> RunContext:
    """强制转为 RGB（等价 PNG 通道）。"""
    ctx.set_img(ctx.img.convert("RGB"))
    return value
