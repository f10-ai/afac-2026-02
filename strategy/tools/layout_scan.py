"""PP-DocLayout-S 滑动窗口版面扫描。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

_LAYOUT_DETECTOR: Any | None = None
_LAYOUT_DETECTOR_DIR: str | None = None

DEFAULT_MODEL_DIR = "/data/fsz/PP-DocLayout-S"
DEFAULT_MODEL_NAME = "PP-DocLayout-S"
DEFAULT_WINDOW_HEIGHT = 4096
DEFAULT_WINDOW_OVERLAP = 1024
DEFAULT_NMS_IOU = 0.5
DEFAULT_CONF_THRESHOLD = 0.3

_LABEL_TO_KIND = {
    "table": "table",
    "text": "text",
    "figure": "figure",
    "image": "figure",
    "header": "header",
    "footer": "footer",
    "title": "header",
    "paragraph_title": "header",
    "doc_title": "header",
    "figure_title": "text",
    "table_title": "text",
    "table_caption": "text",
    "figure_caption": "text",
}


@dataclass
class LayoutElement:
    """滑动窗口检测框（全局坐标）。"""

    label: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int
    window_id: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def iou(self, other: "LayoutElement") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


def _get_layout_detector(model_dir: str, model_name: str, device: str = "cpu") -> Any:
    """Lazy singleton for PP-DocLayout-S。"""
    global _LAYOUT_DETECTOR, _LAYOUT_DETECTOR_DIR
    if _LAYOUT_DETECTOR is None or _LAYOUT_DETECTOR_DIR != model_dir:
        from paddleocr import LayoutDetection

        _LAYOUT_DETECTOR = LayoutDetection(
            model_name=model_name,
            model_dir=model_dir,
            device=device,
        )
        _LAYOUT_DETECTOR_DIR = model_dir
    return _LAYOUT_DETECTOR


def _parse_detection_result(raw: Any, offset_y: int, window_id: int) -> list[LayoutElement]:
    elements: list[LayoutElement] = []
    if raw is None:
        return elements
    batches = raw if isinstance(raw, list) else [raw]
    for batch in batches:
        if not isinstance(batch, dict):
            continue
        boxes = batch.get("boxes") or batch.get("layout_boxes") or []
        for box in boxes:
            if not isinstance(box, dict):
                continue
            label = str(box.get("label") or box.get("category") or "text")
            score = float(box.get("score") or box.get("confidence") or 0.0)
            coord = box.get("coordinate") or box.get("bbox") or box.get("box")
            if coord is None or len(coord) < 4:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in coord[:4]]
            elements.append(
                LayoutElement(
                    label=label.lower(),
                    score=score,
                    x1=x1,
                    y1=y1 + offset_y,
                    x2=x2,
                    y2=y2 + offset_y,
                    window_id=window_id,
                )
            )
    return elements


def global_nms_and_sort(
    elements: list[LayoutElement],
    iou_threshold: float = DEFAULT_NMS_IOU,
    score_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> list[LayoutElement]:
    """跨窗口 NMS + 纵向拼接大元素。"""
    filtered = [e for e in elements if e.score >= score_threshold]
    filtered.sort(key=lambda e: (-e.score, e.y1, e.x1))

    kept: list[LayoutElement] = []
    for elem in filtered:
        if any(elem.iou(k) >= iou_threshold and elem.label == k.label for k in kept):
            continue
        kept.append(elem)

    kept.sort(key=lambda e: (e.y1, e.x1))
    return _stitch_vertical_fragments(kept)


def _stitch_vertical_fragments(
    elements: list[LayoutElement],
    y_gap: int = 24,
    x_overlap_ratio: float = 0.6,
) -> list[LayoutElement]:
    """合并纵向相邻的同标签碎片（大段落/表格）。"""
    if not elements:
        return []
    merged: list[LayoutElement] = []
    for elem in elements:
        if not merged:
            merged.append(elem)
            continue
        prev = merged[-1]
        if elem.label != prev.label:
            merged.append(elem)
            continue
        x_overlap = max(0, min(prev.x2, elem.x2) - max(prev.x1, elem.x1))
        min_w = max(1, min(prev.x2 - prev.x1, elem.x2 - elem.x1))
        y_close = elem.y1 - prev.y2 <= y_gap
        if y_close and x_overlap / min_w >= x_overlap_ratio:
            merged[-1] = LayoutElement(
                label=prev.label,
                score=max(prev.score, elem.score),
                x1=min(prev.x1, elem.x1),
                y1=prev.y1,
                x2=max(prev.x2, elem.x2),
                y2=max(prev.y2, elem.y2),
                window_id=prev.window_id,
                meta={**prev.meta, "stitched": True},
            )
        else:
            merged.append(elem)
    return merged


def scan_layout(
    img: Image.Image,
    *,
    model_dir: str = DEFAULT_MODEL_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cpu",
    window_height: int = DEFAULT_WINDOW_HEIGHT,
    overlap: int = DEFAULT_WINDOW_OVERLAP,
    nms_iou: float = DEFAULT_NMS_IOU,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> list[LayoutElement]:
    """滑动窗口 PP-DocLayout-S 扫描。"""
    w, h = img.size
    detector = _get_layout_detector(model_dir, model_name, device)

    if h <= window_height:
        arr = np.asarray(img.convert("RGB"))
        raw = detector.predict(arr)
        return global_nms_and_sort(
            _parse_detection_result(raw, offset_y=0, window_id=0),
            nms_iou,
            conf_threshold,
        )

    stride = max(1, window_height - overlap)
    all_elements: list[LayoutElement] = []
    window_id = 0
    y = 0
    while y < h:
        y_end = min(y + window_height, h)
        crop = img.crop((0, y, w, y_end))
        arr = np.asarray(crop.convert("RGB"))
        raw = detector.predict(arr)
        all_elements.extend(_parse_detection_result(raw, offset_y=y, window_id=window_id))
        window_id += 1
        if y_end >= h:
            break
        y += stride

    return global_nms_and_sort(all_elements, nms_iou, conf_threshold)


def layout_label_to_kind(label: str) -> str:
    return _LABEL_TO_KIND.get(label.lower(), "text")
