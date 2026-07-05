"""单次实验运行的上下文对象。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image


@dataclass
class RunContext:
    """贯穿 pipeline 各阶段的共享上下文。"""

    config: dict[str, Any]
    file_id: str
    img_path: Path
    gt_path: Optional[Path] = None
    run_dir: Optional[Path] = None
    log_root: Path = field(default_factory=lambda: Path("test/logs"))
    stage: str = "all"
    _img: Optional[Image.Image] = field(default=None, repr=False)

    @property
    def img(self) -> Image.Image:
        """懒加载原始图像。"""
        if self._img is None:
            self._img = Image.open(self.img_path).convert("RGB")
        return self._img

    def set_img(self, img: Image.Image) -> None:
        """预处理阶段可替换图像引用。"""
        self._img = img

    def get_strategy_name(self, stage_key: str) -> str:
        return self.config.get("strategies", {}).get(stage_key, "default")

    def get_tricks(self, stage_key: str) -> list[str]:
        return list(self.config.get("tricks", {}).get(stage_key, []))

    def get_stage_params(self, stage_key: str) -> dict[str, Any]:
        return dict(self.config.get("params", {}).get(stage_key, {}))
