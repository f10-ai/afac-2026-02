"""FinixDoc 策略框架核心模块。"""

from .registry import (
    PREPROCESS,
    STRUCTURE,
    SPLIT,
    MERGE,
    FORMAT,
    TRICK,
    Registry,
)
from .base import GridSpec, Element, Tile, ChunkPlan
from .context import RunContext
from .pipeline import run_stage, run_pipeline

__all__ = [
    "PREPROCESS",
    "STRUCTURE",
    "SPLIT",
    "MERGE",
    "FORMAT",
    "TRICK",
    "Registry",
    "GridSpec",
    "Element",
    "Tile",
    "ChunkPlan",
    "RunContext",
    "run_stage",
    "run_pipeline",
]
