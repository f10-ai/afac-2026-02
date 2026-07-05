"""Trick 钩子：在各阶段 pre/post 对值进行变换。"""

from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING

from .registry import TRICK

if TYPE_CHECKING:
    from .context import RunContext

When = Literal["pre", "post"]


def register_trick(stage: str, when: When, name: str):
    """注册 trick，key 格式: {stage}__{when}__{name}。"""

    key = f"{stage}__{when}__{name}"

    def decorator(fn):
        @TRICK.register(key)
        def wrapper(value: Any, ctx: "RunContext", params: dict | None = None) -> Any:
            return fn(value, ctx, params or {})

        wrapper.__trick_meta__ = {"stage": stage, "when": when, "name": name}
        return wrapper

    return decorator


def apply_tricks(
    stage: str,
    when: When,
    value: Any,
    ctx: "RunContext",
    trick_names: list[str] | None = None,
) -> Any:
    """按顺序应用指定 trick 列表。"""
    names = trick_names or ctx.get_tricks(stage)
    result = value
    for name in names:
        key = f"{stage}__{when}__{name}"
        if key not in TRICK:
            continue
        fn = TRICK.get(key)
        params = ctx.get_stage_params(stage)
        result = fn(result, ctx, params)
    return result
