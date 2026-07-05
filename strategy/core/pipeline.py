"""Pipeline 编排：按配置依次执行各阶段。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

from .context import RunContext
from .logging_run import (
    attach_split_artifacts,
    copy_input_artifacts,
    find_latest_split_run,
    log_merge,
    log_split,
    make_run_dir,
    save_config_snapshot,
)
from .registry import FORMAT, MERGE, PREPROCESS, SPLIT, STRUCTURE
from .trick import apply_tricks
from ..tools.metrics import compute_merge_metrics, compute_split_metrics

# 导入 tools 以触发注册
from .. import tools  # noqa: F401


def run_stage(ctx: RunContext, stage_name: str) -> Any:
    """执行单个阶段并返回阶段产物。"""
    if stage_name == "preprocess":
        fn = PREPROCESS.get(ctx.get_strategy_name("preprocess"))
        value = apply_tricks("preprocess", "pre", ctx, ctx, ctx.get_tricks("preprocess"))
        ctx = fn(ctx, value)
        ctx = apply_tricks("preprocess", "post", ctx, ctx, ctx.get_tricks("preprocess"))
        return ctx

    if stage_name == "structure":
        fn = STRUCTURE.get(ctx.get_strategy_name("structure"))
        elements = apply_tricks("structure", "pre", [], ctx, ctx.get_tricks("structure"))
        elements = fn(ctx, elements if isinstance(elements, list) else [])
        elements = apply_tricks("structure", "post", elements, ctx, ctx.get_tricks("structure"))
        return elements

    if stage_name == "split":
        struct_fn = STRUCTURE.get(ctx.get_strategy_name("structure"))
        elements = struct_fn(ctx, [])
        elements = apply_tricks("structure", "post", elements, ctx, ctx.get_tricks("structure"))

        split_fn = SPLIT.get(ctx.get_strategy_name("split"))
        plan = apply_tricks("split", "pre", elements, ctx, ctx.get_tricks("split"))
        plan = split_fn(ctx, plan if isinstance(plan, list) else elements)
        plan = apply_tricks("split", "post", plan, ctx, ctx.get_tricks("split"))
        return plan

    if stage_name == "merge":
        plan = run_stage(ctx, "split")
        split_run = find_latest_split_run(ctx.log_root, ctx.file_id)
        if split_run is not None:
            attach_split_artifacts(plan, split_run)
        merge_fn = MERGE.get(ctx.get_strategy_name("merge"))
        text = apply_tricks("merge", "pre", plan, ctx, ctx.get_tricks("merge"))
        text = merge_fn(ctx, text if hasattr(text, "tiles") else plan)
        text = apply_tricks("merge", "post", text, ctx, ctx.get_tricks("merge"))
        return text

    if stage_name == "format":
        text = run_stage(ctx, "merge")
        fmt_fn = FORMAT.get(ctx.get_strategy_name("format"))
        text = apply_tricks("format", "pre", text, ctx, ctx.get_tricks("format"))
        text = fmt_fn(ctx, text)
        text = apply_tricks("format", "post", text, ctx, ctx.get_tricks("format"))
        return text

    raise ValueError(f"未知阶段: {stage_name}")


def _build_strategy_label(ctx: RunContext, stage: str) -> str:
    parts = [ctx.get_strategy_name(s) for s in ("preprocess", "structure", "split", "merge", "format")]
    if stage != "all":
        return ctx.get_strategy_name(stage if stage in ctx.config.get("strategies", {}) else "split")
    return "+".join(parts[:3])


def run_pipeline(
    ctx: RunContext,
    stages: Optional[list[str]] = None,
) -> dict[str, Any]:
    """运行完整或部分 pipeline，写入日志目录。"""
    stage = ctx.stage
    all_stages = stages or ["preprocess", "structure", "split", "merge", "format"]
    results: dict[str, Any] = {}

    # preprocess + structure（始终需要）
    if stage in ("all", "split", "merge", "format"):
        pre_fn = PREPROCESS.get(ctx.get_strategy_name("preprocess"))
        ctx = pre_fn(ctx, ctx)
        ctx = apply_tricks("preprocess", "post", ctx, ctx, ctx.get_tricks("preprocess"))

    if stage in ("all", "split", "merge", "format"):
        struct_fn = STRUCTURE.get(ctx.get_strategy_name("structure"))
        elements = struct_fn(ctx, [])
        elements = apply_tricks("structure", "post", elements, ctx, ctx.get_tricks("structure"))
        results["elements"] = elements

    # split
    if stage in ("all", "split"):
        tricks = ctx.get_tricks("split")
        strategy = ctx.get_strategy_name("split")
        run_dir = make_run_dir(ctx.log_root, "split", ctx.file_id, strategy, tricks)
        ctx.run_dir = run_dir
        save_config_snapshot(run_dir, ctx.config)
        copy_input_artifacts(run_dir, ctx.img_path, ctx.gt_path)

        split_fn = SPLIT.get(strategy)
        plan = apply_tricks("split", "pre", elements, ctx, tricks)
        plan = split_fn(ctx, plan if isinstance(plan, list) else elements)
        plan = apply_tricks("split", "post", plan, ctx, tricks)

        metrics = compute_split_metrics(ctx, plan)
        log_split(run_dir, ctx, plan, metrics)
        results["split"] = {"run_dir": str(run_dir), "plan": plan, "metrics": metrics}

    # merge
    if stage in ("all", "merge"):
        if "split" not in results:
            split_tricks = ctx.get_tricks("split")
            split_fn = SPLIT.get(ctx.get_strategy_name("split"))
            plan = apply_tricks("split", "pre", elements, ctx, split_tricks)
            plan = split_fn(ctx, plan if isinstance(plan, list) else elements)
            plan = apply_tricks("split", "post", plan, ctx, split_tricks)
            split_run = find_latest_split_run(ctx.log_root, ctx.file_id)
            if split_run is not None:
                attach_split_artifacts(plan, split_run)
        else:
            plan = results["split"]["plan"]
            split_run_dir = Path(results["split"]["run_dir"])
            if split_run_dir.is_dir():
                attach_split_artifacts(plan, split_run_dir)

        tricks = ctx.get_tricks("merge")
        strategy = ctx.get_strategy_name("merge")
        run_dir = make_run_dir(ctx.log_root, "merge", ctx.file_id, strategy, tricks)
        save_config_snapshot(run_dir, ctx.config)
        copy_input_artifacts(run_dir, ctx.img_path, ctx.gt_path)

        merge_fn = MERGE.get(strategy)
        with tqdm(total=4, desc="Merge stage", leave=True) as stage_pbar:
            merged = apply_tricks("merge", "pre", plan, ctx, tricks)
            stage_pbar.update(1)
            merged = merge_fn(ctx, merged if hasattr(merged, "tiles") else plan)
            stage_pbar.update(1)
            merged = apply_tricks("merge", "post", merged, ctx, tricks)
            stage_pbar.update(1)
            metrics = compute_merge_metrics(ctx, merged)
            stage_pbar.update(1)

        steps = [{"name": "raw_merge", "content": merged}]
        log_merge(run_dir, steps, merged, metrics)
        results["merge"] = {"run_dir": str(run_dir), "text": merged, "metrics": metrics}

    # format
    if stage in ("all", "format"):
        if "merge" not in results:
            plan = results.get("split", {}).get("plan")
            if plan is None:
                split_fn = SPLIT.get(ctx.get_strategy_name("split"))
                plan = split_fn(ctx, elements)
            merge_fn = MERGE.get(ctx.get_strategy_name("merge"))
            merged = merge_fn(ctx, plan)
        else:
            merged = results["merge"]["text"]

        tricks = ctx.get_tricks("format")
        strategy = ctx.get_strategy_name("format")
        run_dir = make_run_dir(ctx.log_root, "format", ctx.file_id, strategy, tricks)
        save_config_snapshot(run_dir, ctx.config)

        fmt_fn = FORMAT.get(strategy)
        formatted = apply_tricks("format", "pre", merged, ctx, tricks)
        formatted = fmt_fn(ctx, formatted)
        formatted = apply_tricks("format", "post", formatted, ctx, tricks)

        (run_dir / "result.md").write_text(formatted, encoding="utf-8")
        results["format"] = {"run_dir": str(run_dir), "text": formatted}

    return results
