#!/usr/bin/env python3
"""FinixDoc 策略框架 CLI 入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# 确保从 finixdoc-framework 根目录可导入 strategy 包
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_fix_backup.core.context import RunContext
from strategy_fix_backup.core.pipeline import run_pipeline
from strategy_fix_backup.core.logging_run import make_run_dir, save_config_snapshot


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(base: Path, p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    return path if path.is_absolute() else (base / path)


def run_single(
    config: dict,
    img_path: Path,
    gt_path: Path | None,
    stage: str,
    file_id: str | None = None,
) -> dict:
    log_root = resolve_path(ROOT, config.get("paths", {}).get("log_root", "test/logs"))
    fid = file_id or img_path.stem
    ctx = RunContext(
        config=config,
        file_id=fid,
        img_path=img_path,
        gt_path=gt_path,
        log_root=log_root or ROOT / "test/logs",
        stage=stage,
    )
    return run_pipeline(ctx)


def run_manifest(config: dict, manifest_path: Path, stage: str) -> list[dict]:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    results = []
    for sample in manifest.get("samples", []):
        img = sample.get("image", "")
        if not img:
            print(f"[skip] {sample.get('id')}: 未填写 image 路径")
            continue
        img_path = resolve_path(ROOT, img)
        gt_path = resolve_path(ROOT, sample.get("gt"))
        if not img_path or not img_path.exists():
            print(f"[skip] {sample.get('id')}: 文件不存在 {img_path}")
            continue
        print(f"[run] {sample.get('id')} -> {img_path}")
        results.append(run_single(config, img_path, gt_path, stage, sample.get("id")))
    return results


def cmd_dry_run(config: dict) -> None:
    """创建 run 目录并写入 config 快照（无需样本图像）。"""
    log_root = resolve_path(ROOT, config.get("paths", {}).get("log_root", "test/logs"))
    tricks = config.get("tricks", {}).get("split", [])
    strategy = config.get("strategies", {}).get("split", "density_adaptive")
    run_dir = make_run_dir(log_root or ROOT / "test/logs", "split", "dry_run", strategy, tricks)
    save_config_snapshot(run_dir, config)
    print(f"dry-run OK: {run_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FinixDoc 文档解析策略框架 — ablation 实验运行器",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "strategy/configs/base.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "split", "merge", "format"],
        default="all",
        help="运行阶段",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="单张输入图像路径",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=None,
        help="Ground Truth Markdown 路径（可选）",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="按 sample_manifest.yaml 批量运行",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅创建 run 目录与 config 快照",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    config.setdefault("run", {})["stage"] = args.stage

    if args.dry_run:
        cmd_dry_run(config)
        return 0

    if args.samples:
        manifest = resolve_path(ROOT, config.get("paths", {}).get("manifest", "test/sample_manifest.yaml"))
        if not manifest or not manifest.exists():
            print(f"manifest 不存在: {manifest}")
            return 1
        run_manifest(config, manifest, args.stage)
        return 0

    if args.input:
        img_path = args.input if args.input.is_absolute() else ROOT / args.input
        gt_path = None
        if args.gt:
            gt_path = args.gt if args.gt.is_absolute() else ROOT / args.gt
        result = run_single(config, img_path, gt_path, args.stage)
        for key, val in result.items():
            if isinstance(val, dict) and "run_dir" in val:
                print(f"{key}: {val['run_dir']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
