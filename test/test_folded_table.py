"""折叠大表 pipeline 测试用例（不自动执行，需 pytest 或手动运行）。

使用前请 import 注册模块：
    import strategy.folded.register
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 触发策略注册（pipeline.py 无法改 tools/__init__.py 时的标准做法）
import strategy.folded.register  # noqa: F401

from strategy.core.base import Element, GridSpec
from strategy.core.context import RunContext
from strategy.core.registry import MERGE, SPLIT
from strategy.folded.detect import detect_folded_table, is_folded_table
from strategy.folded.pipeline import route_table_split_strategy
from strategy.folded.split import _hard_segment_table, split_folded_table

FOLDED_IMAGE = ROOT / "data/finixdocbench_huge_table_100/images/e8b578eb-d776-48d8-8cc7-01090d0ee8b3.jpg"
SIMPLE_IMAGE = ROOT / "data/finixdocbench_huge_table_100/images/a1aaef73-ebc9-404b-a72f-29f2b39125bc.jpg"


def _make_ctx(img_path: Path, **split_params) -> RunContext:
    config = {
        "strategies": {"split": "folded_table_split", "merge": "table_html_2d_folded"},
        "params": {
            "split": {
                "max_tile_w": 1500,
                "max_tile_h": 1200,
                "min_segment": 800,
                "fold_min_valley_width": 25,
                "fold_min_valley_count": 2,
                **split_params,
            },
            "merge": {"header_row_count": 1},
        },
        "tricks": {},
    }
    return RunContext(
        config=config,
        file_id=img_path.stem,
        img_path=img_path,
        log_root=ROOT / "test/logs",
    )


def _full_table_element(img: Image.Image) -> Element:
    w, h = img.size
    return Element(
        kind="table",
        bbox=(0, 0, w, h),
        grid=GridSpec(rows=1, cols=1, row_lines=[0, h], col_lines=[0, w]),
    )


class TestFoldedRegistration:
    def test_strategies_registered_on_import(self):
        assert "folded_table_split" in SPLIT
        assert "table_html_2d_folded" in MERGE


@pytest.mark.skipif(not FOLDED_IMAGE.is_file(), reason="e8b578eb sample missing")
class TestFoldedDetection:
    def test_detects_folded_table_on_e8b578eb(self):
        img = Image.open(FOLDED_IMAGE).convert("RGB")
        table = _full_table_element(img)
        det = detect_folded_table(table, img)
        assert det.is_folded, det.reason
        assert len(det.cut_lines_abs) >= 2

    def test_routing_selects_folded_split(self):
        img = Image.open(FOLDED_IMAGE).convert("RGB")
        table = _full_table_element(img)
        assert route_table_split_strategy(table, img) == "folded_table_split"


@pytest.mark.skipif(not FOLDED_IMAGE.is_file(), reason="e8b578eb sample missing")
class TestFoldedSplit:
    def test_hard_segments_have_zero_overlap(self):
        img = Image.open(FOLDED_IMAGE).convert("RGB")
        table = _full_table_element(img)
        det = detect_folded_table(table, img)
        assert det.is_folded
        segments = _hard_segment_table(table, det.cut_lines_abs)
        assert len(segments) >= 3
        for i in range(len(segments) - 1):
            assert segments[i].bbox[3] <= segments[i + 1].bbox[1]

    def test_split_produces_fold_meta_tiles(self):
        ctx = _make_ctx(FOLDED_IMAGE)
        table = _full_table_element(ctx.img)
        plan = split_folded_table(ctx, [table])
        fold_tiles = [t for t in plan.tiles if t.meta.get("folded_table")]
        assert fold_tiles, "expected folded_table tiles"
        seg_ids = {t.meta.get("fold_segment_idx") for t in fold_tiles}
        assert len(seg_ids) >= 2


@pytest.mark.skipif(not SIMPLE_IMAGE.is_file(), reason="simple table sample missing")
class TestNormalTableRouting:
    def test_skips_normal_table(self):
        img = Image.open(SIMPLE_IMAGE).convert("RGB")
        table = _full_table_element(img)
        assert not is_folded_table(table, img)
        assert route_table_split_strategy(table, img) == "blank_greedy_map_split"


@pytest.mark.skipif(not FOLDED_IMAGE.is_file(), reason="e8b578eb sample missing")
class TestFoldedMergeSchema:
    def test_merge_column_width_matches_schema(self):
        from strategy.tools.table_parse import parse_table

        ctx = _make_ctx(FOLDED_IMAGE)
        table = _full_table_element(ctx.img)
        plan = split_folded_table(ctx, [table])
        schema_cols = max(
            (t.meta.get("fold_schema_cols") or 0 for t in plan.tiles),
            default=0,
        )
        if schema_cols <= 0:
            pytest.skip("grid cols unavailable without structure stage")

        merge_fn = MERGE.get("table_html_2d_folded")
        html = merge_fn(ctx, plan)
        matrix = parse_table(html)
        assert matrix, "merge produced empty matrix"
        widths = {len(row) for row in matrix}
        assert len(widths) == 1, f"ragged columns: {widths}"
        assert next(iter(widths)) == schema_cols or next(iter(widths)) >= schema_cols - 2


if __name__ == "__main__":
    import strategy.folded.register  # noqa: F401

    for path, label in [(FOLDED_IMAGE, "folded"), (SIMPLE_IMAGE, "simple")]:
        if not path.is_file():
            print(f"[skip] {label}: {path}")
            continue
        img = Image.open(path).convert("RGB")
        table = _full_table_element(img)
        det = detect_folded_table(table, img)
        route = route_table_split_strategy(table, img)
        print(f"[{label}] folded={det.is_folded} reason={det.reason!r} cuts={len(det.cut_lines_abs)} route={route}")
