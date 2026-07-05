# FinixDoc 表格 Pipeline 修复方案架构

> 适用范围：`/data/fsz/finixdoc-framework/data/finixdocbench_huge_table_100/images` 全部 100 张表格图（B/A/E/D/C 五类），统一 pipeline，不按类型分支。
> 基线 pipeline：`preprocess → structure(hybrid_model) → split(blank_greedy_map_split + inject_table_anchors) → merge(table_html_2d) → format(gt_align)`。
> 修复已在备份 `strategy_fix_backup/` 实现并部分实测；本文件为落地参考，按此合并回主分支。

---

## 1. 问题诊断（split 与 merge 双层根因）

两张问题图：
- `8ff15f9a`（B 类，107 行 × 29 列，单列行号 + 列头角标）
- `3fa0851c`（E 类，92 行 × 6 列，5 列复合行键长表）

### 1.1 split 层根因：行线检测不稳 + 切层不切超大单格

数据流：`structure` 输出 `Element.grid`（`GridSpec.row_lines/col_lines/axis_reliable`）→ split 的 `_split_axis_grid_aware` 直接读 `grid.row_lines/col_lines` 切 tile（`split_blank_greedy.py:225-249`）。可靠轴完全按网格线累积切分，投影不参与。

| 信号源 | 8ff row | 8ff col | 3fa row | 3fa col |
|---|---|---|---|---|
| CV 形态学 | 2（无内部线） | 2 | 2 | 7（可靠） |
| 投影 | 2（行间无空白谷） | **29**（可靠，准） | 2 | 14 |
| PP-OCR | **81**（真实 107，漏 26） | 57 | **91**（真实 92） | 9 |
| 最终采纳 | ppocr | projection | ppocr | cv |

- **无框表行方向 CV/投影双双失效**：行间空白太窄或被换行/连笔画填满，`h_proj` 谷浅、interior<3 → 行只能靠 PP-OCR 文本框聚类。
- **PP-OCR 行聚类 `_ppocr_row_lines`（`table_grid.py:807`）用单一 `tol=median_h*0.5`**：对行密表偏大，局部漏检 + 产生 297px 怪兽行（8ff，median 的 11.9×）；3fa 上半多行换行被合成 156–168px 大行。
- **`_axis_reliable`（`table_grid.py:185-209`）被异常值欺骗**：`has_big_gap = any(g > 3*mean_g)`，297px 把 mean 拉大，使 297px 不再算 "big gap" → 误判 `row_reliable=True`。
- **切层可靠分支对超大单格原子保留**（`split_blank_greedy.py:150-164`）：一旦 reliable=True，297px 怪兽行永远不会被内部再切 → tile 本身穿字/缺行。
- **列方向稳定**：文字沿列方向形成连续纵向墨迹带，列间有清晰空白谷，`v_proj` 谷深大 → 投影/CV 给出准确列线。

### 1.2 merge 层根因：overlap 签名安全网双零容忍

merge 算法：
- **hstack**（`_hstack_by_col_range_anchor`，`table_merge_2d.py:348-400`）：行拼接纯位置对齐（代码注释原词 "positional"），短边补空。
- **vstack**（`_vstack_bands`，`:536-591`）：anchor-key = 行内纯整数 cell tuple（`_row_anchor_key` :403，`_is_numeric_label` 已排除小数防漂移）。
- **唯一结构纠偏安全网** = overlap 条带签名 suffix-prefix 匹配（`_longest_suffix_prefix_match` :240），要求 tuple **逐元素全等** → (a) 行数必须一致 (b) tuple 元数必须一致。VLM 一打破就归零。

| 故障 | 真因 |
|---|---|
| 3fa 重复行（原 result 19-22/38-40/55-56/73-74） | 纵向 overlap 条带只覆盖左 tile cols [0,1,2,3]（4 列 → anchor 2-tuple `(3,age)`），band 行 6 列（3-tuple `(3,age,period)`），**元数不一致** → 匹配归零 → 不 dedup |
| 3fa 末尾 7 列错位（age 34/34 重复） | 所有右 tile 都多读 1 列（col2 男性）；前 5 band 靠 overlap 签名匹配抬 skip 到 2 幸免；末 band overlap(17 行) vs 右 tile(16 行)**行数不一致** → 签名归零 → skip 留 1 → age 重复 |
| 8ff row48 中间 4 空（`2,027.2`→`2,021.41`） | tile_004 末行 VLM 输出**截断**（mid-row cut-off，缺闭合标签 + 4 个尾 cell），BS4 解析出 9 cell（应 13），positional hstack 把右 tile 值顶错位 |

merge **不消费**网格线计数，`_backfill_matrix` 只补不截；无单行列数校验、无行数校验。

### 1.3 结论：split 和 merge 都有问题

split 产出穿字 tile（行线漏检 + 不切怪兽格），merge 安全网对 VLM 行数/元数零容忍而失效。两层相互放大。

---

## 2. Claude 论断校正

| 论断 | 症状 | 机制 | 评价 |
|---|---|---|---|
| a 3fa 重复行 | ✅ 行号内容全对 | ❌ 真因是 overlap 条带 anchor 2-tuple vs band 3-tuple **元数不一致** → 匹配归零；Claude 只说"vstack 去重失败" | 症状可信，机制不准 |
| b 3fa 7 列错位 | ✅ age 34/34 重复属实 | ⚠️ "tile_15 多读一列"是**普遍现象**（所有右 tile 都多读）；末 band 翻车真因是 overlap(17) vs 右 tile(16) **行数不一致** → 签名归零 | 症状可信，机制部分误判 |
| c 8ff row48 中间空 | ✅ 4 空 + `2,027.2`→`2,021.41` 逐字属实 | ⚠️ 不是"漏读"而是 **VLM 输出截断**（丢闭合标签 + 4 尾 cell） | 症状可信，根因偏弱 |
| d 数值漂移打破 anchor-key | ❌ | ❌ 代码 `_is_numeric_label`（`table_parse.py:196`）**只认纯整数、显式排除小数**，docstring 明说是防漂移 | **错误/过时** |
| 网格线计数不可靠、按计数强制形状不行 | ⚠️ "计数不可靠"方向对 | ❌ merge **根本不消费**网格线，用 VLM 标签计数 + col_range，`_backfill_matrix` 只补不截 | 前提错 |
| VLM 不可靠是统一根因 | ✅ 大方向对 | ⚠️ 更深根因是 **merge 安全网对行数/元数零容忍**，是 merge 自身启发式脆弱 | 框架对，归因偏浅 |

> "8ff PP-OCR 只检出 81-85 条 row_lines，真实 106 行"——**属实**（实测 81 条）。

---

## 3. 修复设计（S1–S3 行专用切分/结构修复 + M1–M5 merge HTML 后处理修复）

### 3.1 split / structure 层（行专用，列代码不碰）

#### S1 — 超大单格局部投影再切
**位置**：`strategy/tools/split_blank_greedy.py`，新增 `_expand_oversize_cells`，在 `_split_axis_grid_aware` 可靠分支 bundling 前调用。

**原理**：可靠轴 bundling 前，对 `span > 4*median_gap` 的怪兽单格，取该段局部 `h_proj` 跑 `_blank_greedy_segments`（`target≈2*median_gap`，`min_seg≈median_gap`，`thresh_ratio=0.08` 捕捉密集数值行间微弱空白谷），把子切点插回 `axis_lines`，使后续 bundling 把怪兽格当成多个独立网格行处理。

**为什么不影响列**：列 cell 小（8ff 列宽 ≤194px，3fa ≤671px，均 < `4*median_gap` 触发阈值），永不进入再切分支。仅对大段触发，列方向是 no-op。

**预期效果**：8ff tile 6/9 的 297px 怪兽行被切成多个正常行；3fa 上半 156–168px 大行被细分。

**实测**：8ff row_lines 从 81 升到 ~102（接近真实 107），grid rows 80→102；3fa rows 90→93（真实 92）。**列切分结果与原版完全一致**。

#### S2 — `_axis_reliable` 抗异常值
**位置**：`strategy/tools/table_grid.py:203-208`（`_axis_reliable` 内 `has_big_gap`）。

**原理**：把 `has_big_gap = any(g > 3*mean_g)` 改成同时用 median 与 p75：
```python
sorted_g = sorted(gaps)
median_g = sorted_g[len(sorted_g) // 2]
p75_g = sorted_g[(len(sorted_g) * 3) // 4]
has_big_gap = any(g > 3 * median_g or g > 2.5 * p75_g for g in gaps)
```
避免单个 297px 异常格把 mean 拉大骗过 `>3*mean` 检测（误判 reliable=True → 切层走可靠分支原子保留）。

**为什么不影响列**：`_axis_reliable` 是行/列共用的判定函数，但列 gaps 均匀（CV ≤0.15），median/mean/p75 接近，判定结果不变；只有行因异常值大才改变判定。属对称函数 + 不对称输入，列侧无副作用。

**预期效果**：8ff row_reliable 在存在 297px 大洞时变 False → 行走投影吸附（行投影弱，靠 S1 兜底）。

#### S3 — PP-OCR 行聚类防桥接
**位置**：`strategy/tools/table_grid.py:811` `_ppocr_row_lines`，**只改此函数，不动 `_ppocr_col_lines`（:867）**。

**原理**：加两道防桥接保护：
1. **过滤异常高瘦检测框**：`h > 4*median_h 且 w < 2*median_h` 的框（PP-OCR 偶尔把竖向边框/装饰误检为细长文本框，单框横跨多行）剔除。
2. **行组高度兜底**：聚类时 `new_height = max(y1) - min(y0) <= 3*median_h`（`group_height_cap`），阻止 running-average 单链漂移把多行串成一组。

**为什么不影响列**：`_ppocr_col_lines` 是独立函数，本修复只动 `_ppocr_row_lines` 函数体。

**预期效果**：8ff row_lines 从 81 升到接近 107，297px 大洞消失；3fa 上半换行多行不再被合成一行。

### 3.2 merge 层（纯 HTML 后处理，VLM 黑盒不可改 prompt）

#### M5 — VLM 输出形态校验（前置防线）
**位置**：`strategy/tools/table_merge_2d.py`，新增 `_validate_tile_matrix`，在 `_matrix_from_tile`（:91）`_trim_matrix` 后调用。

**原理**：依据 tile 的 `col_range` / `row_range` 期望宽度/行数：
- 行 cell 数 < 期望 col 宽度：VLM 截断，右侧补空到期望宽（修 8ff row48 截断行错位源头）。
- 行 cell 数 > 期望 col 宽度：VLM 多读列，截到期望宽（修 3fa 右 tile 多读男性列）。
- 行数 > 期望 row 数：VLM 多读行，截到期望行数（不丢真实数据，截多余尾行）。
- 行数 < 期望 row 数：保留，由 `_backfill_matrix` 在 band 聚合时补齐。
- 期望值缺失时不强制裁剪，仅做宽度对齐 pad。

**预期效果**：从源头拦截 8ff 截断行（9 cell → pad 到 13）和 3fa 多读列（7 cell → 截到 6），不让畸形行进入 hstack/vstack。

#### M4 — hstack 短行 pad
**位置**：`strategy/tools/table_merge_2d.py`，`_hstack_by_col_range_anchor`（:463-464）。

**原理**：拼接前检测 `rpart` 长度，若 `< tail_width`，在末尾补空到 `tail_width`：
```python
rpart = list(rrow[skip:]) if skip else list(rrow)
if len(rpart) < tail_width:
    rpart = rpart + [""] * (tail_width - len(rpart))
```
避免短行把后续 tile 的值顶错位（8ff row48：tile_004 末行截断 9 cell 应 13，positional 把右 tile 值左移）。

**与 M5 协同**：M5 已在源头 pad，M4 是 hstack 处的二次防线，防止 M5 漏网的短行。

#### M2 — anchor-key 元数对齐
**位置**：`strategy/tools/table_merge_2d.py`，新增 `_row_anchor_key_prefix`（:300），`_vstack_bands` overlap 路径（:624-631）改用它。

**原理**：overlap 条带只覆盖 band 左侧若干列，全行 anchor-key 元数 > overlap 元数会导致 suffix-prefix 严格逐元素比较永远归零（3fa 重复行根因）。`_row_anchor_key_prefix(row, width)` 只取 row 前 width 列计算 anchor-key，使 band 行与 overlap 条带元数一致：
```python
overlap_width = max((len(r) for r in overlap_matrix), default=0)
top_sigs = [_row_anchor_key_prefix(row, overlap_width) for row in top]
overlap_sigs = [_row_anchor_key(row) for row in overlap_matrix]
bottom_sigs = [_row_anchor_key_prefix(row, overlap_width) for row in bottom]
```

**预期效果**：3fa overlap 4 列→(3,age) 2-tuple 与 band 截到前 4 列后的 2-tuple 元数一致，suffix-prefix 匹配恢复。

#### M3 — overlap 签名容错匹配
**位置**：`strategy/tools/table_merge_2d.py`，新增 `_fuzzy_suffix_prefix_match`（:283），`_vstack_bands`（:636-641）严格匹配归零时调用。

**原理**：严格 `_longest_suffix_prefix_match` 失败时，用容错匹配——允许最多 `tol=1` 个元素错位/缺失，返回最长 k 使得 `a[-k:]` 与 `b[:k]` 长度一致且逐元素相等数 `>= k-tol`。k 上限 `max_overlap_rows` 防大段 over-skip。**hstack 仍用严格匹配**（列对齐要求高）。

**预期效果**：吸收 VLM 行数 1 行偏差（3fa 末 band overlap 17 行 vs 右 tile 16 行），签名匹配不再归零。

#### M1 — vstack overlap 路径双零回退
**位置**：`strategy/tools/table_merge_2d.py`，`_vstack_bands`（:655-670）`else` 分支。

**原理**：当 `top_match==0` 且 `bot_match==0`（M2/M3 仍救不回）时，**不要 `start=0` 放过**，回退到 recent_keys 扫描逻辑（无 overlap 那条分支 :577-591）：取 top 末尾 `max_overlap_rows` 行的 anchor-key 入 `recent_keys` 集，扫 bottom 前缀跳命中：
```python
else:
    recent_keys = {
        _row_anchor_key_prefix(row, overlap_width)
        for row in top[-max_overlap_rows:]
        if any(normalize_cell(c) for c in row)
    }
    limit = max_overlap_rows if overlap_row is not None else 1
    while start < len(bottom) and start < limit:
        key = _row_anchor_key_prefix(bottom[start], overlap_width)
        if key and key in recent_keys:
            start += 1
        else:
            break
```

**预期效果**：3fa 重复行的最终兜底——即便 overlap 签名全归零，band 行的 (3,age,period) 3-tuple 在 recent_keys 集合里仍能命中 bottom 的 3-tuple 前缀，dedup 不放过。

---

## 4. 为什么不影响列切分（逐条说明）

| 修复 | 影响列吗 | 依据 |
|---|---|---|
| S1 `_expand_oversize_cells` | 否 | 触发阈值 `span > 4*median_gap`；列 cell 宽 ≤194px（8ff）/671px（3fa），均 < 阈值，永不进入再切分支 |
| S2 `_axis_reliable` median/p75 | 否 | 行/列共用函数，但列 gaps 均匀（CV≤0.15），median≈mean≈p75，判定结果不变；只有行异常值大才改变 |
| S3 `_ppocr_row_lines` 防桥接 | 否 | 只改 `_ppocr_row_lines` 函数体，`_ppocr_col_lines`（:867）独立函数未动 |
| M1–M5 merge 修复 | 否 | merge 不消费网格线/切分结构，只后处理 VLM HTML；列对齐仍走原 `_col_skip_from_ranges` + 严格 `_longest_suffix_prefix_match`（hstack 未改用 fuzzy） |

**列切分代码全程未动**：`_ppocr_col_lines`、列的 `prefer_projection=True`（`table_grid.py:1026`）、`_projection_axis_lines` 列分支、`_split_axis_grid_aware` 列传参路径——均保持原样。

---

## 5. 测试结果

### 5.1 split 层（已实测，沙箱 fsz-ner 环境）

| 图 | 指标 | 原版 | 修复后 | 真实 |
|---|---|---|---|---|
| 8ff15f9a | grid rows | 80 | **102** | 107 |
| 8ff15f9a | grid cols | 28 | **28**（不变） | 29 |
| 8ff15f9a | row gap max | 297px（11.9×median） | 正常行距 | — |
| 3fa0851c | grid rows | 90 | **93** | 92 |
| 3fa0851c | grid cols | 6 | **6**（不变） | 6 |
| 3fa0851c | 上半怪兽行 | 156–168px | 消除 | — |

**结论**：S1+S2+S3 显著改善行切分，列切分零变化。8ff 行数从 80→102（接近 107），297px 怪兽行被切开；3fa 行数 90→93，上半怪兽行消除。

### 5.2 merge 层（已实现，端到端 VLM 验证被沙箱 DNS 阻断）

沙箱 `finixdocapi.alipay.com` DNS 间歇故障：split 阶段 VLM 调用成功（8ff 27 次、3fa 48 次），但 merge 阶段对 overlap 条带的补充 VLM 调用 DNS 失败，导致 result 全空无法算 TEDS。

**需在稳定网络环境复跑验证**：
```bash
conda activate fsz-ner
cd /data/fsz/finixdoc-framework
python strategy_fix_backup/run.py --config strategy_fix_backup/configs/blank_greedy_map.yaml --stage all \
  --input data/finixdocbench_huge_table_100/images/8ff15f9a-7129-4c09-858c-e553c653f7ec.jpg
python strategy_fix_backup/run.py --config strategy_fix_backup/configs/blank_greedy_map.yaml --stage all \
  --input data/finixdocbench_huge_table_100/images/3fa0851c-958b-40f1-8233-256df369b293.jpg
```
对比 `result.md` 与 `data/finixdocbench_huge_table_100/mds/<uuid>.md`，用 `strategy/tools/metrics.py` 的 `table_teds` / `ned` 算分。

**验证点**：
- 3fa：重复行（原 result 19-22/38-40/55-56/73-74）消除？末尾 age 34/34 重复消除？列宽回到 6？
- 8ff：row48 中间 4 空消除？`2,027.2` 截断处理？

### 5.3 回归抽样（建议）

从 100 张按 `table_structure_analysis.md` 第 2 节类型清单选代表 UUID（B/A/E/D/C 各 2–3 张），跑全 pipeline 算 TEDS/NED，对比原版基线，确认无退化。注意该报告可能不准，具体看 `mds/` 里表结构。

---

## 6. 鲁棒性论证（统一 pipeline 适配五类）

| 类型 | 数量 | 结构 | 修复如何适配 |
|---|---|---|---|
| **B** 角标+左列行号 | 47 | 单列单调行号 + 列头 | S1 救行密区怪兽格；S3 防桥接；M4/M5 救 VLM 截断；列稳不动 |
| **A** 显式 `<th>` 表头 | 33 | 左几列维度 + 右数值 | 行数适中，S2 防异常值误判；M1–M3 救 vstack 边界 dedup |
| **E** 长表复合行键 | 15 | 2–5 列复合键 | **最受益**：M2 元数对齐直接解决 overlap 条带 vs band 元数不一致；S1 救上半换行区怪兽行 |
| **D** 无表头仅左列行号 | 3 | 单调行号、无列头 | 行密，S1/S3 适用；列少，列代码不触发 |
| **C** 转置多行表头无左行标 | 2 | 网格行索引 | 行密无行标签，anchor-key 为空 → M1 回退 recent_keys 集合为空不 dedup（安全降级，不误删）；S1 救行密区 |

**统一性**：所有修复都是"行专用 + 通用 merge 后处理"，不按类型分支。行修复靠"大段触发"自动只在需要时生效；merge 修复靠"严格匹配归零时回退/容错"自动只在失效时兜底。对已经正确的表（列稳、行稀、VLM 规整），修复分支不触发，零副作用。

---

## 7. 风险与回退

| 修复 | 风险 | 回退 |
|---|---|---|
| S1 超大单格再切 | 局部投影误切，把一个真实大格切成两行 | 提高阈值 `4*median_gap` → `6*median_gap`；或对切出子段 `< min_seg` 的丢弃 |
| S2 median/p75 判定 | 把原本可靠的稀疏行表误判 unreliable | 保留 `count_ok` 前置（线数达标才判）；或加 `and max(gaps) > 2*median_g` 双条件 |
| S3 防桥接 | 过滤掉真实高框（如合并单元格） | `tall_threshold=4*median_h` 偏宽，可调 `6*median_h`；`group_height_cap=3*median_h` 可调 `5*median_h` |
| M5 形态校验截断 | 把 VLM 真实多列表截断丢数据 | 仅在 `expected_w` 来自 col_range 时截；expected 缺失只 pad 不截 |
| M4 短行 pad | 把本该错位的值固定在错误位置 | 与 M5 协同，M5 源头 pad 后 M4 多数情况不触发 |
| M2 元数对齐 | overlap_width 估计偏差导致 key 错位 | `overlap_width = max(len(r) for r in overlap_matrix)` 取实际条带宽，稳健 |
| M3 fuzzy tol=1 | 误匹配 1 行导致多 dedup 1 行 | k 上限 `max_overlap_rows`；tol 可调 0 关闭 |
| M1 双零回退 | recent_keys 误命中删真实行 | `limit = max_overlap_rows if overlap_row else 1`，无 overlap_row 时只扫 1 行；key 为空跳过 |

**全局回退**：所有修复都在备份 `strategy_fix_backup/`，主分支 `strategy/` 未动。任一修复出问题，单独回退该函数即可，修复之间低耦合。

---

## 8. 落地步骤（从备份合并回主分支）

1. **diff 核对**：`diff -r strategy strategy_fix_backup` 确认改动只在 4 个文件：
   - `tools/split_blank_greedy.py`（S1：新增 `_expand_oversize_cells` + 调用）
   - `tools/table_grid.py`（S2：`_axis_reliable` :203；S3：`_ppocr_row_lines` :811）
   - `tools/table_merge_2d.py`（M1–M5）
   - `run.py`（import 路径，合并时**忽略此改动**，主分支保持 `from strategy.*`）
2. **逐个 cherry-pick 函数**：按 S1 → S2 → S3 → M5 → M4 → M2 → M3 → M1 顺序合并，每步跑一次两张问题图 split 验证。
3. **列代码保护核对**：合并后 `diff strategy/tools/table_grid.py strategy_fix_backup/tools/table_grid.py` 应只含 `_axis_reliable` 与 `_ppocr_row_lines`，**不含 `_ppocr_col_lines` / prefer_projection / `_projection_axis_lines`**。
4. **全 pipeline 回归**：稳定网络环境下跑两张问题图 `--stage all`，算 TEDS/NED 对比基线。
5. **100 张全量回归**：跑全部 100 张，统计 TEDS/NED 分布，对比原版，确认无退化且整体提升。
6. **抽样人工核对**：对 B/A/E/D/C 各类抽 1–2 张看 `tiles_overlay.png` 行切分是否合理、result.md 是否对齐 GT。

---

## 附：关键代码位置索引（备份 `strategy_fix_backup/`）

- S1：`tools/split_blank_greedy.py:139-181`（`_expand_oversize_cells`）、`:211`（调用）
- S2：`tools/table_grid.py:203-208`（`_axis_reliable` 的 `has_big_gap`）
- S3：`tools/table_grid.py:811-864`（`_ppocr_row_lines` 防桥接）
- M5：`tools/table_merge_2d.py:100-129`（`_validate_tile_matrix`）、`:96`（调用）
- M4：`tools/table_merge_2d.py:463-464`（hstack 短行 pad）
- M2：`tools/table_merge_2d.py:300-311`（`_row_anchor_key_prefix`）、`:624-631`（vstack 调用）
- M3：`tools/table_merge_2d.py:283-297`（`_fuzzy_suffix_prefix_match`）、`:636-641`（调用）
- M1：`tools/table_merge_2d.py:655-670`（vstack 双零回退）
