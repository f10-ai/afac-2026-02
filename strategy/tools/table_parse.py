"""表格解析与二维矩阵工具。"""

from __future__ import annotations

import re
from html import unescape

from bs4 import BeautifulSoup

_MD_SEP_RE = re.compile(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")


def normalize_cell(text: str) -> str:
    """归一化单元格文本：去空白、合并空格。"""
    s = unescape(str(text or ""))
    s = s.replace("\u200b", "").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s.strip())
    return s


def parse_markdown_table(text: str) -> list[list[str]]:
    """解析 Markdown 管道表格为二维矩阵。"""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    rows: list[list[str]] = []
    for ln in lines:
        if "|" not in ln:
            continue
        if _MD_SEP_RE.match(ln):
            continue
        cells = [normalize_cell(c) for c in ln.strip("|").split("|")]
        if cells:
            rows.append(cells)
    return rows


def parse_html_table(text: str) -> list[list[str]]:
    """解析 HTML table 为二维矩阵（展开 colspan/rowspan 占位）。"""
    soup = BeautifulSoup(text, "html.parser")
    table = soup.find("table")
    if table is None:
        return []

    grid: dict[tuple[int, int], str] = {}
    max_col = 0
    row_idx = 0

    for tr in table.find_all("tr"):
        col_idx = 0
        while (row_idx, col_idx) in grid:
            col_idx += 1
        for cell in tr.find_all(["td", "th"]):
            while (row_idx, col_idx) in grid:
                col_idx += 1
            text_val = normalize_cell(cell.get_text())
            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)
            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[(row_idx + dr, col_idx + dc)] = text_val if dr == 0 and dc == 0 else ""
            col_idx += colspan
            max_col = max(max_col, col_idx)
        row_idx += 1

    if not grid:
        return []

    max_row = max(r for r, _ in grid) + 1
    matrix: list[list[str]] = []
    for r in range(max_row):
        row = [grid.get((r, c), "") for c in range(max_col)]
        matrix.append(row)
    return matrix


def parse_table(text: str) -> list[list[str]]:
    """自动识别 Markdown 或 HTML 表格并解析。"""
    stripped = text.strip()
    if not stripped:
        return []
    if "<table" in stripped.lower():
        rows = parse_html_table(stripped)
        if rows:
            return rows
    if "|" in stripped:
        return parse_markdown_table(stripped)
    return []


def strip_duplicate_header_rows(
    matrix: list[list[str]],
    header_row_count: int = 2,
) -> list[list[str]]:
    """去除连续重复的表头行。"""
    if not matrix or header_row_count <= 0:
        return matrix

    seen: set[tuple[str, ...]] = set()
    result: list[list[str]] = []
    for i, row in enumerate(matrix):
        if i < header_row_count:
            key = tuple(normalize_cell(c) for c in row)
            if key in seen:
                continue
            seen.add(key)
        result.append(row)
    return result


def _rows_equal(a: list[str], b: list[str]) -> bool:
    if len(a) != len(b):
        return False
    return all(normalize_cell(x) == normalize_cell(y) for x, y in zip(a, b))


def hstack_by_label(
    left: list[list[str]] | None,
    right: list[list[str]],
    label_col: int = 0,
) -> list[list[str]]:
    """按标签列横向拼接两个矩阵，去掉右侧重复标签列。"""
    if not right:
        return left or []
    if not left:
        return right

    right_by_label: dict[str, list[str]] = {}
    for row in right:
        if not row:
            continue
        key = normalize_cell(row[label_col]) if label_col < len(row) else ""
        right_by_label[key] = row

    merged: list[list[str]] = []
    used_keys: set[str] = set()
    for lrow in left:
        key = normalize_cell(lrow[label_col]) if label_col < len(lrow) else ""
        rrow = right_by_label.get(key)
        if rrow:
            tail = rrow[label_col + 1 :] if label_col + 1 < len(rrow) else []
            merged.append(lrow + tail)
            used_keys.add(key)
        else:
            merged.append(lrow)

    for key, rrow in right_by_label.items():
        if key not in used_keys:
            merged.append(rrow)
    return merged


def vstack_by_header(
    top: list[list[str]] | None,
    bottom: list[list[str]],
    header_row_count: int = 2,
) -> list[list[str]]:
    """纵向拼接：去掉 bottom 重复表头，并去重重叠数据行。"""
    if not bottom:
        return top or []
    if not top:
        return bottom

    bottom_body = bottom[header_row_count:] if len(bottom) > header_row_count else bottom[:]
    if top and bottom_body and _rows_equal(top[-1], bottom_body[0]):
        bottom_body = bottom_body[1:]
    return top + bottom_body


def apply_merges(
    matrix: list[list[str]],
    merges: list[tuple[int, int, int, int]],
) -> tuple[list[list[str]], set[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    """根据 grid.merges 标记被合并单元格与 span 属性。"""
    skip: set[tuple[int, int]] = set()
    merge_map: dict[tuple[int, int], tuple[int, int]] = {}

    for r0, c0, r1, c1 in merges:
        rowspan = r1 - r0 + 1
        colspan = c1 - c0 + 1
        merge_map[(r0, c0)] = (rowspan, colspan)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) != (r0, c0):
                    skip.add((r, c))

    return matrix, skip, merge_map


def extract_prefix_text(text: str) -> tuple[str, str]:
    """返回 <table> 之前的文本与表格部分。"""
    idx = text.lower().find("<table")
    if idx < 0:
        return text.strip(), ""
    return text[:idx].strip(), text[idx:].strip()


def _is_numeric_label(text: str) -> bool:
    s = normalize_cell(text)
    return s.lstrip("-").isdigit()


def _left_boundary_value(
    global_row: int,
    overlap_left_col: int | None,
    overlap_left: dict[tuple[int, int], str],
    prev_col_range: list[int] | None,
) -> str:
    """取左邻 tile 在交界列上的单元格值（优先 anchor 列，否则向右扫描）。"""
    if not overlap_left or not prev_col_range:
        return ""
    if overlap_left_col is not None:
        val = normalize_cell(overlap_left.get((global_row, overlap_left_col), ""))
        if val:
            return val
    for c in reversed(prev_col_range):
        val = normalize_cell(overlap_left.get((global_row, c), ""))
        if val:
            return val
    return ""


def _row_matches_anchor(
    row: list[str],
    anchor_row: int,
    overlap_top: dict[tuple[int, int], str],
    col_range: list[int],
    *,
    leading_col_skip: int = 0,
) -> bool:
    """判断本地行是否与上方邻块 anchor 行在重叠列上完全一致。"""
    if not row or not col_range or not overlap_top:
        return False
    matched = 0
    for local_j, global_col in enumerate(col_range):
        eff_j = local_j + leading_col_skip
        if eff_j >= len(row):
            break
        left_val = normalize_cell(overlap_top.get((anchor_row, global_col), ""))
        if not left_val:
            continue
        matched += 1
        if normalize_cell(row[eff_j]) != left_val:
            return False
    return matched > 0


def _leading_col_skip_count(
    row: list[str],
    global_row: int,
    *,
    tx: int,
    col_range: list[int],
    tile_label_cols: list[int],
    overlap_left_col: int | None,
    overlap_left: dict[tuple[int, int], str],
    prev_col_range: list[int] | None,
) -> int:
    """横向邻块：跳过视口多出的列，使 row[skip:] 对齐 col_range。"""
    if tx <= 0 or not row or tile_label_cols or not col_range:
        return 0

    left_tail: list[str] = []
    if prev_col_range:
        for c in prev_col_range:
            v = normalize_cell(overlap_left.get((global_row, c), ""))
            if v:
                left_tail.append(v)

    best_skip = 0
    if left_tail:
        for skip in range(1, len(row) + 1):
            prefix = [normalize_cell(row[i]) for i in range(skip)]
            if len(prefix) <= len(left_tail) and left_tail[-len(prefix) :] == prefix:
                best_skip = skip

    count_skip = max(0, len(row) - len(col_range))
    return max(best_skip, count_skip)


def _first_data_local_row(
    local: list[list[str]],
    row_range: list[int],
    tile_header_rows: list[int],
    tile_label_cols: list[int],
    ty: int,
    *,
    overlap_top_row: int | None = None,
    overlap_top: dict[tuple[int, int], str] | None = None,
    col_range: list[int] | None = None,
    tx: int = 0,
    overlap_left_col: int | None = None,
    overlap_left: dict[tuple[int, int], str] | None = None,
    prev_col_range: list[int] | None = None,
) -> int:
    """定位首个应参与映射的本地数据行（跳过表头/列标题/纵向重叠行）。"""
    overlap_top = overlap_top or {}
    overlap_left = overlap_left or {}
    col_range = col_range or []
    label_col = tile_label_cols[0] if tile_label_cols else 0

    def _col_skip(row: list[str], ref_global_row: int) -> int:
        if tx <= 0:
            return 0
        return _leading_col_skip_count(
            row,
            ref_global_row,
            tx=tx,
            col_range=col_range,
            tile_label_cols=tile_label_cols,
            overlap_left_col=overlap_left_col,
            overlap_left=overlap_left,
            prev_col_range=prev_col_range,
        )

    if tile_header_rows:
        start = max(tile_header_rows) + 1
    elif ty == 0:
        start = 1
    else:
        min_rr = min(row_range) if row_range else 0
        if not tile_label_cols:
            start = max(0, len(local) - len(row_range))
            while start < len(local) and overlap_top_row is not None and col_range:
                row = local[start]
                if not row:
                    start += 1
                    continue
                col_skip = _col_skip(row, overlap_top_row or 0)
                if _row_matches_anchor(
                    row,
                    overlap_top_row,
                    overlap_top,
                    col_range,
                    leading_col_skip=col_skip,
                ):
                    start += 1
                    continue
                break
            return start

        for i, row in enumerate(local):
            if not row:
                continue
            col_skip = _col_skip(row, overlap_top_row or 0)
            if overlap_top_row is not None:
                anchor_label = normalize_cell(
                    overlap_top.get((overlap_top_row, label_col), "")
                )
                row_label = (
                    normalize_cell(row[label_col])
                    if label_col < len(row)
                    else normalize_cell(row[0])
                )
                if anchor_label and row_label == anchor_label:
                    continue
                if col_range and _row_matches_anchor(
                    row,
                    overlap_top_row,
                    overlap_top,
                    col_range,
                    leading_col_skip=col_skip,
                ):
                    continue
            label = (
                normalize_cell(row[label_col])
                if label_col < len(row)
                else normalize_cell(row[0])
            )
            if _is_numeric_label(label):
                if int(label) < min_rr:
                    continue
                return i
        return 1 if len(local) > 1 else 0

    while start < len(local):
        row = local[start]
        if not row:
            start += 1
            continue
        if not tile_label_cols and all(
            _is_numeric_label(c) for c in row if normalize_cell(c)
        ):
            start += 1
            continue
        break
    return start


def _local_row_to_global(
    local_i: int,
    row: list[str],
    *,
    row_range: list[int],
    tile_header_rows: list[int],
    grid_header_rows: list[int],
    data_start: int,
    tx: int = 0,
) -> int | None:
    """将本地行映射到全局逻辑行索引。"""
    if not row_range:
        return None

    tile_header_set = set(tile_header_rows)
    if local_i in tile_header_set:
        hdr_idx = tile_header_rows.index(local_i)
        if hdr_idx < len(row_range):
            return row_range[hdr_idx]
        return row_range[0]

    if local_i < data_start:
        if grid_header_rows:
            return grid_header_rows[0]
        return row_range[0]

    # 横向邻块按 row_range 位置对齐，避免把 overlap 列数值误当地理行号
    if tx <= 0 and row and _is_numeric_label(row[0]):
        label = int(normalize_cell(row[0]))
        if tile_header_rows:
            return label + len(grid_header_rows)
        return label

    data_idx = local_i - data_start
    header_slots = len([r for r in row_range if r in set(grid_header_rows)])
    pos = header_slots + data_idx
    if pos < len(row_range):
        return row_range[pos]
    return None


def place_local_to_global(
    local: list[list[str]],
    row_range: list[int],
    col_range: list[int],
    meta: dict,
    grid_header_rows: list[int],
    grid_label_cols: list[int],
    *,
    overlap_left_col: int | None = None,
    overlap_left: dict[tuple[int, int], str] | None = None,
    overlap_top_row: int | None = None,
    overlap_top: dict[tuple[int, int], str] | None = None,
    prev_col_range: list[int] | None = None,
) -> dict[tuple[int, int], str]:
    """将 tile 本地矩阵映射到全局 (row, col) 单元格。"""
    if not local or not row_range or not col_range:
        return {}

    tile_header_rows = list(meta.get("header_rows") or [])
    tile_label_cols = list(meta.get("label_cols") or [])
    grid_pos = meta.get("tile_grid_pos") or [0, 0]
    tx = int(grid_pos[0]) if grid_pos else 0
    ty = int(grid_pos[1]) if len(grid_pos) > 1 else 0

    overlap_left = overlap_left or {}
    overlap_top = overlap_top or {}

    data_start = _first_data_local_row(
        local,
        row_range,
        tile_header_rows,
        tile_label_cols,
        ty,
        overlap_top_row=overlap_top_row,
        overlap_top=overlap_top,
        col_range=col_range,
        tx=tx,
        overlap_left_col=overlap_left_col,
        overlap_left=overlap_left,
        prev_col_range=prev_col_range,
    )

    cells: dict[tuple[int, int], str] = {}
    for local_i, row in enumerate(local):
        if not row:
            continue
        global_row = _local_row_to_global(
            local_i,
            row,
            row_range=row_range,
            tile_header_rows=tile_header_rows,
            grid_header_rows=grid_header_rows,
            data_start=data_start,
            tx=tx,
        )
        if global_row is None:
            continue

        leading_col_skip = _leading_col_skip_count(
            row,
            global_row,
            tx=tx,
            col_range=col_range,
            tile_label_cols=tile_label_cols,
            overlap_left_col=overlap_left_col,
            overlap_left=overlap_left,
            prev_col_range=prev_col_range,
        )

        for local_j, val in enumerate(row):
            if local_j < leading_col_skip:
                continue
            if tile_label_cols:
                if local_j >= len(col_range):
                    continue
                global_col = col_range[local_j]
            else:
                eff_j = local_j - leading_col_skip
                if eff_j < 0 or eff_j >= len(col_range):
                    continue
                global_col = col_range[eff_j]

            cells[(global_row, global_col)] = normalize_cell(val)

    return cells


def cells_to_matrix(cells: dict[tuple[int, int], str], n_rows: int, n_cols: int) -> list[list[str]]:
    """将稀疏单元格字典展开为二维矩阵。"""
    matrix: list[list[str]] = []
    for r in range(n_rows):
        matrix.append([cells.get((r, c), "") for c in range(n_cols)])
    return matrix


def build_gt_style_header(
    matrix: list[list[str]],
    caption: str = "",
) -> tuple[list[list[str]], list[tuple[int, int, int, int]], list[int]]:
    """构建 GT 风格双行表头：标签列 rowspan + 标题 colspan + 年龄行。"""
    if not matrix:
        return [], [], []

    n_cols = max(len(row) for row in matrix)
    padded = [row + [""] * (n_cols - len(row)) for row in matrix]

    label = padded[0][0]
    age_cells = padded[0][1:]
    if not age_cells or not all(
        _is_numeric_label(c) for c in age_cells if normalize_cell(c)
    ):
        merges = infer_merges(padded, None, [0], [0])
        return padded, merges, [0]

    cap = normalize_cell(caption)
    row0 = [label, cap] + [""] * max(0, n_cols - 2)
    row1 = [""] + age_cells
    new_matrix = [row0, row1] + padded[1:]

    merges: list[tuple[int, int, int, int]] = [(0, 0, 1, 0)]
    if n_cols > 1:
        merges.append((0, 1, 0, n_cols - 1))
    return new_matrix, merges, [0]


def infer_merges(
    matrix: list[list[str]],
    grid_merges: list[tuple[int, int, int, int]] | None,
    header_rows: list[int] | None,
    label_cols: list[int] | None,
) -> list[tuple[int, int, int, int]]:
    """推断 colspan/rowspan；优先使用 grid.merges，并检测副标题行。"""
    merges = list(grid_merges or [])
    if merges:
        return merges

    if not matrix:
        return []

    n_cols = len(matrix[0]) if matrix else 0
    header_set = set(header_rows or [0])

    for r, row in enumerate(matrix):
        if r not in header_set or not row:
            continue
        non_empty = [i for i, c in enumerate(row) if normalize_cell(c)]
        if len(non_empty) == 1 and non_empty[0] == 0:
            text = normalize_cell(row[0])
            if text and all(not normalize_cell(row[c]) for c in range(1, n_cols)):
                merges.append((r, 0, r, n_cols - 1))
    return merges


def to_gt_html(
    matrix: list[list[str]],
    *,
    merges: list[tuple[int, int, int, int]] | None = None,
    header_rows: list[int] | None = None,
    compact: bool = True,
) -> str:
    """输出 GT 风格 HTML 表格。"""
    if not matrix:
        return ""

    header_set = set(header_rows or [0])
    _, skip, merge_map = apply_merges(matrix, merges or [])

    lines = ['<table border="1" cellpadding="8" cellspacing="0">']
    for r, row in enumerate(matrix):
        cells: list[str] = []
        for c, cell in enumerate(row):
            if (r, c) in skip:
                continue
            tag = "th" if r in header_set else "td"
            rowspan, colspan = merge_map.get((r, c), (1, 1))
            attrs = ""
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            cells.append(f"<{tag}{attrs}>{normalize_cell(cell)}</{tag}>")
        if compact:
            lines.append("      <tr>" + "".join(cells) + "</tr>")
        else:
            lines.append("      <tr>")
            lines.extend(cells)
            lines.append("</tr>")
    lines.append("</table>")
    return "\n".join(lines)
