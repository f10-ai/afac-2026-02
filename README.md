# FinixDoc Framework

面向长文档 / 大表格 OCR 解析的**策略插件化实验框架**，支持通过 YAML 配置切换 preprocess → structure → split → merge → format 各阶段策略与 trick，便于 ablation 对比。

## 目录结构

```
finixdoc-framework/
├── data/                  # 数据集（images + mds）
├── test/
│   ├── samples/           # 样本副本或 symlink
│   ├── sample_manifest.yaml
│   └── logs/              # 运行日志（split / merge / format）
├── strategy/
│   ├── core/              # 注册表、上下文、pipeline、日志
│   ├── tools/             # 各阶段具体实现
│   ├── configs/base.yaml  # 默认实验配置
│   └── run.py             # CLI 入口
├── requirements.txt
└── README.md
```

## 快速开始

```bash
cd finixdoc-framework
pip install -r requirements.txt

# 查看帮助
python strategy/run.py --help

# 仅验证 run 目录创建
python strategy/run.py --dry-run

# 单张图像（split 阶段无需 VLM API）
python strategy/run.py --input path/to/doc.png --stage split

# 带 GT 的完整 pipeline
python strategy/run.py --input doc.png --gt doc.md --stage all

# 批量样本（需先填写 test/sample_manifest.yaml）
python strategy/run.py --samples --stage split
```

## Run 目录命名

每次实验输出目录格式：

```
run_{idx}__{strategy}__{tricks}__{timestamp}/
```

例如：`run_0001__density_adaptive__full_coverage+table_atomic__20250618_103000/`

split 阶段产物包括：`config_snapshot.yaml`、`plan.json`、`metrics.json`、`chunks_images/`、`chunks_md/`、`overlay/tiles_overlay.png`。

## 配置说明

编辑 `strategy/configs/base.yaml`：

| 字段 | 含义 |
|------|------|
| `strategies.*` | 各阶段策略名（须在 Registry 中已注册） |
| `tricks.*` | 各阶段 pre/post trick 名称列表 |
| `params.*` | 策略/trick 参数字典 |
| `vlm.enabled` | 是否调用 FinixDoc VLM API |
| `vlm.url` | API 地址（默认 FinixDoc `call_with_file`） |
| `vlm.user_id` / `vlm.api_key` | 凭证默认值，可被环境变量覆盖 |

FinixDoc VLM 使用 **multipart/form-data** 上传，**不发送 prompt**：

```bash
curl -X POST 'https://finixdocapi.alipay.com/api/finix_doc/call_with_file' \
  -F 'userId=finixB2002' \
  -F 'apiKey=F935A5503983FB19F26FA3F00A94EBF9' \
  -F 'fileName=finixdoc.png' \
  -F 'file=@/path/to/finixdoc.png'
```

每次调用仅 `fileName` 与 `file` 路径不同；响应 JSON 中解析 Markdown 文本。

环境变量（可选，覆盖 `base.yaml` 默认值）：

- `FINIXDOC_USER_ID` — 用户 ID（默认 `finixB2002`）
- `FINIXDOC_API_KEY` — API 密钥
- `FINIXDOC_API_URL` — API 完整 URL

## 如何新增策略（ablation）

1. 在对应 `tools/*.py` 中用装饰器注册：

```python
from strategy.core.registry import SPLIT

@SPLIT.register("my_strategy")
def split_my_strategy(ctx, elements):
    ...
    return ChunkPlan(...)
```

2. 在 `base.yaml` 的 `strategies.split` 改为 `my_strategy`。

3. 运行对比：`python strategy/run.py --input sample.png --stage split`

## 如何新增 Trick

```python
from strategy.core.trick import register_trick

@register_trick("split", "post", "my_trick")
def trick_my_trick(plan, ctx, params):
    return plan  # 变换后返回
```

在 `base.yaml` 的 `tricks.split` 列表中加入 `my_trick`。

## 已注册 Baseline

| 阶段 | 策略 | 说明 |
|------|------|------|
| preprocess | `default` | RGB 转换；trick: crop_margin, deskew, to_png |
| structure | `hybrid_cv` | CV 投影块检测；trick: filter_small 等 |
| split | `density_adaptive` | 空白谷值 + 表格原子化 |
| merge | `sequential`, `anchor_2d` | 顺序拼接 / 表格 2D anchor |
| format | `gt_align` | GT 对齐 + 表格 HTML 等 trick |

## 指标

- `ned()` — 归一化编辑距离
- `table_teds()` — 简化表格 F1
- split/merge 阶段自动写入 `metrics.json`

## 注意事项

- 无 API Key 时 merge 阶段使用占位 Markdown，**split 阶段可独立运行**。
- 仅修改 `finixdoc-framework/` 目录内文件；数据路径请在 manifest 或 CLI 参数中填写。
# afac-2026-02
