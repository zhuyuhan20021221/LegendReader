# LegendReader

[English](README.md) | **简体中文**

LegendReader 是一种从地质图例页中提取结构化页面级证据的方法。Benchmark 数据公开在 Hugging Face 的 [`nanjinglongpao/GeolegendBenchmark`](https://huggingface.co/datasets/nanjinglongpao/GeolegendBenchmark)，本仓库包含 LegendReader 方法实现与评测流程。

## 方法流程

LegendReader 对每一页图例执行五个阶段：

1. **S1 首行观测**：多模态模型观察整页图例，报告每个图例单元描述文字的首行。
2. **S2 OCR 锚定**：OCR 在独立的 PaddleOCR 环境中运行；首行观测结果与 OCR 文本行对齐，形成定位锚点。
3. **S3 自主版面分割**：多模态模型根据整页图像和首行锚点，将页面划分为互不重叠的矩形子图（chunks）。
4. **S4 分离读取**：对每个子图分别调用一次模型——在 1× 裁片上转录完整描述文字，在 2× 裁片上定位图形符号框。符号框还原到整页坐标，描述框通过 OCR 文本行对齐得到。
5. **S5 证据组装**：将子图结果组装为页面级证据记录：
   ```json
   {"evidence_id": "ev-00001", "symbol": [x1, y1, x2, y2], "text": [x1, y1, x2, y2], "desc": "..."}
   ```

在 Benchmark 评测中，同一个回答模型可以直接根据题面图像回答（`direct`），也可以附加 LegendReader 页面证据后回答（`legendreader`）。

## 环境安装

主环境：

```bash
conda create -n legend_prog python=3.11 -y
conda activate legend_prog
pip install -r requirements.txt
```

LegendReader OCR 环境（PaddleOCR 必须在独立 Python 进程中运行）：

```bash
conda create -n paddleocr python=3.11 -y
conda activate paddleocr
pip install -r requirements-ocr.txt
conda activate legend_prog
export OCR_ENV_PY="$(conda info --base)/envs/paddleocr/bin/python"
```

设置 OpenCode Go API Key：

```bash
export OPENCODE_GO_API_KEY="<your-key>"
```

密钥只从环境变量读取，不会写入代码或结果文件。

## 准备数据

在仓库根目录运行：

```bash
python eval/bench.py prepare
python eval/bench.py check
```

`prepare` 会从 Hugging Face 下载缺失的 Benchmark 文件到：

```text
images/<usgs|cgs>/<page_id>.png
gt/<page_id>.json
tasks/t1..t7/*.jsonl
```

`check` 检查任务文件、题目引用的图片和 GT 文件是否齐全。如需要镜像，可在运行 `prepare` 前设置 `HF_ENDPOINT`。

## 运行评测

Direct 基线：

```bash
python eval/bench.py pipeline --system direct --model hy4-flash --workers 4
```

LegendReader：

```bash
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4
```

常用选项：

- `--tasks t1,t2,...`：只运行指定任务；
- `--workers N`：并发数；
- `--limit N`：每个任务只运行前 N 条，适合快速流程测试；
- `--runs-root PATH`：渲染缓存和 LegendReader 页级证据缓存目录，默认为 `runs/`；
- `--results-dir PATH`：预测与聚合输出目录，默认为 `results/`。做小规模快速测试时建议指向临时目录，避免覆盖仓库中的正式结果。

`pipeline` 会按需渲染 T5/T6 题面、调用模型、解析答案、评分已运行任务，并写出 `aggregate.json`。

## 消融系统

两种消融默认均运行完整 Benchmark，并使用独立的证据缓存和结果目录：

```bash
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4 --no-partition
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4 --model-text-box
```

- `--no-partition`：跳过模型版面划分，文本与符号均直接读取原始尺度的整页图像；结果写入 `results/legendreader_no_partition/<model>/`。
- `--model-text-box`：保留自主版面划分，由模型预测描述框，替代 OCR 文字行框合成；结果写入 `results/legendreader_model_text_box/<model>/`。

两个开关互斥，且只能与 `--system legendreader` 一起使用。不指定开关时，沿用原 LegendReader 流程和结果路径。

## 结果目录

```text
results/
├── direct/
│   └── <model>/
│       ├── t1.jsonl
│       ├── ...
│       ├── t7.jsonl
│       └── aggregate.json
└── legendreader/
    └── <model>/
        ├── t1.jsonl
        ├── ...
        ├── t7.jsonl
        └── aggregate.json
```

每条预测记录包含 `instance_id`、`answer`、`raw`、`parse_status`、`finish_reason`、`model`、`usage`、`latency_s` 和 `run_config`。`aggregate.json` 保存各任务指标、解析统计、百分制任务分和加权 Overall 分数。

## 评测任务

- **T1** 图例单元计数（`count_score`）
- **T2** 符号视觉属性选择题（`em`）
- **T3** 符号框定位（`mean_iou`）
- **T4** 全页描述文字转录（`f1`，CER ≤ 0.5 匹配）
- **T5** 高亮符号属性读取，按 `required_fields` 判定（`joint_acc`）
- **T6** 目标符号与候选描述匹配（`accuracy`）
- **T7** 符号框、文字框与描述的完整结构化抽取（`strict_f1`）

Overall 权重：T1 0.05、T2 0.05、T3 0.15、T4 0.15、T5 0.15、T6 0.15、T7 0.30。

## 仓库结构

```text
legendreader/       # 页面级共享证据提取流程
eval/               # 命令行、模型系统、评分、聚合与渲染
eval/assets/        # T6 候选标题使用的固定字体
results/            # 最终预测与聚合 JSON 文件
```
