# LegendReader

**English** | [简体中文](README.zh-CN.md)

LegendReader is a method for extracting structured, page-level evidence from geological map legends. The benchmark data is published on Hugging Face as [`nanjinglongpao/GeolegendBenchmark`](https://huggingface.co/datasets/nanjinglongpao/GeolegendBenchmark); this repository contains the LegendReader implementation and the evaluation pipeline.

## Method

LegendReader processes one legend page through five stages:

1. **S1 — First-line observation**: the multimodal model observes the full page and reports the first line of each legend-unit description.
2. **S2 — OCR anchoring**: OCR runs in an isolated PaddleOCR environment; the observed first lines are aligned to OCR text lines to form anchors.
3. **S3 — Autonomous layout partition**: the multimodal model receives the page and the first-line anchors and partitions the page into non-overlapping rectangular chunks.
4. **S4 — Split reading**: for each chunk, one call transcribes the full description text from the 1× crop, and another call locates the graphic symbol box from the 2× crop. Symbol boxes are restored to page coordinates; description boxes are aligned to OCR lines.
5. **S5 — Evidence assembly**: chunk results are assembled into page-level evidence records:
   ```json
   {"evidence_id": "ev-00001", "symbol": [x1, y1, x2, y2], "text": [x1, y1, x2, y2], "desc": "..."}
   ```

For benchmark evaluation, the same answerer model answers each task prompt either directly from the page (`direct`) or with LegendReader page evidence appended (`legendreader`).

## Installation

Main environment:

```bash
conda create -n legend_prog python=3.11 -y
conda activate legend_prog
pip install -r requirements.txt
```

LegendReader OCR environment (PaddleOCR must run in a separate Python process):

```bash
conda create -n paddleocr python=3.11 -y
conda activate paddleocr
pip install -r requirements-ocr.txt
conda activate legend_prog
export OCR_ENV_PY="$(conda info --base)/envs/paddleocr/bin/python"
```

Set the OpenCode Go API key:

```bash
export OPENCODE_GO_API_KEY="<your-key>"
```

The key is read only from the environment; it is never written into code or results.

## Prepare data

Run from the repository root:

```bash
python eval/bench.py prepare
python eval/bench.py check
```

`prepare` downloads missing benchmark files from Hugging Face into:

```text
images/<usgs|cgs>/<page_id>.png
gt/<page_id>.json
tasks/t1..t7/*.jsonl
```

`check` validates that task files, referenced images, and GT files are present. If a network mirror is needed, set `HF_ENDPOINT` before running `prepare`.

## Run evaluation

Direct baseline:

```bash
python eval/bench.py pipeline --system direct --model hy4-flash --workers 4
```

LegendReader:

```bash
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4
```

Useful options:

- `--tasks t1,t2,...` — run selected tasks;
- `--workers N` — parallelism;
- `--limit N` — run a limited number of instances per task (useful for smoke tests);
- `--runs-root PATH` — directory for render and LegendReader evidence caches (default: `runs/`);
- `--results-dir PATH` — directory for predictions and aggregates (default: `results/`). Use a temporary directory when running smoke tests so the committed results are not overwritten.

The pipeline renders T5/T6 inputs on demand, calls the selected system, parses answers, scores all executed tasks, and writes `aggregate.json`.

## Ablation systems

Both ablations run the complete benchmark by default and use independent evidence caches and result directories:

```bash
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4 --no-partition
python eval/bench.py pipeline --system legendreader --model hy4-flash --workers 4 --model-text-box
```

- `--no-partition` skips model layout partitioning and reads one full-page chunk at its original scale for both text and symbols. Results are written to `results/legendreader_no_partition/<model>/`.
- `--model-text-box` keeps autonomous partitioning but asks the model to predict each description box instead of composing it from OCR lines. Results are written to `results/legendreader_model_text_box/<model>/`.

The two switches are mutually exclusive and require `--system legendreader`. Without a switch, the original LegendReader pipeline and result paths are used.

## Results layout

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

Each prediction JSONL row includes `instance_id`, `answer`, `raw`, `parse_status`, `finish_reason`, `model`, `usage`, `latency_s`, and `run_config`. `aggregate.json` stores per-task metrics, parse statistics, task scores (0–100), and the weighted Overall score.

## Evaluation tasks

- **T1** Unit counting (`count_score`)
- **T2** Visual attribute multiple choice (`em`)
- **T3** Symbol box localization (`mean_iou`)
- **T4** Full-page description transcription (`f1`, CER ≤ 0.5 matching)
- **T5** Highlighted-symbol attribute reading with `required_fields` (`joint_acc`)
- **T6** Target-symbol to candidate-description matching (`accuracy`)
- **T7** Structured unit extraction with symbol box, text box, and description (`strict_f1`)

Overall weights: T1 0.05, T2 0.05, T3 0.15, T4 0.15, T5 0.15, T6 0.15, T7 0.30.

## Repository layout

```text
legendreader/       # shared page-level evidence extraction pipeline
eval/               # CLI, systems, metrics, aggregation, rendering
eval/assets/        # fixed font used for T6 candidate headers
results/            # final prediction and aggregate JSON files
```
