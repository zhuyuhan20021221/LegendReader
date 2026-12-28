#!/usr/bin/env python3
"""Unified GeolegendBenchmark CLI: prepare / check / pipeline."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import render  # noqa: E402
import systems  # noqa: E402

TASKS = ("t1", "t2", "t3", "t4", "t5", "t6", "t7")


def build_parser():
    ap = argparse.ArgumentParser(prog="bench.py", description="GeolegendBenchmark CLI")
    sub = ap.add_subparsers(dest="command")
    for name in ("check", "prepare"):
        sp = sub.add_parser(name, help=f"{name} public data and assets")
        sp.add_argument("--root", default=str(ROOT))
        sp.add_argument("--tasks", default=",".join(TASKS))
    pp = sub.add_parser("pipeline", help="run benchmark pipeline")
    pp.add_argument("--system", default="direct", choices=("direct", "legendreader"))
    pp.add_argument("--model", default=None)
    pp.add_argument("--root", default=str(ROOT))
    pp.add_argument("--runs-root", "--runs_root", dest="runs_root", default=None)
    pp.add_argument("--results-dir", "--results_dir", dest="results_dir", default=None)
    pp.add_argument("--tasks", default=",".join(TASKS))
    pp.add_argument("--limit", type=int, default=None)
    pp.add_argument("--workers", type=int, default=1)
    pp.add_argument("--no-partition", action="store_true",
                    help="ablation: read the full page without model layout partitioning")
    pp.add_argument("--model-text-box", action="store_true",
                    help="ablation: predict description boxes with the model instead of OCR")
    return ap


def _norm_tasks(v):
    if isinstance(v, str):
        return tuple(x.strip() for x in v.split(",") if x.strip())
    return tuple(v)


def _load_task_instances(root, task):
    d = Path(root) / "tasks" / task
    out = []
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _resolve_page_image(root, rel):
    if not rel:
        return None
    root = Path(root)
    p = Path(str(rel))
    candidates = [p] if p.is_absolute() else [root / p]
    for cand in candidates:
        if cand.is_file():
            return cand
    if not p.is_absolute():
        for sub in ("usgs", "cgs"):
            cand = root / "images" / sub / p.name
            if cand.is_file():
                return cand
    return None


def _data_problems(root, tasks):
    root = Path(root)
    problems = []
    for task in tasks:
        task_dir = root / "tasks" / task
        files = sorted(task_dir.glob("*.jsonl")) if task_dir.is_dir() else []
        insts = []
        for f in files:
            rows = []
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
            if not rows:
                problems.append(f"empty task file: {f}")
            insts.extend(rows)
        if not files or not insts:
            problems.append(f"task {task} has no instances under {task_dir}")
            continue
        for inst in insts:
            image = inst.get("image") if isinstance(inst.get("image"), dict) else {}
            page = image.get("page")
            if not page or _resolve_page_image(root, page) is None:
                problems.append(f"missing image for {inst.get('instance_id')}: {page}")
            pid = inst.get("page_id")
            if not pid or not (root / "gt" / f"{pid}.json").is_file():
                problems.append(f"missing gt for page {pid}")
    return problems


def _cmd_check(args):
    tasks = _norm_tasks(args.tasks)
    problems = _data_problems(args.root, tasks)
    for p in problems:
        print(p)
    return 1 if problems else 0


def _cmd_prepare(args):
    root = Path(args.root)
    tasks = _norm_tasks(args.tasks)
    problems = _data_problems(root, tasks)
    if not problems:
        return 0
    import time
    import huggingface_hub

    repo_id = "nanjinglongpao/GeolegendBenchmark"
    prefixes = ("images/", "gt/", "tasks/")
    for attempt in range(3):
        try:
            huggingface_hub.snapshot_download(
                repo_id, repo_type="dataset", local_dir=str(root),
                allow_patterns=[f"{prefix}*" for prefix in prefixes], max_workers=8)
            break
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"HF download interrupted ({type(exc).__name__}); retrying {attempt + 2}/3")
            time.sleep(2 ** attempt)
    problems_after = _data_problems(root, tasks)
    for p in problems_after:
        print(p)
    return 1 if problems_after else 0


def _cmd_pipeline(args):
    from concurrent.futures import ThreadPoolExecutor

    root = Path(args.root)
    runs_root = Path(args.runs_root) if args.runs_root else root / "runs"
    system_kind = args.system
    if args.no_partition and args.model_text_box:
        print("--no-partition and --model-text-box are mutually exclusive")
        return 1
    if system_kind != "legendreader" and (args.no_partition or args.model_text_box):
        print("ablation switches require --system legendreader")
        return 1
    ablation = ("no_partition" if args.no_partition else
                "model_text_box" if args.model_text_box else "full")
    model = args.model
    if not model:
        try:
            from legendreader import config as lr_config
            model = str(getattr(lr_config, "MODEL", "default"))
        except Exception:
            model = "default"
    limit = getattr(args, "limit", None)
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    tasks = _norm_tasks(args.tasks)
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        print(f"unknown tasks: {unknown}")
        return 1

    problems = _data_problems(root, tasks)
    if problems:
        for p in problems:
            print(p)
        return 1

    cache_dir = runs_root / "render_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    insts_by_task = {}
    for t in tasks:
        insts = _load_task_instances(root, t)
        if limit is not None and limit > 0:
            insts = insts[:limit]
        insts_by_task[t] = insts
    page_ids = []
    for t in tasks:
        for inst in insts_by_task[t]:
            pid = inst.get("page_id")
            if pid not in page_ids:
                page_ids.append(pid)

    results_root = Path(args.results_dir) if getattr(args, "results_dir", None) else root / "results"
    result_system = system_kind if ablation == "full" else f"{system_kind}_{ablation}"
    model_dir = results_root / result_system / model
    model_dir.mkdir(parents=True, exist_ok=True)

    evidence_by_page = {}
    if system_kind == "legendreader":
        for pid in page_ids:
            try:
                ev = systems.extract_page_evidence(
                    page_id=pid, root=root, runs_root=runs_root, model=model,
                    no_partition=args.no_partition, model_text_box=args.model_text_box)
            except Exception as exc:
                print(f"evidence extraction failed for {pid}: {type(exc).__name__}: {exc}")
                ev = {"page_id": pid, "records": None}
            if not isinstance(ev, dict):
                ev = {"page_id": pid, "records": None}
            evidence_by_page[pid] = ev

    rendered_paths = {}
    for t in tasks:
        for inst in insts_by_task[t]:
            if (inst.get("image") or {}).get("render"):
                cached = render.render_cached(inst, root=root, cache_dir=cache_dir)
                rendered_paths[inst["instance_id"]] = str(cached)

    client = systems.make_http_client(model)

    for t in tasks:
        out_path = model_dir / f"{t}.jsonl"
        existing_kept = {}
        if out_path.is_file():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("parse_status") != "error" and "instance_id" in r:
                        existing_kept[r["instance_id"]] = r

        todo = [inst for inst in insts_by_task[t]
                if inst["instance_id"] not in existing_kept]

        def _one(inst):
            pid = inst.get("page_id")
            ev = evidence_by_page.get(pid) if system_kind == "legendreader" else None
            view = systems.build_answer_input(system_kind, inst, evidence=ev)
            if inst["instance_id"] in rendered_paths:
                view = dict(view)
                img = dict(view.get("image") or {})
                img["rendered_cache"] = rendered_paths[inst["instance_id"]]
                view["image"] = img
            row = systems.answer_instance(
                system_kind, view, client=client, evidence=ev, model=model,
                ablation=ablation,
            )
            row["instance_id"] = inst["instance_id"]
            return row

        if workers > 1 and len(todo) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                new_rows = list(pool.map(_one, todo))
        else:
            new_rows = [_one(inst) for inst in todo]

        merged = dict(existing_kept)
        for r in new_rows:
            merged[r["instance_id"]] = r
        rows = [merged[inst["instance_id"]] for inst in insts_by_task[t]
                if inst["instance_id"] in merged]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        out_path.write_text(payload, encoding="utf-8")

    import aggregate as aggregate_mod
    out = aggregate_mod.aggregate(
        result_system, model, tasks_dir=root / "tasks", results_dir=results_root)
    aggregate_mod.write_output(out, results_root)
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "prepare":
            return _cmd_prepare(args)
        if args.command == "pipeline":
            return _cmd_pipeline(args)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
