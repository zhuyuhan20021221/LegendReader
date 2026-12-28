"""Single-run aggregation of task results into aggregate.json."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from metrics import load_jsonl, score_run  # noqa: E402

TASKS = ("t1", "t2", "t3", "t4", "t5", "t6", "t7")
CORE_KEYS = {
    "t1": ("count_score", "em", "mae"),
    "t2": ("em",),
    "t3": ("mean_iou", "acc@0.5", "acc@0.75"),
    "t4": ("p", "r", "f1", "micro_cer", "missed_units"),
    "t5": ("age_acc", "litho_acc", "joint_acc"),
    "t6": ("accuracy",),
    "t7": ("strict_f1", "unit_usability"),
}
PRIMARY_SCORE_KEYS = {
    "t1": "count_score", "t2": "em", "t3": "mean_iou", "t4": "f1",
    "t5": "joint_acc", "t6": "accuracy", "t7": "strict_f1",
}
OVERALL_WEIGHTS = {
    "t1": 0.05, "t2": 0.05, "t3": 0.15, "t4": 0.15,
    "t5": 0.15, "t6": 0.15, "t7": 0.30,
}


def _efficiency(rows):
    inp = outp = tot = 0
    lat, costs = [], []
    for r in rows:
        u = r.get("usage")
        items = u if isinstance(u, list) else [u]
        for d in items:
            if not isinstance(d, dict):
                continue
            inp += int(d.get("prompt_tokens") or 0)
            outp += int(d.get("completion_tokens") or 0)
            tot += int(d.get("total_tokens") or 0)
            if d.get("cost") is not None:
                costs.append(d["cost"])
        if r.get("latency_s") is not None:
            try:
                lat.append(float(r["latency_s"]))
            except (TypeError, ValueError):
                pass
    return {
        "input_tokens": inp,
        "output_tokens": outp,
        "total_tokens": tot,
        "latency_s": {"mean": sum(lat) / len(lat) if lat else None, "n": len(lat)},
        "cost": sum(costs) if costs else None,
    }


def aggregate(system, model=None, tasks_dir=None, results_dir=None):
    if "/" in str(system):
        sys_part, model_part = str(system).split("/", 1)
        system = sys_part
        if not model:
            model = model_part
    if not model:
        raise ValueError("model is required: use --system <system>/<model> or --model")
    system = str(system)
    model = str(model)
    tasks_dir = Path(tasks_dir) if tasks_dir is not None else ROOT / "tasks"
    results_dir = Path(results_dir) if results_dir is not None else ROOT / "results"
    model_dir = results_dir / system / model

    tasks_out = {}
    for task in TASKS:
        task_dir = tasks_dir / task
        files = sorted(task_dir.glob("*.jsonl")) if task_dir.is_dir() else []
        insts = []
        for f in files:
            insts.extend(load_jsonl(f))
        if not insts:
            continue
        res_path = model_dir / f"{task}.jsonl"
        if not res_path.is_file():
            continue
        rows = load_jsonl(res_path)
        ids = {r["instance_id"] for r in insts}
        rows = [r for r in rows if r.get("instance_id") in ids]
        agg = score_run(task, insts, rows)
        metrics = {
            k: v for k, v in agg.items()
            if not k.startswith("parse_")
            and k not in ("n_instances", "n_scored", "n_defaulted")
        }
        buckets = {k: v for k, v in agg.items() if k.startswith("parse_")}
        ptotal = sum(buckets.values())
        parse = {
            "buckets": buckets,
            "fail_ratio": ((ptotal - buckets.get("parse_ok", 0)) / ptotal
                           if ptotal else 0.0),
        }
        block = {
            "n_instances": agg.get("n_instances", len(insts)),
            "n_scored": agg.get("n_scored"),
            "n_defaulted": agg.get("n_defaulted"),
            "metrics": metrics,
            "parse": parse,
            "efficiency": _efficiency(rows),
        }
        if task == "t7" and "gt_outcomes" in metrics:
            block["gt_outcomes"] = metrics["gt_outcomes"]
        tasks_out[task] = block

    task_scores = {}
    for task in TASKS:
        if task not in tasks_out:
            continue
        key = PRIMARY_SCORE_KEYS[task]
        val = tasks_out[task]["metrics"].get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            task_scores[task] = 100.0 * val

    overall = {"weights": dict(OVERALL_WEIGHTS)}
    if set(task_scores) == set(TASKS):
        overall["score"] = sum(OVERALL_WEIGHTS[t] * task_scores[t] for t in TASKS)
    else:
        overall["score"] = None

    return {
        "system": system,
        "model": model,
        "tasks": tasks_out,
        "task_scores": task_scores,
        "overall": overall,
    }


def write_output(out, results_dir=None):
    results_dir = Path(results_dir) if results_dir is not None else ROOT / "results"
    path = results_dir / out["system"] / out["model"] / "aggregate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description="Aggregate single-run results to aggregate.json")
    ap.add_argument("--system", required=True, help="<system>/<model> or system name with --model")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tasks-dir", "--tasks_dir", dest="tasks_dir",
                    default=str(ROOT / "tasks"))
    ap.add_argument("--results-dir", "--results_dir", dest="results_dir",
                    default=str(ROOT / "results"))
    a = ap.parse_args()
    try:
        out = aggregate(a.system, a.model, a.tasks_dir, a.results_dir)
    except ValueError as exc:
        ap.error(str(exc))
    path = write_output(out, a.results_dir)
    score = out["overall"]["score"]
    print(f"{out['system']}/{out['model']}: overall={score} tasks={list(out['tasks'])}")
    print(f"written: {path}")


if __name__ == "__main__":
    main()
