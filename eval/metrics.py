"""Programmatic scoring for the seven benchmark tasks (T1-T7).

Uses stdlib plus rapidfuzz when available (pure-Python edit distance fallback).
"""
import argparse
import ast
import json
import unicodedata
from collections import Counter

try:
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:
    _Lev = None

TASKS = ("t1", "t2", "t3", "t4", "t5", "t6", "t7")
_T2_SUBTYPES = ("color_single", "color_multi", "geometry")
_GEOMS = ("point", "line", "area")
T7_OUTCOMES = (
    "strict",
    "missing_unit",
    "symbol_localisation",
    "text_localisation",
    "transcription",
)


def norm(s):
    """Shared text normalisation: NFKC, lowercase, strip punctuation."""
    s = unicodedata.normalize("NFKC", s).lower().replace("−", "-")
    return "".join(c for c in s if unicodedata.category(c)[0] != "P")


def ed(a, b):
    if _Lev is not None:
        return _Lev.distance(a, b)
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pg, gg):
    m = max(len(pg), len(gg))
    return ed(pg, gg) / m if m else 0.0


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    if inter <= 0:
        return 0.0
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _box4(v):
    """Keep only numeric four-element boxes as [float, ...]; malformed -> None."""
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return None


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


# ---- T1 counting: relative count score (primary) plus EM / MAE ----

def score_t1(gts, preds, metas=None):
    def cnt(x):
        try:
            return int(x["count"])
        except (TypeError, KeyError, ValueError):
            return 0
    per = []
    for g, p in zip(gts, preds):
        c, gg = cnt(p), cnt(g)
        cs = max(0.0, 1.0 - abs(c - gg) / gg) if gg > 0 else float(c == gg)
        per.append({"score": cs, "detail": {"hit": c == gg, "pred": c, "gt": gg,
                                            "count_score": cs}})
    return {"count_score": mean(d["detail"]["count_score"] for d in per),
            "em": mean(d["detail"]["hit"] for d in per),
            "mae": mean(abs(d["detail"]["pred"] - d["detail"]["gt"]) for d in per)}, per


# ---- T2 symbol understanding MCQ: exact match plus subtype breakdown ----

def _t2_subtype(meta):
    f = (meta or {}).get("question_field") or (meta or {}).get("subtype") or ""
    return {"color": "color_single"}.get(f, f)


def score_t2(gts, preds, metas=None):
    per = [{"score": float(p == g), "detail": {"hit": p == g}} for g, p in zip(gts, preds)]
    out = {"em": mean(d["score"] for d in per)}
    if metas is not None:
        sub, geo = {k: [] for k in _T2_SUBTYPES}, {k: [] for k in _GEOMS}
        for g, p, m in zip(gts, preds, metas):
            f = _t2_subtype(m)
            if f in sub:
                sub[f].append(float(p == g))
                if f == "geometry":
                    d = (m.get("derived") or {}).get("geometry")
                    if d in geo:
                        geo[d].append(float(p == g))
        for k in _T2_SUBTYPES:
            if sub[k]:
                out[f"{k}_em"] = mean(sub[k])
        for k in _GEOMS:
            if geo[k]:
                out[f"geometry_{k}_em"] = mean(geo[k])
    return out, per


# ---- T3 semantic localisation: mean IoU plus Acc@0.5 / Acc@0.75 ----

def score_t3(gts, preds, metas=None):
    per = []
    for g, p in zip(gts, preds):
        pg, gg = _box4(p), _box4(g)
        v = iou(pg, gg) if pg is not None and gg is not None else 0.0
        per.append({"score": v, "detail": {"iou": v}})
    return {"mean_iou": mean(d["score"] for d in per),
            "acc@0.5": mean(d["score"] >= 0.5 for d in per),
            "acc@0.75": mean(d["score"] >= 0.75 for d in per)}, per


# ---- T4 full-page transcription: CER<=0.5 greedy F1, micro CER, missed units ----

def match_by_cer(gts, preds, gate):
    """Greedy 1:1 matching in CER order, with length pre-filter and cutoff."""
    raw = []
    for i, g in enumerate(gts):
        lg = len(g)
        for j, p in enumerate(preds):
            m = max(len(p), lg)
            if m == 0:
                raw.append((0.0, i, j, 0))
                continue
            k = int(gate * m + 1e-9)
            if abs(len(p) - lg) > k:
                continue
            d = _Lev.distance(p, g, score_cutoff=k) if _Lev is not None else ed(p, g)
            if d <= k:
                raw.append((d / m, i, j, d))
    fg, fp, out = set(), set(), []
    for c, i, j, d in sorted(raw):
        if i not in fg and j not in fp:
            fg.add(i)
            fp.add(j)
            out.append((i, j, c, d))
    return out


def _t4_pred_texts(p):
    if not isinstance(p, list):
        return []
    return [norm(r["text"]) if isinstance(r, dict) and isinstance(r.get("text"), str) else ""
            for r in p]


def score_t4(gts, preds, metas=None):
    n_g = n_p = n_m = 0
    esum = dsum = 0
    per = []
    for g, p in zip(gts, preds):
        gg = [norm(r["text"]) for r in g]
        pp = _t4_pred_texts(p)
        m = match_by_cer(gg, pp, 0.5)
        mg = {i for i, _, _, _ in m}
        mp = {j for _, j, _, _ in m}
        ng_, np_ = len(gg), len(pp)
        n_g += ng_
        n_p += np_
        n_m += len(m)
        e = sum(d for _, _, _, d in m) \
            + sum(len(pp[j]) for j in range(np_) if j not in mp) \
            + sum(len(gg[i]) for i in range(ng_) if i not in mg)
        d = sum(max(len(pp[j]), len(gg[i])) for i, j, _, _ in m) \
            + sum(len(pp[j]) for j in range(np_) if j not in mp) \
            + sum(len(gg[i]) for i in range(ng_) if i not in mg)
        esum += e
        dsum += d
        _, _, f1_ = prf(len(m), np_, ng_)
        per.append({"score": f1_, "detail": {
            "matched": [[i, j, c] for i, j, c, _ in m],
            "unmatched_gt": [i for i in range(ng_) if i not in mg],
            "unmatched_pred": [j for j in range(np_) if j not in mp]}})
    p, r, f1 = prf(n_m, n_p, n_g)
    return {"p": p, "r": r, "f1": f1,
            "micro_cer": esum / dsum if dsum else 0.0,
            "missed_units": (n_g - n_m) / n_g if n_g else 0.0,
            "n_gt": n_g, "n_pred": n_p, "n_matched": n_m}, per


# ---- T5 attribute extraction: per-field accuracy plus joint exact match ----

def _t5_field_eq(gf, pf):
    if gf is None:
        return pf is None
    if pf is None:
        return False
    return isinstance(pf, str) and norm(pf) == norm(gf)


def score_t5(gts, preds, metas=None):
    per = []
    metas = metas or []
    for i, (g, p) in enumerate(zip(gts, preds)):
        g = g if isinstance(g, dict) else {}
        p = p if isinstance(p, dict) else {}
        meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
        req = meta.get("required_fields")
        if req is None:
            req = [f for f in ("age", "litho") if g.get(f) is not None]
        req = list(dict.fromkeys(f for f in req if f in ("age", "litho")))
        age_ok = _t5_field_eq(g.get("age"), p.get("age"))
        litho_ok = _t5_field_eq(g.get("litho"), p.get("litho"))
        joint = bool(req) and all(_t5_field_eq(g.get(f), p.get(f)) for f in req)
        per.append({"score": float(joint), "detail": {"age_hit": age_ok, "litho_hit": litho_ok,
                                                      "joint_hit": joint, "required_fields": req}})
    age_hits = [d["detail"]["age_hit"] for d in per if "age" in d["detail"]["required_fields"]]
    litho_hits = [d["detail"]["litho_hit"] for d in per if "litho" in d["detail"]["required_fields"]]
    joint_hits = [d["detail"]["joint_hit"] for d in per if d["detail"]["required_fields"]]
    return {"age_acc": mean(age_hits), "litho_acc": mean(litho_hits), "joint_acc": mean(joint_hits),
            "n_age": len(age_hits), "n_litho": len(litho_hits), "n_joint": len(joint_hits)}, per


# ---- T6 single-target selection: accuracy over legal A-H letters ----

def score_t6(gts, preds, metas=None):
    per = []
    for g, p in zip(gts, preds):
        ok = isinstance(p, str) and len(p) == 1 and p in "ABCDEFGH" and p == g
        per.append({"score": float(ok), "detail": {"hit": ok}})
    return {"accuracy": mean(d["score"] for d in per)}, per


# ---- T7 end-to-end unit extraction: strict F1, fields, outcomes ----

def _t7_box(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (ValueError, TypeError):
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                return None
    if isinstance(v, list) and len(v) == 4:
        try:
            return [float(x) for x in v]
        except (TypeError, ValueError):
            return None
    return None


def _t7_text(v):
    return norm(v) if isinstance(v, str) else ""


def score_t7(gts, preds, metas=None):
    cols = ("symbol", "text", "pairing", "transcription")
    n_g = n_p = n_m = n_inv = n_missing_sym = n_sym_given = 0
    tp = dict.fromkeys(cols, 0)
    strict = hall = oop = 0
    q1 = 0.0
    det = {k: 0.0 for k in ("symbol", "text")}
    oc = dict.fromkeys(T7_OUTCOMES, 0)
    per = []
    for grecs, precs in zip(gts, preds):
        grecs = grecs if isinstance(grecs, list) else []
        if isinstance(precs, list):
            recs = [p for p in precs if isinstance(p, dict)]
            n_inv_i = len(precs) - len(recs)
        else:
            recs, n_inv_i = [], 1
        precs = recs
        sym_boxes = [_t7_box(p.get("symbol")) for p in precs]
        miss_i = sum(b is None for b in sym_boxes)
        gsym = [g["symbol"] for g in grecs]
        psym = [b or [0, 0, 0, 0] for b in sym_boxes]
        gtxt = [g["text"] for g in grecs]
        ptxt = [_t7_box(p.get("text")) or [0, 0, 0, 0] for p in precs]
        cand = [(max(iou(psym[pi], gsym[gi]), iou(ptxt[pi], gtxt[gi])), pi, gi)
                for pi in range(len(precs)) for gi in range(len(grecs))]
        cand.sort(key=lambda x: (-x[0], x[1], x[2]))
        up, ug, m = set(), set(), []
        for s, pi, gi in cand:
            if s < 0.5:
                break
            if pi not in up and gi not in ug:
                up.add(pi)
                ug.add(gi)
                m.append((pi, gi))

        def sym_ok(x):
            return iou(psym[x[0]], gsym[x[1]]) >= 0.5

        def txt_ok(x):
            return iou(ptxt[x[0]], gtxt[x[1]]) >= 0.5

        def tr_ok(x):
            return cer(_t7_text(precs[x[0]].get("desc")),
                       _t7_text(grecs[x[1]].get("desc"))) <= 0.5

        hits = {"symbol": sum(sym_ok(x) for x in m),
                "text": sum(txt_ok(x) for x in m),
                "pairing": sum(sym_ok(x) and txt_ok(x) for x in m),
                "transcription": sum(tr_ok(x) for x in m)}
        for pi, gi in m:
            for k, pb, gb in (("symbol", psym, gsym), ("text", ptxt, gtxt)):
                det[k] += iou(pb[pi], gb[gi])
        s_hit = sum(sym_ok(x) and txt_ok(x) and tr_ok(x) for x in m)
        m_by_g = {gi: pi for pi, gi in m}
        gt_out = []
        for gi in range(len(grecs)):
            pi = m_by_g.get(gi)
            if pi is None:
                oc["missing_unit"] += 1
                gt_out.append({"gt": gi, "pred": None, "outcome": "missing_unit"})
                continue
            x = (pi, gi)
            s_ok, t_ok, r_ok = sym_ok(x), txt_ok(x), tr_ok(x)
            outcome = ("strict" if s_ok and t_ok and r_ok else
                       "symbol_localisation" if not s_ok else
                       "text_localisation" if not t_ok else "transcription")
            oc[outcome] += 1
            gt_out.append({"gt": gi, "pred": pi, "outcome": outcome,
                           "symbol_iou": iou(psym[pi], gsym[gi]),
                           "text_iou": iou(ptxt[pi], gtxt[gi]),
                           "desc_cer": cer(_t7_text(precs[pi].get("desc")),
                                           _t7_text(grecs[gi].get("desc")))})
        ng_, np_ = len(grecs), len(precs)
        n_g += ng_
        n_p += np_ + n_inv_i
        n_m += len(m)
        n_inv += n_inv_i
        n_missing_sym += miss_i
        for k in cols:
            tp[k] += hits[k]
        strict += s_hit
        q1 += sum(1 - cer(_t7_text(precs[pi].get("desc")),
                          _t7_text(grecs[gi].get("desc"))) for pi, gi in m)
        hall += sum(all(iou(b, gs) < 0.5 for gs in gsym)
                    for b in sym_boxes if b is not None)
        oop += sum(any(c < 0 or c > 1000 for c in b) for b in sym_boxes if b is not None)
        n_sym_given += sum(b is not None for b in sym_boxes)
        _, _, f1_ = prf(s_hit, np_ + n_inv_i, ng_)
        per.append({"score": f1_, "detail": {"matched": [[pi, gi] for pi, gi in m],
                                             "field_hits": hits,
                                             "gt_outcomes": gt_out,
                                             "n_invalid_record": n_inv_i,
                                             "n_missing_symbol": miss_i,
                                             "unmatched_pred": [j for j in range(np_) if j not in up]}})
    out = {"n_gt": n_g, "n_pred": n_p, "n_matched": n_m,
           "n_unmatched_gt": n_g - n_m, "n_unmatched_pred": n_p - n_m,
           "n_invalid_record": n_inv, "n_missing_symbol": n_missing_sym}
    for k in cols:
        p_, r_, f1_ = prf(tp[k], n_p, n_g)
        out.update({f"{k}_p": p_, f"{k}_r": r_, f"{k}_f1": f1_})
    sp, sr, sf = prf(strict, n_p, n_g)
    out.update({"strict_f1": sf,
                "strict_p": sp,
                "strict_r": sr,
                "unit_usability": strict / n_g if n_g else 0.0,
                "qual_1mcer": q1 / n_m if n_m else 0.0,
                "halluc_rate": hall / n_sym_given if n_sym_given else 0.0,
                "oop_rate": oop / n_sym_given if n_sym_given else 0.0,
                "gt_outcomes": {
                    "n_gt": n_g,
                    "counts": oc,
                    "ratios": {k: v / n_g if n_g else 0.0 for k, v in oc.items()},
                    "precision": {"n_pred": n_p, "n_invalid_record": n_inv,
                                  "n_missing_symbol": n_missing_sym,
                                  "n_unmatched_pred": n_p - n_m,
                                  "strict_hits": strict, "strict_precision": sp}}})
    for k in ("symbol", "text"):
        out[f"{k}_mean_iou"] = det[k] / n_m if n_m else 0.0
    return out, per


# ---- T2-T3 quadrant diagnostic on shared (page_id, unit_id) units ----

def t2_t3_quadrants(t2_insts, t2_pred_rows, t3_insts, t3_pred_rows):
    t2_pm = {r["instance_id"]: r.get("answer") for r in t2_pred_rows}
    t3_pm = {r["instance_id"]: r.get("answer") for r in t3_pred_rows}
    t3_hit = {}
    for r in t3_insts:
        if r.get("task", "t3") != "t3":
            continue
        p = t3_pm.get(r["instance_id"])
        key = (r["page_id"], (r.get("meta") or {}).get("unit_id"))
        pg, gg = _box4(p), _box4(r["answer"])
        v = iou(pg, gg) if pg is not None and gg is not None else 0.0
        t3_hit[key] = t3_hit.get(key, False) or v >= 0.5
    blocks = {k: {"n_intersection": 0, "both_correct": 0, "t2_only": 0, "t3_only": 0,
                  "neither": 0, "t2_correct": 0, "t3_correct": 0} for k in _T2_SUBTYPES}
    for r in t2_insts:
        if r.get("task", "t2") != "t2":
            continue
        sub = _t2_subtype(r.get("meta"))
        if sub not in blocks:
            continue
        key = (r["page_id"], (r.get("meta") or {}).get("unit_id"))
        if key not in t3_hit:
            continue
        b = blocks[sub]
        b["n_intersection"] += 1
        t2_ok = t2_pm.get(r["instance_id"]) == r["answer"]
        t3_ok = t3_hit[key]
        b["t2_correct"] += t2_ok
        b["t3_correct"] += t3_ok
        if t2_ok and t3_ok:
            b["both_correct"] += 1
        elif t2_ok:
            b["t2_only"] += 1
        elif t3_ok:
            b["t3_only"] += 1
        else:
            b["neither"] += 1
    return blocks


SCORERS = {"t1": score_t1, "t2": score_t2, "t3": score_t3, "t4": score_t4,
           "t5": score_t5, "t6": score_t6, "t7": score_t7}
DEFAULT_ANSWER = {"t1": {"count": 0}, "t2": "", "t3": None, "t4": [],
                  "t5": {"age": None, "litho": None}, "t6": "", "t7": []}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_run(task, insts, pred_rows, dump_path=None):
    """Score one task. Missing or null predictions use the task default answer."""
    task = str(task).lower()
    insts = [r for r in insts
             if str(r.get("task", task)).lower() == task]
    pred_rows = pred_rows or []
    pred_map = {r["instance_id"]: r.get("answer")
                for r in pred_rows if "instance_id" in r}
    gts = [r["answer"] for r in insts]
    defaulted = [r["instance_id"] for r in insts if pred_map.get(r["instance_id"]) is None]
    ps = []
    for r in insts:
        v = pred_map.get(r["instance_id"])
        ps.append(DEFAULT_ANSWER[task] if v is None else v)
    agg, per = SCORERS[task](gts, ps, [r.get("meta") for r in insts])
    agg.update({"n_instances": len(insts), "n_scored": len(insts) - len(defaulted),
                "n_defaulted": len(defaulted)})
    ids = {r["instance_id"] for r in insts}
    for k, n in sorted(Counter(r.get("parse_status") or "ok"
                               for r in pred_rows if r.get("instance_id") in ids).items()):
        agg[f"parse_{k}"] = n
    if dump_path:
        with open(dump_path, "w", encoding="utf-8") as f:
            for r, p in zip(insts, per):
                f.write(json.dumps({"instance_id": r["instance_id"], **p}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"_defaulted": defaulted}, ensure_ascii=False) + "\n")
    return agg


def run(task, instances_path, preds_path, dump_path=None):
    return score_run(task, load_jsonl(instances_path), load_jsonl(preds_path), dump_path)


def main():
    ap = argparse.ArgumentParser(description="Score one benchmark task")
    ap.add_argument("task", nargs="?", choices=list(SCORERS))
    ap.add_argument("instances", nargs="?")
    ap.add_argument("preds", nargs="?")
    ap.add_argument("--dump", help="write per-instance scores to a .jsonl file")
    a = ap.parse_args()
    if not (a.task and a.instances and a.preds):
        ap.error("usage: metrics.py <task> <instances.jsonl> <preds.jsonl> [--dump path.jsonl]")
    print(json.dumps(run(a.task, a.instances, a.preds, a.dump), ensure_ascii=False))


if __name__ == "__main__":
    main()
