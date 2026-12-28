"""Shared evidence extraction for geological map legend pages.

Pipeline stages:
S1 observe first-line item descriptions from the full page.
S2 align observed entries to OCR text lines as anchors.
S3 let the multimodal model partition the page into non-overlapping chunks
   around the first-line anchors.
S4 transcribe full descriptions and localize symbol boxes per chunk (split calls).
S5 assemble note.json and records.json in anchor order.
"""
import difflib
import json
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, ocr, prompts, vlm

_MODEL = None
_MODEL_LOCK = threading.Lock()
_STAGES = ("s1", "s2", "s3", "s4")


def _write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _embed(texts):
    global _MODEL
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    with _MODEL_LOCK:
        if _MODEL is None:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(config.EMB_MODEL)
        return _MODEL.encode(texts, batch_size=32, normalize_embeddings=True)


def _norm(s):
    return " ".join((s or "").split()).casefold()


def image_path(page_id):
    for sub in ("usgs", "cgs"):
        p = config.PAGES / sub / f"{page_id}.png"
        if p.exists():
            return p, sub
    raise FileNotFoundError(page_id)


def s1_observe(image):
    resp = vlm.call(image, prompts.S1)
    d = _load_json(resp)
    if not isinstance(d, dict):
        return [], resp
    raw_entries = d.get("entries")
    if not isinstance(raw_entries, list):
        raw_entries = []
    entries = []
    for e in raw_entries:
        if not isinstance(e, dict):
            continue
        text = e.get("desc_first_line")
        if not isinstance(text, str) or not text.strip():
            continue
        entries.append(
            {
                "desc_first_line": text.strip(),
                "kind": "rect" if e.get("kind") == "rect" else "non_rect",
            }
        )
    return entries, resp


def s2_anchor(entries, lines):
    if not entries or not lines:
        return [], list(range(len(entries)))
    queries = [e["desc_first_line"][: config.QUERY_CHARS] for e in entries]
    sims = _embed(queries) @ _embed([l["text"] for l in lines]).T

    assigned, used = {}, set()
    groups = {}
    for i, e in enumerate(entries):
        groups.setdefault(_norm(e["desc_first_line"]), []).append(i)

    for key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        cands = sorted(range(len(lines)), key=lambda j: (-float(sims[idxs[0]][j]), j))
        picked = [j for j in cands if j not in used][: len(idxs)]
        picked.sort(key=lambda j: (lines[j]["bbox"][1], lines[j]["bbox"][0]))
        for i, j in zip(idxs, picked):
            assigned[i] = j
            used.add(j)

    for i in range(len(entries)):
        if i in assigned:
            continue
        best, best_s = None, -1.0
        for j in range(len(lines)):
            if j in used:
                continue
            s = float(sims[i][j])
            if s > best_s:
                best, best_s = j, s
        if best is not None:
            assigned[i], _ = best, used.add(best)

    anchors = []
    for i, j in sorted(assigned.items()):
        a = {
            "entry_idx": i,
            "line_idx": j,
            "bbox": lines[j]["bbox"],
            "text": lines[j]["text"],
            "sim": round(float(sims[i][j]), 4),
        }
        anchors.append(a)
    missing = [i for i in range(len(entries)) if i not in assigned]
    return anchors, missing


def validate_chunks(document, anchors):
    """Validate model S3 partition; keep background chunks and report warnings."""
    valid_ids = {f"u{a.get('entry_idx', k):02d}" for k, a in enumerate(anchors)}
    raw_chunks = document.get("chunks", []) if isinstance(document, dict) else []
    if not isinstance(raw_chunks, list):
        return [], ["document.chunks is not a list"]
    chunks, warnings = [], []
    for k, item in enumerate(raw_chunks):
        if not isinstance(item, dict):
            warnings.append(f"invalid chunk at index {k}: not an object")
            continue
        box = item.get("bbox")
        ids = item.get("entry_ids")
        try:
            box = [float(v) for v in box]
            valid_box = (
                len(box) == 4
                and all(0 <= v <= 1000 for v in box)
                and box[0] < box[2]
                and box[1] < box[3]
            )
        except (TypeError, ValueError):
            valid_box = False
        if not valid_box or not isinstance(ids, list) or any(i not in valid_ids for i in ids):
            warnings.append(f"invalid chunk at index {k}: bad bbox or entry_ids")
            continue
        if not ids:
            warnings.append(f"background-only chunk at index {k}")
        if len(ids) > 6:
            warnings.append(f"chunk at index {k} contains {len(ids)} entries (limit: 6)")
        chunk_id = item.get("chunk_id") or f"c{k:02d}"
        chunks.append({"chunk_id": str(chunk_id), "entry_ids": list(ids), "bbox": box})

    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i]["bbox"], chunks[j]["bbox"]
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 1e-6 and ih > 1e-6:
                warnings.append(
                    f"overlap between chunks {chunks[i]['chunk_id']} and {chunks[j]['chunk_id']}"
                )

    assigned = [i for c in chunks for i in c["entry_ids"]]
    missing = sorted(valid_ids - set(assigned))
    duplicates = sorted({i for i in assigned if assigned.count(i) > 1})
    if missing:
        warnings.append(f"missing entries: {missing}")
    if duplicates:
        warnings.append(f"duplicate entries: {duplicates}")
    return chunks, warnings


def s3_layout(anchors, image):
    """Ask the model to partition the full page into 0-1000 normalized chunks."""
    img = Image.open(image).convert("RGB")
    w, h = img.size
    entries = []
    for k, a in enumerate(anchors):
        b = a["bbox"]
        nb = [round(float(v) / d * 1000, 2) for v, d in zip(b, (w, h, w, h))]
        entries.append(
            {
                "entry_id": f"u{a.get('entry_idx', k):02d}",
                "text": a.get("text", ""),
                "bbox": nb,
            }
        )
    prompt = prompts.S3_LAYOUT.replace("{entries}", json.dumps(entries, ensure_ascii=False))
    resp = vlm.call(image_path=image, prompt=prompt, max_tokens=config.S1_MAX_TOKENS)
    doc = _load_json(resp)
    if not isinstance(doc, dict) or not isinstance(doc.get("chunks"), list):
        raise RuntimeError(f"model S3 returned invalid JSON: {(resp.get('content') or '')[:200]}")
    chunks, warnings = validate_chunks(doc, anchors)
    return {"chunks": chunks, "warnings": warnings, "raw": resp, "image": img}


def _load_json(resp):
    if resp.get("finish_reason") not in (None, "stop"):
        return None
    text = (resp.get("content") or "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i, j = text.find("{"), text.rfind("}")
        if i < 0 or j <= i:
            return None
        try:
            return json.loads(text[i : j + 1])
        except json.JSONDecodeError:
            return None


def _payload_rows(resp):
    d = _load_json(resp)
    if isinstance(d, list):
        d = d[0] if d and isinstance(d[0], dict) else {}
    if not isinstance(d, dict):
        return []
    rows = d.get("rows")
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict)]


def _clean_text(s):
    s = " ".join(s.split())
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)


def _norm_chars(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", s)


def _px_box(box, page_size):
    w, h = page_size
    return [
        round(box[0] / w * 1000, 1),
        round(box[1] / h * 1000, 1),
        round(box[2] / w * 1000, 1),
        round(box[3] / h * 1000, 1),
    ]


def textbox_align(desc_text, lines, anchor, right_edge, page_size):
    target = _norm_chars(desc_text or "")
    cands = [
        l
        for l in lines
        if _norm_chars(l["text"])
        and l["bbox"][1] >= anchor[1] - 2
        and l["bbox"][2] > anchor[0] - 5
        and l["bbox"][0] < right_edge
    ]
    cands.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    if not target or not cands:
        return _px_box(anchor, page_size)

    spans, parts, off = [], [], 0
    for l in cands:
        t = _norm_chars(l["text"])
        spans.append((off, off + len(t), l))
        parts.append(t)
        off += len(t) + 1
    concat = "|".join(parts)

    def inter(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )

    ai = max(range(len(cands)), key=lambda k: inter(anchor, cands[k]["bbox"]))
    hits = [0] * len(cands)
    sm = difflib.SequenceMatcher(None, target, concat, autojunk=False)
    for bl in sm.get_matching_blocks():
        s, e = bl.b, bl.b + bl.size
        for k, (a0, a1, _) in enumerate(spans):
            hits[k] += max(0, min(a1, e) - max(a0, s))

    keep = {
        k for k, (a0, a1, _) in enumerate(spans) if hits[k] >= max(4, 0.3 * (a1 - a0))
    }
    keep.add(ai)
    boxes = [anchor] + [cands[k]["bbox"] for k in sorted(k for k in keep if k >= ai)]
    box = [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]
    return _px_box(box, page_size)


def _norm_box(b, chunk):
    ox, oy = chunk["origin"]
    w, h = chunk["size"]
    return [
        round((b[0] - ox) / w * 1000, 1),
        round((b[1] - oy) / h * 1000, 1),
        round((b[2] - ox) / w * 1000, 1),
        round((b[3] - oy) / h * 1000, 1),
    ]


def restore_box(box, origin, size, page_w, page_h):
    """Convert a 0-1000 box relative to a chunk crop into 0-1000 page coordinates."""
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    px1 = origin[0] + x1 / 1000.0 * size[0]
    py1 = origin[1] + y1 / 1000.0 * size[1]
    px2 = origin[0] + x2 / 1000.0 * size[0]
    py2 = origin[1] + y2 / 1000.0 * size[1]
    px1, px2 = max(0.0, min(page_w, px1)), max(0.0, min(page_w, px2))
    py1, py2 = max(0.0, min(page_h, py1)), max(0.0, min(page_h, py2))
    if px2 <= px1 or py2 <= py1:
        return None
    return [
        round(px1 / page_w * 1000.0, 1),
        round(py1 / page_h * 1000.0, 1),
        round(px2 / page_w * 1000.0, 1),
        round(py2 / page_h * 1000.0, 1),
    ]


def s4_text(plain, rows, context, model_text_box=False):
    row_txt = "\n".join(f'{r["ref"]}: {r["first_line_text"]}' for r in rows)
    template = prompts.TEXT_WITH_BOX if model_text_box else prompts.TEXT
    prompt = template.replace("{context}", context).replace("{rows}", row_txt)
    resp = vlm.call(plain, prompt, max_tokens=config.TEXT_MAX_TOKENS)
    out = {}
    for r in _payload_rows(resp):
        ref, text = r.get("ref"), r.get("desc_text")
        if ref and isinstance(text, str):
            out[ref] = _clean_text(text)
    return out, resp


def s4_symbol(plain, rows, chunk, page_size, context):
    row_txt = "\n".join(
        f'{r["ref"]}: "{r["first_line_text"][:80]}" | first_line_box={r["first_line_box"]}'
        for r in rows
    )
    prompt = prompts.SYMBOL.replace("{context}", context).replace("{rows}", row_txt)
    resp = vlm.call(plain, prompt, max_tokens=config.SYMBOL_MAX_TOKENS)
    out = {}
    for r in _payload_rows(resp):
        ref = r.get("ref")
        box = restore_box(r.get("symbol_box"), chunk["origin"], chunk["size"], *page_size)
        if ref and box is not None:
            out[ref] = box
    return out, resp


def s5_note(page_id, source, image_size, anchors, records, missing_entries, s4_missing=None):
    """Assemble note and evidence records; reading order follows anchor entry order."""
    ref_of = {k: f"u{a.get('entry_idx', k):02d}" for k, a in enumerate(anchors)}
    order = sorted(range(len(anchors)), key=lambda k: (anchors[k].get("entry_idx", k), k))
    by_anchor = {r["anchor_idx"]: r for r in records}
    s4_reason = {m["ref"]: m.get("reason", "both") for m in (s4_missing or [])}
    units = []
    missing = [{"ref": f"u{i:02d}", "stage": "s2"} for i in missing_entries]
    for k in order:
        if k in by_anchor:
            r = by_anchor[k]
            units.append(
                {
                    "ref": ref_of[k],
                    "symbol_box": r["symbol_box"],
                    "desc_box": r["desc_box"],
                    "desc_text": r["desc_text"],
                }
            )
        else:
            ref = ref_of[k]
            missing.append({"ref": ref, "stage": "s4", "reason": s4_reason.get(ref, "both")})

    note = {
        "page_id": page_id,
        "source_dataset": source,
        "image_size": list(image_size),
        "units": units,
        "missing": missing,
    }
    records_out = [
        {"symbol": u["symbol_box"], "text": u["desc_box"], "desc": u["desc_text"]}
        for u in units
    ]
    return note, records_out


def _crop_box(bbox):
    box = tuple(int(round(v)) for v in bbox)
    if box[2] > box[0] and box[3] > box[1]:
        return box
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"invalid chunk bbox: {bbox}")
    return (
        int(bbox[0]),
        int(bbox[1]),
        int(bbox[2]) + 1,
        int(bbox[3]) + 1,
    )


def _chunk(chunk_id, bbox, rows):
    return {
        "chunk_id": chunk_id,
        "bbox": bbox,
        "origin": [bbox[0], bbox[1]],
        "size": [max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1])],
        "rows": rows,
    }


def run_dir(page_id, runs_root=None):
    """Page artifact directory: <runs_root>/pages/<page_id>/ (default config.RUNS)."""
    base = Path(runs_root) if runs_root is not None else Path(config.RUNS)
    return base / "pages" / page_id


def vlm_params(model=None):
    """Request parameters recorded in meta.json."""
    return config.request_params(model or config.MODEL)


def run_page(page_id, force=False, stage="s1", runs_root=None,
             no_partition=False, model_text_box=False):
    if stage not in _STAGES:
        raise ValueError(f"unknown stage: {stage} (expected one of {', '.join(_STAGES)})")
    t_wall = time.perf_counter()
    image, source = image_path(page_id)
    rd = run_dir(page_id, runs_root) if runs_root is not None else run_dir(page_id)
    prev_meta = {}
    if (rd / "meta.json").exists() and not force:
        prev_meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        if not isinstance(prev_meta, dict):
            raise RuntimeError(f"{rd / 'meta.json'} is not a JSON object")
    if stage == "s1" and (rd / "note.json").exists() and not force:
        note = json.loads((rd / "note.json").read_text(encoding="utf-8"))
        return {"page_id": page_id, "skipped": True, "units": len(note.get("units", []))}
    rd.mkdir(parents=True, exist_ok=True)
    timings, usage = {}, []
    wall_base = 0.0
    if not force and stage != "s1" and prev_meta:
        prev_usage = prev_meta.get("usage")
        usage = list(prev_usage) if isinstance(prev_usage, list) else []
        try:
            wall_base = float(prev_meta.get("wall") or 0.0)
        except (TypeError, ValueError):
            wall_base = 0.0

    # OCR does not depend on S1; overlap it with the S1 model call.
    ocr_job, ocr_thread = {}, None
    if stage in ("s1", "s2"):
        def _ocr_worker():
            t = time.perf_counter()
            try:
                ocr_job["lines"] = ocr.run(image)
            except BaseException as e:  # re-raised in the main thread
                ocr_job["error"] = e
            ocr_job["sec"] = time.perf_counter() - t

        ocr_thread = threading.Thread(target=_ocr_worker, daemon=True)
        ocr_thread.start()

    if stage == "s1":
        t0 = time.perf_counter()
        entries, s1resp = s1_observe(image)
        timings["s1"] = round(time.perf_counter() - t0, 1)
        if s1resp.get("usage") is not None:
            usage.append(s1resp["usage"])
        _write(rd / "s1.json", {"entries": entries, "raw": s1resp})
    else:
        s1 = json.loads((rd / "s1.json").read_text(encoding="utf-8"))
        entries, s1resp = s1["entries"], s1.get("raw", {})
        if not force and not usage:
            raw_usage = (s1resp or {}).get("usage")
            if raw_usage is not None:
                usage.append(raw_usage)

    if stage in ("s1", "s2"):
        t0 = time.perf_counter()
        ocr_thread.join()
        if "error" in ocr_job:
            raise ocr_job["error"]
        lines = ocr_job["lines"]
        anchors, miss2 = s2_anchor(entries, lines)
        timings["s2_ocr"] = round(ocr_job["sec"], 1)
        timings["s2"] = round(time.perf_counter() - t0, 1)
        _write(
            rd / "s2.json",
            {
                "n_lines": len(lines),
                "anchors": anchors,
                "missing_entries": miss2,
                "lines": lines,
            },
        )
    else:
        s2 = json.loads((rd / "s2.json").read_text(encoding="utf-8"))
        anchors, miss2 = s2["anchors"], s2["missing_entries"]
        lines = s2.get("lines", [])

    s3_warnings, s3resp = [], None
    if stage in ("s1", "s2", "s3"):
        t0 = time.perf_counter()
        if no_partition:
            img = Image.open(image).convert("RGB")
            W, H = img.size
            chunks = [_chunk("c00", [0.0, 0.0, float(W), float(H)], list(range(len(anchors))))] if anchors else []
        else:
            s3res = s3_layout(anchors, image)
            s3_warnings = s3res["warnings"]
            s3resp = s3res.get("raw")
            if s3resp and s3resp.get("usage") is not None:
                usage.append(s3resp["usage"])
            img = s3res["image"]
            ref_to_k = {f"u{a.get('entry_idx', k):02d}": k for k, a in enumerate(anchors)}
            W, H = img.size
            chunks = []
            for mc in s3res["chunks"]:
                rows_idx = [ref_to_k[r] for r in mc["entry_ids"] if r in ref_to_k]
                if not rows_idx:
                    continue
                b = mc["bbox"]
                px = [
                    round(b[0] / 1000 * W, 1),
                    round(b[1] / 1000 * H, 1),
                    round(b[2] / 1000 * W, 1),
                    round(b[3] / 1000 * H, 1),
                ]
                chunks.append(_chunk(f"c{len(chunks):02d}", px, rows_idx))
        timings["s3"] = round(time.perf_counter() - t0, 1)
        chunk_dir = rd / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        for c in chunks:
            crop = img.crop(_crop_box(c["bbox"]))
            crop.save(chunk_dir / f'{c["chunk_id"]}.png')
            if not no_partition:
                big = crop.resize(
                    (crop.width * config.SCALE, crop.height * config.SCALE), Image.LANCZOS
                )
                big.save(chunk_dir / f'{c["chunk_id"]}_2x.png')
        _write(
            rd / "s3.json",
            {
                "warnings": s3_warnings,
                "chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "bbox": c["bbox"],
                        "rows": [
                            f"u{anchors[i].get('entry_idx', i):02d}" for i in c["rows"]
                        ],
                    }
                    for c in chunks
                ],
            },
        )
    else:
        img = Image.open(image).convert("RGB")
        s3 = json.loads((rd / "s3.json").read_text(encoding="utf-8"))
        s3_warnings = s3.get("warnings", []) or []
        ref_to_anchor = {f"u{a.get('entry_idx', k):02d}": k for k, a in enumerate(anchors)}
        chunks = []
        for c in s3.get("chunks", []):
            row_refs = c.get("rows", c.get("entry_ids", []))
            rows_idx = [ref_to_anchor[r] for r in row_refs if r in ref_to_anchor]
            if not rows_idx:
                continue
            chunks.append(_chunk(c["chunk_id"], c["bbox"], rows_idx))

    t0 = time.perf_counter()
    records, s4log = [], []

    def work(c):
        rows = [
            {
                "ref": f"u{anchors[i].get('entry_idx', i):02d}",
                "anchor_idx": i,
                "first_line_text": anchors[i]["text"],
                "first_line_box": _norm_box(anchors[i]["bbox"], c),
            }
            for i in c["rows"]
        ]
        refs = ", ".join(r["ref"] for r in rows)
        context = (
            f"Context: geological map legend page {page_id} ({source}); "
            f"chunk {c['chunk_id']}; rows {refs}. "
            "Observe how the graphic and description are arranged in this crop."
        )
        text_map, text_resp = s4_text(
            rd / "chunks" / f'{c["chunk_id"]}.png', rows, context,
            model_text_box=model_text_box,
        )
        text_rows = {r.get("ref"): r for r in _payload_rows(text_resp)} if model_text_box else {}
        symbol_image = rd / "chunks" / (
            f'{c["chunk_id"]}.png' if no_partition else f'{c["chunk_id"]}_2x.png'
        )
        sym_map, sym_resp = s4_symbol(
            symbol_image, rows, c, img.size, context
        )
        recs, missing = [], []
        right_edge = c["bbox"][2]
        for r in rows:
            ref = r["ref"]
            t, s = text_map.get(ref), sym_map.get(ref)
            if t and s:
                i = r["anchor_idx"]
                if model_text_box:
                    desc_box = restore_box(
                        text_rows.get(ref, {}).get("desc_box"),
                        c["origin"], c["size"], *img.size,
                    )
                else:
                    desc_box = textbox_align(
                        t, lines, anchors[i]["bbox"], right_edge, img.size
                    )
                if desc_box is None:
                    missing.append({"ref": ref, "reason": "text_box"})
                    continue
                recs.append(
                    {
                        "anchor_idx": i,
                        "symbol_box": s,
                        "desc_box": desc_box,
                        "desc_text": t,
                    }
                )
            else:
                reason = "both" if not t and not s else ("text" if not t else "symbol")
                missing.append({"ref": ref, "reason": reason})
        log = {
            "chunk_id": c["chunk_id"],
            "n_rows": len(rows),
            "n_records": len(rows) - len(missing),
            "missing": missing,
            "text_raw": text_resp,
            "symbol_raw": sym_resp,
        }
        us = [text_resp.get("usage"), sym_resp.get("usage")]
        return recs, log, us

    s4_missing = []
    if chunks:
        with ThreadPoolExecutor(max_workers=config.CHUNK_WORKERS) as ex:
            for recs, log, us in ex.map(work, chunks):
                records += recs
                s4log.append(log)
                s4_missing += log["missing"]
                usage += [u for u in us if u is not None]
    timings["s4"] = round(time.perf_counter() - t0, 1)
    _write(rd / "s4.json", s4log)

    t0 = time.perf_counter()
    note, records_out = s5_note(
        page_id, source, img.size, anchors, records, miss2, s4_missing=s4_missing
    )
    timings["s5"] = round(time.perf_counter() - t0, 1)
    _write(rd / "note.json", note)
    _write(rd / "records.json", records_out)

    api_models = []
    for resp in (s1resp, s3resp):
        if resp and resp.get("model"):
            api_models.append(resp["model"])
    for lg in s4log:
        for key in ("text_raw", "symbol_raw"):
            m = (lg.get(key) or {}).get("model")
            if m:
                api_models.append(m)
    wall = round(wall_base + time.perf_counter() - t_wall, 1)
    params = vlm_params()
    _write(
        rd / "meta.json",
        {
            "page_id": page_id,
            "model": api_models[0] if api_models else config.MODEL,
            "configured_model": config.MODEL,
            "provider": config.PROVIDER,
            "ablation": {
                "no_partition": bool(no_partition),
                "model_text_box": bool(model_text_box),
            },
            "vlm_params": params,
            **params,
            "s3_warnings": s3_warnings,
            "max_tokens": {
                "s1": config.S1_MAX_TOKENS,
                "s4_text": config.TEXT_MAX_TOKENS,
                "s4_symbol": config.SYMBOL_MAX_TOKENS,
            },
            "image_size": list(img.size),
            "n_entries": len(entries),
            "n_lines": len(lines),
            "n_anchors": len(anchors),
            "n_chunks": len(chunks),
            "n_units": len(note["units"]),
            "missing": note["missing"],
            "timings": timings,
            "wall": wall,
            "usage": usage,
        },
    )
    return {
        "page_id": page_id,
        "entries": len(entries),
        "lines": len(lines),
        "anchors": len(anchors),
        "chunks": len(chunks),
        "units": len(note["units"]),
        "missing": len(note["missing"]),
        "sec": round(sum(timings.values()), 1),
        "wall": wall,
    }


def t7_pages(tasks_dir=None):
    """Page IDs from tasks/t7/*.jsonl sorted by filename."""
    base = Path(tasks_dir) if tasks_dir is not None else Path(config.TASKS)
    d = base / "t7" if (base / "t7").is_dir() else base
    return [
        json.loads(f.read_text(encoding="utf-8").splitlines()[0])["page_id"]
        for f in sorted(d.glob("*.jsonl"))
    ]
