"""Direct and LegendReader answer construction, parsing, and OpenCode Go client."""
import base64
import hashlib
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

_ALLOWED = ("task", "page_id", "instance_id", "prompt", "image")
_DEC = json.JSONDecoder()


def build_answer_input(system_kind, instance, evidence=None):
    """Whitelist answerer inputs; never include answers or GT metadata."""
    out = {k: instance[k] for k in _ALLOWED if k in instance}
    if system_kind == "legendreader":
        out["evidence"] = evidence
    return out


def _box4(v, fallback):
    if isinstance(v, (list, tuple)) and len(v) == 4:
        try:
            return [float(x) for x in v]
        except (TypeError, ValueError):
            pass
    return list(fallback)


def build_evidence(page_id, records):
    out_records = []
    for i, rec in enumerate(records or []):
        if not isinstance(rec, dict):
            continue
        sym = rec.get("symbol")
        if not isinstance(sym, (list, tuple)):
            sym = rec.get("symbol_box") or rec.get("bbox_graphic")
        txt = rec.get("text")
        if not isinstance(txt, (list, tuple)):
            txt = rec.get("text_box") or rec.get("bbox_text")
        desc = rec.get("desc")
        out_records.append({
            "evidence_id": f"ev-{i + 1:05d}",
            "symbol": _box4(sym, [0, 0, 0, 0]),
            "text": _box4(txt, [0, 0, 0, 0]),
            "desc": desc if isinstance(desc, str) else ("" if desc is None else str(desc)),
        })
    return {"page_id": page_id, "records": out_records}


def _override_config_root(lr_config, root):
    """Temporarily point package paths at an alternate data root, if provided."""
    if root is None:
        return {}
    try:
        target = Path(root).resolve()
        current_root = Path(lr_config.ROOT).resolve()
    except Exception:
        return {}
    if current_root == target:
        return {}
    mapping = {
        "ROOT": target,
        "PAGES": target / "images",
        "GT": target / "gt",
        "TASKS": target / "tasks",
        "RUNS": target / "runs",
        "OCR_CACHE": target / "runs" / "ocr_cache",
    }
    saved = {}
    for name, val in mapping.items():
        if not hasattr(lr_config, name):
            continue
        cur = getattr(lr_config, name)
        if isinstance(cur, (str, os.PathLike)):
            saved[name] = cur
            setattr(lr_config, name, val)
    return saved


def extract_page_evidence(page_id, root=None, runs_root=None, model=None, force=False,
                          no_partition=False, model_text_box=False):
    from legendreader import pipeline as lr_pipeline
    from legendreader import config as lr_config

    model_name = str(model or getattr(lr_config, "MODEL", "default"))
    if runs_root is not None:
        runs_base = Path(runs_root)
    elif root is not None:
        runs_base = Path(root) / "runs"
    else:
        runs_base = Path(lr_config.RUNS)
    variant = ("no_partition" if no_partition else
               "model_text_box" if model_text_box else "full")
    system_dir = "legendreader" if variant == "full" else f"legendreader_{variant}"
    base_dir = runs_base / system_dir / model_name
    runs_arg = str(base_dir)

    previous_model = lr_config.MODEL
    saved_paths = _override_config_root(lr_config, root)
    try:
        lr_config.MODEL = model_name
        lr_pipeline.run_page(
            page_id, force=bool(force), runs_root=runs_arg,
            no_partition=no_partition, model_text_box=model_text_box,
        )
        rd = Path(lr_pipeline.run_dir(page_id, runs_root=runs_arg)).resolve()
    finally:
        lr_config.MODEL = previous_model
        for name, val in saved_paths.items():
            setattr(lr_config, name, val)

    expected = (base_dir / "pages" / page_id).resolve()
    if rd != expected:
        raise RuntimeError(
            f"evidence run_dir mismatch for page {page_id}: {rd} != {expected}")

    records = None
    rec_path = rd / "records.json"
    if rec_path.is_file():
        loaded = json.loads(rec_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            records = loaded
    usage, wall_s = {}, None
    meta_path = rd / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta, dict):
            usage = meta.get("usage") or {}
            wall_s = meta.get("wall_s") if "wall_s" in meta else meta.get("wall")
    return {
        "page_id": page_id,
        "records": build_evidence(page_id, records)["records"] if records is not None else None,
        "usage": usage,
        "wall_s": wall_s,
    }


def _extract_last_json(text):
    best, best_end, i = None, -1, 0
    while i < len(text):
        if text[i] in "{[":
            try:
                obj, end = _DEC.raw_decode(text, i)
                if end > best_end:
                    best, best_end = obj, end
                i = end
                continue
            except ValueError:
                pass
        i += 1
    return best


def _as_box(v):
    if isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
        return [float(x) for x in v]
    if isinstance(v, dict):
        for k in ("symbol_box", "box", "bbox", "text_box"):
            if k in v:
                b = _as_box(v[k])
                if b is not None:
                    return b
    return None


def _parse_task_answer(task, text):
    v = _extract_last_json(text)
    if task == "t1":
        if isinstance(v, dict) and "count" in v:
            return {"count": v["count"]}
        if v is not None:
            return None
        nums = re.findall(r"-?\d+", text)
        return {"count": int(nums[-1])} if nums else None
    if task == "t2":
        if isinstance(v, str) and len(v) == 1 and v in "ABCDE":
            return v
        m = re.findall(r"\b([A-E])\b", text)
        if m:
            return m[-1]
        s = text.strip()
        return s if len(s) == 1 and s in "ABCDE" else None
    if task == "t3":
        return _as_box(v) or _as_box({"box": text.strip()})
    if task == "t4":
        if isinstance(v, list):
            return v
        return v.get("records") if isinstance(v, dict) else None
    if task == "t5":
        if isinstance(v, dict) and ("age" in v or "litho" in v):
            return {k: v[k] for k in ("age", "litho") if k in v}
        return None
    if task == "t6":
        s = text.strip()
        if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
            try:
                sv = json.loads(s)
            except ValueError:
                return None
            return sv if isinstance(sv, str) and len(sv) == 1 and sv in "ABCDEFGH" else None
        return s if len(s) == 1 and s in "ABCDEFGH" else None
    if task == "t7":
        if isinstance(v, list):
            return v
        return v.get("records") if isinstance(v, dict) else None
    return v


def _parse_with_status(task, text, finish_reason):
    if finish_reason not in (None, "stop"):
        return None, "truncated"
    text = text or ""
    if not text.strip():
        return None, "empty"
    try:
        ans = _parse_task_answer(task, text)
    except Exception:
        return None, "unparseable"
    return (ans, "ok") if ans is not None else (None, "unparseable")


def _invoke_client(client, request):
    if callable(client):
        return client(request)
    for name in ("generate", "complete", "chat"):
        fn = getattr(client, name, None)
        if callable(fn):
            return fn(request)
    raise TypeError("client must be callable or provide generate/complete/chat")


def _unpack_response(resp, default_model):
    if isinstance(resp, str):
        return resp, "stop", {}, default_model
    if not isinstance(resp, dict):
        return str(resp or ""), "stop", {}, default_model
    text = resp.get("text")
    if text is None:
        text = resp.get("content")
    fr = resp.get("finish_reason")
    choices = resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        msg = c0.get("message") or {}
        if text is None:
            text = msg.get("content") or c0.get("text")
        if fr is None:
            fr = c0.get("finish_reason")
    return (text if isinstance(text, str) else ""), fr, (resp.get("usage") or {}), (
        resp.get("model") or default_model)


def _renderer_meta():
    try:
        import render
        info = render.renderer_info()
        fh = info.get("font_hash")
        lay = info.get("layout")
    except Exception:
        fh = lay = None
    if not fh:
        fh = hashlib.sha256(b"geolegend-default-font").hexdigest()
    if isinstance(lay, (dict, list)):
        lay = json.dumps(lay, sort_keys=True, ensure_ascii=False)
    if not lay:
        lay = "default"
    return fh, lay


def _input_image_hash(image):
    if isinstance(image, dict):
        rel = image.get("rendered_cache") or image.get("page")
        if rel:
            p = Path(str(rel))
            candidates = [p] if p.is_absolute() else [p, ROOT / p]
            for c in candidates:
                if c.is_file():
                    return hashlib.sha256(c.read_bytes()).hexdigest()
    raw = json.dumps(image, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def answer_instance(system_kind, instance, client, evidence=None, **gen_params):
    from legendreader import config as lr_config

    task = instance["task"]
    inst_id = instance["instance_id"]
    model_req = gen_params.get("model") or ""
    defaults = lr_config.request_params(model_req) or {}
    temperature = gen_params.get("temperature", defaults.get("temperature"))
    top_p = gen_params.get("top_p", defaults.get("top_p"))
    seed = gen_params.get("seed", defaults.get("seed"))
    reasoning_effort = gen_params.get("reasoning_effort", defaults.get("reasoning_effort"))
    max_tokens = gen_params.get("max_tokens", 32768)
    font_hash, renderer_layout = _renderer_meta()
    run_config = {
        "provider": gen_params.get("provider", "opencode-go"),
        "system_kind": system_kind,
        "ablation": gen_params.get("ablation", "full"),
        "model": model_req,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "renderer_layout": renderer_layout,
        "font_hash": font_hash,
        "input_image_hash": _input_image_hash(instance.get("image")),
        "created": datetime.now(timezone.utc).isoformat(),
    }

    has_evidence = isinstance(evidence, dict) and isinstance(evidence.get("records"), list)
    if system_kind == "legendreader" and not has_evidence:
        return {
            "instance_id": inst_id, "answer": None,
            "raw": "missing page evidence", "parse_status": "error",
            "finish_reason": None, "model": model_req,
            "usage": {}, "latency_s": 0.0, "run_config": run_config,
        }

    view = build_answer_input(system_kind, instance,
                              evidence=evidence if system_kind == "legendreader" else None)
    prompt_text = view.get("prompt", "")
    if system_kind == "legendreader":
        prompt_text = (prompt_text + "\n\nPage evidence (JSON):\n"
                       + json.dumps(view["evidence"], ensure_ascii=False))
    request = {
        "prompt": prompt_text,
        "image": view.get("image"),
        "evidence": view.get("evidence") if system_kind == "legendreader" else None,
        "task": task,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "model": model_req,
    }

    t0 = time.perf_counter()
    try:
        resp = _invoke_client(client, request)
    except Exception as exc:
        return {
            "instance_id": inst_id, "answer": None,
            "raw": f"{type(exc).__name__}: {exc}", "parse_status": "error",
            "finish_reason": None, "model": model_req,
            "usage": {}, "latency_s": round(time.perf_counter() - t0, 4),
            "run_config": run_config,
        }
    latency = round(time.perf_counter() - t0, 4)
    text, finish_reason, usage, model_ret = _unpack_response(resp, model_req)
    ans, status = _parse_with_status(task, text, finish_reason)
    return {
        "instance_id": inst_id, "answer": ans, "raw": text,
        "parse_status": status, "finish_reason": finish_reason,
        "model": model_ret, "usage": usage, "latency_s": latency,
        "run_config": run_config,
    }


DEFAULT_ENDPOINT = "https://opencode.ai/inference/go/openai/v1/chat/completions"


def _image_data_url(image):
    if not isinstance(image, dict):
        return None
    rel = image.get("rendered_cache") or image.get("page")
    if not rel:
        return None
    p = Path(str(rel))
    if not p.is_file() and not p.is_absolute():
        alt = ROOT / p
        if alt.is_file():
            p = alt
    if not p.is_file():
        return None
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    if not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _redact(text, key):
    s = str(text)
    if key:
        s = s.replace(key, "***").replace(f"Bearer {key}", "***")
    return re.sub(r"Bearer\s+\S+", "Bearer ***", s)


def make_http_client(model, base_url=None, api_key_env=None):
    endpoint = (base_url or os.environ.get("OPENCODE_GO_BASE_URL")
                or DEFAULT_ENDPOINT)
    session_id = hashlib.sha256(f"geolegend-bench-session:{model}".encode("utf-8")).hexdigest()[:32]
    model_name = model

    def _lookup_key():
        names = []
        if api_key_env:
            names.append(api_key_env)
        for n in ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"):
            if n not in names:
                names.append(n)
        for name in names:
            val = os.environ.get(name)
            if val:
                return val
        return None

    def _call(request):
        key = _lookup_key()
        if not key:
            raise RuntimeError("missing OpenCode Go API key env (OPENCODE_GO_API_KEY)")
        text_prompt = request.get("prompt") or ""
        data_url = _image_data_url(request.get("image"))
        if data_url:
            content = [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": text_prompt},
            ]
        else:
            content = [{"type": "text", "text": text_prompt}]
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": request.get("max_tokens", 32768),
        }
        for name in ("temperature", "top_p", "seed", "reasoning_effort"):
            if request.get(name) is not None:
                body[name] = request[name]
        if request.get("task") in ("t1", "t5", "t7"):
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            endpoint, data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                "x-opencode-session": session_id,
                "User-Agent": "my-coding-agent/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                detail = ""
            safe = _redact(f"HTTP {exc.code}: {_redact(detail, key)}", key)
            raise RuntimeError(f"upstream request failed ({safe})") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"upstream connection failed: {_redact(exc.reason, key)}") from None
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        return {
            "text": msg.get("content") or "",
            "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
            "model": data.get("model"),
            "usage": data.get("usage") or {},
        }

    return _call
