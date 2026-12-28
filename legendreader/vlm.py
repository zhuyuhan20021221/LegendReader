import base64
import http.client
import json
import os
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

from . import config

_SEM = threading.BoundedSemaphore(config.VLM_CONCURRENCY)
_LOCAL = threading.local()
_URL = urllib.parse.urlsplit(config.API)
_USER_AGENT = "LegendReader (+https://opencode.ai/inference/go)"


class HTTPStatus(Exception):
    def __init__(self, code, body):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code = code
        self.body = body


def _api_key():
    key = os.environ.get("OPENCODE_GO_API_KEY") or os.environ.get("OPENCODE_API_KEY")
    if not key:
        raise RuntimeError("OPENCODE_GO_API_KEY / OPENCODE_API_KEY is not set")
    return key


def _redact(text, key):
    s = str(text or "")
    return s.replace(key, "***REDACTED***") if key else s


def _post(data, key, session):
    """Keep-alive POST; rebuild the connection once if the peer drops it."""
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "User-Agent": _USER_AGENT,
        "x-opencode-session": session,
    }
    for attempt in range(2):
        conn = getattr(_LOCAL, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection(_URL.netloc, timeout=300)
            _LOCAL.conn = conn
        try:
            conn.request("POST", _URL.path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise HTTPStatus(resp.status, _redact(raw.decode(errors="replace"), key))
            return json.loads(raw)
        except HTTPStatus:
            raise
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            _LOCAL.conn = None
            if attempt:
                raise


def call(image_path=None, prompt="", max_tokens=None, json_mode=True, model=None,
         image_paths=None):
    """Single OpenCode Go call; retries keep one x-opencode-session value."""
    key = _api_key()
    mdl = model or config.MODEL
    params = config.request_params(mdl)
    session = uuid.uuid4().hex

    paths = ([image_path] if image_path else []) + list(image_paths or [])
    content = []
    for path in paths:
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}
        )
    content.append({"type": "text", "text": prompt})

    body = {
        "model": mdl,
        "messages": [
            {"role": "system", "content": config.SYSTEM},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens or config.S1_MAX_TOKENS,
    }
    for name in config.PARAM_KEYS:
        if params.get(name) is not None:
            body[name] = params[name]
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    data = json.dumps(body, ensure_ascii=True)
    for attempt in range(4):
        try:
            with _SEM:
                r = _post(data, key, session)
            ch = r["choices"][0]
            return {
                "content": ch["message"].get("content") or "",
                "finish_reason": ch.get("finish_reason"),
                "usage": r.get("usage"),
                "model": r.get("model"),
            }
        except HTTPStatus as e:
            msg = f"HTTP {e.code}: {_redact(e.body, key)[:300]}"
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(msg) from None
        except Exception as e:
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(_redact(f"{type(e).__name__}: {e}", key)) from None
