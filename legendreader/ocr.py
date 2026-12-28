import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from . import config

_SOURCES = ("usgs", "cgs")
_OCR_INFER = Path(__file__).with_name("ocr_infer.py")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def engine_stamp():
    """OCR engine configuration fingerprint; any change invalidates cached lines."""
    return {
        "engine": "paddleocr",
        "paddleocr": "3.7.0",
        "ocr_version": "PP-OCRv6",
        "flags": {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,
        },
        "ocr_infer_sha256": _sha256_file(_OCR_INFER),
    }


def _normalize_lines(lines):
    out = [
        {
            "bbox": [float(v) for v in ln["bbox"]],
            "text": str(ln["text"]),
            "score": float(ln["score"]),
        }
        for ln in lines
    ]
    out.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
    return out


def _cache_slot(image_path, cache_dir=None):
    """Return (source, page_id, resolved_image_path, cache_path)."""
    image = Path(image_path)
    resolved = image.resolve()
    source = "local"
    try:
        rel = resolved.relative_to(config.PAGES.resolve())
    except ValueError:
        rel = None
    if rel is not None and len(rel.parts) >= 2 and rel.parts[0] in _SOURCES:
        source = rel.parts[0]
    elif resolved.parent.name in _SOURCES:
        source = resolved.parent.name
    root = Path(cache_dir) if cache_dir is not None else config.OCR_CACHE
    return source, image.stem, resolved, root / source / f"{image.stem}.json"


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_cache(path, source, page, digest):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    if (
        doc.get("source") != source
        or doc.get("page") != page
        or doc.get("image_sha256") != digest
        or doc.get("engine") != engine_stamp()
    ):
        return None
    lines = doc.get("lines")
    if not isinstance(lines, list):
        return None
    try:
        return _normalize_lines(lines)
    except (KeyError, TypeError, ValueError):
        return None


def _write_cache(path, source, page, digest, lines):
    _atomic_write(
        path,
        {
            "page": page,
            "source": source,
            "image_sha256": digest,
            "engine": engine_stamp(),
            "lines": lines,
        },
    )


def write_cache(image_path, lines, cache_dir=None):
    """Write known lines to the cache without running OCR; returns cache path."""
    source, page, image, path = _cache_slot(image_path, cache_dir)
    _write_cache(path, source, page, _sha256_file(image), _normalize_lines(lines))
    return path


def _run_ocr(image_path):
    python = config.ocr_python()
    script = _OCR_INFER
    try:
        r = subprocess.run(
            [python, str(script), str(image_path)],
            capture_output=True,
            text=True,
            timeout=900,
        )
    except OSError as e:
        raise RuntimeError(f"OCR_ENV_PY is not executable: {python}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"OCR subprocess timed out (900s): {image_path}") from e
    if r.returncode != 0:
        tail = "\n".join(x for x in (r.stderr, r.stdout) if x).strip()[-500:]
        raise RuntimeError(
            f"OCR subprocess failed (returncode={r.returncode}): {tail or 'no output'}"
        )

    line = next((ln for ln in reversed(r.stdout.strip().splitlines()) if ln.startswith("{")), None)
    if line is None:
        raise RuntimeError("OCR output has no JSON")
    d = json.loads(line)

    return _normalize_lines(
        [
            {"bbox": b, "text": t, "score": s}
            for b, t, s in zip(
                d.get("rec_boxes", []), d.get("rec_texts", []), d.get("rec_scores", [])
            )
        ]
    )


def run(image_path):
    source, page, image, path = _cache_slot(image_path)
    try:
        digest = _sha256_file(image)
    except OSError:
        digest = None

    if digest is not None:
        cached = _load_cache(path, source, page, digest)
        if cached is not None:
            return cached

    lines = _run_ocr(image_path)
    if digest is not None:
        _write_cache(path, source, page, digest, lines)
    return lines
