"""Paths, model parameters, and runtime settings for LegendReader."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "images"
GT = ROOT / "gt"
TASKS = Path(os.environ.get("LR_TASKS_ROOT") or ROOT / "tasks")
RUNS = Path(os.environ.get("LR_RUNS_ROOT") or ROOT / "runs")
OCR_CACHE = Path(os.environ.get("OCR_CACHE_DIR") or ROOT / "runs" / "ocr_cache")

API = os.environ.get(
    "OPENCODE_GO_BASE_URL",
    "https://opencode.ai/inference/go/openai/v1/chat/completions",
)
MODEL = os.environ.get("LR_MODEL", "deepseek-v4.1-flash")
PROVIDER = "opencode-go"
SYSTEM = "You are an expert in geology and cartography with a focus on geologic map."

TEMPERATURE = 0
SEED = 42
S1_MAX_TOKENS = 8192
TEXT_MAX_TOKENS = 4096
SYMBOL_MAX_TOKENS = 2048

MODELS = (
    "deepseek-v4.1-flash",
    "hy4-flash",
    "kimi-k3.1-pro",
    "k3.2-flash",
    "glm-5.3-flash",
)
_REASONING_EFFORT = {
    "deepseek-v4.1-flash": "none",
    "hy4-flash": "none",
    "kimi-k3.1-pro": "low",
    "k3.2-flash": "low",
    "glm-5.3-flash": "low",
}
_OMIT_SAMPLING = {"kimi-k3.1-pro", "k3.2-flash"}
PARAM_KEYS = ("temperature", "top_p", "seed", "reasoning_effort")


def request_params(model=None):
    """Request parameters sent to OpenCode Go; omitted parameters are None."""
    key = str(model or MODEL).strip().casefold()
    if key in _OMIT_SAMPLING:
        return {
            "temperature": None,
            "top_p": None,
            "seed": None,
            "reasoning_effort": _REASONING_EFFORT.get(key, "low"),
        }
    return {
        "temperature": TEMPERATURE,
        "top_p": None,
        "seed": SEED,
        "reasoning_effort": _REASONING_EFFORT.get(key, "none"),
    }


OCR_ENV_PY = os.environ.get("OCR_ENV_PY", "").strip()
EMB_MODEL = "intfloat/multilingual-e5-large-instruct"
QUERY_CHARS = 80
SCALE = 2


def _positive_int_env(name, default):
    """Concurrency settings must be integers >= 1."""
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise RuntimeError(f"{name} must be an integer >=1, got: {raw!r}") from None
    if value < 1:
        raise RuntimeError(f"{name} must be an integer >=1, got: {raw!r}")
    return value


PAGE_WORKERS = _positive_int_env("LR_PAGE_WORKERS", 4)
CHUNK_WORKERS = _positive_int_env("LR_CHUNK_WORKERS", 8)
VLM_CONCURRENCY = _positive_int_env("LR_VLM_CONCURRENCY", 8)


def ocr_python():
    """Path to the isolated Python interpreter with PaddleOCR installed."""
    if not OCR_ENV_PY:
        raise RuntimeError(
            "OCR_ENV_PY is not set: specify the Python interpreter with paddleocr "
            "installed, e.g. export OCR_ENV_PY=/path/to/paddleocr-env/bin/python"
        )
    return OCR_ENV_PY
