"""Deterministic rendering for T5 highlight and T6 target-card tasks."""
from pathlib import Path
import hashlib
import json

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = str(ROOT / "eval" / "assets" / "DejaVuSans.ttf")
T5_CANDIDATE_COLORS = (
    (0, 0, 0),
    (220, 30, 0),
    (0, 90, 220),
    (255, 215, 0),
    (0, 130, 0),
)
TARGET_STROKE_COLOR = (220, 0, 0)
CARD_SIZE = (2048, 2048)
MAX_OPTIONS = 8
DEFAULT_FONT_SIZE = 14


def _font(size=None):
    return ImageFont.truetype(FONT_PATH, size or DEFAULT_FONT_SIZE)


def _rel_luminance(rgb):
    def lin(c):
        v = c / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(v) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _pick_t5_color(im, box):
    w, h = im.size
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    patches = []
    for px0, py0, px1, py1 in (
        (x1 - 12, y1 - 12, x2 + 13, y1 - 3),
        (x1 - 12, y2 + 4, x2 + 13, y2 + 13),
        (x1 - 12, y1 - 4, x1 - 3, y2 + 4),
        (x2 + 4, y1 - 4, x2 + 13, y2 + 4),
    ):
        cx0, cy0 = max(0, int(round(px0))), max(0, int(round(py0)))
        cx1, cy1 = min(w, int(round(px1))), min(h, int(round(py1)))
        if cx1 > cx0 and cy1 > cy0:
            patches.append(im.crop((cx0, cy0, cx1, cy1)))
    if patches:
        total = sum(p.size[0] * p.size[1] for p in patches)
        acc = [0.0, 0.0, 0.0]
        for p in patches:
            px = list(p.getdata())
            for c in range(3):
                acc[c] += sum(v[c] for v in px) / total
        bg = tuple(int(round(v)) for v in acc)
    else:
        bg = im.getpixel((max(0, min(w - 1, x1)), max(0, min(h - 1, y1))))[:3]
    bg_l = _rel_luminance(bg)
    best_color = T5_CANDIDATE_COLORS[0]
    best_ratio = -1.0
    for cand in T5_CANDIDATE_COLORS:
        l1, l2 = sorted((bg_l, _rel_luminance(cand)), reverse=True)
        ratio = (l1 + 0.05) / (l2 + 0.05)
        if ratio > best_ratio:
            best_ratio = ratio
            best_color = cand
    return best_color


def _crop_region(image, box, pad=(0, 0, 0, 0)):
    w, h = image.size
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, y1 = x1 - pad[0], y1 - pad[1]
    x2, y2 = x2 + pad[2], y2 + pad[3]
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(image.crop((sx1, sy1, sx2, sy2)), (sx1 - x1, sy1 - y1))
    return canvas, x1, y1


def t6_card_regions(spec):
    candidates = list(spec.get("candidates") or [])[:MAX_OPTIONS]
    n = len(candidates)
    row_h = (CARD_SIZE[1] - 64) // max(n, 1)
    regions = []
    for i in range(n):
        y_top = 32 + i * row_h
        regions.append({
            "title_rect": [1040, y_top, 2016, y_top + 52],
            "image_rect": [1060, y_top + 64, 2000, y_top + row_h - 12],
        })
    return regions


def _render_t6_card(image, spec):
    src = image.convert("RGB")
    card = Image.new("RGB", CARD_SIZE, (255, 255, 255))
    draw = ImageDraw.Draw(card)
    tb = spec.get("target_box") or spec.get("box")
    if not tb or len(tb) != 4:
        raise ValueError("single_target_choice render spec missing target_box")
    tx1, ty1, tx2, ty2 = (float(v) for v in tb)
    tw, th = max(1.0, tx2 - tx1), max(1.0, ty2 - ty1)
    pad_x, pad_y = max(tw * 2.0, 160.0), max(th * 2.0, 160.0)
    ctx, ox, oy = _crop_region(src, (tx1 - pad_x, ty1 - pad_y, tx2 + pad_x, ty2 + pad_y))
    cw, ch = ctx.size
    scale = min(968.0 / cw, 1984.0 / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    ctx_resized = ctx.resize((nw, nh), Image.Resampling.LANCZOS)
    px, py = 32 + (968 - nw) // 2, 32 + (1984 - nh) // 2
    card.paste(ctx_resized, (px, py))
    sx, sy = nw / cw, nh / ch
    rx1 = px + (tx1 - ox) * sx
    ry1 = py + (ty1 - oy) * sy
    rx2 = px + (tx2 - ox) * sx
    ry2 = py + (ty2 - oy) * sy
    draw.rectangle([int(round(rx1)) - 8, int(round(ry1)) - 8,
                    int(round(rx2)) + 8, int(round(ry2)) + 8],
                   outline=TARGET_STROKE_COLOR, width=6)

    candidates = list(spec.get("candidates") or [])[:MAX_OPTIONS]
    if candidates:
        font = _font(36)
        for i, (item, reg) in enumerate(zip(candidates, t6_card_regions(spec))):
            box = item.get("box") if isinstance(item, dict) else item
            if not box or len(box) != 4:
                raise ValueError(f"candidate {i} missing box")
            letter = chr(ord("A") + i)
            tx1, ty1, tx2, ty2 = reg["title_rect"]
            ix1, iy1, ix2, iy2 = reg["image_rect"]
            draw.rectangle([tx1, ty1, tx2, ty2], fill=(232, 234, 238))
            draw.text((tx1 + 16, ty1 + 8), letter, fill=(20, 20, 20), font=font)
            crop, _, _ = _crop_region(src, box)
            cwid, chgt = crop.size
            avail_w, avail_h = ix2 - ix1, iy2 - iy1
            cscale = min(avail_w / cwid, avail_h / chgt)
            cnw, cnh = max(1, int(round(cwid * cscale))), max(1, int(round(chgt * cscale)))
            cres = crop.resize((cnw, cnh), Image.Resampling.NEAREST)
            card.paste(cres, (ix1, iy1 + (avail_h - cnh) // 2))
    return card


def render_image(image, task, render_spec):
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    spec = render_spec or {}
    task = str(task).lower()

    if task == "t5":
        box = spec.get("box")
        if box:
            x1, y1, x2, y2 = (float(v) for v in box)
            color = _pick_t5_color(out, (x1, y1, x2, y2))
            w, h = out.size
            ox1 = max(0, int(round(x1)) - 3)
            oy1 = max(0, int(round(y1)) - 3)
            ox2 = min(w - 1, int(round(x2)) + 3)
            oy2 = min(h - 1, int(round(y2)) + 3)
            if ox2 >= ox1 and oy2 >= oy1:
                draw.rectangle([ox1, oy1, ox2, oy2], outline=color, width=4)
        return out

    if task == "t6":
        return _render_t6_card(out, spec)

    return out


def renderer_info():
    font_hash = hashlib.sha256(Path(FONT_PATH).read_bytes()).hexdigest()
    return {
        "font_hash": font_hash,
        "layout": {
            "t6_card_size": list(CARD_SIZE),
            "max_options": MAX_OPTIONS,
            "option_title_font_size": 36,
            "target_stroke_width": 6,
            "t5_stroke_width": 4,
        },
    }


def render_cached(instance, root=ROOT, cache_dir=None):
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "runs" / "render_cache"
    image_info = instance["image"]
    spec = image_info.get("render") or {}
    task = instance["task"]
    info = renderer_info()
    payload = json.dumps({"font_hash": info["font_hash"], "layout": info["layout"],
                          "task": task, "render": spec}, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    out_path = cache_dir / f"{task}_{instance.get('page_id', 'page')}_{digest}.png"
    if out_path.is_file():
        return out_path
    src_path = root / image_info["page"]
    with Image.open(src_path) as im:
        rendered = render_image(im, task, spec)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rendered.save(out_path)
    return out_path
