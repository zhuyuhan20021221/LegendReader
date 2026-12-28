"""Run in the isolated paddleocr env: python ocr_infer.py <image>."""
import json
import sys


def main():
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        ocr_version="PP-OCRv6",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )
    res = ocr.predict(sys.argv[1])[0]
    texts_raw = res.get("rec_texts")
    scores_raw = res.get("rec_scores")
    boxes_raw = res.get("rec_boxes")
    texts = [str(t) for t in (list(texts_raw) if texts_raw is not None else [])]
    scores = [float(s) for s in (list(scores_raw) if scores_raw is not None else [])]
    scores += [0.0] * (len(texts) - len(scores))
    boxes = []
    for b in (list(boxes_raw) if boxes_raw is not None else []):
        xs = [p[0] if isinstance(p, (list, tuple)) else p for p in b]
        ys = [p[1] if isinstance(p, (list, tuple)) else None for p in b]
        ys = [v for v in ys if v is not None]
        if len(xs) >= 4 and not ys:
            bb = xs[:4]
        else:
            bb = [min(xs), min(ys), max(xs), max(ys)]
        boxes.append([int(round(v)) for v in bb])
    print(json.dumps({"rec_texts": texts, "rec_scores": scores, "rec_boxes": boxes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
