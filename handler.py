"""RunPod serverless handler for PaddleOCR with PP-Structure.

Provides multilingual OCR (with strong support for Asian and Arabic-script
languages such as Persian/Farsi, Arabic, Urdu, Chinese, Japanese, Korean) plus
layout analysis, table recognition, key-value extraction, annotation, and
region cropping.

Output schema is intentionally compatible with the companion ``runpod-easyocr``
worker so downstream code can switch engines without changes.
"""
from __future__ import annotations

import base64
import io
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

try:
    from paddleocr import PPStructure
except Exception:
    PPStructure = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required") from e

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as e:
    raise RuntimeError("Pillow is required") from e

try:
    import cv2
except Exception:
    cv2 = None

try:
    from pdf2image import convert_from_bytes as _pdf2image_convert
except Exception:
    _pdf2image_convert = None

try:
    import fitz
except Exception:
    fitz = None



ALLOWED_LANGUAGES = {
    "en",
    "ch",
    "chinese_cht",
    "arabic",
    "ar",
    "fa",
    "urdu",
    "ur",
    "cyrillic",
    "devanagari",
    "japan",
    "korean",
    "french",
    "german",
    "spanish",
    "portuguese",
    "italian",
    "vi",
    "thai",
    "latin",
    "te",
    "ta",
    "kn",
    "ka",
}

_LANGUAGE_ALIASES = {
    "ar": "arabic",
    "ur": "urdu",
    "persian": "fa",
    "farsi": "fa",
    "chinese": "ch",
    "ch_sim": "ch",
    "ch_tra": "chinese_cht",
    "ja": "japan",
    "ko": "korean",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "pt": "portuguese",
    "it": "italian",
    "th": "thai",
    "ru": "cyrillic",
    "hi": "devanagari",
}


def _normalize_language(code: str) -> str:
    code = (code or "").strip().lower()
    return _LANGUAGE_ALIASES.get(code, code)


def _validate_languages(langs: List[str]) -> Tuple[List[str], List[str]]:
    """Return (canonical_langs, bad_codes)."""
    canon: List[str] = []
    bad: List[str] = []
    for raw in langs:
        c = _normalize_language(str(raw))
        if not c:
            continue
        if c not in ALLOWED_LANGUAGES:
            bad.append(raw)
            continue
        if c not in canon:
            canon.append(c)
    return canon, bad




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    return _to_py_scalar(obj)




_OCR_CACHE: Dict[Tuple[str, bool, bool], Any] = {}
_STRUCTURE_CACHE: Dict[Tuple[str, bool, bool], Any] = {}


def get_ocr(lang: str, use_gpu: bool, use_angle_cls: bool, **kwargs: Any) -> Any:
    """Return a cached PaddleOCR instance for a single language."""
    if PaddleOCR is None:
        raise RuntimeError(
            "paddleocr is not installed. Install via 'pip install paddleocr'."
        )
    key = (lang, bool(use_gpu), bool(use_angle_cls))
    if key not in _OCR_CACHE:
        init_kwargs: Dict[str, Any] = {
            "lang": lang,
            "use_angle_cls": bool(use_angle_cls),
            "use_gpu": bool(use_gpu),
            "show_log": False,
        }
        for k in (
            "det_db_thresh",
            "det_db_box_thresh",
            "det_db_unclip_ratio",
            "drop_score",
            "rec_model_dir",
            "det_model_dir",
            "cls_model_dir",
            "max_text_length",
            "rec_batch_num",
        ):
            if k in kwargs and kwargs[k] is not None:
                init_kwargs[k] = kwargs[k]
        _OCR_CACHE[key] = PaddleOCR(**init_kwargs)
    return _OCR_CACHE[key]


def get_structure(lang: str, use_gpu: bool, use_angle_cls: bool) -> Any:
    """Return a cached PP-Structure instance."""
    if PPStructure is None:
        raise RuntimeError(
            "paddleocr.PPStructure is not available in this build."
        )
    key = (lang, bool(use_gpu), bool(use_angle_cls))
    if key not in _STRUCTURE_CACHE:
        _STRUCTURE_CACHE[key] = PPStructure(
            lang=lang,
            use_gpu=use_gpu,
            use_angle_cls=use_angle_cls,
            show_log=False,
            table=True,
            ocr=True,
            layout=True,
        )
    return _STRUCTURE_CACHE[key]




_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def download_bytes(url: str, timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def decode_image_b64(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def collect_inputs(inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize image/pdf inputs to a list of typed dicts."""
    items: List[Dict[str, Any]] = []

    if isinstance(inp.get("image_url"), str) and inp["image_url"]:
        items.append({"kind": "image_url", "url": inp["image_url"]})
    if isinstance(inp.get("image_b64"), str) and inp["image_b64"]:
        try:
            items.append({"kind": "image_b64", "bytes": decode_image_b64(inp["image_b64"])})
        except Exception as e:
            items.append({"kind": "image_b64", "error": str(e)})

    image_urls = inp.get("image_urls")
    if isinstance(image_urls, str):
        image_urls = [image_urls]
    for u in image_urls or []:
        if isinstance(u, str) and u:
            items.append({"kind": "image_url", "url": u})

    pdf_urls = inp.get("pdf_urls")
    if isinstance(pdf_urls, str):
        pdf_urls = [pdf_urls]
    if not pdf_urls:
        single = inp.get("pdf_url")
        pdf_urls = [single] if single else []
    for u in pdf_urls or []:
        if isinstance(u, str) and u:
            items.append({"kind": "pdf_url", "url": u})

    images = inp.get("images") or []
    if isinstance(images, dict):
        images = [images]
    for i, img in enumerate(images):
        if not isinstance(img, dict):
            items.append({"kind": "image_b64", "error": f"images[{i}] is not an object"})
            continue
        t = img.get("type")
        data = img.get("data")
        if t == "url":
            if not isinstance(data, str) or not data:
                items.append({"kind": "image_url", "error": f"images[{i}].data missing"})
            else:
                items.append({"kind": "image_url", "url": data})
        elif t == "b64":
            try:
                b = decode_image_b64(data)
                items.append({"kind": "image_b64", "bytes": b})
            except Exception as e:
                items.append({"kind": "image_b64", "error": str(e)})
        elif t == "pdf_url":
            if isinstance(data, str) and data:
                items.append({"kind": "pdf_url", "url": data})
            else:
                items.append({"kind": "pdf_url", "error": f"images[{i}].data missing"})
        else:
            items.append({"kind": "image_b64", "error": f"images[{i}].type must be 'url'|'b64'|'pdf_url'"})

    return items




def image_bytes_to_array(image_bytes: bytes) -> np.ndarray:
    """Return an RGB ndarray (H, W, 3) uint8 from raw image bytes."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            return np.array(im.convert("RGB"))
    except Exception:
        if cv2 is None:
            raise
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("could not decode image bytes")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def image_bytes_size(image_bytes: bytes) -> Tuple[int, int]:
    with Image.open(io.BytesIO(image_bytes)) as im:
        return im.size


def array_to_png_bytes(arr: np.ndarray) -> bytes:
    im = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def pdf_bytes_to_image_bytes(
    pdf_bytes: bytes,
    dpi: int = 200,
    page_limit: Optional[int] = None,
) -> List[bytes]:
    """Render a PDF into per-page PNG byte strings."""
    pages: List[bytes] = []

    if _pdf2image_convert is not None:
        try:
            kwargs: Dict[str, Any] = {"dpi": dpi, "fmt": "png"}
            if page_limit:
                kwargs["last_page"] = int(page_limit)
            images = _pdf2image_convert(pdf_bytes, **kwargs)
            for im in images:
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                pages.append(buf.getvalue())
            return pages
        except Exception:
            pages = []

    if fitz is not None:
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            total = len(doc)
            limit = total if not page_limit else min(total, int(page_limit))
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for i in range(limit):
                pix = doc.load_page(i).get_pixmap(matrix=mat, alpha=False)
                pages.append(pix.tobytes("png"))
            return pages
        except Exception:
            pass

    raise RuntimeError("No PDF renderer available (need pdf2image or pymupdf)")




def _looks_like_line_record(x: Any) -> bool:
    """Return True if ``x`` looks like ``[box_pts, (text, conf)]``."""
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        return False
    box, txt = x[0], x[1]
    if not isinstance(box, list) or not box:
        return False
    if not isinstance(box[0], (list, tuple)) or len(box[0]) < 2:
        return False
    if not isinstance(box[0][0], (int, float)):
        return False
    if isinstance(txt, (list, tuple)) and len(txt) >= 1 and isinstance(txt[0], str):
        return True
    return False


def _flatten_ocr_result(raw: Any) -> List[Any]:
    """Flatten PaddleOCR's nested return value to a list of line records.

    PaddleOCR returns one of:
        - newer (>=2.6):  [[ [box, (text, conf)], ... ]]  (one per image)
        - older:          [ [box, (text, conf)], ... ]
        - empty image (newer):  [None]
    We always return a flat list of line records.
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or not raw:
        return []
    first = raw[0]
    if first is None:
        return []
    if _looks_like_line_record(first):
        return raw
    if isinstance(first, list):
        return list(first)
    return []


def _ocr_record_to_dict(rec: Any, width: int, height: int) -> Optional[Dict[str, Any]]:
    """Convert a PaddleOCR line record into a normalized dict.

    Output keys: ``box`` (4 [x,y] points in [0..1]), ``text``, ``confidence``.
    """
    try:
        box_pts, text_conf = rec[0], rec[1]
    except Exception:
        return None
    text = ""
    conf = 0.0
    if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
        text = str(text_conf[0])
        try:
            conf = float(text_conf[1])
        except Exception:
            conf = 0.0
    elif isinstance(text_conf, str):
        text = text_conf

    norm_pts: List[List[float]] = []
    if width > 0 and height > 0:
        for pt in box_pts or []:
            try:
                x = float(_to_py_scalar(pt[0])) / float(width)
                y = float(_to_py_scalar(pt[1])) / float(height)
                x = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
                y = 0.0 if y < 0.0 else (1.0 if y > 1.0 else y)
                norm_pts.append([x, y])
            except Exception:
                continue
    else:
        for pt in box_pts or []:
            try:
                norm_pts.append([float(_to_py_scalar(pt[0])), float(_to_py_scalar(pt[1]))])
            except Exception:
                continue
    return {"box": norm_pts, "text": text, "confidence": conf}


def normalize_ocr(raw: Any, width: int, height: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in _flatten_ocr_result(raw):
        d = _ocr_record_to_dict(rec, width, height)
        if d is not None:
            out.append(d)
    return out


def merge_multilang_ocr(
    per_lang_results: List[List[Dict[str, Any]]],
    iou_threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """Merge OCR results from several language engines.

    Strategy: union of all detections, dedup by IoU of bounding rectangles —
    keep the higher-confidence one. Order roughly top-to-bottom.
    """
    flat: List[Dict[str, Any]] = []
    for results in per_lang_results:
        flat.extend(results)

    def bbox(p):
        xs = [pt[0] for pt in p.get("box") or []]
        ys = [pt[1] for pt in p.get("box") or []]
        if not xs or not ys:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs), min(ys), max(xs), max(ys))

    def iou(a, b):
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        inter = iw * ih
        a_area = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        b_area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = a_area + b_area - inter
        return inter / union if union > 0 else 0.0

    flat.sort(key=lambda r: float(r.get("confidence", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    kept_boxes: List[Tuple[float, float, float, float]] = []
    for rec in flat:
        b = bbox(rec)
        if any(iou(b, kb) >= iou_threshold for kb in kept_boxes):
            continue
        kept.append(rec)
        kept_boxes.append(b)

    kept.sort(key=lambda r: (
        min((pt[1] for pt in r.get("box") or []), default=0.0),
        min((pt[0] for pt in r.get("box") or []), default=0.0),
    ))
    return kept




def task_ocr(
    image_bytes: bytes,
    languages: List[str],
    use_gpu: bool,
    use_angle_cls: bool,
    ocr_kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    arr = image_bytes_to_array(image_bytes)
    h, w = arr.shape[0], arr.shape[1]
    per_lang: List[List[Dict[str, Any]]] = []
    for lang in languages:
        engine = get_ocr(lang, use_gpu, use_angle_cls, **ocr_kwargs)
        raw = engine.ocr(arr, cls=use_angle_cls)
        per_lang.append(normalize_ocr(raw, w, h))
    if len(per_lang) == 1:
        return per_lang[0]
    return merge_multilang_ocr(per_lang)


def task_text_only(ocr_results: List[Dict[str, Any]]) -> str:
    return " ".join(r.get("text", "") for r in ocr_results if r.get("text"))


def _structure_region_to_dict(
    region: Any, width: int, height: int
) -> Dict[str, Any]:
    rtype = ""
    bbox: List[float] = []
    content: Any = None
    if isinstance(region, dict):
        rtype = str(region.get("type") or "")
        bb = region.get("bbox") or []
        try:
            x0, y0, x1, y1 = (float(_to_py_scalar(v)) for v in bb[:4])
            if width > 0 and height > 0:
                bbox = [x0 / width, y0 / height, x1 / width, y1 / height]
            else:
                bbox = [x0, y0, x1, y1]
        except Exception:
            bbox = []
        res = region.get("res")
        if isinstance(res, dict):
            entry: Dict[str, Any] = {}
            if "html" in res:
                entry["html"] = res.get("html")
            if "cells" in res:
                entry["cells"] = json_safe(res.get("cells"))
            if "boxes" in res:
                entry["cell_boxes"] = json_safe(res.get("boxes"))
            content = entry or json_safe(res)
        elif isinstance(res, list):
            content = [
                _ocr_record_to_dict(item, width, height) or {}
                for item in res
            ]
        else:
            content = json_safe(res)
    return {"type": rtype, "bbox": bbox, "content": content}


def task_structure(
    image_bytes: bytes,
    languages: List[str],
    use_gpu: bool,
    use_angle_cls: bool,
) -> List[Dict[str, Any]]:
    arr = image_bytes_to_array(image_bytes)
    h, w = arr.shape[0], arr.shape[1]
    lang = languages[0] if languages else "en"
    engine = get_structure(lang, use_gpu, use_angle_cls)
    raw = engine(arr)
    if not isinstance(raw, list):
        return []
    return [_structure_region_to_dict(r, w, h) for r in raw]


def task_table(
    image_bytes: bytes,
    languages: List[str],
    use_gpu: bool,
    use_angle_cls: bool,
) -> List[Dict[str, Any]]:
    regions = task_structure(image_bytes, languages, use_gpu, use_angle_cls)
    tables: List[Dict[str, Any]] = []
    for region in regions:
        if str(region.get("type", "")).lower() == "table":
            tables.append({
                "bbox": region.get("bbox"),
                "html": (region.get("content") or {}).get("html") if isinstance(region.get("content"), dict) else None,
                "cells": (region.get("content") or {}).get("cells") if isinstance(region.get("content"), dict) else None,
                "cell_boxes": (region.get("content") or {}).get("cell_boxes") if isinstance(region.get("content"), dict) else None,
            })
    return tables


def task_kv(
    image_bytes: bytes,
    languages: List[str],
    use_gpu: bool,
    use_angle_cls: bool,
) -> Dict[str, Any]:
    """Key-value extraction. Best-effort: tries PP-StructureV2 SER/RE if the
    installed paddleocr exposes it; otherwise falls back to a simple OCR-based
    heuristic that pairs ``key: value`` lines.
    """
    arr = image_bytes_to_array(image_bytes)
    lang = languages[0] if languages else "en"

    try:
        engine = get_structure(lang, use_gpu, use_angle_cls)
        raw = engine(arr)
        if isinstance(raw, list) and raw and isinstance(raw[0], dict) and (
            "pred_id" in raw[0] or "label" in raw[0] or "kv" in raw[0]
        ):
            pairs: List[Dict[str, Any]] = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                label = item.get("label") or item.get("pred")
                text = item.get("text") or item.get("transcription")
                if label and text:
                    pairs.append({"label": str(label), "text": str(text)})
            if pairs:
                return {"engine": "ppstructure_v2", "pairs": pairs}
    except Exception:
        pass

    ocr_results = task_ocr(
        image_bytes, languages, use_gpu, use_angle_cls, ocr_kwargs={}
    )
    pairs: List[Dict[str, Any]] = []
    for r in ocr_results:
        t = r.get("text", "")
        m = re.match(r"^\s*([^:：]{1,40})\s*[:：]\s*(.+?)\s*$", t)
        if m:
            pairs.append({"label": m.group(1).strip(), "text": m.group(2).strip()})
    return {"engine": "heuristic", "pairs": pairs}


_CONF_GREEN = (40, 200, 80)
_CONF_YELLOW = (240, 200, 40)
_CONF_RED = (220, 60, 60)


def _conf_color(conf: float) -> Tuple[int, int, int]:
    if conf >= 0.85:
        return _CONF_GREEN
    if conf >= 0.5:
        return _CONF_YELLOW
    return _CONF_RED


def task_annotate(
    image_bytes: bytes,
    ocr_results: List[Dict[str, Any]],
    draw_text: bool = False,
) -> bytes:
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB").copy()
    draw = ImageDraw.Draw(rgb)
    w, h = rgb.size
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for r in ocr_results:
        box = r.get("box") or []
        pts: List[Tuple[float, float]] = []
        for p in box:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((float(p[0]) * w, float(p[1]) * h))
        if len(pts) < 2:
            continue
        color = _conf_color(float(r.get("confidence", 0.0)))
        draw.line(pts + [pts[0]], fill=color, width=2)
        if draw_text and font is not None:
            tx, ty = pts[0]
            try:
                draw.text((tx, max(0, ty - 12)), str(r.get("text", "")), fill=color, font=font)
            except Exception:
                pass
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


def task_crops(
    image_bytes: bytes, ocr_results: List[Dict[str, Any]]
) -> List[bytes]:
    out: List[bytes] = []
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        for r in ocr_results:
            box = r.get("box") or []
            xs = [float(p[0]) * w for p in box if isinstance(p, (list, tuple)) and len(p) >= 2]
            ys = [float(p[1]) * h for p in box if isinstance(p, (list, tuple)) and len(p) >= 2]
            if not xs or not ys:
                continue
            x0 = max(0, int(math.floor(min(xs))))
            y0 = max(0, int(math.floor(min(ys))))
            x1 = min(w, int(math.ceil(max(xs))))
            y1 = min(h, int(math.ceil(max(ys))))
            if x1 <= x0 or y1 <= y0:
                continue
            crop = rgb.crop((x0, y0, x1, y1))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            out.append(buf.getvalue())
    return out




_VALID_TASKS = {"ocr", "text_only", "structure", "table", "kv", "annotate", "crops"}


def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, str(e)


def _run_tasks_on_image_bytes(
    image_bytes: bytes,
    tasks: List[str],
    opts: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the requested task list against a single in-memory image."""
    page_out: Dict[str, Any] = {}
    warnings: List[str] = []
    languages: List[str] = opts["languages"]
    use_gpu: bool = bool(opts.get("use_gpu", True))
    use_angle_cls: bool = bool(opts.get("use_angle_cls", True))
    ocr_kwargs: Dict[str, Any] = opts.get("ocr_kwargs") or {}

    ocr_results: List[Dict[str, Any]] = []
    needs_ocr = bool({"ocr", "text_only", "annotate", "crops"} & set(tasks))
    if needs_ocr:
        try:
            ocr_results = task_ocr(
                image_bytes, languages, use_gpu, use_angle_cls, ocr_kwargs
            )
        except Exception as e:
            warnings.append(f"ocr failed: {e}")
            ocr_results = []

    if "ocr" in tasks:
        page_out["ocr"] = {
            "boxes": [r.get("box") for r in ocr_results],
            "texts": [r.get("text") for r in ocr_results],
            "scores": [r.get("confidence") for r in ocr_results],
        }
        page_out["results"] = ocr_results

    if "text_only" in tasks:
        page_out["text"] = task_text_only(ocr_results)

    if "structure" in tasks:
        try:
            page_out["structure"] = task_structure(
                image_bytes, languages, use_gpu, use_angle_cls
            )
        except Exception as e:
            warnings.append(f"structure failed: {e}")
            page_out["structure"] = []

    if "table" in tasks:
        try:
            page_out["tables"] = task_table(
                image_bytes, languages, use_gpu, use_angle_cls
            )
        except Exception as e:
            warnings.append(f"table failed: {e}")
            page_out["tables"] = []

    if "kv" in tasks:
        try:
            page_out["kv"] = task_kv(image_bytes, languages, use_gpu, use_angle_cls)
        except Exception as e:
            warnings.append(f"kv failed: {e}")
            page_out["kv"] = {"engine": "error", "pairs": []}

    if "annotate" in tasks:
        an, err = _safe(
            task_annotate, image_bytes, ocr_results, bool(opts.get("annotate_text", False))
        )
        if an is not None:
            page_out["annotate_png_b64"] = base64.b64encode(an).decode("ascii")
        else:
            warnings.append(f"annotate failed: {err}")

    if "crops" in tasks:
        cs, err = _safe(task_crops, image_bytes, ocr_results)
        if cs is not None:
            page_out["crops_png_b64"] = [base64.b64encode(c).decode("ascii") for c in cs]
        else:
            warnings.append(f"crops failed: {err}")

    if warnings:
        page_out["warnings"] = warnings
    return page_out


def process_image_input(
    item: Dict[str, Any], opts: Dict[str, Any], tasks: List[str]
) -> Dict[str, Any]:
    kind = item["kind"]
    out: Dict[str, Any] = {"input": {"kind": kind}}
    if kind == "image_url":
        out["input"]["url"] = item.get("url")

    if "error" in item:
        out["error"] = item["error"]
        return out

    try:
        if kind == "image_url":
            image_bytes = download_bytes(item["url"])
        else:
            image_bytes = item["bytes"]
    except Exception as e:
        out["error"] = f"fetch failed: {e}"
        return out

    page = _run_tasks_on_image_bytes(image_bytes, tasks, opts)
    page["index"] = 0
    out["pages"] = [page]
    return out


def process_pdf_input(
    item: Dict[str, Any], opts: Dict[str, Any], tasks: List[str]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"input": {"kind": "pdf_url", "url": item.get("url")}}
    try:
        pdf_bytes = download_bytes(item["url"])
    except Exception as e:
        out["error"] = f"download failed: {e}"
        return out

    try:
        page_pngs = pdf_bytes_to_image_bytes(
            pdf_bytes,
            dpi=int(opts.get("dpi", 200)),
            page_limit=opts.get("page_limit"),
        )
    except Exception as e:
        out["error"] = f"render pdf failed: {e}"
        return out

    pages_out: List[Dict[str, Any]] = []
    for idx, png in enumerate(page_pngs):
        page = _run_tasks_on_image_bytes(png, tasks, opts)
        page["index"] = idx
        pages_out.append(page)
    out["pages"] = pages_out
    return out




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    items = collect_inputs(inp)
    if not items:
        return {
            "error": (
                "Missing input. Provide 'image_url', 'image_b64', 'image_urls', "
                "'images', or 'pdf_url'/'pdf_urls'."
            )
        }

    tasks = inp.get("tasks") or ["ocr"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad_tasks = [t for t in tasks if t not in _VALID_TASKS]
    if bad_tasks:
        return {
            "error": f"Unknown task(s): {bad_tasks}. Valid tasks: {sorted(_VALID_TASKS)}"
        }

    default_langs_env = os.getenv("PADDLE_LANGS", "en")
    raw_langs: List[str] = inp.get("languages") or [
        l.strip() for l in default_langs_env.split(",") if l.strip()
    ]
    languages, bad_langs = _validate_languages(raw_langs)
    if not languages:
        return {
            "error": (
                f"No valid languages. Got {raw_langs}, bad={bad_langs}. "
                f"Allowed: {sorted(ALLOWED_LANGUAGES)}"
            )
        }

    use_gpu_default = os.getenv("PADDLE_USE_GPU", "true").lower() in ("1", "true", "yes")
    use_gpu = bool(inp.get("use_gpu", inp.get("gpu", use_gpu_default)))
    use_angle_cls = bool(inp.get("use_angle_cls", True))

    ocr_kwargs: Dict[str, Any] = {}
    for k in (
        "det_db_thresh",
        "det_db_box_thresh",
        "det_db_unclip_ratio",
        "drop_score",
        "rec_model_dir",
        "det_model_dir",
        "cls_model_dir",
        "max_text_length",
        "rec_batch_num",
    ):
        if k in inp and inp[k] is not None:
            ocr_kwargs[k] = inp[k]

    opts: Dict[str, Any] = {
        "languages": languages,
        "use_gpu": use_gpu,
        "use_angle_cls": use_angle_cls,
        "ocr_kwargs": ocr_kwargs,
        "annotate_text": bool(inp.get("annotate_text", False)),
        "dpi": int(inp.get("dpi", 200)),
        "page_limit": inp.get("page_limit"),
    }

    outputs: List[Dict[str, Any]] = []
    for item in items:
        if item.get("kind") == "pdf_url":
            outputs.append(process_pdf_input(item, opts, tasks))
        else:
            outputs.append(process_image_input(item, opts, tasks))

    response: Dict[str, Any] = {
        "results": outputs,
        "tasks": tasks,
        "languages": languages,
        "use_gpu": use_gpu,
        "use_angle_cls": use_angle_cls,
        "engine": "paddleocr",
    }
    if bad_langs:
        response["warnings"] = [f"ignored unknown languages: {bad_langs}"]
    return json_safe(response)


if runpod is not None:
    runpod.serverless.start({"handler": handler})
