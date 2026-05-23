"""CPU smoke tests for the PaddleOCR handler.

PaddleOCR and PPStructure are mocked via ``sys.modules`` injection so the
test suite can run on a Mac without GPU or paddlepaddle. The mocks return
deterministic OCR records that exercise the parser, the multi-language
merge, the structure/table parsers, annotate/crops output, etc.

Run with::

    python3 test_handler.py

Exits 0 and prints ``ALL TESTS PASSED`` on success.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import types
from typing import Any, Dict, List, Tuple


_DET_BOXES_FOR_LANG: Dict[str, List[Tuple[List[List[float]], Tuple[str, float]]]] = {
    "en": [
        ([[10.0, 10.0], [200.0, 10.0], [200.0, 50.0], [10.0, 50.0]], ("Hello world", 0.97)),
        ([[10.0, 70.0], [260.0, 70.0], [260.0, 110.0], [10.0, 110.0]], ("Total: $42.50", 0.92)),
    ],
    "fa": [
        ([[20.0, 20.0], [300.0, 20.0], [300.0, 60.0], [20.0, 60.0]], ("سلام دنیا", 0.95)),
        ([[20.0, 80.0], [400.0, 80.0], [400.0, 120.0], [20.0, 120.0]], ("متن فارسی نمونه", 0.91)),
    ],
    "arabic": [
        ([[15.0, 15.0], [310.0, 15.0], [310.0, 55.0], [15.0, 55.0]], ("مرحبا بالعالم", 0.94)),
    ],
    "ch": [
        ([[5.0, 5.0], [120.0, 5.0], [120.0, 40.0], [5.0, 40.0]], ("你好世界", 0.96)),
    ],
}


class _MockPaddleOCR:
    def __init__(self, lang: str = "en", **kwargs: Any) -> None:
        self.lang = lang
        self.kwargs = kwargs

    def ocr(self, image: Any, cls: bool = True) -> List[List[Any]]:
        recs = _DET_BOXES_FOR_LANG.get(self.lang, _DET_BOXES_FOR_LANG["en"])
        return [[list(r) for r in recs]]


class _MockPPStructure:
    def __init__(self, lang: str = "en", **kwargs: Any) -> None:
        self.lang = lang
        self.kwargs = kwargs

    def __call__(self, image: Any) -> List[Dict[str, Any]]:
        h = getattr(image, "shape", (400, 600, 3))[0]
        w = getattr(image, "shape", (400, 600, 3))[1]
        return [
            {
                "type": "title",
                "bbox": [10.0, 5.0, w - 10.0, 40.0],
                "res": [
                    [[[10.0, 5.0], [w - 10.0, 5.0], [w - 10.0, 40.0], [10.0, 40.0]], ("Document Title", 0.99)]
                ],
            },
            {
                "type": "text",
                "bbox": [10.0, 50.0, w - 10.0, 200.0],
                "res": [
                    [[[10.0, 50.0], [w - 10.0, 50.0], [w - 10.0, 90.0], [10.0, 90.0]], ("Paragraph line one.", 0.95)],
                    [[[10.0, 100.0], [w - 10.0, 100.0], [w - 10.0, 140.0], [10.0, 140.0]], ("Paragraph line two.", 0.94)],
                ],
            },
            {
                "type": "table",
                "bbox": [10.0, 210.0, w - 10.0, h - 10.0],
                "res": {
                    "html": "<table><tr><td>Name</td><td>Score</td></tr><tr><td>Ada</td><td>99</td></tr></table>",
                    "cells": [
                        {"row": 0, "col": 0, "text": "Name"},
                        {"row": 0, "col": 1, "text": "Score"},
                        {"row": 1, "col": 0, "text": "Ada"},
                        {"row": 1, "col": 1, "text": "99"},
                    ],
                    "boxes": [
                        [10, 210, 120, 250],
                        [120, 210, w - 10, 250],
                        [10, 250, 120, 290],
                        [120, 250, w - 10, 290],
                    ],
                },
            },
        ]


def _install_module(name: str, module: types.ModuleType) -> None:
    sys.modules[name] = module


_paddleocr_mod = types.ModuleType("paddleocr")
_paddleocr_mod.PaddleOCR = _MockPaddleOCR
_paddleocr_mod.PPStructure = _MockPPStructure
_install_module("paddleocr", _paddleocr_mod)

if "cv2" not in sys.modules:
    cv2_mod = types.ModuleType("cv2")
    cv2_mod.IMREAD_COLOR = 1
    cv2_mod.COLOR_BGR2RGB = 4

    def _imdecode(arr, flag):
        return None

    def _cvtColor(arr, code):
        return arr

    cv2_mod.imdecode = _imdecode
    cv2_mod.cvtColor = _cvtColor
    _install_module("cv2", cv2_mod)

os.environ.setdefault("PADDLE_USE_GPU", "false")
os.environ.setdefault("PADDLE_LANGS", "en")

import requests

_real_requests_get = requests.get


def _fake_requests_get(url: str, timeout: int = 60):
    class _Resp:
        status_code = 200
        content = _make_text_png()

        def raise_for_status(self) -> None:
            return None

    return _Resp()


requests.get = _fake_requests_get


from PIL import Image, ImageDraw, ImageFont


def _make_text_png(text: str = "Hello world", size: Tuple[int, int] = (600, 200)) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, 36)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()
    draw.text((20, 60), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


import handler as H



_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  ok   {name}")
    else:
        msg = f"  FAIL {name}: {detail}" if detail else f"  FAIL {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _png_b64() -> str:
    return base64.b64encode(_make_text_png()).decode("ascii")




def test_language_validation() -> None:
    _section("language code validation")
    canon, bad = H._validate_languages(["en", "fa", "ar", "ch_sim", "fr", "garbage"])
    _check(
        "canonical includes fa",
        "fa" in canon,
        f"canon={canon}",
    )
    _check(
        "ar aliases to arabic",
        "arabic" in canon,
        f"canon={canon}",
    )
    _check(
        "ch_sim aliases to ch",
        "ch" in canon,
        f"canon={canon}",
    )
    _check(
        "fr aliases to french",
        "french" in canon,
        f"canon={canon}",
    )
    _check(
        "garbage is rejected",
        bad == ["garbage"],
        f"bad={bad}",
    )
    _check(
        "no duplicates in canonical",
        len(canon) == len(set(canon)),
        f"canon={canon}",
    )


def test_input_dispatch() -> None:
    _section("input dispatch (url / b64 / list / pdf)")

    items = H.collect_inputs({"image_url": "https://example.com/img.png"})
    _check("image_url is collected", len(items) == 1 and items[0]["kind"] == "image_url")

    items = H.collect_inputs({"image_b64": _png_b64()})
    _check(
        "image_b64 decoded",
        len(items) == 1 and items[0]["kind"] == "image_b64" and items[0].get("bytes"),
        f"items={items}",
    )

    items = H.collect_inputs({"image_urls": ["a.png", "b.png"]})
    _check("image_urls list", len(items) == 2 and all(i["kind"] == "image_url" for i in items))

    items = H.collect_inputs({
        "images": [
            {"type": "url", "data": "https://x/a.png"},
            {"type": "b64", "data": _png_b64()},
        ]
    })
    _check(
        "mixed images list",
        len(items) == 2 and items[0]["kind"] == "image_url" and items[1]["kind"] == "image_b64",
    )

    items = H.collect_inputs({"pdf_url": "https://example.com/doc.pdf"})
    _check("pdf_url is collected", len(items) == 1 and items[0]["kind"] == "pdf_url")


def test_ocr_task() -> None:
    _section("ocr task end-to-end (mocked)")
    event = {"input": {"image_b64": _png_b64(), "languages": ["en"], "use_gpu": False, "tasks": ["ocr"]}}
    resp = H.handler(event)
    _check("response has results", isinstance(resp.get("results"), list) and len(resp["results"]) == 1)
    pages = resp["results"][0].get("pages") or []
    _check("page exists", len(pages) == 1, f"pages={pages}")
    ocr = pages[0].get("ocr") if pages else {}
    _check(
        "ocr has boxes/texts/scores arrays",
        isinstance(ocr, dict) and "boxes" in ocr and "texts" in ocr and "scores" in ocr,
        f"ocr={ocr}",
    )
    _check(
        "ocr returned expected count",
        ocr.get("texts") and len(ocr["texts"]) == 2,
        f"texts={ocr.get('texts')}",
    )
    _check(
        "first text matches mock",
        ocr.get("texts", [""])[0] == "Hello world",
        f"first={ocr.get('texts')}",
    )
    first_box = ocr.get("boxes", [[]])[0] if ocr.get("boxes") else []
    _check(
        "boxes normalized to [0,1]",
        all(0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0 for p in first_box),
        f"first_box={first_box}",
    )


def test_text_only_task() -> None:
    _section("text_only task")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en"],
            "use_gpu": False,
            "tasks": ["text_only"],
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    _check(
        "text is concatenated",
        "text" in page and "Hello world" in page["text"] and "Total" in page["text"],
        f"text={page.get('text')}",
    )


def test_structure_task() -> None:
    _section("structure task")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en"],
            "use_gpu": False,
            "tasks": ["structure"],
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    regions = page.get("structure") or []
    _check("3 regions returned", len(regions) == 3, f"regions={regions}")
    types = [r.get("type") for r in regions]
    _check("region types include text and table", "table" in types and "text" in types, f"types={types}")
    title_region = next((r for r in regions if r.get("type") == "title"), None)
    _check(
        "title content is list of OCR items",
        isinstance(title_region.get("content"), list) and title_region["content"][0].get("text") == "Document Title",
        f"content={title_region.get('content') if title_region else None}",
    )


def test_table_task() -> None:
    _section("table task")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en"],
            "use_gpu": False,
            "tasks": ["table"],
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    tables = page.get("tables") or []
    _check("one table extracted", len(tables) == 1, f"tables={tables}")
    table = tables[0]
    _check(
        "table has html",
        isinstance(table.get("html"), str) and "<table>" in table["html"],
        f"html={table.get('html')}",
    )
    _check(
        "table has cells",
        isinstance(table.get("cells"), list) and len(table["cells"]) == 4,
        f"cells={table.get('cells')}",
    )


def test_annotate_task() -> None:
    _section("annotate task produces non-empty b64")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en"],
            "use_gpu": False,
            "tasks": ["annotate"],
            "annotate_text": True,
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    b64 = page.get("annotate_png_b64") or ""
    _check("annotate_png_b64 non-empty", isinstance(b64, str) and len(b64) > 100, f"len={len(b64)}")
    raw = base64.b64decode(b64)
    _check(
        "annotate output is valid PNG",
        raw.startswith(b"\x89PNG"),
        f"prefix={raw[:8]!r}",
    )


def test_crops_task() -> None:
    _section("crops task length matches detection count")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en"],
            "use_gpu": False,
            "tasks": ["ocr", "crops"],
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    crops = page.get("crops_png_b64") or []
    texts = page["ocr"]["texts"]
    _check(
        "crops count == detection count",
        len(crops) == len(texts),
        f"crops={len(crops)} texts={len(texts)}",
    )
    if crops:
        raw = base64.b64decode(crops[0])
        _check("crop[0] is valid PNG", raw.startswith(b"\x89PNG"), f"prefix={raw[:8]!r}")


def test_multilingual_merge() -> None:
    _section("multilingual merge (en + fa)")
    event = {
        "input": {
            "image_b64": _png_b64(),
            "languages": ["en", "fa"],
            "use_gpu": False,
            "tasks": ["ocr"],
        }
    }
    resp = H.handler(event)
    page = resp["results"][0]["pages"][0]
    texts = page["ocr"]["texts"]
    _check(
        "multilingual merge keeps both lang detections",
        any("Hello" in t for t in texts) and any("سلام" in t for t in texts),
        f"texts={texts}",
    )


def test_invalid_task_rejected() -> None:
    _section("invalid task rejected")
    event = {"input": {"image_b64": _png_b64(), "tasks": ["bogus"], "languages": ["en"]}}
    resp = H.handler(event)
    _check("error returned", isinstance(resp.get("error"), str) and "Unknown task" in resp["error"], f"resp={resp}")


def test_missing_input_rejected() -> None:
    _section("missing input rejected")
    resp = H.handler({"input": {}})
    _check("missing input returns error", isinstance(resp.get("error"), str), f"resp={resp}")


def test_normalize_handles_both_formats() -> None:
    _section("normalize_ocr handles wrapped and flat formats")
    wrapped = [[
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], ("a", 0.9)],
    ]]
    flat = [
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], ("b", 0.8)],
    ]
    w = H.normalize_ocr(wrapped, 100, 100)
    f = H.normalize_ocr(flat, 100, 100)
    _check("wrapped parsed", len(w) == 1 and w[0]["text"] == "a", f"got={w}")
    _check("flat parsed", len(f) == 1 and f[0]["text"] == "b", f"got={f}")


def test_pdf_input_with_mock_pdf() -> None:
    """PDF rendering via PyMuPDF — only run if fitz is installed."""
    _section("PDF input (best-effort)")
    if H.fitz is None and H._pdf2image_convert is None:
        _check("PDF renderer available (skipped)", True, "no renderer")
        return
    if H.fitz is None:
        _check("PyMuPDF available (skipped)", True)
        return
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text(fitz.Point(40, 80), "Synthetic PDF", fontsize=18)
    buf = io.BytesIO()
    doc.save(buf)
    pdf_bytes = buf.getvalue()
    doc.close()

    original = requests.get

    def _r(url, timeout=60):
        class R:
            status_code = 200
            content = pdf_bytes

            def raise_for_status(self) -> None:
                return None

        return R()

    requests.get = _r
    try:
        resp = H.handler({
            "input": {
                "pdf_url": "https://example.com/x.pdf",
                "languages": ["en"],
                "use_gpu": False,
                "tasks": ["ocr"],
                "page_limit": 1,
            }
        })
    finally:
        requests.get = original
    pages = resp["results"][0].get("pages") or []
    _check("pdf rendered and ocr ran", len(pages) >= 1, f"pages={len(pages)}")




def main() -> int:
    tests = [
        test_language_validation,
        test_input_dispatch,
        test_ocr_task,
        test_text_only_task,
        test_structure_task,
        test_table_task,
        test_annotate_task,
        test_crops_task,
        test_multilingual_merge,
        test_invalid_task_rejected,
        test_missing_input_rejected,
        test_normalize_handles_both_formats,
        test_pdf_input_with_mock_pdf,
    ]
    for t in tests:
        try:
            t()
        except Exception as e:
            import traceback

            traceback.print_exc()
            _FAILURES.append(f"{t.__name__}: {e}")

    print()
    if _FAILURES:
        print(f"FAILED: {len(_FAILURES)} test(s): {_FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
