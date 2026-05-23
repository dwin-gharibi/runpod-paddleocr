# Runpod PaddleOCR (Multilingual + Tables + Layout)

Serverless OCR worker for [RunPod](https://www.runpod.io/) powered by
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and PP-Structure.

This worker is the companion of `runpod-easyocr` — it ships an alternative
recognition engine that is generally stronger on:

- **Asian scripts** (Simplified + Traditional Chinese, Japanese, Korean)
- **Arabic-script languages** (Arabic, Persian/Farsi, Urdu)
- **Structured documents** — layout detection, table recognition (with HTML
  output), key-value / form extraction

Output schema matches `runpod-easyocr` so downstream pipelines can switch
engines by changing the endpoint URL.

---

## Features

| Task | What it does |
|-------|-------------|
| `ocr` | Text detection + recognition. Returns boxes (normalized 0..1), texts, and confidence scores. |
| `text_only` | Concatenated text across all detected regions. |
| `structure` | PP-Structure layout analysis. Regions tagged as `text`, `title`, `figure`, `table`, `list`, `reference`. |
| `table` | Table recognition. Returns HTML reconstruction plus per-cell content and pixel bounding boxes. |
| `kv` | Key-value (form) extraction. Uses PP-StructureV2 SER/RE if available, otherwise falls back to a heuristic regex parser. |
| `annotate` | Draws colored boxes (green/yellow/red by confidence) on the input image. Returned as a base64 PNG. |
| `crops` | Crops every detected text region. Returns a list of base64 PNGs. |

---

## Supported languages

PaddleOCR ships separate recognition models per script. This worker accepts
the following codes (with friendly aliases):

| Family | Code(s) | Aliases |
|--------|---------|---------|
| English | `en` | |
| Chinese (Simplified) | `ch` | `chinese`, `ch_sim` |
| Chinese (Traditional) | `chinese_cht` | `ch_tra` |
| **Arabic** | `arabic` | `ar` |
| **Persian / Farsi** | `fa` | `persian`, `farsi` |
| **Urdu** | `urdu` | `ur` |
| Cyrillic (Russian, etc.) | `cyrillic` | `ru` |
| Devanagari (Hindi, etc.) | `devanagari` | `hi` |
| Japanese | `japan` | `ja` |
| Korean | `korean` | `ko` |
| Vietnamese | `vi` | |
| Thai | `thai` | `th` |
| Latin (generic) | `latin` | |
| French, German, Spanish, Portuguese, Italian | `french`, `german`, `spanish`, `portuguese`, `italian` | `fr`, `de`, `es`, `pt`, `it` |
| Telugu, Tamil, Kannada, Georgian | `te`, `ta`, `kn`, `ka` | |

When you pass multiple languages, the worker spins up one PaddleOCR engine
per language (cached after first use), runs each independently against the
image, and merges the detections via IoU-based deduplication. This is slower
than single-language requests but recovers text that any one engine would
have missed (a common situation with mixed-script documents).

---

## When to use PaddleOCR vs EasyOCR

| Use PaddleOCR (this worker) when... | Use EasyOCR (the companion worker) when... |
|--------------------------------------|---------------------------------------------|
| Document is mostly **Chinese, Japanese, Korean, Arabic, Persian, or Urdu** | Document is mostly **Latin-script** (English, European languages) |
| You need **table** recognition with HTML output | You need quick **PDF-page-by-PDF-page** OCR with built-in deskewing |
| You need **layout regions** (titles vs paragraphs vs tables) | You need **rich text post-processing** (translation, hOCR, searchable PDF) |
| You're parsing **forms / receipts** with key-value pairs | You need **per-word bounding boxes** via Tesseract for legacy pipelines |

In practice, running both endpoints in parallel and picking the one with
higher mean confidence per language gives the best end-to-end accuracy.

---

## Input / output schema

### Request

```json
{
  "input": {
    "image_url": "https://...",
    "image_b64": "iVBORw0KGgo...",
    "image_urls": ["https://...", "https://..."],
    "images": [
      {"type": "url", "data": "https://..."},
      {"type": "b64", "data": "iVBORw0..."}
    ],
    "pdf_url": "https://...",
    "pdf_urls": ["https://..."],

    "languages": ["en", "fa", "arabic"],
    "use_gpu": true,
    "use_angle_cls": true,
    "tasks": ["ocr", "structure", "table"],

    "det_db_thresh": 0.3,
    "det_db_box_thresh": 0.5,
    "drop_score": 0.5,
    "max_text_length": 25,
    "rec_model_dir": null,
    "det_model_dir": null,

    "annotate_text": false,
    "dpi": 200,
    "page_limit": 5
  }
}
```

Any one of `image_url`, `image_b64`, `image_urls`, `images`, `pdf_url`, or
`pdf_urls` is sufficient. Multiple may be combined; results are returned in
input order.

### Response

```json
{
  "results": [
    {
      "input": {"kind": "image_url", "url": "..."},
      "pages": [
        {
          "index": 0,
          "ocr": {
            "boxes": [[[0.01,0.05], [0.4,0.05], [0.4,0.12], [0.01,0.12]]],
            "texts": ["Hello world"],
            "scores": [0.97]
          },
          "results": [
            {"box": [...], "text": "Hello world", "confidence": 0.97}
          ],
          "text": "Hello world",
          "structure": [...],
          "tables": [...],
          "kv": {"engine": "...", "pairs": [...]},
          "annotate_png_b64": "...",
          "crops_png_b64": ["...", "..."]
        }
      ]
    }
  ],
  "tasks": ["ocr"],
  "languages": ["en"],
  "use_gpu": true,
  "use_angle_cls": true,
  "engine": "paddleocr"
}
```

`boxes` coordinates are normalized to `[0, 1]` so they can be applied to
re-scaled images without further math.

---

## Example payloads

### 1. Basic English OCR

```json
{
  "input": {
    "image_url": "https://example.com/receipt.png",
    "languages": ["en"],
    "tasks": ["ocr"]
  }
}
```

### 2. Persian receipt with annotation

```json
{
  "input": {
    "image_url": "https://example.com/receipt-fa.jpg",
    "languages": ["fa"],
    "tasks": ["ocr", "annotate"],
    "annotate_text": true
  }
}
```

### 3. Mixed Chinese + English flyer

```json
{
  "input": {
    "image_url": "https://example.com/flyer.png",
    "languages": ["ch", "en"],
    "tasks": ["ocr", "text_only"]
  }
}
```

### 4. Extract tables from a financial report

```json
{
  "input": {
    "image_url": "https://example.com/quarterly-report-page-7.png",
    "languages": ["en"],
    "tasks": ["table"]
  }
}
```

### 5. Layout segmentation of an arXiv paper page

```json
{
  "input": {
    "image_url": "https://example.com/arxiv-page1.png",
    "languages": ["en"],
    "tasks": ["structure"]
  }
}
```

### 6. Key-value extraction from a form

```json
{
  "input": {
    "image_url": "https://example.com/passport.jpg",
    "languages": ["en"],
    "tasks": ["kv"]
  }
}
```

### 7. Multi-page PDF OCR

```json
{
  "input": {
    "pdf_url": "https://arxiv.org/pdf/2210.05391.pdf",
    "languages": ["en"],
    "tasks": ["ocr", "text_only"],
    "page_limit": 5,
    "dpi": 200
  }
}
```

### 8. Batch with mixed inputs

```json
{
  "input": {
    "images": [
      {"type": "url", "data": "https://example.com/a.png"},
      {"type": "b64", "data": "iVBORw0..."},
      {"type": "pdf_url", "data": "https://example.com/doc.pdf"}
    ],
    "languages": ["en", "fa"],
    "tasks": ["ocr", "crops"]
  }
}
```

---

## Deployment

```bash
# Build
docker build -t runpod-paddleocr .

# Run locally (CPU; set PADDLE_USE_GPU=false)
docker run --rm -p 8000:8000 \
  -e PADDLE_USE_GPU=false \
  -e PADDLE_LANGS=en \
  runpod-paddleocr
```

Push the image to your registry and point a RunPod serverless template at it,
or use the `.runpod/hub.json` definition included here to publish to the
RunPod Hub.

The first request for each language pulls the recognition model — which may
take 10-30 seconds. Subsequent requests reuse the cached engine.

### Environment variables

| Variable | Default | Notes |
|----------|---------|-------|
| `PADDLE_LANGS` | `en` | Comma-separated default languages. Overridden by per-request `languages`. |
| `PADDLE_USE_GPU` | `true` | Whether to enable GPU inference by default. |

---

## Performance notes

- **Model size:** Each language model is ~10-50 MB. Plan for ~25 GB container
  disk to accommodate models, PaddlePaddle weights, and the layout/table
  detectors.
- **Cold start:** First call to a language is dominated by model download
  (10-30 s) + a one-off CUDA warmup. Subsequent calls amortize to single-digit
  hundreds of ms per typical document page on a 4090.
- **Multi-language requests** linearly scale latency with the number of
  languages (one engine call per language). Use single-language requests
  whenever the script is known.
- **PP-Structure** is meaningfully more expensive than plain OCR (the layout
  detector adds 1-3× per-page latency). Restrict it to the pages that need
  layout/table extraction.
- **Angle classifier** (`use_angle_cls`) is on by default; turn it off for a
  ~15% latency win when documents are guaranteed upright.

---

## Testing locally

```bash
# Run the offline test suite (CPU; mocks PaddleOCR + PPStructure)
python3 test_handler.py
# -> ALL TESTS PASSED
```

The test file injects `sys.modules['paddleocr']` with a mock implementation
so the handler can be smoke-tested on macOS without PaddlePaddle installed.
