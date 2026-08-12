# AI Vision Lab — Intelligent Image & Text Recognition

**DecodeLabs Artificial Intelligence Project 4 — Industrial Training Kit**

A modular, portfolio-quality computer-vision application combining
classical OpenCV preprocessing, real Tesseract OCR, and OpenCV-DNN
MobileNet-SSD object detection behind a professional Streamlit
dashboard — with genuine confidence scoring and an 80% validation
threshold throughout.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Features](#4-features)
5. [Technologies](#5-technologies)
6. [Installation](#6-installation)
7. [Tesseract Setup](#7-tesseract-setup)
8. [MobileNet-SSD Setup](#8-mobilenet-ssd-setup)
9. [How to Run](#9-how-to-run)
10. [How OCR Works](#10-how-ocr-works)
11. [How Object Detection Works](#11-how-object-detection-works)
12. [Preprocessing Explained](#12-preprocessing-explained)
13. [Confidence Validation (80% Threshold)](#13-confidence-validation-80-threshold)
14. [Project Architecture](#14-project-architecture)
15. [Testing](#15-testing)
16. [Troubleshooting](#16-troubleshooting)
17. [Limitations](#17-limitations)
18. [Future Improvements](#18-future-improvements)

---

## 1. Project Overview

AI Vision Lab is a computer-vision application that lets a user upload
an image and either:

- extract text from it using **Tesseract OCR**, with real, word-level
  confidence and 80%-threshold validation, or
- detect objects in it using **OpenCV DNN + MobileNet-SSD**.

Both modes run through a proper OpenCV preprocessing pipeline, produce
professional annotated output images, and support exporting results as
JSON, TXT, CSV, and an evaluator-ready analysis report.

## 2. Problem Statement

Classroom OCR/detection demos frequently (a) hardcode or fake
confidence values, (b) use a single, unexplained preprocessing step,
and (c) present results in a raw, unstructured way that's hard to
evaluate or demo. This project addresses all three: every confidence
score comes straight from the underlying model, preprocessing is
explicit and comparable, and results are presented through a
structured, validated, exportable pipeline.

## 3. Objectives

- Implement real OCR and object detection using open, offline,
  pretrained computer-vision technologies (no paid/cloud API required).
- Apply a genuine, explainable OpenCV preprocessing pipeline.
- Validate every OCR result against a configurable 80% confidence
  threshold, using only real model output.
- Present results through a professional, evaluator-ready Streamlit UI.
- Ship with tests, documentation, and clean, modular architecture
  suitable for a GitHub portfolio.

## 4. Features

- **Dashboard** — live session statistics (images processed,
  validations, average confidence/time).
- **OCR mode** — Tesseract OCR with word-level confidence, bounding
  boxes, and a "Smart OCR" mode that tries 5 preprocessing/PSM
  combinations and keeps the genuinely best-scoring result.
- **Object Detection mode** — OpenCV DNN + MobileNet-SSD (20 VOC
  classes), with confidence filtering and clamped, validated bounding
  boxes.
- **Preprocessing Lab** — visual, side-by-side comparison of every
  pipeline stage.
- **History** — lightweight, exportable session log (metadata only, no
  stored images).
- **Reports** — a Markdown analysis report suitable for an evaluator.
- **System Health** — live dependency/model checks (READY / WARNING /
  ERROR), never hardcoded.
- **Exports** — JSON, TXT, CSV, and annotated PNG downloads.
- Robust error handling for invalid/corrupted/oversized/unsupported
  uploads — the app never crashes on bad input.

## 5. Technologies

Python · OpenCV · OpenCV DNN · pytesseract · Tesseract OCR ·
MobileNet-SSD · NumPy · Streamlit

## 6. Installation

Requires **Python 3.9+**.

```bash
git clone <your-fork-url> AI-Vision-Lab
cd AI-Vision-Lab

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

You also need the **Tesseract OCR** binary (system-level, not a pip
package — see next section) and, for Object Detection, the
**MobileNet-SSD** model files (see [section 8](#8-mobilenet-ssd-setup)).

## 7. Tesseract Setup

`pytesseract` is a thin Python wrapper — it requires the actual
Tesseract binary to be installed and on your system `PATH`.

**macOS (Homebrew):**
```bash
brew install tesseract
```

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install -y tesseract-ocr
```

**Windows:**
Download and run the installer from the
[UB-Mannheim Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki),
and ensure the install directory is added to your `PATH`.

**Verify:**
```bash
tesseract --version
```

The app's **System Health** page will show `READY` for Tesseract once
this is correctly installed.

## 8. MobileNet-SSD Setup

See [`models/README.md`](models/README.md) for full details. In short:
download `MobileNetSSD_deploy.prototxt` and
`MobileNetSSD_deploy.caffemodel` from
[chuanqi305/MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)
and place both files in the `models/` directory. Object Detection mode
will clearly report that it's unavailable (rather than faking results)
until this is done.

## 9. How to Run

```bash
streamlit run main.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`)
in your browser.

To generate the bundled synthetic demo images:

```bash
python scripts/generate_sample_images.py
```

## 10. How OCR Works

1. The uploaded image is validated (type, size, integrity) and decoded
   with OpenCV.
2. **Smart OCR** (default) builds five preprocessing/PSM variants
   (grayscale, adaptive threshold, Otsu threshold, 2x-upscaled +
   contrast, sparse-text PSM) and runs real Tesseract OCR
   (`pytesseract.image_to_data`) on each.
3. Each attempt's genuine mean confidence and word count are compared
   using `score = confidence * log(1 + word_count)`; the highest-scoring
   real result is kept.
4. The result is validated against the confidence threshold (default
   80%) and rendered with word-level bounding boxes.

Full detail: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## 11. How Object Detection Works

The uploaded image is converted into a 300×300 blob (matching
MobileNet-SSD's expected input, with the model's training scale/mean
values), passed through `cv2.dnn.Net.forward()`, and the resulting
`(1, 1, N, 7)` tensor is parsed into per-candidate class IDs,
confidences, and normalized boxes. Detections below the confidence
threshold are discarded; surviving boxes are converted to pixel
coordinates and clamped to the image bounds before being drawn.

Full detail: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## 12. Preprocessing Explained

The **Preprocessing Lab** page shows, for any uploaded image:

```
Original → Grayscale → Blurred → Enhanced (CLAHE) → Deskewed → Thresholded (final OCR input)
```

Each stage exists for a specific reason (noise reduction, uneven
lighting correction, rotation correction, binarization) — see
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the reasoning behind
each step.

## 13. Confidence Validation (80% Threshold)

Every OCR result's `mean_confidence` (the real average of Tesseract's
own per-word confidence scores) is compared against a configurable
threshold, defaulting to the **80%** required by the Project 4 spec:

```
confidence >= threshold  →  VALIDATED
confidence <  threshold  →  LOW CONFIDENCE
```

**Important:** OCR/model confidence measures the engine's certainty in
its own recognition — it is **not** the same as real-world semantic
accuracy. A confidently-misread character can still score high. Always
visually verify results for anything critical.

When a result is `LOW CONFIDENCE`, the UI shows concrete suggestions
(better resolution, alternative preprocessing/PSM, etc.) generated by
`low_confidence_suggestions()`.

## 14. Project Architecture

```
AI-Vision-Lab/
│
├── app/
│   ├── core/            # config, exceptions, logging, image I/O,
│   │                     health checks, session history
│   ├── preprocessing/    # OpenCV preprocessing pipeline
│   ├── ocr/              # Tesseract OCR engine + Smart OCR
│   ├── detection/        # OpenCV DNN + MobileNet-SSD
│   ├── vision/           # annotation / bounding-box drawing
│   ├── reports/          # exports (JSON/TXT/CSV/PNG) + report generator
│   └── ui/                # Streamlit pages + app entry
│
├── models/               # MobileNet-SSD model files (not bundled)
├── assets/sample_images/ # synthetic demo images
├── scripts/               # sample-image generator
├── tests/                 # unit tests
├── docs/                  # methodology documentation
├── requirements.txt
├── README.md
├── .gitignore
└── main.py                # streamlit run main.py
```

Each concern (validation, preprocessing, OCR, detection, visualization,
export, UI) lives in its own module — there is no single monolithic
script.

## 15. Testing

```bash
python -m unittest discover -s tests -v
```

46 tests cover: image validation (type/size/corruption), preprocessing
transforms (shape/dtype/binarity), OCR parsing and the 80% threshold
rule, Smart OCR candidate selection, bounding-box clamping, missing
model/dependency handling, and export/report generation. Tests that
require Tesseract or the MobileNet-SSD model files are **skipped**
(not faked) automatically when those aren't present in the environment.

## 16. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Tesseract OCR is not installed...` | Tesseract binary missing/not on PATH | See [section 7](#7-tesseract-setup) |
| Object Detection page shows a warning banner | MobileNet-SSD files missing | See [section 8](#8-mobilenet-ssd-setup) |
| `UnsupportedFileTypeError` on upload | File extension not JPG/PNG/WEBP | Convert or re-export the image |
| `FileTooLargeError` | Upload exceeds 15 MB | Resize/compress the image |
| Low OCR confidence on a clear image | Wrong PSM for the layout | Try Smart OCR, or a different mode in the OCR settings panel |
| Streamlit shows a blank page | Wrong working directory | Run `streamlit run main.py` from the repo root |

Technical stack traces are never shown to end users — they are logged
to `logs/ai_vision_lab.log` for developers.

## 17. Limitations

- MobileNet-SSD recognizes only 20 general Pascal VOC classes; it is
  not a fine-grained or open-vocabulary detector.
- Tesseract accuracy depends heavily on image quality, resolution,
  lighting, and layout complexity.
- This project favors offline/classical CV models over larger, more
  accurate cloud APIs by design (per the assignment's "no cloud API
  required" requirement).
- Session history and statistics are in-memory only and reset when the
  Streamlit process restarts.

## 18. Future Improvements

- Support additional/newer detection models (e.g. YOLO via OpenCV DNN)
  as a selectable alternative to MobileNet-SSD.
- Multi-language OCR (Tesseract supports many `lang` packs).
- Persistent history (SQLite) instead of in-memory session state.
- Batch processing of multiple images in one run.

---

*Built for the DecodeLabs Artificial Intelligence Project 4 —
Industrial Training Kit.*
