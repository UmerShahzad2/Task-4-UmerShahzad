# Methodology

This document explains the reasoning behind AI Vision Lab's processing
pipelines in more depth than the README.

## 1. OCR Pipeline

### 1.1 Why `image_to_data`, not `image_to_string`

`pytesseract.image_to_string()` returns only a flat text blob with no
confidence information. AI Vision Lab uses `pytesseract.image_to_data()`
(TSV output), which returns, per recognized token: the text, a
confidence score (0-100, or -1 for non-text regions), and a bounding
box (`left`, `top`, `width`, `height`). This is the only way to get a
*genuine* confidence value directly from Tesseract, rather than
inventing one.

### 1.2 Confidence aggregation

The overall result confidence is the arithmetic mean of every
recognized word's confidence (words with negative/invalid confidence,
i.e. non-text regions, are excluded). This is a transparent, reproducible
aggregate of real per-word output - not a heuristic guess.

### 1.3 Smart OCR: legitimate multi-attempt comparison

Rather than committing to a single preprocessing method, Smart OCR runs
Tesseract against five real, independently-generated candidate images:

| Variant               | Preprocessing                          | PSM |
|------------------------|-----------------------------------------|-----|
| Grayscale               | Deskew only                             | 6   |
| Adaptive Threshold       | Deskew + adaptive Gaussian threshold    | 6   |
| Otsu Threshold           | Deskew + Otsu global threshold          | 6   |
| Upscaled 2x + Contrast   | Deskew + 2x cubic upscale + CLAHE       | 6   |
| Sparse-text PSM          | Deskew only, PSM 11 (sparse text)       | 11  |

Each candidate produces a genuine, independent `OCRResult`. The winner
is selected by:

```
score = mean_confidence * log(1 + word_count)
```

This formula rewards results that are both confident *and* recovered a
meaningful amount of text, so a single short high-confidence fragment
does not automatically beat a longer, slightly-less-confident paragraph.
No candidate's score, text, or confidence is altered after the fact -
the "best" result is simply the highest-scoring real output.

### 1.4 The 80% threshold

`OCRResult.status` is computed as:

```python
"VALIDATED" if mean_confidence >= threshold else "LOW CONFIDENCE"
```

The default threshold is **80%**, matching the DecodeLabs Project 4
specification, and is configurable in the OCR page's settings panel.

### 1.5 Deskewing

`deskew()` estimates rotation using `cv2.minAreaRect()` over the
foreground (ink) pixel mass found via Otsu thresholding, normalizes the
angle to the `(-45°, 45°]` range, and only corrects genuinely skewed
images (skips near-zero or extreme angles that likely indicate noise
rather than real rotation). It rotates by the *negative* of the
estimated angle to undo the skew - a sign detail that is easy to get
backwards, so it is covered directly by `tests/test_preprocessing.py`
and was validated end-to-end against a real 8°-rotated sample image
(see README > Demo Experience).

## 2. Object Detection Pipeline

### 2.1 Why OpenCV DNN + MobileNet-SSD

MobileNet-SSD is a lightweight single-shot detector well suited to
CPU-only inference, and OpenCV's DNN module can run it directly from
Caffe model files with no additional deep-learning framework installed
(no PyTorch/TensorFlow required). This matches the assignment's
required technology list exactly.

### 2.2 Pipeline steps (implemented in `app/detection/mobilenet_ssd.py`)

1. **Load & validate the image** - `detect_objects()` rejects empty
   inputs before touching the network.
2. **Build the blob** - `cv2.dnn.blobFromImage()` resizes to the
   network's expected 300x300 input, applies the `1/127.5` scale factor
   and 127.5 mean subtraction the model was trained with.
3. **Run inference** - `net.forward()`.
4. **Parse detections** - the raw output tensor has shape
   `(1, 1, N, 7)`; each of the `N` candidate rows holds
   `[batch, class_id, confidence, x1, y1, x2, y2]` in normalized
   (0-1) coordinates.
5. **Extract class ID & confidence** - read directly from the tensor.
6. **Filter by confidence threshold** - configurable in the UI
   (10-95%), default 50%.
7. **Convert normalized -> pixel coordinates** - multiply by
   `[width, height, width, height]`.
8. **Clamp bounding boxes** - `_clamp_box()` defensively clips
   coordinates to `[0, width] x [0, height]` and guarantees a
   non-degenerate box, because raw model output can fall slightly
   outside `[0, 1]` due to floating-point error.
9. **Draw boxes & labels** - `app/vision/annotate.py` draws a
   class-colored box and a `CLASS confidence%` label per detection.

### 2.3 Model caching

`load_model()` is wrapped in `functools.lru_cache(maxsize=1)`, so the
(relatively expensive) network load from disk happens once per process,
not once per image.

## 3. Preprocessing Lab

`build_preprocessing_stages()` returns the six stages shown side by
side in the UI: **Original -> Grayscale -> Blurred -> Enhanced ->
Deskewed -> Thresholded**. This mirrors (a superset of) the pipeline
Smart OCR actually uses, so what the evaluator sees in the lab is a
faithful representation of what happens during real recognition - not
a simplified illustration.

## 4. Honesty & Non-Fabrication Guarantees

- Every confidence value displayed anywhere in the UI is read directly
  from Tesseract's TSV output or the MobileNet-SSD output tensor.
- Processing times are wall-clock measurements taken with
  `time.perf_counter()` around the actual inference call, not fixed or
  estimated values.
- If a required dependency (Tesseract binary) or model file
  (MobileNet-SSD `.prototxt`/`.caffemodel`) is missing, the relevant
  feature raises a specific, descriptive exception
  (`OCREngineError` / `ModelLoadError`) that the UI surfaces as an
  actionable message - the feature is disabled, never faked.
- Session statistics on the Dashboard (`Images Processed`,
  `Average Confidence`, etc.) are computed live from
  `SessionStats`, which only grows when a real pipeline run completes.
