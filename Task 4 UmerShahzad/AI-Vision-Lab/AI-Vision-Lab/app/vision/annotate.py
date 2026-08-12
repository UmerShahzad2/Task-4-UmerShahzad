"""Draw professional, readable annotations for OCR and detection results."""

from __future__ import annotations

import cv2
import numpy as np

from app.detection.mobilenet_ssd import DetectionResult
from app.ocr.engine import OCRResult

# Color palette (BGR) - a small, consistent, professional set.
_COLOR_VALIDATED = (86, 196, 110)     # green
_COLOR_LOW_CONFIDENCE = (66, 135, 245)  # amber/orange
_COLOR_BOX = (255, 176, 40)           # cyan-blue
_COLOR_TEXT_BG = (32, 32, 32)
_COLOR_TEXT_FG = (255, 255, 255)

_DETECTION_PALETTE = [
    (86, 196, 110), (66, 135, 245), (245, 155, 66), (200, 90, 220),
    (66, 215, 245), (150, 200, 60), (245, 66, 120), (120, 120, 245),
]


def _draw_label(
    image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]
) -> None:
    """Draw a small filled label above (x, y), clamped inside the image."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.5, 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    y_top = max(y - th - baseline - 4, 0)
    x_left = max(min(x, image.shape[1] - tw - 6), 0)

    cv2.rectangle(
        image, (x_left, y_top), (x_left + tw + 6, y_top + th + baseline + 4),
        color, thickness=-1,
    )
    cv2.putText(
        image, text, (x_left + 3, y_top + th + 1), font, scale,
        _COLOR_TEXT_FG, thickness, cv2.LINE_AA,
    )


def annotate_ocr(image: np.ndarray, result: OCRResult) -> np.ndarray:
    """Draw word-level bounding boxes and confidence-colored outlines."""
    annotated = image.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    for word in result.words:
        x1, y1, x2, y2 = word.box
        color = _COLOR_VALIDATED if word.confidence >= result.threshold else _COLOR_LOW_CONFIDENCE
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

    banner_text = f"{result.status}  |  Confidence: {result.mean_confidence:.1f}%  |  Words: {result.word_count}"
    banner_color = _COLOR_VALIDATED if result.is_validated else _COLOR_LOW_CONFIDENCE
    _draw_top_banner(annotated, banner_text, banner_color)
    return annotated


def annotate_detections(image: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Draw class-colored bounding boxes and confidence labels."""
    annotated = image.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    for detection in result.detections:
        x1, y1, x2, y2 = detection.box
        color = _DETECTION_PALETTE[detection.class_id % len(_DETECTION_PALETTE)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name.upper()} {detection.confidence:.1f}%"
        _draw_label(annotated, label, x1, y1, color)

    banner_text = f"{result.object_count} object(s) detected  |  Threshold: {result.threshold:.0f}%"
    _draw_top_banner(annotated, banner_text, _COLOR_BOX)
    return annotated


def _draw_top_banner(image: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    """Draw a slim, semi-transparent status banner across the top of the image."""
    h, w = image.shape[:2]
    bar_height = max(28, int(h * 0.06))

    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), _COLOR_TEXT_BG, thickness=-1)
    cv2.addWeighted(overlay, 0.65, image, 0.35, 0, dst=image)

    cv2.rectangle(image, (0, bar_height - 3), (w, bar_height), color, thickness=-1)
    cv2.putText(
        image, text, (10, int(bar_height * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
        0.55, _COLOR_TEXT_FG, 1, cv2.LINE_AA,
    )
