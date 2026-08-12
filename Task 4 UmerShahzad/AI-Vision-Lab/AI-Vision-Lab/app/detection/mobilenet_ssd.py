"""Object detection using OpenCV's DNN module and a pretrained MobileNet-SSD.

Implements the full required pipeline: load image -> validate -> build
blob -> run inference -> parse detections -> extract class/confidence ->
filter by threshold -> convert normalized coordinates to pixel
coordinates -> clamp boxes to the image bounds.

The Caffe model files (`MobileNetSSD_deploy.prototxt` /
`MobileNetSSD_deploy.caffemodel`) are NOT bundled with this repository
(they are ~23 MB and distributed separately). If they are missing,
`load_model` raises `ModelLoadError` with exact setup instructions
instead of silently faking predictions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from app.core.config import (
    DETECTION_CONFIDENCE_DEFAULT,
    MOBILENET_PROTOTXT,
    MOBILENET_SSD_CLASSES,
    MOBILENET_WEIGHTS,
)
from app.core.exceptions import DetectionError, ModelLoadError
from app.core.logger import get_logger

logger = get_logger(__name__)

_INPUT_SIZE = (300, 300)
_SCALE_FACTOR = 0.007843  # 1/127.5
_MEAN = (127.5, 127.5, 127.5)


def model_files_present() -> bool:
    return MOBILENET_PROTOTXT.exists() and MOBILENET_WEIGHTS.exists()


@lru_cache(maxsize=1)
def load_model() -> "cv2.dnn.Net":
    """Load and cache the MobileNet-SSD network (loaded once per process).

    Cached with lru_cache so repeated detections in the same Streamlit
    session do not reload the network from disk every time.
    """
    if not model_files_present():
        raise ModelLoadError(
            "MobileNet-SSD model files were not found in /models. "
            "Expected:\n"
            f"  - {MOBILENET_PROTOTXT.name}\n"
            f"  - {MOBILENET_WEIGHTS.name}\n"
            "Download them (see README > MobileNet-SSD setup) and place "
            "both files in the 'models/' directory."
        )
    try:
        net = cv2.dnn.readNetFromCaffe(
            str(MOBILENET_PROTOTXT), str(MOBILENET_WEIGHTS)
        )
    except cv2.error as exc:
        raise ModelLoadError(
            "The MobileNet-SSD model files exist but could not be loaded "
            f"by OpenCV DNN. They may be corrupted or incompatible: {exc}"
        ) from exc
    logger.info("MobileNet-SSD model loaded and cached.")
    return net


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float  # 0-100 percent
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixel coordinates


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    threshold: float = DETECTION_CONFIDENCE_DEFAULT * 100
    processing_time_seconds: float = 0.0
    image_width: int = 0
    image_height: int = 0
    model: str = "OpenCV DNN + MobileNet-SSD (Caffe, VOC-20)"

    @property
    def object_count(self) -> int:
        return len(self.detections)

    @property
    def classes_found(self) -> list[str]:
        return sorted({d.class_name for d in self.detections})

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "threshold_percent": self.threshold,
            "object_count": self.object_count,
            "classes_found": self.classes_found,
            "processing_time_seconds": round(self.processing_time_seconds, 3),
            "image_size": [self.image_width, self.image_height],
            "detections": [
                {
                    "class": d.class_name,
                    "confidence": round(d.confidence, 2),
                    "box": list(d.box),
                }
                for d in self.detections
            ],
        }


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    """Clamp a bounding box to valid image coordinates.

    Never trust raw model output blindly - normalized coordinates can
    fall slightly outside [0, 1] due to floating point error, which
    would otherwise draw boxes outside the actual image.
    """
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def detect_objects(
    image: np.ndarray,
    confidence_threshold: float = DETECTION_CONFIDENCE_DEFAULT,
) -> DetectionResult:
    """Run the full MobileNet-SSD detection pipeline on a BGR image.

    `confidence_threshold` is on the 0..1 scale used internally by the
    model; results are reported to the caller on a 0..100 percent scale.
    """
    if image is None or image.size == 0:
        raise DetectionError("Cannot run detection on an empty image.")

    net = load_model()  # raises ModelLoadError if unavailable

    (h, w) = image.shape[:2]

    start = time.perf_counter()
    try:
        blob = cv2.dnn.blobFromImage(
            image, _SCALE_FACTOR, _INPUT_SIZE, _MEAN, swapRB=False, crop=False
        )
        net.setInput(blob)
        raw_output = net.forward()
    except cv2.error as exc:
        raise DetectionError(f"MobileNet-SSD inference failed: {exc}") from exc
    elapsed = time.perf_counter() - start

    if raw_output is None or raw_output.ndim != 4:
        raise DetectionError(
            "MobileNet-SSD returned an unexpected output shape - the "
            "model files may be incompatible."
        )

    detections: list[Detection] = []
    num_candidates = raw_output.shape[2]

    for i in range(num_candidates):
        confidence = float(raw_output[0, 0, i, 2])
        if confidence < confidence_threshold:
            continue

        class_id = int(raw_output[0, 0, i, 1])
        if class_id < 0 or class_id >= len(MOBILENET_SSD_CLASSES):
            # Defensive: never trust the raw class index blindly.
            continue

        box = raw_output[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1, x2, y2 = _clamp_box(x1, y1, x2, y2, w, h)

        detections.append(
            Detection(
                class_id=class_id,
                class_name=MOBILENET_SSD_CLASSES[class_id],
                confidence=confidence * 100,
                box=(x1, y1, x2, y2),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)

    result = DetectionResult(
        detections=detections,
        threshold=confidence_threshold * 100,
        processing_time_seconds=elapsed,
        image_width=w,
        image_height=h,
    )
    logger.info(
        "Detection complete: %d objects found (threshold=%.0f%%, time=%.3fs)",
        result.object_count, result.threshold, elapsed,
    )
    return result
