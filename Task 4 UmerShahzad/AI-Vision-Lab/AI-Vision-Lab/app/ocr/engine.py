"""Real OCR extraction using pytesseract's `image_to_data` API.

This module deliberately avoids the shallow `image_to_string()`-only
approach: it pulls structured, word-level output (text, confidence,
bounding box) directly from Tesseract's TSV output, so every confidence
value shown in the UI is the genuine number Tesseract produced - never
invented or hand-assigned.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field

import numpy as np
import pytesseract
from pytesseract import Output

from app.core.config import CONFIDENCE_THRESHOLD_DEFAULT, TESSERACT_DEFAULT_LANG
from app.core.exceptions import OCREngineError
from app.core.logger import get_logger

logger = get_logger(__name__)


def is_tesseract_available() -> bool:
    """Check whether the Tesseract binary is installed and reachable."""
    try:
        if shutil.which("tesseract") is None:
            return False
        pytesseract.get_tesseract_version()
        return True
    except Exception:  # pragma: no cover - defensive
        return False


@dataclass(frozen=True)
class OCRWord:
    """A single recognized word with its real Tesseract confidence."""

    text: str
    confidence: float  # 0-100, straight from Tesseract
    left: int
    top: int
    width: int
    height: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2)."""
        return self.left, self.top, self.left + self.width, self.top + self.height


@dataclass
class OCRResult:
    """Structured OCR output - the single source of truth for the UI."""

    raw_text: str
    words: list[OCRWord] = field(default_factory=list)
    mean_confidence: float = 0.0
    threshold: float = CONFIDENCE_THRESHOLD_DEFAULT
    processing_time_seconds: float = 0.0
    psm_used: int = 6
    preprocessing_method: str = "grayscale"
    engine: str = "pytesseract + Tesseract OCR"

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def is_validated(self) -> bool:
        return self.mean_confidence >= self.threshold

    @property
    def status(self) -> str:
        return "VALIDATED" if self.is_validated else "LOW CONFIDENCE"

    def to_dict(self) -> dict:
        return {
            "text": self.raw_text,
            "confidence": round(self.mean_confidence, 2),
            "threshold": self.threshold,
            "status": self.status,
            "word_count": self.word_count,
            "processing_time_seconds": round(self.processing_time_seconds, 3),
            "psm_used": self.psm_used,
            "preprocessing_method": self.preprocessing_method,
            "engine": self.engine,
            "words": [
                {
                    "text": w.text,
                    "confidence": round(w.confidence, 2),
                    "box": w.box,
                }
                for w in self.words
            ],
        }


def run_ocr(
    image: np.ndarray,
    psm: int = 6,
    lang: str = TESSERACT_DEFAULT_LANG,
    preprocessing_method: str = "grayscale",
    threshold: float = CONFIDENCE_THRESHOLD_DEFAULT,
) -> OCRResult:
    """Run Tesseract on a preprocessed image and return a structured result.

    Confidence is computed as the mean of Tesseract's own per-word
    confidence values for every word with non-empty text and a valid
    (>=0) confidence score. This is a genuine aggregate of real model
    output, not a fabricated number.
    """
    if not is_tesseract_available():
        raise OCREngineError(
            "Tesseract OCR is not installed or not on the system PATH. "
            "Install it (see README > Tesseract setup) and try again."
        )

    config = f"--oem 3 --psm {psm}"
    start = time.perf_counter()
    try:
        data = pytesseract.image_to_data(
            image, lang=lang, config=config, output_type=Output.DICT
        )
    except pytesseract.TesseractError as exc:
        raise OCREngineError(f"Tesseract failed to process the image: {exc}") from exc
    elapsed = time.perf_counter() - start

    words: list[OCRWord] = []
    confidences: list[float] = []

    n_boxes = len(data.get("text", []))
    for i in range(n_boxes):
        text = data["text"][i].strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0

        if text and conf >= 0:
            words.append(
                OCRWord(
                    text=text,
                    confidence=conf,
                    left=int(data["left"][i]),
                    top=int(data["top"][i]),
                    width=int(data["width"][i]),
                    height=int(data["height"][i]),
                )
            )
            confidences.append(conf)

    mean_conf = float(np.mean(confidences)) if confidences else 0.0
    raw_text = " ".join(w.text for w in words)

    result = OCRResult(
        raw_text=raw_text,
        words=words,
        mean_confidence=mean_conf,
        threshold=threshold,
        processing_time_seconds=elapsed,
        psm_used=psm,
        preprocessing_method=preprocessing_method,
    )
    logger.info(
        "OCR complete: %d words, mean_conf=%.2f, psm=%d, method=%s, time=%.3fs",
        result.word_count, mean_conf, psm, preprocessing_method, elapsed,
    )
    return result


def low_confidence_suggestions(result: OCRResult) -> list[str]:
    """Actionable suggestions shown when a result falls below threshold."""
    suggestions = [
        "Improve image quality or use a higher-resolution scan/photo.",
        "Increase image resolution (Smart OCR already tries a 2x upscale).",
        "Try a different preprocessing method in the Preprocessing Lab "
        "(adaptive threshold works well for uneven lighting).",
        "Try another Tesseract PSM configuration - sparse or single-line "
        "text often needs a different page segmentation mode.",
        "Ensure the text is not heavily skewed, blurred, or occluded.",
    ]
    if result.word_count == 0:
        suggestions.insert(
            0, "No words were recognized at all - confirm the image "
            "actually contains readable text."
        )
    return suggestions
