"""Smart OCR: run several real OCR attempts and select the strongest.

"Smart" here means legitimate comparison, not fabrication - every
candidate is a genuine Tesseract run on a genuine preprocessing variant.
The winner is chosen using a transparent, real-output-based score:

    score = mean_confidence * log(1 + word_count)

This favours results that are both confident AND actually recognized a
meaningful amount of text (so a single lucky high-confidence word does
not beat a longer, slightly-less-confident paragraph).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from app.core.config import CONFIDENCE_THRESHOLD_DEFAULT
from app.core.logger import get_logger
from app.ocr.engine import OCRResult, run_ocr
from app.preprocessing.pipeline import build_ocr_ready_variants

logger = get_logger(__name__)


def _score(result: OCRResult) -> float:
    if result.word_count == 0:
        return 0.0
    return result.mean_confidence * math.log1p(result.word_count)


@dataclass
class SmartOCRReport:
    best: OCRResult
    all_attempts: list[OCRResult]
    total_time_seconds: float

    def to_dict(self) -> dict:
        payload = self.best.to_dict()
        payload["smart_ocr"] = {
            "attempts_evaluated": len(self.all_attempts),
            "total_time_seconds": round(self.total_time_seconds, 3),
            "candidates": [
                {
                    "method": r.preprocessing_method,
                    "psm": r.psm_used,
                    "confidence": round(r.mean_confidence, 2),
                    "word_count": r.word_count,
                    "score": round(_score(r), 2),
                }
                for r in self.all_attempts
            ],
        }
        return payload


def run_smart_ocr(
    image: np.ndarray,
    threshold: float = CONFIDENCE_THRESHOLD_DEFAULT,
    max_variants: int | None = None,
) -> SmartOCRReport:
    """Try several preprocessing/PSM combinations and keep the best result."""
    variants = build_ocr_ready_variants(image)
    if max_variants:
        variants = variants[:max_variants]

    start = time.perf_counter()
    attempts: list[OCRResult] = []
    for variant in variants:
        try:
            result = run_ocr(
                variant.image,
                psm=variant.psm,
                preprocessing_method=variant.label,
                threshold=threshold,
            )
            attempts.append(result)
        except Exception as exc:  # noqa: BLE001 - one bad variant shouldn't stop the rest
            logger.warning("Smart OCR variant '%s' failed: %s", variant.name, exc)

    total_time = time.perf_counter() - start

    if not attempts:
        # Every variant failed (e.g. Tesseract missing) - propagate the
        # underlying error by attempting once more so a real exception
        # bubbles up with a clean message.
        result = run_ocr(image, threshold=threshold)
        attempts.append(result)

    best = max(attempts, key=_score)
    logger.info(
        "Smart OCR selected '%s' (psm=%d, conf=%.2f, words=%d) out of %d attempts",
        best.preprocessing_method, best.psm_used, best.mean_confidence,
        best.word_count, len(attempts),
    )
    return SmartOCRReport(best=best, all_attempts=attempts, total_time_seconds=total_time)
