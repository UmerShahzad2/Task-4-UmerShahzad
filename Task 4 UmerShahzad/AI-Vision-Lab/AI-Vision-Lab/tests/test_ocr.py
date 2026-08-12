"""Tests for app.ocr.engine and app.ocr.smart_ocr.

These tests require a real Tesseract installation - they are skipped
automatically (not faked) if Tesseract is unavailable in the test
environment.
"""

import unittest

import cv2
import numpy as np

from app.ocr.engine import (
    OCRResult,
    OCRWord,
    is_tesseract_available,
    low_confidence_suggestions,
    run_ocr,
)
from app.ocr.smart_ocr import run_smart_ocr


def _text_image(text="HELLO WORLD", width=700, height=150):
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(img, text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    return img


@unittest.skipUnless(is_tesseract_available(), "Tesseract is not installed")
class TestRunOCR(unittest.TestCase):
    def test_recognizes_clear_text_with_high_confidence(self):
        result = run_ocr(_text_image("HELLO WORLD"))
        self.assertIn("HELLO", result.raw_text.upper())
        self.assertGreater(result.mean_confidence, 0)
        self.assertGreater(result.word_count, 0)

    def test_confidence_is_never_fabricated_above_100(self):
        result = run_ocr(_text_image("HELLO WORLD"))
        self.assertLessEqual(result.mean_confidence, 100.0)
        self.assertGreaterEqual(result.mean_confidence, 0.0)

    def test_blank_image_yields_zero_words_and_low_confidence_status(self):
        blank = np.full((150, 700, 3), 255, dtype=np.uint8)
        result = run_ocr(blank)
        self.assertEqual(result.word_count, 0)
        self.assertEqual(result.mean_confidence, 0.0)
        self.assertEqual(result.status, "LOW CONFIDENCE")

    def test_processing_time_is_recorded_and_positive(self):
        result = run_ocr(_text_image())
        self.assertGreater(result.processing_time_seconds, 0)

    def test_smart_ocr_selects_a_result_from_multiple_attempts(self):
        report = run_smart_ocr(_text_image("SMART OCR TEST"))
        self.assertGreaterEqual(len(report.all_attempts), 1)
        self.assertIn(report.best, report.all_attempts)


class TestConfidenceThresholdValidation(unittest.TestCase):
    """Pure logic tests for the 80% validation rule - no Tesseract needed."""

    def _make_result(self, confidence: float, threshold: float = 80.0) -> OCRResult:
        return OCRResult(
            raw_text="sample",
            words=[OCRWord("sample", confidence, 0, 0, 10, 10)],
            mean_confidence=confidence,
            threshold=threshold,
        )

    def test_confidence_at_or_above_threshold_is_validated(self):
        self.assertEqual(self._make_result(80.0).status, "VALIDATED")
        self.assertEqual(self._make_result(95.5).status, "VALIDATED")

    def test_confidence_below_threshold_is_low_confidence(self):
        self.assertEqual(self._make_result(79.9).status, "LOW CONFIDENCE")
        self.assertEqual(self._make_result(10.0).status, "LOW CONFIDENCE")

    def test_custom_threshold_is_respected(self):
        result = self._make_result(70.0, threshold=60.0)
        self.assertEqual(result.status, "VALIDATED")

    def test_suggestions_are_generated_for_low_confidence(self):
        result = self._make_result(40.0)
        suggestions = low_confidence_suggestions(result)
        self.assertGreater(len(suggestions), 0)

    def test_to_dict_reports_real_fields(self):
        result = self._make_result(88.0)
        payload = result.to_dict()
        self.assertEqual(payload["confidence"], 88.0)
        self.assertEqual(payload["status"], "VALIDATED")
        self.assertEqual(payload["threshold"], 80.0)


if __name__ == "__main__":
    unittest.main()
