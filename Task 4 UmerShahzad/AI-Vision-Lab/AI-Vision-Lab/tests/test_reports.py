"""Tests for app.reports.export and app.reports.report_generator."""

import json
import unittest

import cv2
import numpy as np

from app.reports.export import (
    build_csv_export,
    build_json_export,
    build_txt_export,
    encode_image_png,
)
from app.reports.report_generator import build_analysis_report


class TestExports(unittest.TestCase):
    def setUp(self):
        self.ocr_dict = {
            "text": "HELLO WORLD", "confidence": 91.4, "threshold": 80.0,
            "status": "VALIDATED", "word_count": 2,
            "processing_time_seconds": 1.32, "preprocessing_method": "grayscale",
            "words": [{"text": "HELLO", "confidence": 92.0, "box": [0, 0, 10, 10]}],
        }

    def test_json_export_contains_real_fields_not_placeholders(self):
        payload = build_json_export(self.ocr_dict, "sample.jpg", "OCR")
        data = json.loads(payload)
        self.assertEqual(data["confidence"], 91.4)
        self.assertEqual(data["status"], "VALIDATED")
        self.assertEqual(data["source_image"], "sample.jpg")
        self.assertIn("generated_at", data)

    def test_txt_export_includes_extracted_text(self):
        text = build_txt_export(self.ocr_dict, "sample.jpg", "OCR")
        self.assertIn("HELLO WORLD", text)
        self.assertIn("VALIDATED", text)

    def test_csv_export_has_header_and_row(self):
        csv_text = build_csv_export(self.ocr_dict, "OCR")
        lines = csv_text.strip().splitlines()
        self.assertEqual(lines[0], "word,confidence,x1,y1,x2,y2")
        self.assertEqual(len(lines), 2)

    def test_encode_image_png_returns_valid_png_bytes(self):
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        png_bytes = encode_image_png(img)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        # round-trip decode to confirm validity
        decoded = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, img.shape)


class TestReportGenerator(unittest.TestCase):
    def test_report_contains_all_required_sections(self):
        report = build_analysis_report(
            source_image="test.jpg", mode="OCR",
            preprocessing_steps=["Grayscale", "Threshold"],
            technology_used="pytesseract + Tesseract",
            result_summary="HELLO WORLD", confidence=91.4, threshold=80.0,
            status="VALIDATED", processing_time=1.32,
        )
        for expected in (
            "Analysis Report", "Preprocessing Pipeline", "Confidence Validation",
            "Limitations", "91.40%", "80%", "VALIDATED",
        ):
            self.assertIn(expected, report)


if __name__ == "__main__":
    unittest.main()
