"""Tests for app.detection.mobilenet_ssd.

Bounding-box math and missing-model handling are tested without
requiring the actual (large, separately-distributed) model files.
Full inference tests are skipped if the model is not present, rather
than faking output.
"""

import unittest

import numpy as np

from app.core.exceptions import DetectionError, ModelLoadError
from app.detection.mobilenet_ssd import (
    _clamp_box,
    detect_objects,
    model_files_present,
)


class TestBoundingBoxClamping(unittest.TestCase):
    def test_box_within_bounds_is_unchanged(self):
        self.assertEqual(_clamp_box(10, 10, 50, 50, 300, 300), (10, 10, 50, 50))

    def test_negative_coordinates_are_clamped_to_zero(self):
        x1, y1, x2, y2 = _clamp_box(-20, -15, 100, 100, 300, 300)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)

    def test_coordinates_beyond_image_are_clamped_to_edges(self):
        x1, y1, x2, y2 = _clamp_box(10, 10, 500, 600, 300, 300)
        self.assertLessEqual(x2, 300)
        self.assertLessEqual(y2, 300)

    def test_degenerate_box_is_expanded_to_minimum_one_pixel(self):
        x1, y1, x2, y2 = _clamp_box(50, 50, 50, 50, 300, 300)
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

    def test_clamped_box_always_stays_inside_image(self):
        for raw in [(-100, -100, 1000, 1000), (150, 150, 900, 10), (0, 0, 0, 0)]:
            x1, y1, x2, y2 = _clamp_box(*raw, 200, 200)
            self.assertTrue(0 <= x1 <= 200)
            self.assertTrue(0 <= y1 <= 200)
            self.assertTrue(0 <= x2 <= 200)
            self.assertTrue(0 <= y2 <= 200)


class TestMissingModelHandling(unittest.TestCase):
    @unittest.skipIf(model_files_present(), "Model files are present in this environment")
    def test_detect_objects_raises_clear_error_when_model_missing(self):
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        with self.assertRaises(ModelLoadError) as ctx:
            detect_objects(img)
        message = str(ctx.exception)
        self.assertIn("models", message.lower())

    def test_detect_objects_rejects_empty_image(self):
        with self.assertRaises(DetectionError):
            detect_objects(np.zeros((0, 0, 3), dtype=np.uint8))


@unittest.skipUnless(model_files_present(), "MobileNet-SSD model files not installed")
class TestRealDetection(unittest.TestCase):
    def test_detection_confidences_are_within_valid_range(self):
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        result = detect_objects(img)
        for det in result.detections:
            self.assertGreaterEqual(det.confidence, 0.0)
            self.assertLessEqual(det.confidence, 100.0)

    def test_confidence_filtering_respects_threshold(self):
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        result = detect_objects(img, confidence_threshold=0.9)
        for det in result.detections:
            self.assertGreaterEqual(det.confidence, 90.0)


if __name__ == "__main__":
    unittest.main()
