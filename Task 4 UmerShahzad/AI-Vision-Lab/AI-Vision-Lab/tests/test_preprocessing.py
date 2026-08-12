"""Tests for app.preprocessing.pipeline."""

import unittest

import cv2
import numpy as np

from app.preprocessing.pipeline import (
    adaptive_threshold,
    build_ocr_ready_variants,
    build_preprocessing_stages,
    deskew,
    enhance_contrast,
    gaussian_blur,
    otsu_threshold,
    to_grayscale,
    upscale,
)


def _text_image(width=400, height=120, angle=0):
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TEST 123", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    if angle:
        center = (width // 2, height // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, matrix, (width, height), borderValue=(255, 255, 255))
    return img


class TestGrayscale(unittest.TestCase):
    def test_converts_bgr_to_single_channel(self):
        img = _text_image()
        gray = to_grayscale(img)
        self.assertEqual(gray.ndim, 2)
        self.assertEqual(gray.shape[:2], img.shape[:2])

    def test_passthrough_already_grayscale(self):
        gray_input = np.zeros((30, 30), dtype=np.uint8)
        result = to_grayscale(gray_input)
        self.assertIs(result, gray_input)


class TestThresholding(unittest.TestCase):
    def setUp(self):
        self.gray = to_grayscale(_text_image())

    def test_adaptive_threshold_is_binary(self):
        result = adaptive_threshold(self.gray)
        unique_values = set(np.unique(result).tolist())
        self.assertTrue(unique_values.issubset({0, 255}))

    def test_otsu_threshold_is_binary(self):
        result = otsu_threshold(self.gray)
        unique_values = set(np.unique(result).tolist())
        self.assertTrue(unique_values.issubset({0, 255}))

    def test_threshold_preserves_dimensions(self):
        result = adaptive_threshold(self.gray)
        self.assertEqual(result.shape, self.gray.shape)


class TestOtherTransforms(unittest.TestCase):
    def test_gaussian_blur_preserves_shape(self):
        gray = to_grayscale(_text_image())
        blurred = gaussian_blur(gray, 5)
        self.assertEqual(blurred.shape, gray.shape)

    def test_enhance_contrast_preserves_shape_and_dtype(self):
        gray = to_grayscale(_text_image())
        enhanced = enhance_contrast(gray)
        self.assertEqual(enhanced.shape, gray.shape)
        self.assertEqual(enhanced.dtype, gray.dtype)

    def test_upscale_doubles_dimensions(self):
        gray = to_grayscale(_text_image(100, 50))
        big = upscale(gray, 2.0)
        self.assertEqual(big.shape, (100, 200))

    def test_deskew_returns_same_shape(self):
        gray = to_grayscale(_text_image(angle=8))
        result = deskew(gray)
        self.assertEqual(result.shape, gray.shape)

    def test_deskew_handles_blank_image_without_raising(self):
        blank = np.full((100, 100), 255, dtype=np.uint8)
        result = deskew(blank)  # should not raise
        self.assertEqual(result.shape, blank.shape)


class TestPipelineBuilders(unittest.TestCase):
    def test_build_preprocessing_stages_returns_all_expected_keys(self):
        img = _text_image()
        stages = build_preprocessing_stages(img)
        expected_keys = {
            "1_original", "2_grayscale", "3_blurred",
            "4_enhanced", "5_deskewed", "6_thresholded",
        }
        self.assertEqual(set(stages.keys()), expected_keys)

    def test_build_ocr_ready_variants_returns_multiple_distinct_strategies(self):
        img = _text_image()
        variants = build_ocr_ready_variants(img)
        self.assertGreaterEqual(len(variants), 3)
        names = {v.name for v in variants}
        self.assertIn("adaptive_threshold", names)
        self.assertIn("otsu_threshold", names)
        self.assertIn("upscaled", names)


if __name__ == "__main__":
    unittest.main()
