"""Tests for app.core.image_io - validation, decoding, error handling."""

import unittest

import cv2
import numpy as np

from app.core.exceptions import (
    CorruptedImageError,
    FileTooLargeError,
    InvalidImageError,
    UnsupportedFileTypeError,
)
from app.core.image_io import (
    load_and_validate_image,
    validate_file_size,
    validate_filename,
)
from app.core.config import MAX_UPLOAD_SIZE_MB


def _make_png_bytes(width=40, height=30) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestFilenameValidation(unittest.TestCase):
    def test_accepts_supported_extensions(self):
        for name in ("photo.jpg", "photo.JPEG", "photo.png", "photo.webp"):
            validate_filename(name)  # should not raise

    def test_rejects_unsupported_extension(self):
        with self.assertRaises(UnsupportedFileTypeError):
            validate_filename("script.exe")

    def test_rejects_missing_extension(self):
        with self.assertRaises(UnsupportedFileTypeError):
            validate_filename("noext")


class TestFileSizeValidation(unittest.TestCase):
    def test_accepts_reasonable_size(self):
        validate_file_size(1024)  # should not raise

    def test_rejects_empty_file(self):
        with self.assertRaises(InvalidImageError):
            validate_file_size(0)

    def test_rejects_oversized_file(self):
        too_big = (MAX_UPLOAD_SIZE_MB + 1) * 1024 * 1024
        with self.assertRaises(FileTooLargeError):
            validate_file_size(too_big)


class TestImageDecoding(unittest.TestCase):
    def test_valid_png_loads_successfully(self):
        data = _make_png_bytes(64, 48)
        image, meta = load_and_validate_image(data, "test.png")
        self.assertEqual(image.shape[1], 64)
        self.assertEqual(image.shape[0], 48)
        self.assertEqual(meta.filename, "test.png")
        self.assertEqual(meta.width, 64)
        self.assertEqual(meta.height, 48)

    def test_corrupted_bytes_raise_corrupted_image_error(self):
        with self.assertRaises(CorruptedImageError):
            load_and_validate_image(b"this is not an image", "bad.png")

    def test_wrong_extension_raises_before_decoding(self):
        data = _make_png_bytes()
        with self.assertRaises(UnsupportedFileTypeError):
            load_and_validate_image(data, "bad.txt")

    def test_never_raises_raw_exception_type(self):
        """All failures must surface as AIVisionLabError subclasses."""
        from app.core.exceptions import AIVisionLabError

        with self.assertRaises(AIVisionLabError):
            load_and_validate_image(b"", "empty.png")


if __name__ == "__main__":
    unittest.main()
