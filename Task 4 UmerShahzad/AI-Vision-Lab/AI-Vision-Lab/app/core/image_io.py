"""Image loading and validation utilities.

Every uploaded file is treated as untrusted input: it is never executed,
its extension/size are validated before decoding, and decoding itself is
wrapped so a corrupted or malicious file cannot crash the application.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.core.config import MAX_UPLOAD_SIZE_MB, SUPPORTED_IMAGE_EXTENSIONS
from app.core.exceptions import (
    CorruptedImageError,
    FileTooLargeError,
    InvalidImageError,
    UnsupportedFileTypeError,
)
from app.core.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ImageMeta:
    """Lightweight metadata describing a validated image."""

    filename: str
    width: int
    height: int
    channels: int
    size_bytes: int

    @property
    def size_kb(self) -> float:
        return round(self.size_bytes / 1024, 1)

    @property
    def dimensions(self) -> str:
        return f"{self.width} x {self.height}"


def validate_filename(filename: str) -> None:
    """Validate the file extension against the supported allow-list."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"'{suffix or 'unknown'}' is not a supported image format. "
            f"Supported formats: {allowed}"
        )


def validate_file_size(size_bytes: int) -> None:
    """Validate the uploaded file does not exceed the configured limit."""
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes <= 0:
        raise InvalidImageError("The uploaded file is empty.")
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"File is {size_bytes / (1024 * 1024):.1f} MB, which exceeds "
            f"the {MAX_UPLOAD_SIZE_MB} MB limit."
        )


def decode_image(file_bytes: bytes, filename: str = "upload") -> np.ndarray:
    """Decode raw bytes into a BGR OpenCV image.

    Raises CorruptedImageError if the bytes cannot be interpreted as a
    valid image (never lets the OpenCV/NumPy exception propagate raw).
    """
    try:
        array = np.frombuffer(file_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Unexpected error decoding image %s", filename)
        raise CorruptedImageError(
            f"'{filename}' could not be read. It may be corrupted."
        ) from exc

    if image is None or image.size == 0:
        raise CorruptedImageError(
            f"'{filename}' could not be decoded. The file appears to be "
            "corrupted or is not a valid image."
        )
    return image


def load_and_validate_image(
    file_bytes: bytes, filename: str
) -> tuple[np.ndarray, ImageMeta]:
    """Run the full validation pipeline and return (image, metadata).

    This is the single entry point the UI layer should call for every
    uploaded file - it never raises an unhandled/raw exception.
    """
    validate_filename(filename)
    validate_file_size(len(file_bytes))
    image = decode_image(file_bytes, filename)

    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    meta = ImageMeta(
        filename=filename,
        width=width,
        height=height,
        channels=channels,
        size_bytes=len(file_bytes),
    )
    logger.info("Validated image '%s' (%sx%s)", filename, width, height)
    return image, meta
