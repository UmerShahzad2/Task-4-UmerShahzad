"""OpenCV preprocessing building blocks used before OCR.

Every function is a small, independently testable transformation.
`build_ocr_ready_variants` combines them into a handful of named
pipelines (e.g. "adaptive_threshold", "otsu", "upscaled") so the Smart
OCR engine can legitimately try several and pick the strongest result,
instead of blindly chaining every operation together.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or already-grayscale) image to single-channel gray."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply mild Gaussian blur to reduce sensor/JPEG noise."""
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Adaptive (locally-varying) binarization - robust to uneven lighting."""
    blurred = gaussian_blur(gray, 3)
    return cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 11,
    )


def otsu_threshold(gray: np.ndarray) -> np.ndarray:
    """Global binarization using Otsu's automatic threshold selection."""
    blurred = gaussian_blur(gray, 5)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """CLAHE-based local contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp-mask style sharpening to crisp up soft/blurry text edges."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)


def upscale(image: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """Upscale small images - Tesseract performs poorly under ~300 DPI."""
    height, width = image.shape[:2]
    new_size = (int(width * factor), int(height * factor))
    interpolation = cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
    return cv2.resize(image, new_size, interpolation=interpolation)


def deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate and correct small rotations using the minAreaRect of ink pixels.

    Falls back to the original image untouched if no clear text mass is
    found (e.g. a near-blank image), so this never raises.
    """
    inverted = cv2.bitwise_not(gray)
    _, binary = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 20:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Only correct genuinely skewed images - avoid "fixing" already
    # straight text based on tiny bounding-box noise.
    if abs(angle) < 0.5 or abs(angle) > 20:
        return gray

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    # Rotate by the negative of the estimated skew to correct it (OpenCV's
    # rotation matrix convention: positive angle = counter-clockwise).
    matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


@dataclass(frozen=True)
class PreprocessingVariant:
    """A named preprocessing pipeline result, ready for OCR."""

    name: str
    label: str
    image: np.ndarray
    psm: int


def build_preprocessing_stages(image: np.ndarray) -> dict[str, np.ndarray]:
    """Build the step-by-step stages shown in the Preprocessing Lab.

    Returns an ordered dict: original -> grayscale -> blurred ->
    thresholded -> enhanced -> final OCR input.
    """
    gray = to_grayscale(image)
    blurred = gaussian_blur(gray, 3)
    enhanced = enhance_contrast(blurred)
    deskewed = deskew(enhanced)
    thresholded = adaptive_threshold(deskewed)

    return {
        "1_original": image,
        "2_grayscale": gray,
        "3_blurred": blurred,
        "4_enhanced": enhanced,
        "5_deskewed": deskewed,
        "6_thresholded": thresholded,
    }


def build_ocr_ready_variants(image: np.ndarray) -> list[PreprocessingVariant]:
    """Build several legitimate candidate pipelines for the Smart OCR engine.

    Each variant pairs a different preprocessing strategy with a Tesseract
    Page Segmentation Mode (PSM) that tends to suit it. The OCR layer runs
    all of them and selects the strongest result by actual confidence -
    nothing here is a guess at the final answer.
    """
    gray = to_grayscale(image)
    deskewed_gray = deskew(gray)

    variants = [
        PreprocessingVariant("grayscale", "Grayscale", deskewed_gray, psm=6),
        PreprocessingVariant(
            "adaptive_threshold", "Adaptive Threshold",
            adaptive_threshold(deskewed_gray), psm=6,
        ),
        PreprocessingVariant(
            "otsu_threshold", "Otsu Threshold",
            otsu_threshold(deskewed_gray), psm=6,
        ),
        PreprocessingVariant(
            "upscaled", "Upscaled 2x + Contrast",
            enhance_contrast(upscale(deskewed_gray, 2.0)), psm=6,
        ),
        PreprocessingVariant(
            "sparse_text", "Grayscale (sparse-text PSM)",
            deskewed_gray, psm=11,
        ),
    ]
    return variants
