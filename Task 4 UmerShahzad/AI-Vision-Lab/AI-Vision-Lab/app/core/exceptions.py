"""Custom exception hierarchy for AI Vision Lab.

Using specific exception types (instead of bare Exception / raw
tracebacks) lets the UI layer show clean, user-friendly messages while
full technical detail is still logged for developers.
"""


class AIVisionLabError(Exception):
    """Base class for all application-specific errors."""


class InvalidImageError(AIVisionLabError):
    """Raised when an uploaded file is not a usable image."""


class UnsupportedFileTypeError(AIVisionLabError):
    """Raised when the uploaded file extension/MIME type is not supported."""


class FileTooLargeError(AIVisionLabError):
    """Raised when the uploaded file exceeds the configured size limit."""


class CorruptedImageError(AIVisionLabError):
    """Raised when image bytes cannot be decoded by OpenCV/Pillow."""


class OCREngineError(AIVisionLabError):
    """Raised when the Tesseract OCR engine is missing or fails."""


class ModelLoadError(AIVisionLabError):
    """Raised when the MobileNet-SSD model files are missing or invalid."""


class DetectionError(AIVisionLabError):
    """Raised when DNN inference fails or produces invalid output."""


class DependencyMissingError(AIVisionLabError):
    """Raised when a required third-party dependency is not installed."""
