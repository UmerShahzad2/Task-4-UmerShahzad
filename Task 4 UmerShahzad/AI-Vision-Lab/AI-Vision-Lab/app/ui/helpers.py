"""Shared helpers used across Streamlit pages."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from app.core.exceptions import AIVisionLabError
from app.core.image_io import ImageMeta, load_and_validate_image
from app.core.logger import get_logger
from app.core.session_history import SessionStats

logger = get_logger(__name__)


def to_display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale OpenCV image to RGB for st.image()."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def init_session_state() -> None:
    """Initialize all st.session_state keys used across pages, once."""
    if "stats" not in st.session_state:
        st.session_state.stats = SessionStats()
    if "current_image" not in st.session_state:
        st.session_state.current_image = None
    if "current_meta" not in st.session_state:
        st.session_state.current_meta = None
    if "last_report" not in st.session_state:
        st.session_state.last_report = None


def handle_upload(uploaded_file) -> tuple[np.ndarray, ImageMeta] | tuple[None, None]:
    """Validate + decode an `st.file_uploader` result with clean error UI.

    Never lets a corrupted/invalid upload crash the app - all failures
    are caught and shown as a friendly `st.error` message.
    """
    if uploaded_file is None:
        return None, None
    try:
        file_bytes = uploaded_file.getvalue()
        image, meta = load_and_validate_image(file_bytes, uploaded_file.name)
        return image, meta
    except AIVisionLabError as exc:
        st.error(f"⚠️ {exc}")
        return None, None
    except Exception:  # pragma: no cover - final safety net
        logger.exception("Unexpected error handling upload '%s'", getattr(uploaded_file, "name", "?"))
        st.error(
            "⚠️ An unexpected error occurred while reading this file. "
            "Please try a different image."
        )
        return None, None
