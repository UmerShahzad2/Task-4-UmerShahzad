"""Preprocessing Lab: visually compare each stage of the OpenCV pipeline."""

from __future__ import annotations

import streamlit as st

from app.preprocessing.pipeline import build_preprocessing_stages
from app.ui.helpers import handle_upload, to_display_rgb

_STAGE_LABELS = {
    "1_original": "Original",
    "2_grayscale": "Grayscale",
    "3_blurred": "Gaussian Blurred",
    "4_enhanced": "Contrast Enhanced (CLAHE)",
    "5_deskewed": "Deskewed",
    "6_thresholded": "Adaptive Threshold (Final OCR Input)",
}


def render() -> None:
    st.markdown("## 🧪 Preprocessing Lab")
    st.caption(
        "See exactly how each OpenCV preprocessing step transforms the "
        "image before it reaches the OCR engine: "
        "Original → Grayscale → Blurred → Enhanced → Deskewed → Thresholded."
    )

    uploaded_file = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"], key="lab_upload"
    )

    image, meta = handle_upload(uploaded_file)
    if image is None:
        st.info("Upload an image to visually explore the preprocessing pipeline.")
        return

    stages = build_preprocessing_stages(image)

    st.markdown("#### Step-by-step pipeline")
    cols = st.columns(3)
    for idx, (key, stage_image) in enumerate(stages.items()):
        with cols[idx % 3]:
            st.image(
                to_display_rgb(stage_image), caption=_STAGE_LABELS.get(key, key),
                use_container_width=True,
            )

    st.markdown("---")
    st.markdown("#### Side-by-side: Original vs. Final OCR Input")
    left, right = st.columns(2)
    left.image(to_display_rgb(stages["1_original"]), caption="Original", use_container_width=True)
    right.image(to_display_rgb(stages["6_thresholded"]), caption="Final OCR Input", use_container_width=True)

    with st.expander("ℹ️ Why each step matters"):
        st.markdown(
            "- **Grayscale** — removes color information Tesseract doesn't "
            "need, reducing noise.\n"
            "- **Gaussian blur** — smooths sensor/JPEG noise before "
            "thresholding, avoiding speckled binarization.\n"
            "- **CLAHE contrast enhancement** — boosts local contrast so "
            "faint or shadowed text becomes readable.\n"
            "- **Deskew** — straightens slightly rotated text using the "
            "minimum-area bounding rectangle of ink pixels.\n"
            "- **Adaptive threshold** — binarizes text using a locally "
            "varying threshold, which handles uneven lighting far better "
            "than a single global cutoff."
        )
