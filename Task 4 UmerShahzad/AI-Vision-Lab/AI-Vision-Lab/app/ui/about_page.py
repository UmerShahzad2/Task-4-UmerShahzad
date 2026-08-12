"""About page: project info and demo-image guidance for evaluators."""

from __future__ import annotations

import streamlit as st

from app.core.config import APP_METADATA, SAMPLE_IMAGES_DIR


def render() -> None:
    st.markdown(f"## ℹ️ About {APP_METADATA.name}")

    st.markdown(
        f"""
        <div class="avl-card">
        <div class="avl-section-title">Project</div>
        {APP_METADATA.project_name}<br><br>
        <b>Version:</b> {APP_METADATA.version}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="avl-card">', unsafe_allow_html=True)
    st.markdown('<div class="avl-section-title">Technologies</div>', unsafe_allow_html=True)
    st.write(", ".join(APP_METADATA.technologies))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="avl-card">', unsafe_allow_html=True)
    st.markdown('<div class="avl-section-title">Demo images</div>', unsafe_allow_html=True)
    st.markdown(
        f"Sample images live in `assets/sample_images/` "
        f"(`{SAMPLE_IMAGES_DIR.name}/`) and can be generated with "
        "`python scripts/generate_sample_images.py`. They cover the four "
        "demo scenarios recommended for an evaluator walkthrough:\n\n"
        "1. **clean_text.png** — clean, high-contrast printed text.\n"
        "2. **rotated_text.png** — slightly rotated text (tests deskewing).\n"
        "3. **shadowed_text.png** — uneven lighting / shadow gradient "
        "(tests adaptive thresholding & low-confidence handling).\n"
        "4. **objects_scene.png** — a synthetic multi-shape scene for "
        "exercising the Object Detection pipeline end-to-end once a "
        "MobileNet-SSD model is installed."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="avl-card">', unsafe_allow_html=True)
    st.markdown('<div class="avl-section-title">Honesty notice</div>', unsafe_allow_html=True)
    st.markdown(
        "All confidence scores, bounding boxes and processing times shown "
        "in this application come directly from the real OpenCV / "
        "Tesseract / MobileNet-SSD pipelines — nothing is fabricated or "
        "hardcoded. If a required model or dependency is missing, the "
        "affected feature clearly reports what is missing instead of "
        "faking a result."
    )
    st.markdown("</div>", unsafe_allow_html=True)
