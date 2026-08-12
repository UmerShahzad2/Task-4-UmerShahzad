"""Dashboard page: overview, hero banner and real session statistics."""

from __future__ import annotations

import streamlit as st

from app.core.config import APP_METADATA, CONFIDENCE_THRESHOLD_DEFAULT
from app.core.system_health import overall_state, run_all_checks
from app.ui.styles import status_badge


def render() -> None:
    st.markdown(
        f"""
        <div class="avl-hero">
            <h1>🔬 {APP_METADATA.name}</h1>
            <p>{APP_METADATA.subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    checks = run_all_checks()
    state = overall_state(checks)
    st.markdown(
        f"**System status:** {status_badge(state.value)}  "
        f"&nbsp;•&nbsp; **Confidence threshold:** {CONFIDENCE_THRESHOLD_DEFAULT:.0f}%",
        unsafe_allow_html=True,
    )

    st.write("")
    stats = st.session_state.stats

    col1, col2, col3 = st.columns(3)
    col1.metric("Images Processed", stats.images_processed)
    col2.metric("Successful Validations", stats.successful_validations)
    col3.metric("Low Confidence Results", stats.low_confidence_results)

    col4, col5, col6 = st.columns(3)
    col4.metric("Objects Detected", stats.objects_detected_total)
    col5.metric("Avg. Confidence", f"{stats.average_confidence:.1f}%" if stats.images_processed else "—")
    col6.metric("Avg. Processing Time", f"{stats.average_processing_time:.2f}s" if stats.images_processed else "—")

    st.write("")
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        st.markdown('<div class="avl-section-title">What this app does</div>', unsafe_allow_html=True)
        st.markdown(
            "- **OCR Mode** — extracts text with real, word-level Tesseract "
            "confidence and validates it against an 80% threshold.\n"
            "- **Object Detection** — runs MobileNet-SSD through OpenCV's "
            "DNN module to localize and classify objects.\n"
            "- **Preprocessing Lab** — visually compares grayscale, "
            "blur, threshold and enhancement stages.\n"
            "- **Reports & Export** — generates evaluator-ready reports "
            "and exports (JSON / TXT / CSV / annotated image)."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        st.markdown('<div class="avl-section-title">Get started</div>', unsafe_allow_html=True)
        st.markdown(
            "1. Open **OCR** or **Object Detection** from the sidebar.\n"
            "2. Upload an image (JPG, PNG, or WEBP).\n"
            "3. Review the confidence-validated results and annotated output.\n"
            "4. Export or generate a report from the **Reports** page.\n\n"
            "No sample handy? Check **About → Demo Images** for ready-made "
            "test cases."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if stats.images_processed == 0:
        st.info(
            "No images processed yet this session. Head to **OCR** or "
            "**Object Detection** in the sidebar to get started."
        )
