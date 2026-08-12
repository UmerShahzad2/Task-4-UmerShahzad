"""OCR mode page: upload -> preprocess -> Smart OCR -> validate -> export."""

from __future__ import annotations

import streamlit as st

from app.core.config import CONFIDENCE_THRESHOLD_DEFAULT
from app.core.exceptions import AIVisionLabError
from app.ocr.engine import low_confidence_suggestions, run_ocr
from app.ocr.smart_ocr import run_smart_ocr
from app.reports.export import (
    build_csv_export,
    build_json_export,
    build_txt_export,
    encode_image_png,
)
from app.ui.helpers import handle_upload, to_display_rgb
from app.ui.styles import status_badge
from app.vision.annotate import annotate_ocr


def render() -> None:
    st.markdown("## 📝 OCR — Text Recognition")
    st.caption(
        "Extract text using pytesseract + Tesseract OCR, with genuine "
        "word-level confidence and 80% threshold validation."
    )

    with st.expander("⚙️ Recognition settings", expanded=False):
        c1, c2 = st.columns(2)
        threshold = c1.slider(
            "Confidence threshold (%)", min_value=50, max_value=95,
            value=int(CONFIDENCE_THRESHOLD_DEFAULT), step=1,
        )
        smart_mode = c2.toggle(
            "Smart OCR (try multiple pipelines, keep the best)", value=True,
        )

    uploaded_file = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"], key="ocr_upload"
    )

    image, meta = handle_upload(uploaded_file)
    if image is None:
        st.info("Upload a JPG, PNG or WEBP image containing text to begin.")
        return

    col_preview, col_meta = st.columns([2, 1])
    with col_preview:
        st.image(to_display_rgb(image), caption="Uploaded image", use_container_width=True)
    with col_meta:
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        st.markdown('<div class="avl-section-title">Image info</div>', unsafe_allow_html=True)
        st.write(f"**File:** {meta.filename}")
        st.write(f"**Dimensions:** {meta.dimensions} px")
        st.write(f"**Size:** {meta.size_kb} KB")
        st.markdown("</div>", unsafe_allow_html=True)

    run_clicked = st.button("🚀 Run OCR", type="primary", use_container_width=True)
    if not run_clicked:
        return

    try:
        with st.spinner("Running OCR pipeline..."):
            if smart_mode:
                report = run_smart_ocr(image, threshold=threshold)
                result = report.best
            else:
                result = run_ocr(image, threshold=threshold)
                report = None
    except AIVisionLabError as exc:
        st.error(f"⚠️ {exc}")
        return

    st.session_state.stats.record(
        filename=meta.filename, mode="OCR",
        result_summary=result.raw_text or "(no text recognized)",
        confidence=result.mean_confidence, status=result.status,
        processing_time=result.processing_time_seconds,
    )
    st.session_state.last_report = {
        "mode": "OCR", "source_image": meta.filename, "result": result.to_dict(),
    }

    st.markdown("---")
    st.markdown(f"### Result &nbsp; {status_badge(result.status)}", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", f"{result.mean_confidence:.1f}%")
    m2.metric("Words Recognized", result.word_count)
    m3.metric("Processing Time", f"{result.processing_time_seconds:.3f}s")
    m4.metric("PSM / Method", f"{result.psm_used}")

    st.markdown('<div class="avl-card">', unsafe_allow_html=True)
    st.markdown('<div class="avl-section-title">Extracted text</div>', unsafe_allow_html=True)
    st.code(result.raw_text or "(no text recognized)", language=None)
    st.caption(f"Preprocessing method used: **{result.preprocessing_method}**")
    st.markdown("</div>", unsafe_allow_html=True)

    if not result.is_validated:
        st.warning(
            f"Confidence ({result.mean_confidence:.1f}%) is below the "
            f"{threshold}% threshold — status: **LOW CONFIDENCE**."
        )
        with st.expander("💡 Suggestions to improve confidence", expanded=True):
            for tip in low_confidence_suggestions(result):
                st.markdown(f'<div class="avl-suggestion">{tip}</div>', unsafe_allow_html=True)

    st.caption(
        "Note: OCR confidence reflects Tesseract's certainty in its own "
        "character/word recognition - it is not the same as overall "
        "real-world accuracy. Always visually verify critical results."
    )

    annotated = annotate_ocr(image, result)
    st.markdown("#### Annotated output")
    st.image(to_display_rgb(annotated), use_container_width=True)

    if smart_mode and report is not None:
        with st.expander(f"🧠 Smart OCR comparison ({len(report.all_attempts)} attempts)"):
            for attempt in sorted(report.all_attempts, key=lambda r: r.mean_confidence, reverse=True):
                marker = "⭐ " if attempt is result else "— "
                st.write(
                    f"{marker}**{attempt.preprocessing_method}** (PSM {attempt.psm_used}): "
                    f"{attempt.mean_confidence:.1f}% confidence, {attempt.word_count} words"
                )

    st.markdown("#### Export")
    result_dict = result.to_dict()
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button(
        "⬇ JSON", build_json_export(result_dict, meta.filename, "OCR"),
        file_name="ocr_result.json", mime="application/json", use_container_width=True,
    )
    e2.download_button(
        "⬇ TXT", build_txt_export(result_dict, meta.filename, "OCR"),
        file_name="ocr_result.txt", mime="text/plain", use_container_width=True,
    )
    e3.download_button(
        "⬇ CSV", build_csv_export(result_dict, "OCR"),
        file_name="ocr_words.csv", mime="text/csv", use_container_width=True,
    )
    e4.download_button(
        "⬇ Annotated PNG", encode_image_png(annotated),
        file_name="ocr_annotated.png", mime="image/png", use_container_width=True,
    )
