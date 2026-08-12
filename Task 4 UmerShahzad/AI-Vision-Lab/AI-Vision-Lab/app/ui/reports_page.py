"""Reports page: generate an evaluator-ready analysis report."""

from __future__ import annotations

import streamlit as st

from app.reports.report_generator import build_analysis_report

_PREPROCESSING_STEPS_BY_MODE = {
    "OCR": [
        "Grayscale conversion", "Gaussian blur (noise reduction)",
        "CLAHE contrast enhancement", "Deskewing", "Adaptive thresholding",
    ],
    "Object Detection": [
        "BGR to blob conversion (300x300, mean subtraction, scale 1/127.5)",
    ],
}


def render() -> None:
    st.markdown("## 📄 Reports")
    st.caption(
        "Generate a professional analysis report from the most recent "
        "result — suitable for demonstrating this project to an "
        "internship evaluator."
    )

    last = st.session_state.get("last_report")
    if not last:
        st.info(
            "No result to report on yet. Run OCR or Object Detection "
            "first, then return here to generate a report."
        )
        return

    mode = last["mode"]
    result = last["result"]

    if mode == "OCR":
        result_summary = result.get("text", "")
        confidence = result.get("confidence", 0.0)
        threshold = result.get("threshold", 80.0)
        status = result.get("status", "LOW CONFIDENCE")
        technology = (
            f"pytesseract + Tesseract OCR (PSM {result.get('psm_used')}, "
            f"preprocessing: {result.get('preprocessing_method')})"
        )
    else:
        classes = ", ".join(result.get("classes_found", [])) or "none"
        result_summary = f"{result.get('object_count', 0)} object(s) detected: {classes}"
        confidences = [d["confidence"] for d in result.get("detections", [])]
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        threshold = result.get("threshold_percent", 50.0)
        status = "VALIDATED" if result.get("object_count", 0) > 0 else "LOW CONFIDENCE"
        technology = result.get("model", "OpenCV DNN + MobileNet-SSD")

    report_md = build_analysis_report(
        source_image=last["source_image"],
        mode=mode,
        preprocessing_steps=_PREPROCESSING_STEPS_BY_MODE.get(mode, []),
        technology_used=technology,
        result_summary=result_summary,
        confidence=confidence,
        threshold=threshold,
        status=status,
        processing_time=result.get("processing_time_seconds", 0.0),
    )

    st.markdown(report_md)
    st.download_button(
        "⬇ Download report (Markdown)", report_md,
        file_name="ai_vision_lab_report.md", mime="text/markdown",
    )
