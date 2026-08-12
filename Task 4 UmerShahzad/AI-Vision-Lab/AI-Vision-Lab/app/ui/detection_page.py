"""Object Detection mode page: MobileNet-SSD via OpenCV DNN."""

from __future__ import annotations

import streamlit as st

from app.core.config import DETECTION_CONFIDENCE_DEFAULT
from app.core.exceptions import AIVisionLabError, ModelLoadError
from app.detection.mobilenet_ssd import detect_objects, model_files_present
from app.reports.export import (
    build_csv_export,
    build_json_export,
    build_txt_export,
    encode_image_png,
)
from app.ui.helpers import handle_upload, to_display_rgb
from app.vision.annotate import annotate_detections


def render() -> None:
    st.markdown("## 🎯 Object Detection")
    st.caption(
        "Detects objects using OpenCV DNN with a pretrained MobileNet-SSD "
        "(Caffe, 20 VOC classes)."
    )

    if not model_files_present():
        st.warning(
            "⚠️ **MobileNet-SSD model files are missing.** Object Detection "
            "is unavailable until they are added.\n\n"
            "Download `MobileNetSSD_deploy.prototxt` and "
            "`MobileNetSSD_deploy.caffemodel` and place both files in the "
            "`models/` directory. See the README's **MobileNet-SSD setup** "
            "section for direct links and instructions."
        )
        return

    threshold_pct = st.slider(
        "Detection confidence threshold (%)", min_value=10, max_value=95,
        value=int(DETECTION_CONFIDENCE_DEFAULT * 100), step=5,
    )

    uploaded_file = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "webp"], key="detect_upload"
    )

    image, meta = handle_upload(uploaded_file)
    if image is None:
        st.info("Upload a JPG, PNG or WEBP image containing objects to begin.")
        return

    st.image(to_display_rgb(image), caption="Uploaded image", use_container_width=True)

    run_clicked = st.button("🚀 Run Object Detection", type="primary", use_container_width=True)
    if not run_clicked:
        return

    try:
        with st.spinner("Running MobileNet-SSD inference..."):
            result = detect_objects(image, confidence_threshold=threshold_pct / 100)
    except ModelLoadError as exc:
        st.error(f"⚠️ {exc}")
        return
    except AIVisionLabError as exc:
        st.error(f"⚠️ {exc}")
        return

    status = "VALIDATED" if result.object_count > 0 else "LOW CONFIDENCE"
    st.session_state.stats.record(
        filename=meta.filename, mode="Object Detection",
        result_summary=f"{result.object_count} objects: {', '.join(result.classes_found)}",
        confidence=(
            sum(d.confidence for d in result.detections) / result.object_count
            if result.object_count else 0.0
        ),
        status=status, processing_time=result.processing_time_seconds,
    )
    st.session_state.last_report = {
        "mode": "Object Detection", "source_image": meta.filename, "result": result.to_dict(),
    }

    st.markdown("---")
    st.markdown("### Results")

    m1, m2, m3 = st.columns(3)
    m1.metric("Objects Detected", result.object_count)
    m2.metric("Classes Found", len(result.classes_found))
    m3.metric("Processing Time", f"{result.processing_time_seconds:.3f}s")

    if result.object_count == 0:
        st.warning(
            f"No objects met the {threshold_pct}% confidence threshold. "
            "Try lowering the threshold or use an image containing one of "
            "the 20 supported VOC classes (person, car, dog, chair, ...)."
        )
    else:
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        st.markdown('<div class="avl-section-title">Detected objects</div>', unsafe_allow_html=True)
        for det in result.detections:
            st.write(f"**{det.class_name.upper()}** — {det.confidence:.1f}% — box `{det.box}`")
        st.markdown("</div>", unsafe_allow_html=True)

    annotated = annotate_detections(image, result)
    st.markdown("#### Annotated output")
    st.image(to_display_rgb(annotated), use_container_width=True)

    st.markdown("#### Export")
    result_dict = result.to_dict()
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button(
        "⬇ JSON", build_json_export(result_dict, meta.filename, "Object Detection"),
        file_name="detection_result.json", mime="application/json", use_container_width=True,
    )
    e2.download_button(
        "⬇ TXT", build_txt_export(result_dict, meta.filename, "Object Detection"),
        file_name="detection_result.txt", mime="text/plain", use_container_width=True,
    )
    e3.download_button(
        "⬇ CSV", build_csv_export(result_dict, "Object Detection"),
        file_name="detections.csv", mime="text/csv", use_container_width=True,
    )
    e4.download_button(
        "⬇ Annotated PNG", encode_image_png(annotated),
        file_name="detection_annotated.png", mime="image/png", use_container_width=True,
    )
