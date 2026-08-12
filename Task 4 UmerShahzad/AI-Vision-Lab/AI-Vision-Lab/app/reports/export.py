"""Export processing results as TXT, JSON, CSV and annotated images.

Every export is built directly from the real result objects produced by
the OCR / detection pipelines - nothing here invents data.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

import cv2
import numpy as np


def build_json_export(result_dict: dict, source_image: str, mode: str) -> str:
    """Build a pretty-printed JSON export payload."""
    payload = {
        "mode": mode,
        "source_image": source_image,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **result_dict,
    }
    return json.dumps(payload, indent=2, default=str)


def build_txt_export(result_dict: dict, source_image: str, mode: str) -> str:
    """Build a plain-text human-readable export."""
    lines = [
        "AI VISION LAB - RESULT EXPORT",
        "=" * 40,
        f"Source image : {source_image}",
        f"Mode         : {mode}",
        f"Generated at : {datetime.now(timezone.utc).isoformat()}",
        "-" * 40,
    ]

    if mode == "OCR":
        lines += [
            f"Status              : {result_dict.get('status')}",
            f"Confidence          : {result_dict.get('confidence')}%",
            f"Threshold           : {result_dict.get('threshold')}%",
            f"Words recognized    : {result_dict.get('word_count')}",
            f"Preprocessing method: {result_dict.get('preprocessing_method')}",
            f"Processing time     : {result_dict.get('processing_time_seconds')}s",
            "-" * 40,
            "Extracted text:",
            result_dict.get("text", ""),
        ]
    else:
        lines += [
            f"Objects detected : {result_dict.get('object_count')}",
            f"Classes found    : {', '.join(result_dict.get('classes_found', []))}",
            f"Threshold        : {result_dict.get('threshold_percent')}%",
            f"Processing time  : {result_dict.get('processing_time_seconds')}s",
            "-" * 40,
            "Detections:",
        ]
        for det in result_dict.get("detections", []):
            lines.append(
                f"  - {det['class'].upper():<15} {det['confidence']:>6.2f}%  box={det['box']}"
            )

    return "\n".join(lines)


def build_csv_export(result_dict: dict, mode: str) -> str:
    """Build a CSV export - one row per word (OCR) or detection."""
    buffer = io.StringIO()

    if mode == "OCR":
        writer = csv.writer(buffer)
        writer.writerow(["word", "confidence", "x1", "y1", "x2", "y2"])
        for w in result_dict.get("words", []):
            box = w["box"]
            writer.writerow([w["text"], w["confidence"], *box])
    else:
        writer = csv.writer(buffer)
        writer.writerow(["class", "confidence", "x1", "y1", "x2", "y2"])
        for d in result_dict.get("detections", []):
            box = d["box"]
            writer.writerow([d["class"], d["confidence"], *box])

    return buffer.getvalue()


def encode_image_png(image: np.ndarray) -> bytes:
    """Encode a BGR/gray OpenCV image as PNG bytes for download."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Failed to encode annotated image as PNG.")
    return buffer.tobytes()
