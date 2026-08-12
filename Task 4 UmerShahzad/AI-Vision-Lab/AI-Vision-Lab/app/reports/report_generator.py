"""Generate a professional, evaluator-ready analysis report (Markdown)."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import APP_METADATA

_LIMITATIONS = [
    "Tesseract OCR confidence reflects character/word recognition "
    "certainty only - it is not a guarantee of semantic correctness "
    "(e.g. a misread digit can still score high confidence).",
    "MobileNet-SSD (VOC-20) recognizes only 20 general object classes; "
    "it is not a general-purpose or fine-grained detector.",
    "Performance depends on image quality, lighting, resolution, "
    "rotation and occlusion.",
    "This project uses classical/offline models for full local "
    "operation - no cloud API or paid service is required.",
]


def build_analysis_report(
    *,
    source_image: str,
    mode: str,
    preprocessing_steps: list[str],
    technology_used: str,
    result_summary: str,
    confidence: float,
    threshold: float,
    status: str,
    processing_time: float,
) -> str:
    """Build a Markdown analysis report suitable for an internship evaluator."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"# {APP_METADATA.name} - Analysis Report",
        "",
        f"**Project:** {APP_METADATA.project_name}",
        f"**Generated:** {now}",
        "",
        "## 1. Input",
        f"- **Source image:** `{source_image}`",
        f"- **Processing mode:** {mode}",
        "",
        "## 2. Preprocessing Pipeline",
    ]
    lines += [f"- {step}" for step in preprocessing_steps] or ["- None applied"]

    lines += [
        "",
        "## 3. Technology / Model",
        f"- {technology_used}",
        "",
        "## 4. Result",
        f"```\n{result_summary}\n```",
        "",
        "## 5. Confidence Validation",
        f"- **Measured confidence:** {confidence:.2f}%",
        f"- **Required threshold:** {threshold:.0f}%",
        f"- **Validation status:** **{status}**",
        "",
        "> Note: model confidence reflects the algorithm's certainty in "
        "its own output, not an independent measure of real-world "
        "accuracy. Always visually verify results for critical use.",
        "",
        "## 6. Performance",
        f"- **Processing time:** {processing_time:.3f} seconds",
        "",
        "## 7. Limitations",
    ]
    lines += [f"- {item}" for item in _LIMITATIONS]

    lines += [
        "",
        "## 8. Technologies Used",
        f"- {', '.join(APP_METADATA.technologies)}",
        "",
        "---",
        f"*Report generated automatically by {APP_METADATA.name} v{APP_METADATA.version}.*",
    ]

    return "\n".join(lines)
