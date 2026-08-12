"""Session history: a lightweight log of every processed image."""

from __future__ import annotations

import streamlit as st

from app.ui.styles import status_badge


def render() -> None:
    st.markdown("## 🕓 History")
    st.caption(
        "A lightweight, in-memory log of everything processed this "
        "session. No image data is stored — only result metadata."
    )

    stats = st.session_state.stats
    if not stats.entries:
        st.info("No history yet. Process an image in OCR or Object Detection to see it here.")
        return

    for entry in reversed(stats.entries):
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        c1, c2 = st.columns([3, 1])
        with c1:
            st.write(f"**{entry.filename}** &nbsp;·&nbsp; {entry.mode} &nbsp;·&nbsp; {entry.timestamp}")
            st.caption(entry.result_summary[:200])
        with c2:
            st.markdown(status_badge(entry.status), unsafe_allow_html=True)
            st.caption(f"{entry.confidence:.1f}% · {entry.processing_time:.2f}s")
        st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇ Export full history (CSV)", stats.export_csv(),
        file_name="ai_vision_lab_history.csv", mime="text/csv",
    )
