"""Streamlit application entry point - sidebar navigation + page routing."""

from __future__ import annotations

import streamlit as st

from app.core.config import APP_METADATA
from app.ui import (
    about_page,
    dashboard,
    detection_page,
    history_page,
    ocr_page,
    preprocessing_lab,
    reports_page,
    system_health_page,
)
from app.ui.helpers import init_session_state
from app.ui.styles import CUSTOM_CSS

_PAGES = {
    "Dashboard": dashboard,
    "OCR": ocr_page,
    "Object Detection": detection_page,
    "Preprocessing Lab": preprocessing_lab,
    "History": history_page,
    "Reports": reports_page,
    "System Health": system_health_page,
    "About": about_page,
}


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_METADATA.name} — {APP_METADATA.subtitle}",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    with st.sidebar:
        st.markdown(f"### 🔬 {APP_METADATA.name}")
        st.caption(APP_METADATA.subtitle)
        st.markdown("---")
        page_name = st.radio(
            "Navigate", list(_PAGES.keys()), label_visibility="collapsed"
        )
        st.markdown("---")
        st.caption(f"v{APP_METADATA.version} · DecodeLabs AI Project 4")

    _PAGES[page_name].render()


if __name__ == "__main__":
    main()
