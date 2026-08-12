"""System Health page: verify every runtime dependency is available."""

from __future__ import annotations

import streamlit as st

from app.core.system_health import HealthState, overall_state, run_all_checks
from app.ui.styles import status_badge


def render() -> None:
    st.markdown("## 🩺 System Health")
    st.caption(
        "Live checks of every dependency this application needs — "
        "nothing here is hardcoded to always show READY."
    )

    checks = run_all_checks()
    state = overall_state(checks)

    st.markdown(f"### Overall status: {status_badge(state.value)}", unsafe_allow_html=True)
    st.write("")

    for check in checks:
        st.markdown('<div class="avl-card">', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 4])
        with c1:
            st.markdown(status_badge(check.state.value), unsafe_allow_html=True)
        with c2:
            st.write(f"**{check.name}**")
            st.caption(check.detail)
        st.markdown("</div>", unsafe_allow_html=True)

    if state != HealthState.READY:
        st.info(
            "Resolve WARNING/ERROR items above before relying on the "
            "corresponding feature. See the README's Installation, "
            "Tesseract setup, and MobileNet-SSD setup sections."
        )
