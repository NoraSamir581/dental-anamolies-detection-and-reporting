"""Dentivue — Multimodal Dental Assistant (Streamlit entry point).

Run from this folder:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

import config
from ui import components as C
from ui import state
from ui.pages import PAGES
from ui.styles import inject_styles

st.set_page_config(
    page_title=f"{config.APP_NAME} · {config.APP_SUBTITLE}",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()
state.init_state()
state.apply_pending_nav()

# Large checkpoints are fetched once per container (see utils/weights.py). This is a
# no-op when the artifacts are already on disk.
weights = state.bootstrap_weights()

BRAND = """
<div class="sidebar-brand">
  <div class="sidebar-mark">
    <svg viewBox="0 0 24 24" fill="none" stroke="#082B34" stroke-width="1.8"
         stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 3.5c-2.2 0-3.1 1.1-4.6 1.1C5.6 4.6 4 6.4 4 9.3c0 2.4 1 4.2 1.7 6.1.5 1.4.7 5.1 2.5 5.1 1.6 0 1.3-2.7 1.9-4.4.3-.9.8-1.4 1.9-1.4s1.6.5 1.9 1.4c.6 1.7.3 4.4 1.9 4.4 1.8 0 2-3.7 2.5-5.1.7-1.9 1.7-3.7 1.7-6.1 0-2.9-1.6-4.7-3.4-4.7-1.5 0-2.4-1.1-4.6-1.1Z"/>
    </svg>
  </div>
  <div>
    <div class="sidebar-title">Dentivue</div>
    <div class="sidebar-sub">Multimodal Dental AI</div>
  </div>
</div>
"""

with st.sidebar:
    st.markdown(BRAND, unsafe_allow_html=True)
    st.radio(
        "Navigation",
        config.NAV_SECTIONS,
        key="nav",
        label_visibility="collapsed",
    )
    st.markdown("---")

    status = state.status_snapshot()
    cv_ready = status["cv"]["image_level"]["available"]
    nlp_ready = status["nlp"]["available"]

    def dot(ok: bool) -> str:
        return "dot-green" if ok else "dot-red"

    st.markdown(
        f'<div class="sidebar-status">'
        f'<div><span class="dot {dot(cv_ready)}"></span>Vision model <b>{"ready" if cv_ready else "missing"}</b></div>'
        f'<div><span class="dot {dot(nlp_ready)}"></span>Language model <b>{"ready" if nlp_ready else "not exported"}</b></div>'
        f'<div><span class="dot dot-green"></span>Fusion <b>decision-level</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption("Colour photographs only · radiographs out of scope")
    if weights.get("status") == "unavailable":
        st.caption("⚠️ Language model unavailable on this instance · retry on Technical Information")
    st.caption(f"v{config.APP_VERSION} · research prototype")

PAGES[st.session_state["nav"]]()
C.footer()
