"""Multimodal analysis: decision-level integration of vision and note findings."""
from __future__ import annotations

import streamlit as st

import config
from ui import components as C
from ui import state

STATUS_TITLE = {
    "corroborated": "Supported by both modalities",
    "image_only": "Image evidence only",
    "note_only": "Clinical-note evidence only",
    "discordant": "Discordant evidence — review required",
}


def _evidence_rows(items: list[dict], source: str) -> str:
    if not items:
        return '<div class="evidence-line"><span class="evidence-label">No positive finding</span>' \
               '<span class="evidence-value">—</span></div>'
    rows = []
    for item in items:
        score = item.get("score")
        thr = item.get("threshold")
        score_txt = "—" if score is None else f"{float(score):.3f}"
        thr_txt = "—" if thr is None else f"{float(thr):.3f}"
        rows.append(
            f'<div class="evidence-line"><span class="evidence-label">{C.esc(source)}</span>'
            f'<span class="evidence-value"><b>{C.esc(item.get("label_display") or item.get("label"))}</b>'
            f' · score {score_txt} · threshold {thr_txt}</span></div>'
        )
    return "".join(rows)


def _family_card(family: dict) -> None:
    st.markdown(
        f'<div class="finding"><div class="finding-head"><div>'
        f'<div class="finding-name">{C.esc(family.get("family_display"))}</div>'
        f'<div class="finding-meta">{C.esc(STATUS_TITLE.get(family.get("status"), family.get("status")))}'
        f' · evidence counted once at family level</div></div>'
        f'{C.family_badge(family)}</div>'
        f'<div style="margin-top:8px">{_evidence_rows(family.get("image_findings"), "Image model")}'
        f'{_evidence_rows(family.get("note_findings"), "Note model")}</div>'
        f'<div class="card-text" style="margin-top:10px">{C.esc(family.get("explanation"))}</div>'
        f'<div class="finding-meta" style="margin-top:6px"><i>Mapping:</i> '
        f'{C.esc(family.get("mapping_rationale"))}</div></div>',
        unsafe_allow_html=True,
    )


def _family_list(families: list[dict], empty_message: str) -> None:
    if not families:
        C.alert("info", empty_message)
        return
    for family in families:
        _family_card(family)


def render() -> None:
    C.page_header(
        "Step 04 · Integration",
        "Multimodal Analysis",
        "Vision and language findings are mapped to explicit clinical families. Agreement is "
        "reported qualitatively; no combined confidence score is calculated.",
        right=C.status_pill("Decision-level fusion", "accent"),
    )

    if not state.has_images() and not state.has_note():
        C.empty_state(
            "Nothing to integrate yet",
            "Add photographs and/or a clinical note on the Patient Input page, then run the analysis.",
            icon="link",
        )
        if st.button("Go to Patient Input", type="primary"):
            state.goto("Patient Input")
        return

    missing = ((state.has_images() and not st.session_state.get("cv_result"))
               or (state.has_note() and not st.session_state.get("nlp_result")))
    if missing:
        with st.spinner("Running the remaining modality and integrating findings…"):
            result = state.compose_result()
    else:
        result = state.compose_result()
    if not result:
        C.alert("info", "No analysis could be produced from the current inputs.")
        return

    fusion = result.get("fusion") or {}
    counts = fusion.get("counts") or {}
    integrated = fusion.get("integrated_findings") or []

    C.metric_row([
        {"label": "Corroborated", "value": str(counts.get("corroborated", 0)),
         "sub": "both modalities", "icon": "check", "tone": "green"},
        {"label": "Image only", "value": str(counts.get("image_only", 0)),
         "sub": "vision evidence", "icon": "image", "tone": "teal"},
        {"label": "Note only", "value": str(counts.get("note_only", 0)),
         "sub": "clinical-note evidence", "icon": "note", "tone": "amber"},
        {"label": "Discordant", "value": str(counts.get("discordant", 0)),
         "sub": "needs review", "icon": "alert",
         "tone": "red" if counts.get("discordant") else "teal"},
    ])

    st.markdown(
        f'<div class="card card-mint"><div class="finding-head"><div>'
        f'<div class="card-title">{C.esc(fusion.get("headline", ""))}</div>'
        f'<div class="card-text">{C.esc(fusion.get("fusion_method", ""))}</div></div>'
        f'{C.status_pill(str(fusion.get("status", "")).replace("_", " "), C.status_tone(fusion.get("status")))}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    modes = fusion.get("modalities") or {}
    cv_mode = modes.get("cv") or {}
    nlp_mode = modes.get("nlp") or {}
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            f'<div class="card card-tight"><div class="finding-head"><div class="card-title">'
            f'Vision modality</div>{C.status_pill("Available" if cv_mode.get("available") else "Unavailable", "green" if cv_mode.get("available") else "red")}</div>'
            f'<div class="card-text">'
            + (f'{cv_mode.get("n_findings", 0)} finding(s) above threshold · unit: '
               f'{C.esc(cv_mode.get("unit") or "not run")}'
               if cv_mode.get("available")
               else C.esc(cv_mode.get("reason") or "No image result."))
            + "</div></div>",
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            f'<div class="card card-tight"><div class="finding-head"><div class="card-title">'
            f'Language modality</div>{C.status_pill("Available" if nlp_mode.get("available") else "Unavailable", "green" if nlp_mode.get("available") else "red")}</div>'
            f'<div class="card-text">'
            + (f'{nlp_mode.get("n_findings", 0)} finding(s) above threshold · note model'
               if nlp_mode.get("available")
               else C.esc(nlp_mode.get("reason") or "No note result."))
            + "</div></div>",
            unsafe_allow_html=True,
        )

    C.section("Integrated findings", "Grouped by evidence status; every finding keeps its source")
    tab_all, tab_shared, tab_image, tab_note, tab_conflict = st.tabs([
        f"All ({len(integrated)})",
        f"Corroborated ({counts.get('corroborated', 0)})",
        f"Image only ({counts.get('image_only', 0)})",
        f"Note only ({counts.get('note_only', 0)})",
        f"Conflicts ({counts.get('discordant', 0)})",
    ])
    with tab_all:
        _family_list(integrated, "No family received positive evidence from either modality.")
    with tab_shared:
        _family_list(fusion.get("shared_findings") or [],
                     "No family was independently supported by both modalities in this case.")
    with tab_image:
        _family_list(fusion.get("image_only_findings") or [],
                     "No image-only family. Absence of a note label is not evidence of absence.")
    with tab_note:
        _family_list(fusion.get("note_only_findings") or [],
                     "No note-only family. Absence of an image label is not evidence of absence.")
    with tab_conflict:
        _family_list(fusion.get("discordant_findings") or [],
                     "No documented contradiction was detected in this case.")

    C.section("How the integration works", "Transparent decision-level logic")
    st.markdown(
        f'<div class="card"><div class="card-title">Confidence policy</div>'
        f'<div class="card-text">{C.esc(fusion.get("confidence_policy", ""))}</div></div>',
        unsafe_allow_html=True,
    )
    for item in fusion.get("explanation") or []:
        st.markdown(f"- {item}")

    conflicts = fusion.get("conflicts") or []
    if conflicts:
        with st.expander(f"Discordance details ({len(conflicts)})"):
            for conflict in conflicts:
                st.markdown(
                    f'<div class="note-box note-danger">{C.esc(conflict.get("message", ""))}</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("Fusion limitations"):
        for item in fusion.get("limitations") or []:
            st.markdown(f"- {item}")
        st.markdown(f"*{fusion.get('disclaimer', config.DISCLAIMER)}*")

    C.divider()
    nav_a, nav_b = st.columns([1, 1])
    with nav_a:
        if st.button("Back to NLP analysis", width="stretch"):
            state.goto("NLP Analysis")
    with nav_b:
        if st.button("Continue to final report", type="primary", width="stretch"):
            state.goto("Final Report")
