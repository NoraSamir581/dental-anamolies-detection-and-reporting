"""NLP analysis page: BiomedBERT findings plus clearly separated rule-based support."""
from __future__ import annotations

import streamlit as st

import config
from nlp.preprocessing import INPUT_COLS, SECTION_LABELS
from ui import components as C
from ui import state


def _note_preview() -> None:
    mode = st.session_state.get("note_mode")
    if mode == "Structured sections":
        data = st.session_state.get("structured") or {}
        rows = [{"Section": SECTION_LABELS[col], "Text": data.get(col) or "—"} for col in INPUT_COLS]
        C.dataframe(rows)
    else:
        note = st.session_state.get("note") or ""
        st.markdown(
            f'<div class="card card-tight"><div class="card-title">Clinical note</div>'
            f'<div class="card-text" style="white-space:pre-wrap">{C.esc(note)}</div>'
            f'<div class="finding-meta" style="margin-top:8px">{len(note)} characters</div></div>',
            unsafe_allow_html=True,
        )


def _scores_table(scores: list[dict]) -> None:
    C.dataframe(
        [{
            "Finding": s.get("label_display") or s.get("label"),
            "Model score": round(s.get("score", 0), 4),
            "Threshold": round(s.get("decision_threshold", 0), 4),
            "Margin": round(s.get("margin", 0), 4),
            "Above threshold": bool(s.get("above_threshold")),
            "Reliability": (s.get("reliability") or "—").replace("_", " "),
        } for s in scores],
    )


def _supporting_block(support: dict) -> None:
    C.section(
        "Supporting rule-based extraction",
        "Deterministic keyword rules from the original project — not BiomedBERT predictions",
    )
    C.alert(
        "warn",
        support.get("note") or "Keyword rules are supporting information only and can be incomplete or wrong.",
        title="Separate from the model output",
    )
    symptoms = support.get("symptoms") or []
    negated_symptoms = support.get("negated_symptoms") or []
    teeth = support.get("tooth_numbers") or []
    mentions = support.get("label_mentions") or []
    negated = support.get("negated_label_mentions") or []

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Symptoms mentioned**", unsafe_allow_html=True)
        st.markdown(
            C.chip_list([s["symptom"] for s in symptoms]) if symptoms
            else '<div class="card-text">No symptom keyword found.</div>',
            unsafe_allow_html=True,
        )
        if negated_symptoms:
            st.caption("Negated: " + ", ".join(s["symptom"] for s in negated_symptoms))
    with col_b:
        st.markdown("**FDI tooth numbers**", unsafe_allow_html=True)
        st.markdown(
            C.chip_list([f"Tooth {t['tooth']}" for t in teeth], "sand") if teeth
            else '<div class="card-text">No explicit tooth number found.</div>',
            unsafe_allow_html=True,
        )
        if teeth:
            st.caption("Only numbers preceded by 'tooth', 'teeth' or '#' and valid in FDI notation.")

    st.markdown("**Keyword findings**", unsafe_allow_html=True)
    if mentions:
        C.dataframe(
            [{"Rule label": m["label_display"], "Matched text": m["matched_text"]} for m in mentions],
            height=min(320, 38 * len(mentions) + 40),
        )
    else:
        st.caption("No positive keyword mention.")

    if negated:
        with st.expander(f"Negated keyword mentions ({len(negated)})"):
            C.dataframe(
                [{"Rule label": m["label_display"], "Matched text": m["matched_text"]} for m in negated],
                height=min(280, 38 * len(negated) + 40),
            )


def render() -> None:
    result = st.session_state.get("nlp_result")
    note_mode = st.session_state.get("note_mode", "Free-text note")
    C.page_header(
        "Step 03 · Language",
        "NLP Analysis",
        "BiomedBERT multi-label classifier over five clinical-note sections, with validation-tuned "
        "per-label thresholds. Rule-based extraction is shown separately and never replaces the model.",
        right=C.status_pill(note_mode, "teal" if state.has_note() else "gray"),
    )

    if not state.has_note():
        C.empty_state(
            "No clinical note in this session",
            "Add a free-text note or fill the structured clinical sections on the Patient Input page.",
            icon="note",
        )
        if st.button("Go to Patient Input", type="primary"):
            state.goto("Patient Input")
        return

    status = state.status_snapshot()
    nlp_status = status["nlp"]
    C.section("Saved clinical text", "This is exactly what the model receives (after the original cleaner)")
    _note_preview()

    C.section("Run language model", "Sigmoid multi-label classification with per-label thresholds")
    col_a, col_b = st.columns([1.2, 2])
    with col_a:
        run = st.button("Run NLP analysis", type="primary", width="stretch",
                        disabled=not nlp_status["available"])
    with col_b:
        st.caption("The original cleaner removes digits, so tooth numbers shown below come from the "
                   "separate rule extractor.")

    if not nlp_status["available"]:
        C.alert(
            "warn",
            nlp_status.get("reason") or "The BiomedBERT checkpoint is not available.",
            title="Language model not available",
        )
        st.code("python -m nlp.training --force", language="powershell")
        st.caption("Run this command from E:\\Dental_Project\\Multimodal_Dental_Assistant. "
                   "Training uses the existing complete_dataset.csv and the original notebook logic.")

    if run:
        with st.spinner("Running BiomedBERT inference…"):
            result = state.run_nlp(force=True)
        if result and result.get("status") == "ok":
            st.toast("Language analysis complete.")
        st.rerun()

    if not result:
        C.alert("info", "The note is saved. Run the language model to produce findings.",
                title="Ready to analyse")
        return

    if result.get("status") != "ok":
        error = (result.get("error") or {}).get("message") or "Unknown language-model error."
        C.alert("danger", error, title="Language analysis failed")
        return

    findings = result.get("findings") or []
    top = findings[0] if findings else None
    C.metric_row([
        {"label": "Findings above threshold", "value": str(len(findings)),
         "sub": f"of {len(result.get('label_scores') or [])} labels", "icon": "check",
         "tone": "green" if findings else "amber"},
        {"label": "Top finding", "value": top.get("label_display") if top else "None",
         "sub": (f"score {top.get('score'):.3f}" if top else "no label crossed threshold"),
         "icon": "spark", "tone": "accent"},
        {"label": "Input mode", "value": (result.get("input_mode") or "—").replace("_", " ").title(),
         "sub": "structured sections" if result.get("input_mode") == "structured" else "free-text mapping",
         "icon": "note", "tone": "teal"},
        {"label": "Model", "value": "BiomedBERT",
         "sub": f"{nlp_status.get('num_labels', 11)} labels · max {nlp_status.get('max_length', 512)} tokens",
         "icon": "cpu", "tone": "teal"},
    ])

    C.section("Model findings", "Positive labels only; a label below threshold is not evidence of absence")
    if findings:
        for f in findings:
            st.markdown(C.finding_card(f, "BiomedBERT score"), unsafe_allow_html=True)
    else:
        C.alert("info", "No label crossed its decision threshold. This does not rule out disease.",
                title="No positive findings")

    scores = result.get("label_scores") or []
    if scores:
        C.section("All label scores", "Sigmoid model outputs with validation-tuned thresholds")
        C.score_chart(scores, key="nlp_scores", height=420)
        with st.expander("Score table"):
            _scores_table(scores)

    if result.get("supporting"):
        _supporting_block(result["supporting"])

    warnings = result.get("warnings") or []
    if warnings:
        C.section("Warnings", "")
        for message in warnings:
            C.alert("warn", message)

    with st.expander("Model limitations"):
        for item in result.get("limitations") or []:
            st.markdown(f"- {item}")
        st.markdown(f"*{result.get('disclaimer', config.DISCLAIMER)}*")

    C.divider()
    nav_a, nav_b = st.columns([1, 1])
    with nav_a:
        if st.button("Back to CV analysis", width="stretch"):
            state.goto("CV Analysis")
    with nav_b:
        if st.button("Continue to multimodal analysis", type="primary", width="stretch"):
            state.goto("Multimodal Analysis")
