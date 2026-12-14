"""Dashboard: system status, evidence and entry point."""
from __future__ import annotations

import streamlit as st

import config
from ui import components as C
from ui import state
from utils.io import read_json


def _cv_macro(unit: str) -> float | None:
    metrics = read_json(config.CV_ARTIFACT_DIR / "metrics.json", {}) or {}
    rows = metrics.get(unit) or []
    values = [r.get("auroc") for r in rows if isinstance(r, dict) and r.get("auroc") is not None]
    return sum(values) / len(values) if values else None


def render() -> None:
    status = state.status_snapshot()
    cv = status["cv"]
    nlp = status["nlp"]

    cv_ready = cv["image_level"]["available"]
    nlp_ready = nlp["available"]
    both_ready = cv_ready and nlp_ready
    session_ready = state.has_images() or state.has_note()

    header_right = C.status_pill(
        "All systems ready" if both_ready else ("Partial availability" if (cv_ready or nlp_ready) else "Models unavailable"),
        "green" if both_ready else ("amber" if (cv_ready or nlp_ready) else "red"),
    )
    C.page_header(
        "Clinical AI workspace",
        "Multimodal Dental Assistant",
        "A computer-vision model reads dental photographs, a BiomedBERT model reads clinical "
        "notes, and a transparent decision-level layer integrates their findings into one "
        "evidence summary.",
        right=header_right,
    )

    nlp_test = (nlp.get("metrics") or {}).get("test") or {}
    cv_auroc = _cv_macro("image_level")
    visit_auroc = _cv_macro("checkup_level")

    C.metric_row([
        {"label": "Vision model", "value": "Ready" if cv_ready else "Unavailable",
         "sub": (f"ResNet18 · 11 labels · macro AUROC {cv_auroc:.3f}" if cv_auroc else "Checkpoint not found"),
         "icon": "image", "tone": "green" if cv_ready else "red"},
        {"label": "Language model", "value": "Ready" if nlp_ready else "Unavailable",
         "sub": (f"BiomedBERT · micro F1 {nlp_test.get('micro_f1', 0):.3f}" if nlp_test
                 else "Checkpoint could not be prepared"),
         "icon": "note", "tone": "green" if nlp_ready else "amber"},
        {"label": "Fusion layer", "value": "Decision-level",
         "sub": "12 clinical families · no fused score",
         "icon": "link", "tone": "accent"},
        {"label": "Current session", "value": "In progress" if session_ready else "Empty",
         "sub": (f"{len(state.image_bytes())} image(s) · "
                 f"{'note saved' if state.has_note() else 'no note'}"),
         "icon": "spark", "tone": "teal" if session_ready else "amber"},
    ])

    if not nlp_ready:
        C.alert(
            "warn",
            "The BiomedBERT checkpoint is not available on this instance, so clinical-note "
            "predictions are disabled. The vision and fusion sections keep working. Retry the "
            "download from Technical Information, or regenerate the checkpoint locally with "
            "`python -m nlp.training --force`.",
            title="Language model unavailable",
        )
    if not cv_ready:
        C.alert(
            "danger",
            "The vision checkpoint could not be located. Restore artifacts/cv/ from the original "
            "project before running image analysis.",
            title="Vision model unavailable",
        )

    C.section("Workflow", "From uploaded photographs and a clinical note to a downloadable report")
    C.workflow_strip()

    C.section("What the system does", "Every output is produced by a real trained model")
    cols = st.columns(3)
    with cols[0]:
        st.markdown(C.card(
            "Visual analysis",
            "ResNet18 image-level and visit-level models score 11 orodental findings on colour "
            "photographs, with per-label validation thresholds, dataset-relative quality flags and "
            "Grad-CAM attention maps.<br><br>"
            f"<b>{len(cv.get('labels', []))} labels</b> · single image or up to "
            f"{config.CV_MAX_IMAGES} photographs per visit.",
            variant="mint",
        ), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(C.card(
            "Clinical language analysis",
            "BiomedBERT multi-label classifier over five clinical-note sections, with "
            "validation-tuned per-label thresholds. A clearly separated rule layer extracts "
            "symptoms, negations and FDI tooth numbers that the model's digit-stripping cleaner "
            "cannot see.",
            variant="",
        ), unsafe_allow_html=True)
    with cols[2]:
        st.markdown(C.card(
            "Evidence integration",
            "Thresholded findings are mapped to 12 explicit clinical families and classified as "
            "corroborated, image-only, note-only or discordant. Evidence is counted once per "
            "family; no combined confidence is invented.",
            variant="sand",
        ), unsafe_allow_html=True)

    C.section("Model evidence", "Held-out test performance from the original experiments")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="card-title">Vision model — image level</div>', unsafe_allow_html=True)
        metrics = read_json(config.CV_ARTIFACT_DIR / "metrics.json", {}) or {}
        rows = sorted(metrics.get("image_level") or [], key=lambda r: r.get("auroc", 0), reverse=True)
        if rows:
            C.dataframe(
                [{"Finding": r["label"], "AUROC": round(r["auroc"], 3),
                  "F1": round(r.get("f1", 0), 3), "Positive images": r.get("n_pos_images")}
                 for r in rows],
                height=420,
            )
            st.caption(
                f"Macro AUROC {cv_auroc:.3f} · visit-level macro AUROC "
                f"{visit_auroc:.3f}. Dental Caries is a weak label and is flagged in the "
                "analysis view."
            )
        else:
            st.caption("metrics.json not found.")
    with right:
        st.markdown('<div class="card-title">Language model — held-out test</div>', unsafe_allow_html=True)
        if nlp_test:
            per_label = nlp_test.get("per_label") or []
            C.dataframe(
                [{"Finding": r["label"], "F1": round(r.get("f1", 0), 3),
                  "AUROC": round(r["auroc"], 3) if r.get("auroc") is not None else None,
                  "Support": r.get("support")}
                 for r in sorted(per_label, key=lambda r: r.get("f1", 0), reverse=True)],
                height=390,
            )
            st.caption(
                f"Micro F1 {nlp_test.get('micro_f1', 0):.3f} · macro F1 "
                f"{nlp_test.get('macro_f1', 0):.3f} · subset accuracy "
                f"{nlp_test.get('subset_accuracy', 0):.3f}. Rare labels have unstable estimates."
            )
        else:
            st.markdown(
                "<div class='card-text'>The model has not been exported yet. Run "
                "<code>python -m nlp.training --force</code> from the project folder; metrics "
                "will appear here automatically after training.</div>",
                unsafe_allow_html=True,
            )

    if st.session_state.get("result"):
        result = st.session_state["result"]
        fusion = result.get("fusion") or {}
        C.section("Current analysis", "The latest integrated result in this session")
        st.markdown(
            f'<div class="card card-mint"><div class="card-title">'
            f'{C.esc(fusion.get("headline", ""))}</div>'
            f'<div class="card-text">Patient reference: '
            f'<b>{C.esc(result.get("patient_ref"))}</b> · analysis '
            f'<b>{C.esc(result.get("analysis_id"))}</b></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open final report", type="primary"):
            state.goto("Final Report")

    C.section("Start here", "Inputs are stored only in this browser session")
    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        if st.button("Start patient analysis", type="primary", width="stretch"):
            state.goto("Patient Input")
    with col_b:
        if st.button("Review technical details", width="stretch"):
            state.goto("Technical Information")
    with col_c:
        st.caption("Supported images: JPEG / PNG colour photographs, up to 8 per visit. "
                   "Radiographs are out of scope.")
