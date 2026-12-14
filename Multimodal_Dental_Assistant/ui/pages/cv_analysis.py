"""CV analysis page: real vision-model findings, quality checks and Grad-CAM."""
from __future__ import annotations

import streamlit as st

import config
from ui import components as C
from ui import state


def _image_strip(images: list[dict]) -> None:
    cols = st.columns(min(4, len(images)))
    for i, item in enumerate(images):
        with cols[i % len(cols)]:
            st.image(item["bytes"], width="stretch")
            st.caption(f"{item['name']} · {item.get('width', '?')}×{item.get('height', '?')}")


def _quality_block(result: dict) -> None:
    inputs = result.get("inputs") or []
    if not inputs:
        return
    for item in inputs:
        quality = item.get("quality") or {}
        scope = item.get("scope") or {}
        labels = quality.get("labels") or []
        tone = "green" if not labels else "amber"
        flags = C.chip_list(labels, "sand") if labels else C.chip_list(["No quality flags"], "")
        st.markdown(
            f'<div class="finding"><div class="finding-head"><div class="finding-name">'
            f'Photograph {int(item.get("index", 0)) + 1} · quality</div>'
            f'{C.status_pill(quality.get("status", "not evaluated"), tone)}</div>'
            f'<div class="finding-meta">{C.esc(item.get("format"))} · '
            f'{item.get("width")}×{item.get("height")} · '
            f'{(item.get("file_size_bytes") or 0) / 1024:.0f} KB · '
            f'SHA-256 {(item.get("sha256") or "")[:12]}…</div>{flags}</div>',
            unsafe_allow_html=True,
        )
        if scope.get("within_scope") is False:
            C.alert("danger", scope.get("message", "Out-of-scope image."), title="Input scope")
        elif scope.get("within_scope") is None:
            C.alert("warn", scope.get("message", "Input scope not assessed."), title="Input scope")


def _scores_table(scores: list[dict]) -> None:
    if not scores:
        return
    C.dataframe(
        [{
            "Finding": s.get("label"),
            "Model score": round(s.get("score", 0), 4),
            "Threshold": round(s.get("decision_threshold", 0), 4) if s.get("decision_threshold") is not None else None,
            "Above threshold": bool(s.get("above_threshold", s.get("score", 0) >= (s.get("decision_threshold") or 1))),
            "Reliability": (s.get("reliability") or "—").replace("_", " "),
        } for s in scores],
    )


def render() -> None:
    result = st.session_state.get("cv_result")
    C.page_header(
        "Step 02 · Vision",
        "CV Analysis",
        "A ResNet18 model trained on colour dental photographs. One image uses the image-level "
        "model; two to eight images use the visit-level model with mean+max pooling.",
        right=(C.status_pill(f"{len(state.image_bytes())} photograph(s)", "teal")
               if state.has_images() else C.status_pill("No images", "gray")),
    )

    if not state.has_images():
        C.empty_state(
            "No photographs in this session",
            "Add one to eight colour photographs on the Patient Input page, then run the vision model here.",
            icon="image",
        )
        if st.button("Go to Patient Input", type="primary"):
            state.goto("Patient Input")
        return

    _image_strip(st.session_state["images"])

    status = state.status_snapshot()
    cv_ready = status["cv"]["image_level"]["available"]
    C.section("Run vision model", "Preprocessing is identical to training: EXIF, letterbox 224×224, ImageNet normalisation")
    col_a, col_b = st.columns([1.2, 2])
    with col_a:
        run = st.button("Run vision analysis", type="primary", width="stretch",
                        disabled=not cv_ready)
    with col_b:
        st.caption("Grad-CAM is computed for the highest-scoring label. It highlights influential "
                   "regions, not a lesion segmentation.")
    if run:
        with st.spinner("Loading checkpoint and scoring the photographs…"):
            result = state.run_cv(force=True, explain=True)
        if result and result.get("status") == "ok":
            st.toast("Vision analysis complete.")
        st.rerun()

    if not result:
        C.alert("info", "Photographs are saved. Run the vision model to produce findings.",
                title="Ready to analyse")
        return

    if result.get("status") != "ok":
        error = (result.get("error") or {}).get("message") or "Unknown vision error."
        C.alert("danger", error, title="Vision analysis failed")
        _quality_block(result)
        return

    findings = result.get("findings") or []
    top = findings[0] if findings else None
    C.metric_row([
        {"label": "Prediction unit", "value": "Image" if result.get("unit") == "single image" else "Visit",
         "sub": result.get("unit") or "—", "icon": "image", "tone": "teal"},
        {"label": "Findings above threshold", "value": str(len(findings)),
         "sub": f"of {len(result.get('label_scores') or [])} labels", "icon": "check",
         "tone": "green" if findings else "amber"},
        {"label": "Top finding", "value": top.get("label") if top else "None",
         "sub": (f"score {top.get('score'):.3f}" if top else "no label crossed threshold"),
         "icon": "spark", "tone": "accent"},
        {"label": "Model", "value": "ResNet18",
         "sub": (result.get("model") or {}).get("backbone") or "—", "icon": "cpu", "tone": "teal"},
    ])

    scope = result.get("scope") or {}
    if scope.get("within_scope") is False:
        C.alert("danger", scope.get("message", "Out-of-scope image."), title="Out of scope")
    elif scope.get("within_scope") is True:
        C.alert("success", scope.get("message", "Within the verified training distribution."),
                title="Input scope verified")

    C.section("Detected findings", "Model score vs. validation-derived decision threshold")
    if findings:
        for f in findings:
            st.markdown(C.finding_card(f, "Image model score"), unsafe_allow_html=True)
    else:
        C.alert("info", "No label crossed its decision threshold. This does not mean the "
                        "photographs are disease-free; the models only report positive findings.",
                title="No positive findings")

    C.section("All label scores", "Uncalibrated model scores — not probabilities")
    scores = result.get("label_scores") or []
    if scores:
        C.score_chart(scores, key="cv_scores", height=380)
        with st.expander("Score table"):
            _scores_table(scores)

    explanation = result.get("explanation") or {}
    C.section("Explainability", "Grad-CAM on the ResNet18 final convolutional stage")
    if explanation.get("heatmap_png"):
        cam_col, txt_col = st.columns([1, 1.1])
        with cam_col:
            st.image(explanation["heatmap_png"], caption="Grad-CAM overlay", width="stretch")
        with txt_col:
            st.markdown(
                f'<div class="finding"><div class="finding-name">Target label: '
                f'{C.esc(explanation.get("target_label"))}</div>'
                f'<div class="finding-meta">{C.esc(explanation.get("method"))}</div>'
                f'<div class="card-text" style="margin-top:8px">'
                f'{C.esc(explanation.get("evidence_summary", ""))}</div></div>',
                unsafe_allow_html=True,
            )
            C.alert("warn", explanation.get("interpretation_note", ""), title="How to read this map")
            if explanation.get("image_index_in_visit") is not None:
                st.caption(f"Photograph index in visit: {explanation['image_index_in_visit']}")
    else:
        C.alert("info", "Grad-CAM was not produced for this result (no positive finding, or "
                        "explainability was disabled).")

    C.section("Image quality", "Dataset-relative flags compared with the training split")
    _quality_block(result)

    warnings = result.get("warnings") or []
    if warnings:
        for message in warnings:
            C.alert("warn", message)
    with st.expander("Model limitations"):
        for item in result.get("limitations") or []:
            st.markdown(f"- {item}")
        st.markdown(f"*{result.get('disclaimer', config.DISCLAIMER)}*")

    C.divider()
    nav_a, nav_b = st.columns([1, 1])
    with nav_a:
        if st.button("Back to inputs", width="stretch"):
            state.goto("Patient Input")
    with nav_b:
        if st.button("Continue to NLP analysis", type="primary", width="stretch"):
            state.goto("NLP Analysis")
