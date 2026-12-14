"""Final report page: structured summary with JSON, Markdown and PDF export."""
from __future__ import annotations

import hashlib

import streamlit as st

import config
from report.pdf_generator import build_pdf
from report.report_generator import (build_report, report_to_json, report_to_markdown,
                                     save_report_bundle)
from ui import components as C
from ui import state

STATUS_TONE = {
    "corroborated": "green",
    "image_only": "teal",
    "note_only": "amber",
    "discordant": "red",
}


def _artifacts(result: dict, report: dict) -> dict:
    json_text = report_to_json(report)
    markdown_text = report_to_markdown(report)
    key = hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    cached = st.session_state.get("_report_cache")
    if cached and cached.get("key") == key:
        return cached
    artifacts = {
        "key": key,
        "json": json_text.encode("utf-8"),
        "markdown": markdown_text.encode("utf-8"),
        "pdf": build_pdf(report),
        "stem": f"dental_report_{result.get('analysis_id', 'unknown')}".replace("/", "_"),
    }
    st.session_state["_report_cache"] = artifacts
    return artifacts


def _findings_table(rows: list[dict], kind: str) -> None:
    if not rows:
        C.alert("info", "No finding crossed its decision threshold, or this modality was not run.")
        return
    if kind == "cv":
        C.dataframe([{
            "Finding": r.get("label"),
            "Model score": r.get("score"),
            "Threshold": r.get("threshold"),
            "Reliability": (r.get("reliability") or "—").replace("_", " "),
            "Test AUROC": round(r["test_auroc"], 3) if r.get("test_auroc") is not None else None,
        } for r in rows])
    else:
        C.dataframe([{
            "Finding": r.get("label"),
            "Model score": r.get("score"),
            "Threshold": r.get("threshold"),
            "Reliability": (r.get("reliability") or "—").replace("_", " "),
            "Test F1": round(r["test_f1"], 3) if r.get("test_f1") is not None else None,
        } for r in rows])


def render() -> None:
    C.page_header(
        "Step 05 · Delivery",
        "Final Report",
        "A structured evidence summary with patient reference, modality outputs, integrated "
        "findings and limitations. Export as JSON, Markdown or a signed-layout PDF.",
        right=C.status_pill("Research summary", "teal"),
    )

    if not state.has_images() and not state.has_note():
        C.empty_state(
            "No analysis to report",
            "Add inputs and run the multimodal analysis before generating a report.",
            icon="report",
        )
        if st.button("Go to Patient Input", type="primary"):
            state.goto("Patient Input")
        return

    result = state.compose_result()
    if not result:
        C.alert("warn", "The report could not be built because no modality produced a result.")
        return
    report = build_report(result)
    meta = report["meta"]
    fusion = report["fusion"]
    artifacts = _artifacts(result, report)

    st.markdown(
        f'<div class="card card-mint"><div class="finding-head"><div>'
        f'<div class="eyebrow" style="margin-bottom:2px">Multimodal dental AI report</div>'
        f'<div class="card-title" style="font-size:1.25rem">Patient reference: '
        f'{C.esc(meta.get("patient_ref"))}</div>'
        f'<div class="card-text">Analysis {C.esc(meta.get("analysis_id"))} · generated '
        f'{C.esc(meta.get("created_utc"))} · {C.esc(meta.get("app"))} '
        f'{C.esc(meta.get("app_version"))}</div></div>'
        f'{C.status_pill(str(fusion.get("status", "")).replace("_", " "), C.status_tone(fusion.get("status")))}'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    C.disclaimer_box()

    C.section("Download", "Files are generated locally from the current session")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("Download PDF report", data=artifacts["pdf"],
                           file_name=f"{artifacts['stem']}.pdf", mime="application/pdf",
                           width="stretch", type="primary")
    with d2:
        st.download_button("Download JSON", data=artifacts["json"],
                           file_name=f"{artifacts['stem']}.json", mime="application/json",
                           width="stretch")
    with d3:
        st.download_button("Download Markdown", data=artifacts["markdown"],
                           file_name=f"{artifacts['stem']}.md", mime="text/markdown",
                           width="stretch")

    save_col, note_col = st.columns([1, 1.6])
    with save_col:
        if st.button("Save report bundle to disk", width="stretch"):
            bundle = save_report_bundle(result)
            st.session_state["report_bundle"] = bundle
            st.success("Saved JSON, Markdown and PDF in the project reports folder.")
    with note_col:
        bundle = st.session_state.get("report_bundle")
        if bundle:
            st.caption(f"Reports folder: `{config.REPORTS_DIR}`")
            for label, path in (("JSON", bundle["json_path"]), ("Markdown", bundle["markdown_path"]),
                               ("PDF", bundle["pdf_path"])):
                st.markdown(f"- {label}: `{path}`")
        else:
            st.caption("Downloads work without saving. Saving writes a copy into "
                       "`Multimodal_Dental_Assistant/reports/`.")

    C.section("1 · Input summary", "Exactly what was processed")
    inp = report["input_summary"]
    C.metric_row([
        {"label": "Photographs", "value": str(inp.get("n_images", 0)),
         "sub": inp.get("cv_unit") or "vision not run", "icon": "image", "tone": "teal"},
        {"label": "Note", "value": f"{inp.get('note_chars', 0)} chars",
         "sub": (inp.get("nlp_input_mode") or "language not run").replace("_", " "),
         "icon": "note", "tone": "teal"},
        {"label": "Integrated families", "value": str(fusion.get("counts", {}).get("integrated_families", 0)),
         "sub": f"{fusion.get('counts', {}).get('corroborated', 0)} corroborated", "icon": "link", "tone": "accent"},
        {"label": "Status", "value": str(fusion.get("status", "—")).replace("_", " ").title(),
         "sub": "evidence summary", "icon": "shield",
         "tone": "red" if fusion.get("status") == "review_required" else "green"},
    ])
    if inp.get("images"):
        with st.expander("Image provenance"):
            C.dataframe([{
                "#": (im.get("index") or 0) + 1,
                "Format": im.get("format"),
                "Pixels": f"{im.get('width')}×{im.get('height')}",
                "Size (KB)": round((im.get("file_size_bytes") or 0) / 1024, 1),
                "SHA-256": (im.get("sha256") or "")[:24] + "…",
            } for im in inp["images"]])

    C.section("2 · Visual findings", "Image model, held-out test performance included")
    _findings_table(report["visual_findings"], "cv")

    C.section("3 · Clinical findings", "BiomedBERT note model")
    _findings_table(report["clinical_findings"], "nlp")

    C.section("4 · Symptoms, tooth numbers and supporting rules",
              "Rule-based extractors, clearly separated from model output")
    symptoms = report["symptoms"]
    teeth = report["tooth_numbers"]
    mentions = report["rule_based_support"]["label_mentions"]
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Symptoms**", unsafe_allow_html=True)
        st.markdown(C.chip_list([s["symptom"] for s in symptoms]) if symptoms
                    else '<div class="card-text">None extracted.</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown("**FDI tooth numbers**", unsafe_allow_html=True)
        st.markdown(C.chip_list([f"Tooth {t['tooth']}" for t in teeth], "sand") if teeth
                    else '<div class="card-text">None extracted.</div>', unsafe_allow_html=True)
    if mentions:
        with st.expander(f"Keyword mentions ({len(mentions)})"):
            C.dataframe([{"Rule label": m["label_display"], "Matched text": m["matched_text"]}
                         for m in mentions])

    C.section("5 · Integrated findings", "Evidence counted once per clinical family")
    if report["integrated_findings"]:
        for item in report["integrated_findings"]:
            st.markdown(
                f'<div class="finding"><div class="finding-head"><div>'
                f'<div class="finding-name">{C.esc(item.get("finding"))}</div>'
                f'<div class="finding-meta">{C.esc(item.get("status_label"))}</div></div>'
                f'{C.status_pill(str(item.get("status", "")).replace("_", " "), STATUS_TONE.get(item.get("status"), "gray"))}'
                f'</div><div class="card-text" style="margin-top:8px">'
                f'{C.esc(item.get("explanation"))}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        C.alert("info", "No integrated findings were produced.")

    if report["possible_anomalies"]:
        C.section("6 · Possible anomalies", "Not a diagnosis — evidence pointers for professional review")
        for item in report["possible_anomalies"]:
            st.markdown(f"- **{item['finding']}** — {item['status']}. {item['basis']}")

    C.section("7 · Evidence and confidence policy", "No combined score is computed")
    conf = report["confidence_information"]
    st.markdown(
        f'<div class="card"><div class="kv">'
        f'<div class="k">Fusion method</div><div class="v">{C.esc(fusion.get("method"))}</div>'
        f'<div class="k">CV scores</div><div class="v">{C.esc(conf.get("cv_scores"))}</div>'
        f'<div class="k">NLP scores</div><div class="v">{C.esc(conf.get("nlp_scores"))}</div>'
        f'<div class="k">Combined score</div><div class="v">Not calculated — no paired validation data</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    C.section("8 · Limitations", "Inherited from both original experiments and the fusion design")
    for item in report["limitations"]:
        st.markdown(f"- {item}")

    with st.expander("Markdown report preview"):
        st.markdown(report_to_markdown(report))

    with st.expander("Structured JSON preview"):
        st.code(report_to_json(report)[:8000] + ("\n… (truncated)" if len(report_to_json(report)) > 8000 else ""),
                language="json")

    C.divider()
    nav_a, nav_b = st.columns([1, 1])
    with nav_a:
        if st.button("Back to multimodal analysis", width="stretch"):
            state.goto("Multimodal Analysis")
    with nav_b:
        if st.button("New patient", width="stretch"):
            state.goto("Patient Input")
