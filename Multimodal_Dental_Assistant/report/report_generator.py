"""Structured report construction and JSON/Markdown export."""
from __future__ import annotations

import json
from pathlib import Path

import config
from utils.io import utc_now

STATUS_LABELS = {
    "corroborated": "Supported by both modalities",
    "image_only": "Image evidence only",
    "note_only": "Clinical note evidence only",
    "discordant": "Discordant evidence — review required",
}


def _score(x):
    return None if x is None else round(float(x), 4)


def build_report(result: dict) -> dict:
    cv = result.get("cv") or {}
    nlp = result.get("nlp") or {}
    fusion = result.get("fusion") or {}
    supporting = (nlp.get("supporting") or {})

    visual = []
    for f in cv.get("findings", []):
        visual.append({
            "label": f.get("label"),
            "score": _score(f.get("score")),
            "threshold": _score(f.get("decision_threshold")),
            "reliability": f.get("reliability"),
            "evidence": "image model",
            "test_auroc": (f.get("model_performance") or {}).get("test_auroc"),
        })

    clinical = []
    for f in nlp.get("findings", []):
        clinical.append({
            "label": f.get("label_display") or f.get("label"),
            "label_key": f.get("label"),
            "score": _score(f.get("score")),
            "threshold": _score(f.get("decision_threshold")),
            "reliability": f.get("reliability"),
            "evidence": "BiomedBERT note model",
            "test_f1": (f.get("model_performance") or {}).get("test_f1"),
        })

    integrated = []
    for fam in fusion.get("integrated_findings", []):
        integrated.append({
            "family": fam.get("family"),
            "finding": fam.get("family_display"),
            "status": fam.get("status"),
            "status_label": STATUS_LABELS.get(fam.get("status"), fam.get("status")),
            "image_evidence": [
                {"label": i.get("label"), "score": i.get("score"), "threshold": i.get("threshold")}
                for i in fam.get("image_findings", [])
            ],
            "note_evidence": [
                {"label": i.get("label_display"), "score": i.get("score"), "threshold": i.get("threshold")}
                for i in fam.get("note_findings", [])
            ],
            "explanation": fam.get("explanation"),
            "mapping_rationale": fam.get("mapping_rationale"),
        })

    # Keep Grad-CAM metadata in the exported report but never the binary image
    # payload: it would bloat the JSON and duplicate the downloaded PNG.
    cv_explanation = None
    raw_explanation = cv.get("explanation")
    if raw_explanation:
        cv_explanation = {
            k: v for k, v in raw_explanation.items()
            if k not in ("heatmap_png", "heatmap_overlay_png_base64")
        }
        cv_explanation["heatmap_available"] = bool(
            raw_explanation.get("heatmap_png") or raw_explanation.get("heatmap_overlay_png_base64")
        )

    report = {
        "meta": {
            "title": "Multimodal Dental AI Report",
            "app": config.APP_NAME,
            "subtitle": config.APP_SUBTITLE,
            "app_version": config.APP_VERSION,
            "analysis_id": result.get("analysis_id"),
            "patient_ref": result.get("patient_ref", "Not provided"),
            "created_utc": result.get("created_utc") or utc_now(),
            "status": result.get("status"),
            "disclaimer": config.DISCLAIMER,
            "report_type": "AI-assisted structured finding summary — not a diagnosis",
        },
        "input_summary": {
            "n_images": result.get("inputs", {}).get("n_images", 0),
            "images": result.get("inputs", {}).get("image_metadata", []),
            "note_chars": result.get("inputs", {}).get("note_chars", 0),
            "note_present": bool(result.get("inputs", {}).get("note_chars", 0)),
            "nlp_input_mode": result.get("inputs", {}).get("input_mode"),
            "structured_sections": result.get("inputs", {}).get("structured_sections_used", []),
            "cv_unit": cv.get("unit"),
        },
        "visual_findings": visual,
        "clinical_findings": clinical,
        "symptoms": supporting.get("symptoms", []),
        "negated_symptoms": supporting.get("negated_symptoms", []),
        "tooth_numbers": supporting.get("tooth_numbers", []),
        "rule_based_support": {
            "label_mentions": supporting.get("label_mentions", []),
            "negated_label_mentions": supporting.get("negated_label_mentions", []),
            "note": supporting.get("note"),
        },
        "integrated_findings": integrated,
        "shared_findings": [f.get("family_display") for f in fusion.get("shared_findings", [])],
        "image_only_findings": [f.get("family_display") for f in fusion.get("image_only_findings", [])],
        "note_only_findings": [f.get("family_display") for f in fusion.get("note_only_findings", [])],
        "discordant_findings": [f.get("family_display") for f in fusion.get("discordant_findings", [])],
        "possible_anomalies": [
            {
                "finding": fam.get("family_display"),
                "status": STATUS_LABELS.get(fam.get("status"), fam.get("status")),
                "basis": fam.get("explanation"),
            }
            for fam in fusion.get("integrated_findings", [])
            if fam.get("status") != "discordant"
        ],
        "fusion": {
            "status": fusion.get("status"),
            "headline": fusion.get("headline"),
            "method": fusion.get("fusion_method"),
            "confidence_policy": fusion.get("confidence_policy"),
            "explanation": fusion.get("explanation", []),
            "conflicts": fusion.get("conflicts", []),
            "counts": fusion.get("counts", {}),
        },
        "cv_results": {
            "status": cv.get("status"),
            "unit": cv.get("unit"),
            "model": cv.get("model", {}),
            "all_label_scores": cv.get("label_scores", []),
            "explanation": cv_explanation,
            "quality": cv.get("quality"),
            "scope": cv.get("scope"),
            "warnings": cv.get("warnings", []),
        },
        "nlp_results": {
            "status": nlp.get("status"),
            "model_text": nlp.get("model_text"),
            "all_label_scores": nlp.get("label_scores", []),
            "top_labels": nlp.get("top_labels", []),
            "warnings": nlp.get("warnings", []),
        },
        "confidence_information": {
            "policy": fusion.get("confidence_policy"),
            "cv_scores": "Uncalibrated model scores, not probabilities.",
            "nlp_scores": "Sigmoid model outputs with validation-tuned thresholds, not calibrated probabilities.",
            "combined_score": None,
        },
        "limitations": list(dict.fromkeys(
            (cv.get("limitations") or []) + (nlp.get("limitations") or []) + (fusion.get("limitations") or [])
        )),
        "disclaimer": config.DISCLAIMER,
        "provenance": {
            "cv_module": cv.get("module_version"),
            "nlp_module": nlp.get("module_version"),
            "fusion_module": fusion.get("module"),
            "processing": result.get("processing", {}),
        },
    }
    return report


def report_to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=str)


def report_to_markdown(report: dict) -> str:
    meta = report["meta"]
    lines = [
        f"# {meta['title']}",
        "",
        f"**Patient reference:** {meta['patient_ref']}  ",
        f"**Analysis ID:** {meta['analysis_id']}  ",
        f"**Generated:** {meta['created_utc']}  ",
        f"**System:** {meta['app']} {meta['app_version']}  ",
        "",
        f"> {meta['disclaimer']}",
        "",
        "## 1. Input summary",
        f"- Images supplied: {report['input_summary']['n_images']}",
        f"- CV unit: {report['input_summary']['cv_unit'] or 'not run'}",
        f"- Clinical note characters: {report['input_summary']['note_chars']}",
        f"- NLP input mode: {report['input_summary']['nlp_input_mode'] or 'not run'}",
        "",
        "## 2. Visual findings (image model)",
    ]
    if report["visual_findings"]:
        for f in report["visual_findings"]:
            lines.append(f"- **{f['label']}** — score {f['score']} (threshold {f['threshold']}, reliability {f['reliability']})")
    else:
        lines.append("- No visual finding crossed its decision threshold, or no usable image was supplied.")
    lines += ["", "## 3. Clinical findings (BiomedBERT)"]
    if report["clinical_findings"]:
        for f in report["clinical_findings"]:
            lines.append(f"- **{f['label']}** — score {f['score']} (threshold {f['threshold']}, reliability {f['reliability']})")
    else:
        lines.append("- No clinical label crossed its decision threshold, or no note was supplied.")
    lines += ["", "## 4. Supporting rule-based information"]
    if report["symptoms"]:
        lines.append("- Symptoms: " + ", ".join(s["symptom"] for s in report["symptoms"]))
    if report["tooth_numbers"]:
        lines.append("- Tooth numbers (FDI): " + ", ".join(str(t["tooth"]) for t in report["tooth_numbers"]))
    if report["rule_based_support"]["label_mentions"]:
        lines.append("- Keyword mentions: " + ", ".join(
            m["label_display"] for m in report["rule_based_support"]["label_mentions"]))
    if not (report["symptoms"] or report["tooth_numbers"] or report["rule_based_support"]["label_mentions"]):
        lines.append("- No supporting rule-based information extracted.")
    lines += ["", "## 5. Integrated multimodal findings"]
    if report["integrated_findings"]:
        for f in report["integrated_findings"]:
            lines.append(f"- **{f['finding']}** — {f['status_label']}")
            lines.append(f"  - {f['explanation']}")
    else:
        lines.append("- No integrated findings.")
    lines += ["", "## 6. Fusion explanation"]
    for item in report["fusion"]["explanation"]:
        lines.append(f"- {item}")
    lines += ["", "## 7. Limitations"]
    for item in report["limitations"]:
        lines.append(f"- {item}")
    lines += ["", "---", meta["disclaimer"], ""]
    return "\n".join(lines)


def save_report_bundle(result: dict, out_dir: str | Path = config.REPORTS_DIR) -> dict:
    """Write JSON + Markdown next to the report (PDF is generated separately)."""
    from .pdf_generator import build_pdf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = build_report(result)
    stem = f"dental_report_{result.get('analysis_id', 'unknown')}".replace("/", "_")
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    pdf_path = out / f"{stem}.pdf"
    json_path.write_text(report_to_json(report), encoding="utf-8")
    md_path.write_text(report_to_markdown(report), encoding="utf-8")
    pdf_path.write_bytes(build_pdf(report))
    return {
        "report": report,
        "json_path": str(json_path),
        "markdown_path": str(md_path),
        "pdf_path": str(pdf_path),
    }
