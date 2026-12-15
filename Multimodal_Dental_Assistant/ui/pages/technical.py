"""Technical information: models, datasets, formats, artifacts and system status."""
from __future__ import annotations

import json

import streamlit as st

import config
from multimodal.label_mapping import mapping_table
from ui import components as C
from ui import state
from utils.io import read_json, system_info


def _cv_label_table(unit: str) -> None:
    cfg_name = config.CV_IMAGE_CONFIG if unit == "image_level" else config.CV_VISIT_CONFIG
    cfg = read_json(config.CV_ARTIFACT_DIR / cfg_name, {}) or {}
    metrics = read_json(config.CV_ARTIFACT_DIR / "metrics.json", {}) or {}
    per_label = {r["label"]: r for r in (metrics.get(unit) or [])}
    rows = []
    for label in cfg.get("labels", []):
        info = (cfg.get("label_info") or {}).get(label, {})
        m = per_label.get(label, {})
        rows.append({
            "Label": label,
            "Decision threshold": round(info.get("threshold", 0), 3),
            "Reliability": (info.get("reliability") or "—").replace("_", " "),
            "Test AUROC": round(m.get("auroc", 0), 3) if m.get("auroc") is not None else None,
            "Test F1": round(m.get("f1", 0), 3) if m.get("f1") is not None else None,
            "Positive test cases": m.get("n_pos_images"),
        })
    C.dataframe(rows)


def _nlp_label_table(status: dict) -> None:
    cfg_labels = status.get("labels") or []
    thresholds = status.get("thresholds") or {}
    test = (status.get("metrics") or {}).get("test") or {}
    per_label = {r["label"]: r for r in (test.get("per_label") or [])}
    rows = []
    for label in cfg_labels:
        m = per_label.get(label, {})
        rows.append({
            "Label": label,
            "Decision threshold": round(thresholds.get(label, 0.5), 3),
            "Test F1": round(m.get("f1", 0), 3) if m.get("f1") is not None else None,
            "Test AUROC": round(m.get("auroc", 0), 3) if m.get("auroc") is not None else None,
            "Support": m.get("support"),
        })
    C.dataframe(rows)


def render() -> None:
    C.page_header(
        "System · Transparency",
        "Technical Information",
        "Architectures, datasets, thresholds, artifact integrity and runtime information. "
        "Everything shown here is read from the actual exported artifacts.",
        right=C.status_pill(f"v{config.APP_VERSION}", "teal"),
    )

    if st.button("Refresh model and artifact status"):
        state.refresh_status()
        st.rerun()

    status = state.status_snapshot()
    cv = status["cv"]
    nlp = status["nlp"]
    mm = status["multimodal"]

    tab_models, tab_data, tab_fusion, tab_runtime = st.tabs(
        ["Models", "Datasets & inputs", "Fusion mapping", "Runtime & artifacts"]
    )

    with tab_models:
        C.section("Vision model", "ResNet18, ImageNet-initialised, two prediction units")
        col_a, col_b = st.columns(2)
        for col, key, title in ((col_a, "image_level", "Image-level model"),
                                (col_b, "visit_level", "Visit-level model")):
            info = cv[key]
            with col:
                C.metric_row([
                    {"label": title, "value": "Ready" if info.get("available") else "Unavailable",
                     "sub": info.get("weights") or "—", "icon": "image",
                     "tone": "green" if info.get("available") else "red"},
                ])
                details = {
                    "Backbone": info.get("backbone") or "—",
                    "Weights size": f"{(info.get('weights_bytes') or 0) / 1e6:.1f} MB",
                    "SHA-256": (info.get("weights_sha256") or "—")[:20] + "…",
                    "Created": info.get("created_utc") or "—",
                }
                if key == "visit_level":
                    details["Pooling"] = info.get("pooling") or "—"
                    details["Max images"] = str(info.get("max_images_per_visit") or "—")
                st.markdown(C.kv_list(details), unsafe_allow_html=True)

        st.markdown("**Image-level thresholds and test performance**")
        _cv_label_table("image_level")
        st.markdown("**Visit-level thresholds and test performance**")
        _cv_label_table("checkup_level")
        st.caption("Decision thresholds maximise per-label F1 on the validation split. "
                   "Scores are uncalibrated model outputs, not probabilities.")

        C.section("Language model", "BiomedBERT multi-label classifier")
        if nlp.get("available"):
            training = nlp.get("training") or {}
            C.metric_row([
                {"label": "Architecture", "value": "BiomedBERT",
                 "sub": nlp.get("base_model", ""), "icon": "note", "tone": "green"},
                {"label": "Labels", "value": str(nlp.get("num_labels")),
                 "sub": "multi-label sigmoid", "icon": "check", "tone": "teal"},
                {"label": "Max tokens", "value": str(nlp.get("max_length")),
                 "sub": "WordPiece", "icon": "cpu", "tone": "teal"},
                {"label": "Best epoch", "value": str(training.get("best_epoch", "—")),
                 "sub": f"val macro F1 {training.get('best_val_macro_f1_at_0_5', 0):.3f}"
                        if training.get("best_val_macro_f1_at_0_5") is not None else "—",
                 "icon": "spark", "tone": "accent"},
            ])
            st.markdown(C.kv_list({
                "Weights": nlp.get("weights") or "—",
                "Weights size": f"{(nlp.get('weights_bytes') or 0) / 1e6:.1f} MB",
                "SHA-256": (nlp.get("weights_sha256") or "—")[:20] + "…",
                "Device at inference": nlp.get("device") or "not loaded yet",
                "Created": nlp.get("created_utc") or "—",
            }), unsafe_allow_html=True)
            st.markdown("**Per-label thresholds and test performance**")
            _nlp_label_table(nlp)
            test = (nlp.get("metrics") or {}).get("test") or {}
            if test:
                st.caption(
                    f"Micro F1 {test.get('micro_f1', 0):.3f} · macro F1 "
                    f"{test.get('macro_f1', 0):.3f} · subset accuracy "
                    f"{test.get('subset_accuracy', 0):.3f} · samples {test.get('n_samples')}"
                )
        else:
            C.alert("warn", nlp.get("reason") or "NLP model unavailable.",
                    title="Language model not available")
            st.code("python -m nlp.training --force", language="powershell")

        C.section("Multimodal layer", "Decision-level only")
        st.markdown(C.kv_list({
            "Fusion method": mm.get("fusion_method"),
            "Combined confidence": "Not calculated (Boolean: no paired validation data)",
            "CV available": "Yes" if mm.get("cv_available") else "No",
            "NLP available": "Yes" if mm.get("nlp_available") else "No",
            "Clinical families": str(len(mapping_table())),
        }), unsafe_allow_html=True)

    with tab_data:
        C.section("Vision dataset", "Casangels Oro-dental Dataset (COde)")
        image_cfg = read_json(config.CV_ARTIFACT_DIR / config.CV_IMAGE_CONFIG, {}) or {}
        dataset = image_cfg.get("dataset") or {}
        st.markdown(C.kv_list({
            "Dataset": dataset.get("name", "COde"),
            "DOI": dataset.get("doi", "—"),
            "Checkups": str(dataset.get("n_checkups", "—")),
            "Patients": str(dataset.get("n_patients", "—")),
            "Unique photographs": str((dataset.get("photograph_duplicates") or {}).get("unique_images", "—")),
            "Label source": dataset.get("label_provenance", "—"),
            "License": (dataset.get("license_note") or "CC BY 4.0")[:220] + "…",
        }), unsafe_allow_html=True)

        C.section("Language dataset", "COde clinical notes, complete_dataset.csv")
        nlp_ds = nlp.get("dataset") or {}
        st.markdown(C.kv_list({
            "Dataset": nlp_ds.get("name", "COde clinical notes"),
            "Raw rows": str(nlp_ds.get("n_raw_rows", "—")),
            "Rows with labels": str(nlp_ds.get("n_labelled_rows", "—")),
            "Rows used": str(nlp_ds.get("n_used_rows", "—")),
            "Note groups (proxy patients)": str(nlp_ds.get("n_patients_proxy", "—")),
            "Label source": nlp_ds.get("label_source", "—"),
        }), unsafe_allow_html=True)
        if nlp.get("metrics", {}).get("split_sizes"):
            st.caption("Split sizes: " + json.dumps(nlp["metrics"]["split_sizes"]))

        C.section("Supported inputs", "Verified against the training contract")
        st.markdown(C.kv_list({
            "Image formats": "JPEG, PNG (colour photographs)",
            "Maximum images per visit": str(config.CV_MAX_IMAGES),
            "Maximum file size": f"{config.CV_MAX_UPLOAD_MB} MB",
            "Minimum side": "64 px",
            "Preprocessing": "EXIF orient → RGB → downscale to 256 px → letterbox 224×224 → ImageNet normalisation",
            "Radiographs": "Out of scope: greyscale-like images are blocked (chroma p95 < 6.0)",
            "Clinical note": "free text or five structured sections; max 512 WordPiece tokens",
            "Output formats": "PDF, JSON, Markdown",
        }), unsafe_allow_html=True)

        C.section("Training commands", "Only needed to reproduce the experiments")
        st.code(
            "python -m cv.training --verify\n"
            "python -m nlp.training --force\n"
            "python -m nlp.training --smoke   # tiny pipeline check, separate folder",
            language="powershell",
        )
        st.caption("CV retraining reproduces the original notebook on Colab/Kaggle; it is not "
                   "performed locally because the image archive is not present and the delivered "
                   "checkpoints are already evaluated on the held-out split.")

    with tab_fusion:
        C.section("Label-family mapping", "The only place the two label vocabularies meet")
        rows = []
        for family in mapping_table():
            rows.append({
                "Clinical family": family["display"],
                "CV labels": ", ".join(family["cv_labels"]) or "—",
                "NLP labels": ", ".join(family["nlp_labels"]) or "—",
            })
        C.dataframe(rows)
        st.caption("Family-level matches are not subtype diagnoses. Broad NLP labels such as "
                   "periodontal and malocclusion are explicitly marked as family-level corroboration.")
        with st.expander("Mapping rationale for every family"):
            for family in mapping_table():
                st.markdown(f"**{family['display']}** — {family['rationale']}")

        C.section("Evidence status vocabulary", "")
        st.markdown(
            "- **Corroborated** — at least one positive finding in the family from each modality.\n"
            "- **Image only** — only the vision model crossed threshold; the note's silence is not a negative.\n"
            "- **Note only** — only the language model crossed threshold.\n"
            "- **Discordant** — positive evidence plus a documented contradiction (explicit negation "
            "or mutually exclusive CV subtypes).\n\n"
            "No numeric multimodal confidence is computed; the per-modality scores are preserved "
            "and never added or averaged."
        )

    with tab_runtime:
        C.section("Processing status", "Timings from the latest analysis in this session")
        result = st.session_state.get("result")
        if result:
            processing = result.get("processing") or {}
            st.markdown(C.kv_list({
                "Analysis ID": result.get("analysis_id"),
                "CV unit": processing.get("cv_unit") or "not run",
                "CV seconds": str(processing.get("cv_seconds", "—")),
                "NLP seconds": str(processing.get("nlp_seconds", "—")),
                "Fusion seconds": str(processing.get("fusion_seconds", "—")),
                "Total seconds": str(processing.get("total_seconds", "—")),
            }), unsafe_allow_html=True)
        else:
            st.caption("No analysis has been run in this session.")

        C.section("Runtime", "Read from the current Python environment")
        info = system_info()
        st.markdown(C.kv_list({
            "Python": info.get("python", "—"),
            "Platform": info.get("platform", "—"),
            "Processor": info.get("processor", "—"),
            "PyTorch": str(info.get("torch")),
            "CUDA available": str(info.get("cuda_available")),
            "GPU": str(info.get("cuda_device")),
            "Transformers": str(info.get("transformers")),
            "Streamlit": str(info.get("streamlit")),
            "ReportLab": str(info.get("reportlab")),
            "Pillow": str(info.get("PIL")),
            "RAM": f"{info.get('ram_gb', '—')} GB",
        }), unsafe_allow_html=True)

        C.section("Artifacts and paths", "Resolved from the project directory")
        st.markdown(C.kv_list({
            "Project root": str(config.PROJECT_ROOT),
            "CV artifacts": str(config.CV_ARTIFACT_DIR),
            "NLP artifacts": str(config.NLP_ARTIFACT_DIR),
            "Reports": str(config.REPORTS_DIR),
            "Hugging Face cache": str(config.CACHE_DIR / "huggingface"),
            "Image weights SHA-256": (cv["image_level"].get("weights_sha256") or "—")[:32] + "…",
            "Visit weights SHA-256": (cv["visit_level"].get("weights_sha256") or "—")[:32] + "…",
            "NLP weights SHA-256": (nlp.get("weights_sha256") or "—")[:32] + "…",
        }), unsafe_allow_html=True)

        C.section("Model weights", "How the checkpoints reached this instance")
        weights = state.weights_report()
        w_status = (weights.get("status") or "not checked").capitalize()
        st.markdown(C.kv_list({
            "Bootstrap status": w_status,
            "Source": weights.get("source") or "—",
            "Size": f"{(weights.get('bytes') or 0) / 1e6:.1f} MB" if weights.get("bytes") else "—",
            "Integrity": ("SHA-256 matches the published release asset"
                          if weights.get("verified")
                          else "local checkpoint · hash recorded, not the published asset"),
            "Download URL": config.NLP_WEIGHTS_URL,
            "Published as": (f"{len(config.NLP_WEIGHTS_PARTS)} release assets, "
                             f"verified individually and as a whole"
                             if not config.NLP_WEIGHTS_OVERRIDE_URL
                             else "single file (override)"),
        }), unsafe_allow_html=True)
        if weights.get("status") == "unavailable":
            C.alert("warn", weights.get("detail") or "The checkpoint could not be fetched.",
                    title="Language-model weights unavailable")
            if st.button("Retry weight download"):
                state.retry_weights()
                st.rerun()

        C.section("Known limitations", "Documented, not hidden")
        for item in [
            "CV labels are checkup-level keywords inherited by photographs, not lesion annotations.",
            "Dental Caries has weak image performance (AUROC ≈ 0.66) and is flagged as weak.",
            "The CV model supports colour photographs only; radiographs are blocked.",
            "NLP labels are regex-derived from diagnosis text, not clinician annotations.",
            "No true patient identifier exists in the NLP dataset; grouping uses note text.",
            "NLP rare labels (impaction, residual root, developmental anomaly) have very small test support.",
            "There is no paired image-note dataset, so fusion logic is unvalidated against adjudication.",
            "No external validation, calibration or prospective clinical study has been performed.",
            "This system is an educational research prototype and not a medical device.",
        ]:
            st.markdown(f"- {item}")
