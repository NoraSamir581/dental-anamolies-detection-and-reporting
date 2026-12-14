"""Patient input: patient reference, photographs and clinical note."""
from __future__ import annotations

import io

import streamlit as st
from PIL import Image, ImageOps

import config
from cv import preprocessing as cvp
from nlp.preprocessing import INPUT_COLS, SECTION_LABELS
from ui import components as C
from ui import state

MAX_REF = 64


def _text_input(key: str, default: str, label: str, **kwargs) -> str:
    if key not in st.session_state:
        st.session_state[key] = default
    return st.text_input(key=key, label=label, **kwargs)


def _textarea(key: str, default: str, label: str, **kwargs) -> str:
    if key not in st.session_state:
        st.session_state[key] = default
    return st.text_area(key=key, label=label, **kwargs)


def _validate_uploads(uploads) -> tuple[list[dict], list[str]]:
    items: list[dict] = []
    errors: list[str] = []
    if len(uploads) > config.CV_MAX_IMAGES:
        errors.append(f"At most {config.CV_MAX_IMAGES} photographs can be analysed in one visit.")
    for up in uploads:
        data = up.getvalue()
        quick = cvp.validate_upload(up.name, len(data))
        if quick:
            errors.append(f"{up.name}: {' '.join(quick)}")
            continue
        try:
            _img, info = cvp.load_bytes(data)
        except cvp.ImageRejected as exc:
            errors.append(f"{up.name}: rejected ({exc}).")
            continue
        items.append({
            "name": up.name,
            "bytes": data,
            "size": len(data),
            "sha256": info["sha256"],
            "format": info["format"],
            "width": info["original_width"],
            "height": info["original_height"],
        })
    return items, errors


def _preview(items: list[dict]) -> None:
    if not items:
        return
    cols = st.columns(min(4, len(items)))
    for i, item in enumerate(items):
        with cols[i % len(cols)]:
            try:
                img = Image.open(io.BytesIO(item["bytes"]))
                img = ImageOps.exif_transpose(img).convert("RGB")
                st.image(img, width="stretch")
                width, height = img.size
                fmt = item.get("format") or img.format or "?"
            except Exception:
                st.markdown('<div class="note-box note-danger">Preview unavailable.</div>',
                            unsafe_allow_html=True)
                continue
            st.caption(
                f"**{item['name']}** · {width}×{height} · {fmt} · "
                f"{item.get('size', 0) / 1024:.0f} KB"
            )


def render() -> None:
    C.page_header(
        "Step 01 · Inputs",
        "Patient Input",
        "Provide a local reference, one to eight colour dental photographs and/or a clinical "
        "note. Nothing is uploaded to a server: processing happens in this local session.",
        right=C.status_pill("Local processing", "teal"),
    )
    C.disclaimer_box()

    gen = st.session_state.get("input_generation", 0)
    if "input_generation" not in st.session_state:
        st.session_state["input_generation"] = gen
    status = state.status_snapshot()
    cv_ready = status["cv"]["image_level"]["available"]
    nlp_ready = status["nlp"]["available"]

    col_left, col_right = st.columns([1.05, 1], gap="large")

    with col_left:
        C.section("Patient reference", "Local identifier only — no name or hospital ID required")
        patient_ref = _text_input(
            f"patient_ref_{gen}", st.session_state.get("patient_ref", ""),
            label="Patient reference",
            placeholder="e.g. DEMO-001 (optional)",
            max_chars=MAX_REF,
            label_visibility="collapsed",
        )

        C.section("Dental photographs", f"JPEG or PNG · max {config.CV_MAX_IMAGES} images · max 20 MB each")
        uploads = st.file_uploader(
            "Upload dental photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key=f"uploads_{gen}",
            label_visibility="collapsed",
            help="Colour intra-oral or extra-oral photographs only. Radiographs are outside the "
                 "verified training distribution and are blocked by the model.",
        )
        if uploads:
            _preview([{"name": u.name, "bytes": u.getvalue(), "size": len(u.getvalue()),
                       "format": u.name.rsplit(".", 1)[-1].upper()} for u in uploads])
        elif st.session_state.get("images"):
            _preview(st.session_state["images"])
            st.caption("Showing the photographs saved in this session.")
        else:
            st.markdown(
                '<div class="note-box note-info">Drop colour photographs here, or use the file '
                'picker. One photograph uses the image-level model; two or more use the '
                'visit-level model.</div>',
                unsafe_allow_html=True,
            )

        if not cv_ready:
            C.alert("danger", "The vision checkpoint is unavailable; image analysis is disabled.",
                    title="Vision model missing")

    with col_right:
        C.section("Clinical note", "Five clinical sections or a single free-text note")
        mode = st.radio(
            "Note format",
            ["Free-text note", "Structured sections"],
            horizontal=True,
            key=f"mode_{gen}",
            index=0 if st.session_state.get("note_mode", "Free-text note") == "Free-text note" else 1,
        )

        structured: dict[str, str] = {}
        if mode == "Free-text note":
            note = _textarea(
                f"note_{gen}",
                st.session_state.get("note", ""),
                label="Clinical note",
                placeholder=(
                    "Example: The patient reports pain in the lower right molar for two weeks. "
                    "Clinical examination shows deep caries on tooth 46, gingival bleeding and "
                    "calculus. No swelling. Radiograph shows no periapical pathology."
                ),
                height=322,
                label_visibility="collapsed",
            )
        else:
            note = ""
            for col in INPUT_COLS:
                structured[col] = _textarea(
                    f"si_{col}_{gen}", (st.session_state.get("structured") or {}).get(col, ""),
                    label=SECTION_LABELS[col],
                    placeholder=SECTION_LABELS[col],
                    height=68 if col != "present_illness" else 100,
                )

        if not nlp_ready:
            C.alert("warn", "The BiomedBERT model is not exported yet; note analysis is disabled "
                             "until training finishes.", title="Language model pending")

    structured_payload = None
    if mode == "Structured sections" and any(str(v or "").strip() for v in structured.values()):
        structured_payload = structured

    C.divider()
    C.section("Validation", "Inputs are checked before any model runs")
    errors: list[str] = []
    warnings: list[str] = []
    prepared: list[dict] = []
    if uploads:
        prepared, upload_errors = _validate_uploads(uploads)
        errors.extend(upload_errors)
    elif st.session_state.get("images"):
        prepared = st.session_state["images"]

    if not prepared and not note.strip() and not structured_payload:
        warnings.append("Supply at least one photograph or a clinical note to run an analysis.")
    if patient_ref and len(patient_ref.strip()) > MAX_REF:
        errors.append(f"The patient reference must be {MAX_REF} characters or fewer.")
    if note.strip() and len(note.strip()) < 20:
        warnings.append("The clinical note is very short; the language model has little context.")
    if prepared and len(prepared) == 1:
        warnings.append("Single photograph: the image-level model will be used. Add more photographs "
                        "to use the visit-level model.")

    if errors:
        for message in errors:
            C.alert("danger", message)
    if warnings:
        for message in warnings:
            C.alert("warn", message)
    if not errors and not warnings and (prepared or note.strip() or structured_payload):
        C.alert("success", "Inputs look valid and are ready for analysis.", title="Validation passed")

    snapshot = {
        "ref": patient_ref.strip(),
        "note": note,
        "mode": mode,
        "structured": structured if mode == "Structured sections" else {},
        "files": [(u.name, u.size) for u in uploads],
    }
    dirty = st.session_state.get("saved_snapshot") != snapshot

    C.section("Run analysis", "Saving new inputs clears earlier results in this session")
    b1, b2, b3 = st.columns([1.4, 1, 0.8])
    with b1:
        run_clicked = st.button(
            "Save & run full analysis",
            type="primary",
            width="stretch",
            disabled=bool(errors) or not (prepared or note.strip() or structured_payload),
        )
    with b2:
        save_clicked = st.button("Save inputs only", width="stretch", disabled=bool(errors))
    with b3:
        clear_clicked = st.button("Clear", width="stretch")

    if dirty and not run_clicked and not save_clicked:
        st.caption("Unsaved changes: edit values take effect after saving or running.")

    if clear_clicked:
        state.clear_patient()
        st.session_state["input_generation"] = gen + 1
        st.session_state["saved_snapshot"] = None
        st.rerun()

    if save_clicked or run_clicked:
        if errors:
            st.error("Fix the validation errors before saving.")
        else:
            changed = state.save_inputs(patient_ref, prepared, note, mode, structured_payload)
            st.session_state["saved_snapshot"] = snapshot
            st.session_state["report_bundle"] = None
            st.success("Inputs saved." + (" Earlier results were cleared." if changed else ""))
            if run_clicked:
                with st.spinner("Running vision and language models, then integrating findings…"):
                    try:
                        state.compose_result()
                    except Exception as exc:  # keep the UI alive and show the real error
                        st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
                        st.stop()
                if st.session_state.get("result"):
                    st.toast("Analysis complete.")
                    state.goto("CV Analysis")

    if st.session_state.get("result"):
        result = st.session_state["result"]
        C.section("Session summary", "Latest processed inputs")
        C.metric_row([
            {"label": "Analysis ID", "value": result.get("analysis_id", "—"), "sub": "Session reference",
             "icon": "report", "tone": "teal"},
            {"label": "Photographs", "value": str(result.get("inputs", {}).get("n_images", 0)),
             "sub": (result.get("processing", {}).get("cv_unit") or "not run"),
             "icon": "image", "tone": "accent"},
            {"label": "Note", "value": f"{result.get('inputs', {}).get('note_chars', 0)} chars",
             "sub": (result.get("inputs", {}).get("input_mode") or "not run").replace("_", " "),
             "icon": "note", "tone": "teal"},
            {"label": "Integrated", "value": str((result.get("fusion") or {}).get("counts", {}).get("integrated_families", 0)),
             "sub": "clinical families", "icon": "link", "tone": "green"},
        ])
        if st.button("Continue to CV analysis", type="primary"):
            state.goto("CV Analysis")
