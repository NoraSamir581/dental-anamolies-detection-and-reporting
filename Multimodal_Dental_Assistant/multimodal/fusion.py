"""Decision-level multimodal fusion.

Why decision-level?
--------------------
No paired (image, note) training table exists, so a joint feature-level model cannot be
trained or validated. The two independent models are combined through an explicit label-
family map, preserving every original score and never inventing a fused probability.

Status vocabulary
-----------------
- ``corroborated`` : at least one positive finding from each modality in the same family.
- ``image_only``   : only the image model produced a positive finding in that family.
- ``note_only``    : only the note model produced a positive finding in that family.
- ``discordant``   : the family has positive evidence plus a documented contradiction
                     (explicit negation in the note, or mutually exclusive CV subtypes).

A missing positive label is NOT treated as a negative finding: multi-label models do not
output "healthy", and the datasets contain no negative annotations.
"""
from __future__ import annotations

from typing import Optional

from .label_mapping import (CV_LABEL_TO_FAMILY, FAMILIES, FAMILY_BY_KEY, NLP_LABEL_DISPLAY,
                            NLP_LABEL_TO_FAMILY)


def _cv_item(finding: dict) -> dict:
    key = finding.get("label_key") or ""
    return {
        "modality": "cv",
        "label": finding.get("label"),
        "label_key": key,
        "label_display": finding.get("label"),
        "score": finding.get("score"),
        "score_type": finding.get("score_type"),
        "threshold": finding.get("decision_threshold"),
        "reliability": finding.get("reliability"),
        "family": CV_LABEL_TO_FAMILY.get(key),
        "source": "image",
        "model_performance": finding.get("model_performance", {}),
    }


def _nlp_item(finding: dict) -> dict:
    label = finding.get("label") or ""
    return {
        "modality": "nlp",
        "label": label,
        "label_key": label,
        "label_display": NLP_LABEL_DISPLAY.get(label, finding.get("label_display", label)),
        "score": finding.get("score"),
        "score_type": finding.get("score_type"),
        "threshold": finding.get("decision_threshold"),
        "reliability": finding.get("reliability"),
        "family": NLP_LABEL_TO_FAMILY.get(label),
        "source": "clinical_note",
        "model_performance": finding.get("model_performance", {}),
    }


def _modality_state(result: Optional[dict], kind: str) -> dict:
    if not result:
        return {"present": False, "available": False, "reason": f"No {kind} result was supplied."}
    status = result.get("status")
    available = bool(status == "ok" and result.get("usable_for_fusion", True) is not False)
    reason = None
    if not available:
        err = result.get("error") or {}
        scope = result.get("scope") or {}
        reason = (err.get("message") or scope.get("message")
                  or "; ".join(result.get("warnings", [])) or f"{kind} unavailable.")
    return {
        "present": True,
        "available": available,
        "status": status,
        "reason": reason,
        "unit": result.get("unit"),
        "n_findings": len(result.get("findings", [])),
        "n_scores": len(result.get("label_scores", [])),
    }


def _explicit_negations(nlp: Optional[dict]) -> list[dict]:
    if not nlp:
        return []
    support = nlp.get("supporting") or {}
    out = []
    for item in support.get("negated_label_mentions", []):
        label = item.get("label")
        family = NLP_LABEL_TO_FAMILY.get(label)
        if family:
            out.append({"label": label, "family": family, "matched_text": item.get("matched_text", "")})
    return out


def _fmt_score(item: dict) -> str:
    score = item.get("score")
    threshold = item.get("threshold")
    score_txt = "n/a" if score is None else f"{float(score):.3f}"
    thr_txt = "n/a" if threshold is None else f"{float(threshold):.3f}"
    return f"{item['label']} ({score_txt} ≥ {thr_txt})"


def _family_explanation(family_key: str, cv_items: list[dict], nlp_items: list[dict],
                        status: str, conflicts: list[dict]) -> str:
    fam = FAMILY_BY_KEY[family_key]
    if status == "corroborated":
        cv_txt = ", ".join(_fmt_score(i) for i in cv_items)
        nlp_txt = ", ".join(_fmt_score(i) for i in nlp_items)
        text = (
            f"Both modalities support the {fam.display.lower()} family. Image model: {cv_txt}. "
            f"Note model: {nlp_txt}. The evidence is counted once at family level; scores are "
            "not added or combined."
        )
        if fam.key in {"periodontal_disease", "malocclusion"}:
            text += (" The NLP label is broader than the CV labels, so this is family-level "
                     "corroboration, not a subtype-level agreement.")
        return text
    if status == "image_only":
        cv_txt = ", ".join(_fmt_score(i) for i in cv_items)
        return (
            f"Only the image model reports the {fam.display.lower()} family: {cv_txt}. The note model "
            "did not cross its threshold for this family; that is not evidence of absence."
        )
    if status == "note_only":
        nlp_txt = ", ".join(_fmt_score(i) for i in nlp_items)
        return (
            f"Only the note model reports the {fam.display.lower()} family: {nlp_txt}. The image model "
            "did not cross its threshold for this family; that is not evidence of absence."
        )
    if status == "discordant":
        parts = [c["message"] for c in conflicts]
        return f"Contradictory evidence for the {fam.display.lower()} family. " + " ".join(parts)
    return fam.description


def fuse(cv_result: Optional[dict] = None, nlp_result: Optional[dict] = None) -> dict:
    """Combine the two model outputs without inventing confidence values."""
    cv_state = _modality_state(cv_result, "image")
    nlp_state = _modality_state(nlp_result, "note")

    cv_items = [_cv_item(f) for f in (cv_result or {}).get("findings", [])]
    nlp_items = [_nlp_item(f) for f in (nlp_result or {}).get("findings", [])]
    cv_items = [i for i in cv_items if i["family"]]
    nlp_items = [i for i in nlp_items if i["family"]]

    negations = _explicit_negations(nlp_result)
    conflicts: list[dict] = []

    by_family: dict[str, dict] = {}
    for fam in FAMILIES:
        by_family[fam.key] = {"cv": [], "nlp": []}
    for item in cv_items:
        by_family[item["family"]]["cv"].append(item)
    for item in nlp_items:
        by_family[item["family"]]["nlp"].append(item)

    integrated: list[dict] = []
    for fam in FAMILIES:
        cvs = by_family[fam.key]["cv"]
        nlps = by_family[fam.key]["nlp"]
        if not cvs and not nlps:
            continue

        family_conflicts: list[dict] = []
        # 1) explicit negation in the note + positive image evidence
        for neg in negations:
            if neg["family"] == fam.key and cvs:
                family_conflicts.append({
                    "type": "explicit_note_negation_vs_image",
                    "family": fam.key,
                    "message": (
                        f"The note contains an explicit negation matching '{neg['label']}' "
                        f"(\"{neg['matched_text']}\") while the image model reports "
                        f"{', '.join(i['label'] for i in cvs)}. This is unresolved, not a diagnosis."
                    ),
                    "evidence": neg,
                })
        # 2) mutually exclusive CV subtypes both positive
        for a, b in fam.mutually_exclusive_cv:
            a_items = [i for i in cvs if i["label_key"] == a]
            b_items = [i for i in cvs if i["label_key"] == b]
            if a_items and b_items:
                a_name = a_items[0]["label"] or a
                b_name = b_items[0]["label"] or b
                family_conflicts.append({
                    "type": "mutually_exclusive_cv_subtypes",
                    "family": fam.key,
                    "message": (
                        f"The image model reports both '{a_name}' and '{b_name}', which are mutually "
                        "exclusive Angle classifications. Treat both as uncertain until reviewed."
                    ),
                })
        # 3) the note model positive while the note's own rules contain a negation
        for neg in negations:
            if neg["family"] == fam.key and nlps:
                family_conflicts.append({
                    "type": "note_model_vs_note_negation",
                    "family": fam.key,
                    "message": (
                        f"The note model reports '{nlps[0]['label']}' but the note contains a negated "
                        f"mention (\"{neg['matched_text']}\"). The rule is a supporting check, not ground truth."
                    ),
                    "evidence": neg,
                })

        if cvs and nlps:
            status = "corroborated"
            strength = "two_modalities"
        elif cvs:
            status = "image_only"
            strength = "one_modality"
        else:
            status = "note_only"
            strength = "one_modality"

        if family_conflicts:
            status = "discordant"
            strength = "discordant"
            conflicts.extend(family_conflicts)

        integrated.append({
            "family": fam.key,
            "family_display": fam.display,
            "description": fam.description,
            "status": status,
            "evidence_strength": strength,
            "evidence_count": len(cvs) + len(nlps),
            "image_findings": cvs,
            "note_findings": nlps,
            "conflicts": family_conflicts,
            "explanation": _family_explanation(fam.key, cvs, nlps, status, family_conflicts),
            "mapping_rationale": fam.rationale,
            "has_both_modalities": bool(cvs and nlps),
        })

    shared = [f for f in integrated if f["status"] == "corroborated"]
    image_only = [f for f in integrated if f["status"] == "image_only"]
    note_only = [f for f in integrated if f["status"] == "note_only"]
    discordant = [f for f in integrated if f["status"] == "discordant"]

    if not cv_state["available"] and not nlp_state["available"]:
        status = "no_evidence"
        headline = "No modality produced usable evidence."
    elif not integrated:
        status = "no_positive_findings"
        headline = "Both models ran, but no finding crossed its decision threshold."
    elif discordant:
        status = "review_required"
        headline = f"{len(integrated)} family/families integrated; {len(discordant)} need review."
    else:
        status = "ok"
        headline = (
            f"{len(integrated)} family/families integrated: {len(shared)} corroborated, "
            f"{len(image_only)} image-only, {len(note_only)} note-only."
        )

    explanation = [
        "Fusion is decision-level: each model's thresholded findings are mapped to an explicit "
        "clinical family. No image features and note embeddings are concatenated.",
        "A family is 'corroborated' only when both modalities independently produced at least one "
        "positive finding in that family. Evidence is counted once per family, not per label.",
        "Single-modality findings are preserved and labelled as image-only or note-only. A label "
        "below threshold is not a negative finding, so these are not called false.",
        "Discordance is reported only for documented contradictions: an explicit negation in the "
        "note or two mutually exclusive CV subtypes. Otherwise disagreement is expressed as "
        "'not corroborated', not as a conflict.",
        "No fused confidence or probability is calculated. The two scores come from different "
        "models, units and label definitions, and no paired validation set exists to calibrate a "
        "combined score.",
    ]

    limitations = [
        "No paired image-note dataset exists, so the fusion logic itself has not been validated "
        "against clinician adjudication.",
        "The note model's absence of a label is not evidence of absence.",
        "CV labels are checkup-level keywords inherited by images, not lesion annotations.",
        "NLP labels are keyword-derived from diagnosis text and include noisy broad families.",
        "This is an educational decision-support prototype, not a diagnosis.",
    ]

    return {
        "module": "multimodal_fusion",
        "status": status,
        "headline": headline,
        "method": "decision_level_label_family_mapping",
        "fusion_method": (
            "Thresholded model outputs → explicit CV/NLP label-family map → per-family evidence "
            "classification. No feature concatenation and no combined probability."
        ),
        "confidence_policy": (
            "No numeric multimodal confidence is produced. Per-modality scores are preserved; "
            "agreement is reported as a qualitative evidence status (corroborated / single-modality / "
            "discordant)."
        ),
        "modalities": {"cv": cv_state, "nlp": nlp_state},
        "counts": {
            "integrated_families": len(integrated),
            "corroborated": len(shared),
            "image_only": len(image_only),
            "note_only": len(note_only),
            "discordant": len(discordant),
            "cv_findings": len(cv_items),
            "nlp_findings": len(nlp_items),
        },
        "integrated_findings": integrated,
        "shared_findings": shared,
        "image_only_findings": image_only,
        "note_only_findings": note_only,
        "discordant_findings": discordant,
        "conflicts": conflicts,
        "explanation": explanation,
        "limitations": limitations,
        "disclaimer": (
            "Integrated findings are an evidence summary, not a diagnosis. Review all primary "
            "model outputs and the original images/notes."
        ),
    }
