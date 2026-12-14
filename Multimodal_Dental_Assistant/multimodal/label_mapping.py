"""Explicit mapping between the CV and NLP label vocabularies.

The two models were trained on different label sets. They are NOT the same classes and must
never be concatenated. This module defines the canonical clinical families used by the
decision-level fusion layer and documents why each mapping exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Family:
    key: str
    display: str
    description: str
    cv_labels: tuple[str, ...] = ()
    nlp_labels: tuple[str, ...] = ()
    rationale: str = ""
    mutually_exclusive_cv: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "display": self.display,
            "description": self.description,
            "cv_labels": list(self.cv_labels),
            "nlp_labels": list(self.nlp_labels),
            "rationale": self.rationale,
            "mutually_exclusive_cv": [list(p) for p in self.mutually_exclusive_cv],
        }


FAMILIES: tuple[Family, ...] = (
    Family(
        key="dental_caries",
        display="Dental caries",
        description="Carious tooth substance / cavitated lesions.",
        cv_labels=("dental_caries",),
        nlp_labels=("caries",),
        rationale="Both models use the same clinical concept and label name; direct 1:1 mapping.",
    ),
    Family(
        key="pulpal_disease",
        display="Pulpal disease",
        description="Pulpitis / pulpal involvement.",
        cv_labels=("pulpitis",),
        nlp_labels=("pulp_disease",),
        rationale="CV 'Pulpitis' and NLP 'pulp_disease' (pulpitis/necrosis) describe the same pulpal family.",
    ),
    Family(
        key="periodontal_disease",
        display="Periodontal disease",
        description="Gingival inflammation and/or periodontitis.",
        cv_labels=("gingivitis", "periodontitis"),
        nlp_labels=("periodontal",),
        rationale=(
            "NLP 'periodontal' is a broad family (gingivitis, periodontitis, calculus). The CV model "
            "has separate Gingivitis and Periodontitis labels, so the match is family-level, not 1:1."
        ),
    ),
    Family(
        key="tooth_structure",
        display="Tooth structure loss / defect",
        description="Loss or defect of hard tooth structure (crown defect, wear, fracture).",
        cv_labels=("tooth_structure_loss",),
        nlp_labels=("tooth_structure_defect",),
        rationale="CV 'Tooth Structure Loss' and NLP 'tooth_structure_defect' share the same construct.",
    ),
    Family(
        key="malocclusion",
        display="Malocclusion / alignment",
        description="Angle class, crowding, overbite and related orthodontic findings.",
        cv_labels=("class_ii_malocclusion", "class_iii_malocclusion", "dental_crowding", "deep_overbite"),
        nlp_labels=("malocclusion",),
        rationale=(
            "NLP 'malocclusion' is a broad orthodontic family. The CV model splits it into Angle "
            "Class II/III, crowding and deep overbite. A match is family-level corroboration, never "
            "the same subtype diagnosis."
        ),
        mutually_exclusive_cv=(("class_ii_malocclusion", "class_iii_malocclusion"),),
    ),
    Family(
        key="dentofacial_profile",
        display="Dentofacial profile / skeletal pattern",
        description="Convex profile and mandibular skeletal asymmetry.",
        cv_labels=("convex_profile", "mandibular_skeletal_asymmetry"),
        nlp_labels=(),
        rationale=(
            "The image model has profile/skeletal labels with no reliable note equivalent. NLP "
            "'malocclusion' is too broad to serve as a direct counterpart, so this family remains image-only."
        ),
    ),
    Family(
        key="missing_teeth",
        display="Missing teeth",
        description="Edentulous space / tooth loss.",
        nlp_labels=("missing_teeth",),
        rationale="No matching CV label exists (CV has 'Tooth Structure Loss', which is not tooth loss).",
    ),
    Family(
        key="impaction",
        display="Tooth impaction",
        description="Impacted / partially erupted tooth.",
        nlp_labels=("impaction",),
        rationale="No matching CV label exists in the verified image label set.",
    ),
    Family(
        key="discoloration",
        display="Discoloration / staining",
        description="Pigmentation, staining or discoloration.",
        nlp_labels=("discoloration",),
        rationale="No matching CV label exists in the verified image label set.",
    ),
    Family(
        key="previous_treatment",
        display="Previous dental treatment",
        description="Restorations, root canal treatment, implants.",
        nlp_labels=("previous_treatment",),
        rationale="No matching CV label exists.",
    ),
    Family(
        key="developmental_anomaly",
        display="Developmental anomaly",
        description="Microdontia, supernumerary teeth, hypoplasia, fluorosis.",
        nlp_labels=("developmental_anomaly",),
        rationale="No matching CV label exists in the verified image label set.",
    ),
    Family(
        key="residual_root",
        display="Residual root",
        description="Retained root fragment.",
        nlp_labels=("residual_root",),
        rationale="No matching CV label exists.",
    ),
)

FAMILY_BY_KEY = {f.key: f for f in FAMILIES}
CV_LABEL_TO_FAMILY = {label: f.key for f in FAMILIES for label in f.cv_labels}
NLP_LABEL_TO_FAMILY = {label: f.key for f in FAMILIES for label in f.nlp_labels}

NLP_LABEL_DISPLAY = {
    "caries": "Dental caries",
    "developmental_anomaly": "Developmental anomaly",
    "discoloration": "Discoloration / staining",
    "impaction": "Tooth impaction",
    "malocclusion": "Malocclusion / alignment",
    "missing_teeth": "Missing teeth",
    "periodontal": "Periodontal disease",
    "previous_treatment": "Previous dental treatment",
    "pulp_disease": "Pulpal disease",
    "residual_root": "Residual root",
    "tooth_structure_defect": "Tooth structure defect",
}


def family_for_cv(label_key: str) -> Family | None:
    return FAMILY_BY_KEY.get(CV_LABEL_TO_FAMILY.get(label_key, ""))


def family_for_nlp(label: str) -> Family | None:
    return FAMILY_BY_KEY.get(NLP_LABEL_TO_FAMILY.get(label, ""))


def mapping_table() -> list[dict]:
    return [f.to_dict() for f in FAMILIES]


def mapping_notes() -> list[str]:
    return [
        "CV and NLP label spaces are different; no label is copied across modalities.",
        "Broad NLP labels (periodontal, malocclusion) are matched at family level only.",
        "Families with one modality are explicitly reported as single-modality evidence.",
        "No numeric multimodal confidence is computed because no paired dataset exists.",
    ]
