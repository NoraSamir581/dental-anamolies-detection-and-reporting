"""NLP preprocessing, label rules and supporting extraction tests."""
from __future__ import annotations

import pandas as pd

from nlp import preprocessing as pp


def test_clean_input_reproduces_notebook_contract():
    assert pp.clean_input("Tooth 46 has DEEP caries!!!") == "tooth has deep caries"
    assert pp.clean_input("Visit https://example.com or mail a@b.com") == "visit or mail"
    assert pp.clean_input("Gingivitis____present") == "gingivitispresent"
    assert pp.clean_input("Café / naïve") == "caf nave"


def test_build_model_text_free_text_mode():
    raw, cleaned, mode = pp.build_model_text("Pain in tooth 36.")
    assert mode == "free_text"
    assert raw.startswith("sec_chief_complaint Pain in tooth 36.")
    assert "sec_present_illness missing" in raw
    assert "36" not in cleaned
    assert cleaned.startswith("secchiefcomplaint pain in tooth")
    assert "secpresentillness missing" in cleaned


def test_build_model_text_structured_mode():
    structured = {col: "" for col in pp.INPUT_COLS}
    structured["examination"] = "Deep caries on tooth 46"
    structured["chief_complaint"] = "Pain"
    raw, cleaned, mode = pp.build_model_text(structured=structured)
    assert mode == "structured"
    assert "sec_chief_complaint Pain" in raw
    assert "sec_examination Deep caries on tooth 46" in raw
    assert "sec_radiographs_examination missing" in raw
    assert "deep caries on tooth" in cleaned


def test_clean_diagnosis_removes_codes_and_stopwords():
    assert pp.clean_diagnosis("K02.100 caries of dentin") == "caries dentin"
    assert pp.clean_diagnosis("same as previous") is None
    assert pp.clean_diagnosis(None) is None


def test_label_rules_are_reproduced():
    assert "caries" in pp.get_labels("deep caries dentin")
    assert "periodontal" in pp.get_labels("gingivitis calculus")
    assert "malocclusion" in pp.get_labels("dental crowding")
    assert "pulp_disease" in pp.get_labels("pulpitis")
    assert "tooth_structure_defect" in pp.get_labels("tooth structure loss")
    assert "missing_teeth" not in pp.get_labels("tooth structure loss")
    assert "missing_teeth" in pp.get_labels("tooth loss")
    assert pp.get_labels(None) == []


def test_format_target_is_alphabetical_and_aligned():
    df = pd.DataFrame({
        "diagnosis": ["caries", "gingivitis", "caries and pulpitis", "no diagnosis"],
        "patient_record": ["a", "b", "c", "d"],
    })
    out, y, labels, counts, n_before = pp.format_target(df, min_count=1)
    assert labels == sorted(labels)
    assert y.shape == (len(out), len(labels))
    assert n_before == 4
    assert counts["caries"] == 2
    assert set(labels) == {"caries", "periodontal", "pulp_disease"}


def test_rule_based_mentions_are_marked_and_negation_aware():
    mentions = pp.rule_based_label_mentions(
        "No caries seen previously. The current examination shows deep caries on tooth 46."
    )
    caries = [m for m in mentions if m["label"] == "caries"]
    assert len(caries) == 2
    assert caries[0]["negated"] is True
    assert caries[1]["negated"] is False
    assert all(m["source"] == "rule_based_support" for m in mentions)


def test_symptom_extraction_and_negation():
    info = pp.supporting_information("Severe pain and bleeding gums. No swelling.")
    names = {s["symptom"] for s in info["symptoms"]}
    assert "pain" in names
    assert "gingival bleeding" in names or "bleeding" in names
    assert "swelling" not in names
    assert any(s["symptom"] == "swelling" for s in info["negated_symptoms"])


def test_tooth_number_extraction_uses_fdi_and_context():
    teeth = pp.extract_tooth_numbers("Tooth 36 and teeth 47, 48 show caries. A 34-year-old male.")
    assert [t["tooth"] for t in teeth] == [36, 47, 48]
    assert all(t["notation"] == "FDI" for t in teeth)
    assert pp.extract_tooth_numbers("A 34-year-old male with 2 visits.") == []
    assert pp.extract_tooth_numbers("tooth 99") == []


def test_supporting_information_is_separate_namespace():
    info = pp.supporting_information("Deep caries on tooth 46 with pain.")
    assert info["source"] == "rule_based_support"
    assert "not BiomedBERT predictions" in info["note"]
    assert info["tooth_numbers"][0]["tooth"] == 46
    assert any(m["label"] == "caries" for m in info["label_mentions"])
    assert any(s["symptom"] == "pain" for s in info["symptoms"])
