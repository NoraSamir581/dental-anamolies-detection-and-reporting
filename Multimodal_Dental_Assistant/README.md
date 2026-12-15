# Dentivue — Multimodal Dental Assistant

A local, research-grade assistant that reads **colour dental photographs** with a trained
ResNet18 vision model, reads **clinical notes** with a fine-tuned BiomedBERT classifier, and
integrates both through an explicit **decision-level fusion layer**. It ships as a seven-section
Streamlit application with PDF, JSON and Markdown reports.

> **Safety:** this is an AI-assisted review aid for professional and educational use only.
> Outputs are possible-finding summaries from research prototypes, not diagnoses, and must not
> be used to make treatment decisions.

---

## 1. What is inside

| Component | Status | Artifact |
|---|---|---|
| Vision model — image level | Trained and evaluated on the original held-out split | `artifacts/cv/dental_image_model_resnet18.pt` |
| Vision model — visit level | Trained and evaluated on the original held-out split | `artifacts/cv/dental_visit_model_resnet18.pt` |
| Language model — BiomedBERT | Trained locally from the original notebook logic | `artifacts/nlp/model/` (float16 weights fetched from release `nlp-model-v1`) |
| Decision-level fusion | Implemented; explicitly unvalidated against adjudication | `multimodal/` |
| Reports | JSON, Markdown, PDF | `report/` |
| Application | Seven sections, custom CSS, local processing | `app.py`, `ui/` |
| Hosted deployment | Streamlit Community Cloud, CPU-only, 1 GB RAM | `DEPLOY.md`, `utils/weights.py` |

The original project is preserved byte-for-byte at `..\Original_Project` and was never modified.
The delivered CV checkpoints are the original trained artifacts, copied unchanged. They were **not**
retrained locally. The NLP model had no saved weights anywhere in the supplied material, so it was
retrained here with the original architecture, split and training logic; the resulting metrics are
reported below and in `FINAL_SUMMARY.md`.

---

## 2. Project layout

```
Multimodal_Dental_Assistant/
├─ app.py                     Streamlit entry point
├─ config.py                  Central paths, model contract, app identity
├─ requirements.txt           Pinned runtime and test dependencies
├─ artifacts/
│  ├─ cv/                     Original CV checkpoints, configs, metrics, vendored module
│  └─ nlp/                    Exported BiomedBERT model, tokenizer, config and metrics
├─ cv/                        CV adapter, preprocessing, verification, original module copy
├─ nlp/                       Note preprocessing, BiomedBERT adapter, training/export CLI
├─ multimodal/                Label-family map, decision-level fusion, end-to-end pipeline
├─ report/                    Structured report builder, JSON/Markdown export, PDF generator
├─ ui/                        Styles, components, session state, seven page modules
├─ tests/                     Pytest suite (unit, contract, end-to-end, Streamlit)
├─ scripts/                   Convenience .cmd launchers
├─ reports/                   Generated report bundles (JSON / Markdown / PDF)
├─ PROJECT_AUDIT.md           Phase-1 audit of the original project
├─ TEST_REPORT.md             Executed test evidence
├─ FINAL_SUMMARY.md           Delivery summary and real model metrics
└─ README.md                  This file
```

---

## 3. Quick start (Windows)

From `E:\Dental_Project\Multimodal_Dental_Assistant`:

```powershell
# 1. Runtime + test dependencies (CPU build of PyTorch)
pip install -r requirements.txt

# 2. Optional: faster local inference on a CUDA GPU — replaces the CPU build
pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126

# 3. Launch the app
python -m streamlit run app.py
```

Or double-click `scripts\run_app.cmd`. The app opens at <http://localhost:8501>.

The Hugging Face cache is redirected to `E:\Dental_Project\.cache\huggingface`; nothing is written
outside the permitted project directory.

### Hosted deployment

`DEPLOY.md` documents the Streamlit Community Cloud setup in full. In short: the main file is
`Multimodal_Dental_Assistant/app.py`, Python must be 3.12, dependencies come from the repository-root
`requirements.txt` (CPU-only PyTorch wheels), and the 209 MB float16 language model is downloaded once
at start-up from four assets of the `nlp-model-v1` GitHub Release (each part verified separately, then
the assembled file verified against its full SHA-256). If that download is impossible the app still
starts and reports the language model as unavailable.

```text
https://share.streamlit.io/deploy?repository=omaralboghdady/dental-anamolies-detection-and-reporting&branch=main&mainModule=Multimodal_Dental_Assistant/app.py
```

---

## 4. The seven sections

1. **Dashboard** — model availability, held-out metrics, workflow and current session summary.
2. **Patient Input** — patient reference, 1–8 colour photographs, free-text or five structured
   clinical sections, validation and one-click full analysis.
3. **CV Analysis** — findings vs. per-label thresholds, all 11 scores, input scope, dataset-relative
   quality flags, Grad-CAM overlay and model limitations.
4. **NLP Analysis** — BiomedBERT findings and all label scores, plus rule-based symptoms/FDI tooth
   numbers shown in a clearly separated “supporting information” block.
5. **Multimodal Analysis** — findings grouped into 12 clinical families as corroborated, image-only,
   note-only or discordant; every per-modality score is preserved.
6. **Final Report** — input provenance, visual and clinical findings, supporting rules, integrated
   evidence, confidence policy, limitations; downloads PDF/JSON/Markdown and can save a bundle.
7. **Technical Information** — architectures, thresholds, test performance, dataset provenance,
   label-family map, runtime, artifact hashes and known limitations.

Results are cached per saved input signature, so moving between pages never re-runs a model. The
analysis ID is stable for the same inputs.

---

## 5. Vision model

- **Backbone:** torchvision ResNet18, ImageNet1K_V1 initialisation.
- **Image level:** one sigmoid logit per label, `fc = Linear(512, 11)`.
- **Visit level:** shared encoder, mean+max pooling over up to 8 photographs, dropout + `Linear(1024, 11)`.
- **Preprocessing:** EXIF orientation → RGB → longest side 256 px → aspect-preserving letterbox
  224×224 → ImageNet normalisation. Identical in training and inference.
- **Scope:** only colour photographs have verified training data. Greyscale/radiograph-like images
  (`chroma_p95 < 6.0`) are **blocked** and receive no findings. This system is not an X-ray model.
- **Explainability:** Grad-CAM on `layer4` for the highest-scoring label; explicitly not a lesion
  segmentation or tooth localisation.

### Held-out performance (original experiment)

Image-level test set: 3,956 images, macro AUROC **0.8628**.

| Label | AUROC | F1 |
|---|---:|---:|
| Gingivitis | 0.927 | 0.828 |
| Mandibular Skeletal Asymmetry | 0.912 | 0.458 |
| Convex Profile | 0.907 | 0.558 |
| Dental Crowding | 0.899 | 0.665 |
| Deep Overbite | 0.894 | 0.393 |
| Tooth Structure Loss | 0.893 | 0.592 |
| Periodontitis | 0.884 | 0.526 |
| Class II Malocclusion | 0.858 | 0.659 |
| Pulpitis | 0.840 | 0.383 |
| Class III Malocclusion | 0.822 | 0.286 |
| Dental Caries | **0.656** | 0.280 |

Visit-level test set: 1,167 visits, macro AUROC **≈ 0.901**; Dental Caries remains weak (0.681).

All scores are **uncalibrated model outputs**, not probabilities. Dental Caries is flagged as weak
throughout the UI and report.

---

## 6. Language model

- **Base model:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`.
- **Architecture:** `BertForSequenceClassification`, 11 sigmoid outputs, embeddings + first 8 encoder
  layers frozen, BCE-with-logits with `pos_weight = sqrt(neg/pos)`.
- **Input:** five clinical sections rendered as `sec_<column> <text|missing>`, cleaned with the
  original notebook cleaner (digits and punctuation removed).
- **Split:** grouped 70/15/15 on the note text (no patient ID exists in the CSV), seed 42.
  Sizes: **4,812 train / 718 validation / 2,021 test**.
- **Training:** 10 epochs, AdamW, lr 2e-5, batch 8 × grad-accum 2, best validation macro-F1,
  then per-label thresholds tuned on validation (grid 0.10–0.90).
- **Rule-based extraction:** symptoms, negations and FDI tooth numbers are extracted separately and
  labelled `rule_based_support`. They never replace or modify the model output.

### Held-out test performance (this training run)

The exported model was evaluated once on the untouched 2,021-note test split, using the
thresholds tuned on the validation split:

- **micro F1 = 0.9179**, **macro F1 = 0.7062**, subset accuracy = 0.8753
- best validation macro-F1 at 0.5 = 0.7090 (epoch 8 of 10)
- training time ≈ 368 min on a Quadro T1000 (4.29 GB)

| Label | Threshold | Test support | F1 | Precision | Recall | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Dental caries (`caries`) | 0.75 | 86 | 0.833 | 0.798 | 0.872 | 0.985 |
| Developmental anomaly | 0.70 | 10 | 0.706 | 0.857 | 0.600 | 0.996 |
| Discoloration / staining | 0.30 | 74 | 0.733 | 0.598 | 0.946 | 0.993 |
| Tooth impaction | 0.45 | 2 | 0.286 | 0.200 | 0.500 | 0.996 |
| Malocclusion / alignment | 0.80 | 1,348 | 0.995 | 0.999 | 0.991 | 0.999 |
| Missing teeth | 0.90 | 29 | 0.786 | 0.815 | 0.759 | 0.986 |
| Periodontal disease | 0.85 | 296 | 0.953 | 0.989 | 0.919 | 0.995 |
| Previous dental treatment | 0.15 | 13 | 0.161 | 0.102 | 0.385 | 0.942 |
| Pulpal disease | 0.65 | 161 | 0.793 | 0.892 | 0.714 | 0.984 |
| Residual root | 0.50 | 2 | 0.800 | 0.667 | 1.000 | 1.000 |
| Tooth structure defect | 0.25 | 160 | 0.722 | 0.606 | 0.894 | 0.979 |

The micro score is dominated by the very common `malocclusion` label. `previous_treatment`,
`impaction` and `residual_root` have tiny support (13, 2 and 2 test positives), so their
metrics are unstable and should not be read as reliable performance. The unusually high AUROCs
reflect the keyword-derived labels and the grouped-by-text split, not clinical validation.


The original cleaner strips digits, so the model never sees tooth numbers; those come only from the
separate rule extractor.

---

## 7. Decision-level fusion (no invented confidence)

There is **no paired image-note dataset**, so a joint model cannot be trained or validated. Instead:

1. Each model applies its own validation-derived thresholds.
2. Positive labels are mapped to **12 explicit clinical families** (`multimodal/label_mapping.py`).
3. Each family is classified as:
   - **corroborated** — at least one positive finding from each modality;
   - **image-only** or **note-only** — one modality only (silence is not a negative);
   - **discordant** — positive evidence plus a documented contradiction, such as an explicit
     negation in the note or two mutually exclusive CV Angle subtypes.
4. Evidence is counted **once per family**, never per label.
5. **No combined score is produced.** Per-modality scores are preserved and never added, averaged or
   blended. The UI and report say so explicitly.

Family-level matches are not subtype diagnoses. Broad NLP labels such as `periodontal` and
`malocclusion` are marked as family-level corroboration.

---

## 8. Reports

The Final Report page builds all three formats locally from the current session:

- **PDF** — three-plus pages, section numbering adapts to content, embedded provenance and limitations.
- **JSON** — complete structured evidence, all label scores, fusion reasoning and input metadata.
- **Markdown** — human-readable equivalent.
- **Save bundle** — writes `reports/dental_report_<analysis_id>.{json,md,pdf}`.

Grad-CAM binary payloads are excluded from exported JSON; only the heatmap metadata is kept.

---

## 9. Data and provenance

- **Vision:** Casangels Oro-dental Dataset (COde), DOI `10.57967/hf/6421`, CC BY 4.0. 8,775 checkups,
  4,800 patients, 37,020 unique photographs. Labels are check-up-level keywords matched from clinician
  notes and inherited by every photograph of that check-up — they are **not image annotations**.
- **Language:** the same COde clinical-note table (`complete_dataset.csv`, 8,775 rows). Labels are
  regex-derived from the diagnosis field, not clinician annotations.
- No image archive is distributed with this build; the checkpoints and the small real test crops in
  `tests/assets/` are the only image data present.

---

## 10. Reproducing training

The vision experiment is preserved in `Original_Project/dental_cv.ipynb` and requires the COde image
archive plus a GPU. It is intentionally not re-run here: the delivered checkpoints are already
evaluated on the original held-out split, and new weights would not be comparable.

```powershell
# Language model (already executed for this delivery)
python -m nlp.training --epochs 10 --batch-size 8 --grad-accum 2 --force
# Tiny pipeline check, written to a separate folder
python -m nlp.training --smoke
# Verify the CV artifacts without training
python -m cv.training --verify
```

Or use `scripts\train_nlp.cmd`, `scripts\verify_cv.cmd`.

---

## 11. Tests

```powershell
python -m pytest -q
```

The suite covers preprocessing contracts, CV loading/inference/scope/Grad-CAM, fusion logic, report
and PDF generation, end-to-end pipelines with real photographs, the deployment weight bootstrap
(download, hash verification, cache marker, failure paths) and Streamlit startup/navigation plus
populated-state rendering. **99 tests**, all passing; see `TEST_REPORT.md` for the executed results.

---

## 12. Known limitations

- CV labels are check-up-level keywords inherited by photographs, not lesion annotations.
- Dental Caries is weak (image AUROC ≈ 0.66) and is flagged as such.
- The CV model supports colour photographs only; radiographs are blocked by design.
- NLP labels are regex-derived from diagnosis text, not clinician annotations.
- No true patient identifier exists in the NLP table; the grouped split uses note text, so patient
  leakage cannot be fully excluded.
- Rare NLP labels (impaction, residual root, developmental anomaly) have very small test support.
- There is no paired image-note dataset, so the fusion layer has not been validated against clinician
  adjudication.
- No external validation, calibration or prospective clinical study has been performed.
- This is an educational research prototype, **not a medical device**.

---

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| “Language model unavailable” | The 209 MB float16 checkpoint is missing. Locally: `python -m nlp.training --force`. Hosted: Technical Information → **Retry weight download**, or create the `nlp-model-v1` release asset. |
| Vision model unavailable | Restore `artifacts/cv/*.pt` and configs; check `python -m cv.training --verify`. |
| CUDA out of memory | Close other GPU processes; the models fall back to CPU automatically only if CUDA is unavailable, not on OOM. |
| Radiograph rejected | Expected: only colour photographs are within the verified training distribution. |
| `use_container_width` warnings | Not used in this codebase; Streamlit 1.68 uses `width="stretch"`. |
| Hosted app killed for memory | Check `DEPLOY.md` §3: CPU wheels + float16 checkpoint keep the peak near 850 MB of the 1 GB free tier. |

---

## 14. Preservation of the original work

- `E:\Dental_Project\Original_Project` remains unchanged (notebooks, CSV, CV module, artifacts).
- The CV inference module is vendored **unchanged** as
  `cv/original_dental_cv_module.py`, with `cv/original_cv_data.py` for its optional data helpers.
- All new code, artifacts and reports live under `Multimodal_Dental_Assistant/`.
- No original file was deleted, renamed, moved or overwritten.



