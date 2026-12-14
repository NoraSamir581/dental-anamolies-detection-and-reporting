# PROJECT_AUDIT.md

**Project:** Multimodal Dental Assistant
**Audit date:** 2026-12-13
**Original project inspected:** `E:\Dental_Project (original)` (preserved byte-for-byte)
**Audit snapshot used for the new build:** `E:\Dental_Project\Original_Project`
**New implementation:** `E:\Dental_Project\Multimodal_Dental_Assistant`

> This audit is based on reading the actual source code of every Python file and
> every notebook cell, not on filenames or summaries. No original file was modified.

---

## 1. Files inspected

| Path | Size | What it is |
|---|---:|---|
| `dental_cv.ipynb` | 2.7 MB | Full CV training notebook (183 cells), with real run outputs, splits, metrics, and exported artifact code. |
| `dental-nlp.ipynb` | 225 KB | BiomedBERT multi-label note classifier notebook (42 cells), preprocessing, grouped split, training, threshold tuning, test metrics. |
| `chatbotipynb.ipynb` | 255 KB | Earlier/duplicate NLP experiment with the same cleaning, label rules and BiomedBERT training; no chatbot/LLM code, no saved model. |
| `complete_dataset.csv` | 8.5 MB | COde clinical notes table: 8,775 rows x 14 columns. |
| `link_drive_allOutput` | 83 B | Google Drive link to `all_outputs.zip`. Downloaded and inspected: it contains CV artifacts only (no NLP weights). |
| `CV/dental_cv_module.py` | 40 KB | Production CV inference module (940 lines): validation, quality checks, preprocessing, ResNet18, Grad-CAM, checkpoints, image-level and visit-level analyzers. |
| `CV/cv_data.py` | 15 KB | Dataset inventory, duplicate/leakage analysis, patient-group folds, metadata mapping checks, fallback config builder. |
| `CV/cv_artifacts/metrics.json` | 8 KB | Image-level and checkup-level test metrics. |
| `CV/cv_artifacts/dental_image_model_config.json` | 16 KB | Image-level model config: labels, thresholds, provenance, quality thresholds, environment. |
| `CV/cv_artifacts/dental_visit_model_config.json` | 16 KB | Visit-level model config: labels, thresholds, pooling, provenance. |
| `CV/cv_artifacts/dental_image_model_resnet18.pt` | 42.7 MB | Trained image-level ResNet18 checkpoint (self-describing: state_dict + classes + thresholds + metrics). |
| `CV/cv_artifacts/dental_visit_model_resnet18.pt` | 42.8 MB | Trained visit-level ResNet18 checkpoint. |
| `CV/cv_artifacts/cv_visit_metrics.json` | 4 KB | Visit-level test metrics. |
| `CV/cv_deliverables/*` | same | Duplicate copy of the CV artifacts and module. |
| `CV/cv_deliverables/DENTAL_CV_README.md` | 0 B | Empty file. |
| `CV/__pycache__/*` | — | Compiled caches only; ignored. |

No image files, no COde image directory, and no `Dental_Full_Pipeline_Final_2.ipynb` are present on this machine. The CV artifacts are the only trained image models available.

---

## 2. How the existing CV component works

### 2.1 Architecture
- Backbone: **torchvision ResNet18**, ImageNet1K_V1 initialization.
- Image-level head: one logit per label (`fc = Linear(512, 11)`), trained with sigmoid/BCE.
- Visit-level head: shared ResNet18 encoder, `fc = Identity`, mean+max pooling over up to 8 photographs, then `Dropout(0.3) + Linear(1024, 11)`.
- No detection/segmentation head; no tooth-level localization.

### 2.2 Dataset and labels
- Dataset: **Casangels Oro-dental Dataset (COde)**, DOI `10.57967/hf/6421`, CC BY 4.0.
- 8,775 checkups, 4,800 patients, 49,938 photograph files / 37,020 unique images.
- 24.6% exact duplicate photographs; 6,950 duplicate groups cross patient IDs.
- Labels are **checkup-level keywords from clinician text notes**, then inherited by every image of that checkup. They are not image annotations.
- 11 supported labels:
  `Gingivitis`, `Class II Malocclusion`, `Dental Crowding`, `Tooth Structure Loss`,
  `Dental Caries`, `Convex Profile`, `Mandibular Skeletal Asymmetry`, `Periodontitis`,
  `Class III Malocclusion`, `Pulpitis`, `Deep Overbite`.
- Label inclusion rule: >= 400 labelled checkups and >= 30 patients in both validation and test.

### 2.3 Preprocessing
Identical for training and inference:
- Decode with PIL, apply EXIF orientation, convert to RGB.
- Allowed formats: JPEG/PNG only; max 20 MB; minimum side 64 px; decompression-bomb guard.
- Downscale longest side to 256 px (LANCZOS).
- Aspect-preserving **letterbox** to 224x224 (no crop), pad RGB (124,116,104).
- Normalize with ImageNet mean/std `(0.485,0.456,0.406)/(0.229,0.224,0.225)`.
- Tensor shape `3x224x224`.

### 2.4 Input-scope validation
- Only **colour photographs** have verified training data.
- A greyscale/radiograph-like image is detected with `chroma_p95 < 6.0` (95th percentile RGB spread over lit pixels).
- Out-of-scope images receive quality checks but **no findings**. This is correct and must be preserved: the model must not be advertised as an X-ray model.
- Dataset-relative quality flags: blur, dark/bright, low contrast, clipped pixels, low resolution. Thresholds come from the training split, not a clinical standard.

### 2.5 Training and evaluation
- Split: duplicate-aware patient-group stratified folds `(14, 3, 3)` of 20 → 70/15/15. Patients linked by identical images stay in one split.
- Image-level split sizes: train 17,934 / val 4,025 / test 3,956.
- Visit-level split sizes: train 5,286 / val 1,194 / test 1,167 (mean ~3.28 photos/visit).
- Per-label threshold tuned on validation to maximize F1.
- Metrics: AUROC, AP, precision, recall, F1, bootstrap 95% CI.
- Grad-CAM on `layer4`; heatmap overlay returned as base64 PNG. Explicitly not a lesion segmentation.
- Checkpoints are self-describing: `state_dict`, classes, input size, normalization, thresholds, label info, metrics.

### 2.6 Inference output
`CVAnalyzer.analyze(bytes)` returns:
`status`, `image_input`, `image_quality`, `input_scope`, `model_status`, `findings`,
`label_scores` (all labels, sorted), `explanation` (Grad-CAM), `warnings`,
`limitations`, `disclaimer`.

Each finding: label, label_key, uncalibrated score, score type, decision threshold,
threshold source, evidence source, finding type, reliability, model performance.

`CVVisitAnalyzer.analyze_visit(list_of_bytes)` returns per-photo scores plus pooled
visit scores and Grad-CAM for the highest-scoring photo.

### 2.7 Existing CV performance
Image-level test (3,956 images), macro AUROC **0.8628**:

| Label | AUROC | AP | F1 |
|---|---:|---:|---:|
| Gingivitis | 0.9268 | 0.8247 | 0.8276 |
| Class II Malocclusion | 0.8575 | 0.5985 | 0.6589 |
| Dental Crowding | 0.8989 | 0.6567 | 0.6654 |
| Tooth Structure Loss | 0.8926 | 0.6195 | 0.5915 |
| Dental Caries | **0.6560** | 0.2136 | 0.2803 |
| Convex Profile | 0.9065 | 0.5109 | 0.5580 |
| Mandibular Skeletal Asymmetry | 0.9120 | 0.4362 | 0.4579 |
| Periodontitis | 0.8839 | 0.4687 | 0.5263 |
| Class III Malocclusion | 0.8222 | 0.2657 | 0.2863 |
| Pulpitis | 0.8403 | 0.3380 | 0.3832 |
| Deep Overbite | 0.8938 | 0.3348 | 0.3929 |

Visit-level test (1,167 visits), macro AUROC ≈ **0.9013**; Gingivitis 0.932,
Tooth Structure Loss 0.931, Mandibular Asymmetry 0.927, Crowding 0.920,
Periodontitis 0.914, Convex Profile 0.923, Class III 0.884, Pulpitis 0.857,
Deep Overbite 0.894, Class II 0.883, Dental Caries **0.681**.

**Dental Caries is a weak label** and must be displayed with a warning. All scores are
uncalibrated model scores, not probabilities.

---

## 3. How the existing NLP component works

### 3.1 Data and labels
- Input columns: `chief_complaint`, `present_illness`, `past_medical_record`,
  `examination`, `radiographs_examination`.
- Each row is joined with section markers: `sec_<column> <text or missing>`.
- Cleaning removes URLs, e-mails, phone numbers, non-ASCII, `#`, **all digits**,
  repeated characters, punctuation, and lowercases.
- Targets are regex-extracted from the `diagnosis` column (not used as model input).
- 11 labels (alphabetical): `caries`, `developmental_anomaly`, `discoloration`,
  `impaction`, `malocclusion`, `missing_teeth`, `periodontal`,
  `previous_treatment`, `pulp_disease`, `residual_root`, `tooth_structure_defect`.
- 8,775 raw rows → 7,551 rows with at least one label (1,224 dropped).
- 1,048 tooth-structure labels, 3,263 malocclusion, 2,239 periodontal, 584 caries,
  450 pulp, 288 missing teeth, 516 discoloration, 88 previous treatment,
  57 impaction, 55 developmental, 32 residual root.
- Multi-label density: 6,570 rows with 1 label, 906 with 2, 62 with 3, 13 with 4.

### 3.2 Architecture and training
- `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`, 12-layer BERT-base,
  109.5M parameters, 30,522 token vocabulary.
- `AutoModelForSequenceClassification`, `num_labels=11`,
  `problem_type="multi_label_classification"` → sigmoid per label + BCEWithLogits.
- Tokenizer: BiomedBERT WordPiece, max length **512**, dynamic padding.
- Freeze embeddings + first 8 of 12 encoder layers.
- Weighted BCE `pos_weight = sqrt(neg/pos)` computed from the training split.
- AdamW, lr 2e-5, weight decay 0.01, 10 epochs, batch 16, 10% warmup, fp16.
- Group split: `GroupShuffleSplit` on `patient_record` text (there is **no true patient
  ID column**), 70/15/15 → 4,812 / 718 / 2,021 rows.
- Validation macro-F1 selects the best epoch; per-label thresholds tuned on validation
  from 0.10 to 0.90 in 0.05 steps.
- Notebook thresholds: caries .60, developmental .50, discoloration .30, impaction .55,
  malocclusion .75, missing .75, periodontal .80, previous .15, pulp .55,
  residual .45, tooth-structure .40.

### 3.3 Existing NLP test metrics (from notebook output)
- Subset accuracy 0.8644, Hamming accuracy 0.9818, Hamming loss 0.0182.
- Micro F1 0.9098, macro F1 0.7127, weighted F1 0.9249.
- Micro recall 0.9340, macro recall 0.7607.
- Per label: caries .82, developmental .67, discoloration .67, impaction .40,
  malocclusion 1.00, missing teeth .73, periodontal .94, previous treatment .10,
  pulp .79, residual root 1.00 (only 2 positives), tooth structure .73.
- `malocclusion` F1 1.00 and `residual_root` F1 1.00 are inflated by class imbalance /
  label-rule behavior; they must not be presented as clinical accuracy.

### 3.4 Critical finding
**No trained NLP model, tokenizer, config, label order or threshold file exists anywhere
in the project.** The notebook prints metrics and keeps the model in memory only.
The Drive `all_outputs.zip` contains CV artifacts only. Therefore the NLP component
is incomplete and must be trained and exported before multimodal fusion can be real.

---

## 4. Dataset details (`complete_dataset.csv`)

- 8,775 records, 14 columns, no fully duplicated rows.
- `patient_record` has 2,871 unique values; 5,903 rows share a record text with another
  row. This is a **visit/record text**, not a patient identifier.
- Missing values: `diagnosis` 1,172 (13.4%), `chief_complaint` 499 (5.7%),
  `present_illness` 1,612 (18.4%), `past_medical_record` 4,519 (51.5%),
  `examination` 207 (2.4%), `radiographs_examination` 6,694 (76.3%),
  `anomalies_en` 1,121 (12.8%), `treatment_plan` 5,119 (58.3%).
- 232 duplicate joined clinical-text rows; 74 rows have no usable clinical text.
- 3,422 distinct diagnosis strings (free text + ICD codes).
- Label source `diagnosis` and the richer `anomalies_en` field are **not used as input**,
  so there is no direct target leakage into the model text.
- **No image filename, image ID, or visit ID column exists in this CSV**, so there is no
  row-level pairing between this notes table and the COde photographs.
- **No paired CV/NLP training data exists** in the supplied project. The CV and NLP
  datasets overlap conceptually (both from COde) but are not joinable at the record level.

### Leakage assessment
- CV: duplicate-aware patient-group split is implemented; residual near-duplicates and
  mixed view types remain a documented limitation.
- NLP: split is grouped by record text, not true patient ID, because no patient ID is
  available. Records from the same patient with different note text can cross splits.
  Documented as a limitation; cannot be fixed from the supplied data.
- NLP labels are derived from diagnosis text, but inputs exclude `diagnosis`. The
  notebook's leakage guard finds "diagnosis" in only 0.04% of input text (from the
  unused `patient_record` field).

---

## 5. Available artifacts and missing artifacts

### Available and verified
- `dental_image_model_resnet18.pt` + config → loads successfully with torch 2.14.1,
  11 labels, status `available: true`.
- `dental_visit_model_resnet18.pt` + config → loads successfully.
- CV metrics for both units.
- Complete NLP dataset and reproducible notebook logic.

### Missing
- NLP model weights (`model.safetensors` / `pytorch_model.bin`).
- NLP tokenizer files (`vocab.txt`, `tokenizer_config.json`).
- NLP label order, thresholds, and metadata exported as files.
- Any paired multimodal training set.
- Any COde image directory on this machine (only artifacts and notebook outputs).
- `DENTAL_CV_README.md` is empty.
- No tests, no app, no report generator, no documentation in the original project.

---

## 6. Errors, bugs and incomplete implementations found

1. **NLP model is never saved.** Training ends with the model only in RAM. This is the
   single largest blocker and is fixed in this project.
2. **The NLP notebook depends on Colab/Kaggle paths** (`/kaggle/input/...`,
   `/content/complete_dataset.csv`) and cannot run locally unchanged.
3. **No patient identifier in the NLP dataset.** The split groups by note text. This
   over-groups identical notes but cannot guarantee patient-level separation.
4. **`clean_input` deletes all digits**, so the model cannot see tooth numbers. Tooth
   numbers must be extracted separately with rules (implemented here).
5. **Target label rules are noisy.** `malocclusion` matches "retention/retained", which
   can mean a retained primary tooth; `missing_teeth` has a negative lookbehind but still
   overlaps `tooth_structure_defect`. This is inherited, not silently "fixed", because
   changing labels would invalidate the existing experiment.
6. **`chatbotipynb.ipynb` is not a chatbot.** It is a second copy of the NLP experiment
   with different split sizes and no inference app.
7. **CV probabilities are uncalibrated** yet named `confidence` in `predict()`.
   The new UI explicitly labels them "model score, not probability".
8. **CV only supports colour photographs.** Asking it for X-rays is explicitly blocked.
9. **`predict()` reloads the model on every call** (slow in a web app). The new service
   caches the analyzer.
10. **Threshold selection is per-label F1 on a small validation split**, so rare labels
    (`residual_root`, `impaction`, `previous_treatment`) have unstable thresholds.
11. **The CV label set and NLP label set are different vocabularies.** They cannot be
    concatenated as if they were the same classes; explicit family mapping is required.
12. **No paired data** means feature-level fusion is not scientifically valid. A
    transparent decision-level fusion is the correct choice.

---

## 7. What must be improved

### CV (complete, wrap, do not retrain)
- Reuse the trained checkpoints and the exact preprocessing contract.
- Add a cached service layer, explicit error handling, image quality/scope reporting.
- Support both single-image and multi-image visit analysis from the same UI.
- Expose Grad-CAM safely, with the existing "not a segmentation" disclaimer.
- Add automated tests for validation, preprocessing, loading, inference, labels,
  confidence handling, and Grad-CAM.
- Do **not** retrain; the existing experiment is already evaluated and must be preserved.

### NLP (must be completed)
- Reproduce the BiomedBERT architecture and training logic faithfully.
- Export weights, config, tokenizer, label order, thresholds, and metadata.
- Save validation/test metrics and training history.
- Provide a local, reusable training CLI and a loadable inference adapter.
- Keep rule-based extraction as a clearly separated supporting feature.
- Add tests for cleaning, tokenization, loading, inference, thresholds, alignment.

### Multimodal (must be built)
- Decision-level fusion with an explicit label-family map.
- Preserve every modality's raw findings and scores.
- Classify each family as corroborated, image-only, note-only, or discordant.
- Avoid double-counting and avoid inventing a fused confidence.
- Handle image-only, notes-only, both, and neither.
- Explain exactly how each integrated statement was obtained.

### Application and delivery
- Professional Streamlit app with 7 sections, custom CSS, real backend calls.
- Structured report with JSON and PDF export, evidence attribution, limitations.
- Automated pytest suite, executed and documented honestly.
- README, FINAL_SUMMARY, TEST_REPORT, requirements, run scripts.

---

## 8. Proposed multimodal architecture

```
                 ┌──────────────────────────────┐
Dental photo(s) →│ CV preprocessing + validation │→ ResNet18 (image or visit)
                 └──────────────────────────────┘        │
                                                         ▼
                                              Visual findings + scores
                                                         │
                                                         ├──────────────┐
                                                         ▼              │
                                              Label-family mapping      │
                                                         ▲              │
Clinical note  →┌──────────────────────────────┐          │              │
                 │ NLP cleaning + tokenization  │→ BiomedBERT (11 labels)
                 └──────────────────────────────┘          │
                                                         ▼              ▼
                                              Clinical findings + scores
                                                         │
                                                         ▼
                                        Decision-level fusion engine
                                   (corroborated / single-modality /
                                    discordant / no evidence)
                                                         │
                                                         ▼
                                      Structured report + JSON + PDF
```

### Why decision-level fusion
There are **no paired image–note training samples**, so a joint feature-level model
cannot be trained or validated. Combining the two independent models' decisions through
an explicit, documented label-family map is the only scientifically defensible option.
No combined probability or confidence score is produced.

### Label-family mapping (canonical)

| Family | CV labels | NLP labels |
|---|---|---|
| Dental caries | Dental Caries | caries |
| Pulpal disease | Pulpitis | pulp_disease |
| Periodontal disease | Gingivitis, Periodontitis | periodontal |
| Tooth structure | Tooth Structure Loss | tooth_structure_defect |
| Malocclusion | Class II, Class III, Dental Crowding, Deep Overbite | malocclusion |
| Dentofacial profile | Convex Profile, Mandibular Skeletal Asymmetry | — |
| Missing teeth | — | missing_teeth |
| Impaction | — | impaction |
| Discoloration | — | discoloration |
| Previous treatment | — | previous_treatment |
| Developmental anomaly | — | developmental_anomaly |
| Residual root | — | residual_root |

The NLP `malocclusion` label is broader than the CV orthodontic subtypes, so a match is
reported as **family-level corroboration**, never as the same diagnosis.

---

## 9. Implementation plan

1. Create `E:\Dental_Project\Multimodal_Dental_Assistant` and preserve a full copy of the
   original project under `E:\Dental_Project\Original_Project`.
2. Copy the trained CV artifacts into `artifacts/cv/` with SHA-256 provenance; vendor the
   original CV module unchanged and build a cached adapter around it.
3. Build a faithful BiomedBERT training/export CLI; train on the existing CSV with the
   original architecture, split, class weights, epochs and threshold search; export all
   artifacts to `artifacts/nlp/`.
4. Implement label mapping, decision-level fusion, and an end-to-end pipeline.
5. Implement the report generator (dict/Markdown/JSON/PDF).
6. Build the 7-section Streamlit application with custom CSS and backend-wired pages.
7. Write and execute pytest tests (CV, NLP, fusion, report, Streamlit).
8. Launch Streamlit, exercise the full workflow with real COde photographs (cropped from
   the original notebook's own output) and real clinical notes, and fix reproducible bugs.
9. Write README, FINAL_SUMMARY, TEST_REPORT; verify original files are unchanged and all
   new files are inside `E:\Dental_Project`.
