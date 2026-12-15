# FINAL_SUMMARY.md

**Project:** Dentivue — Multimodal Dental Assistant
**Delivered:** 2026-12-13
**New implementation:** `E:\Dental_Project\Multimodal_Dental_Assistant`
**Original preserved:** `E:\Dental_Project\Original_Project` (byte-for-byte copy of the supplied project)

---

## 1. Objective

Build a complete, real, working multimodal dental assistant from the supplied CV + NLP work:

- inspect the original project and document it;
- use the already-trained vision models unchanged;
- produce the missing trained NLP model;
- integrate both through a defensible fusion layer;
- ship a polished seven-section Streamlit application with PDF/JSON reports;
- run tests and launch the app;
- document everything honestly.

---

## 2. What was delivered

| Area | Deliverable | Status |
|---|---|---|
| Audit | `PROJECT_AUDIT.md` — 12 sections, real metrics, gaps, fusion plan | Complete |
| Vision | Original ResNet18 image + visit checkpoints, verified loadable | Complete (not retrained) |
| Language | BiomedBERT trained and exported locally with original notebook logic | Complete |
| Fusion | Decision-level label-family integration, no invented confidence | Complete |
| App | Seven sections, custom CSS, sidebar navigation, local processing | Complete |
| Reports | PDF (ReportLab), JSON, Markdown, saved bundles | Complete |
| Tests | Pytest suite covering CV, NLP, fusion, reports, pipeline, deployment, Streamlit | Complete (99 passed) |
| Deployment | CPU-only cloud packaging, one-time checkpoint download, `DEPLOY.md` | Complete |
| Docs | README, FINAL_SUMMARY, TEST_REPORT, PROJECT_AUDIT, requirements | Complete |

---

## 3. Vision model — delivered artifacts, not retrained

The original project already contained the trained CV experiment. The checkpoints were copied
byte-for-byte into `artifacts/cv/` and verified:

| Check | Result |
|---|---|
| Image checkpoint loads | Yes |
| Visit checkpoint loads | Yes |
| Per-label thresholds present | Yes, both levels |
| Image weights SHA-256 | `9af413052c9e156307bf5f6567f997b7ed3d01048616264ad1c57f5f817bbb58` |
| Visit weights SHA-256 | `36d95db38bae4d60ac4210cb02bc48eee68bc5bc8abf3d3462aac0a4169e0b28` |

### Held-out performance (original experiment)

Image-level, 3,956 test images, **macro AUROC 0.8628**:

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
| Dental Caries | 0.656 | 0.280 |

Visit-level: 1,167 test visits, macro AUROC ≈ 0.9013. Dental Caries remains the weakest label
(0.681) and is flagged as weak wherever it appears.

**Scope:** colour photographs only. Greyscale/radiograph-like inputs (`chroma_p95 < 6.0`) are
blocked and receive no findings. This system is not an X-ray model and does not claim to be.

---

## 4. Language model — trained in this build

No saved BiomedBERT weights existed anywhere in the supplied material (the Drive archive held CV
artifacts only). The model was therefore trained locally, faithfully reproducing the notebook:

- base `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`;
- 11 alphabetical labels, sigmoid outputs, BCE-with-logits, `pos_weight = sqrt(neg/pos)`;
- embeddings + first 8 encoder layers frozen;
- grouped 70/15/15 split on note text (no patient ID), seed 42;
- sizes **4,812 / 718 / 2,021** train/validation/test;
- 10 epochs, AdamW, lr 2e-5, batch 8 × grad-accum 2;
- best validation macro-F1 checkpoint, then per-label thresholds tuned on validation (0.10–0.90).

### Held-out test performance (this training run)

Exported model, untouched 2,021-note test split, thresholds tuned on validation:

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
`impaction` and `residual_root` have tiny test support (13, 2 and 2 positives), so their
metrics are unstable. High AUROCs reflect keyword-derived labels and the grouped-by-text
split, not clinical validation.


Rule-based symptom/negation/FDI-tooth extraction is computed separately and labelled
`rule_based_support`; it never alters model output.

---

## 5. Fusion — decision-level, explicitly unvalidated

No paired image-note dataset exists, so no joint model can be trained or validated. The fusion
layer instead:

1. applies each model's own thresholds;
2. maps positive labels into 12 explicit clinical families;
3. labels each family **corroborated / image-only / note-only / discordant**;
4. counts evidence once per family;
5. **never produces a combined score** — all per-modality scores are preserved verbatim.

Discordance is only declared for a documented contradiction: an explicit negation in the note, or
two mutually exclusive Angle subtypes in the image output. Missing positive labels are never
treated as negatives.

---

## 6. Application

Seven sections, all functional:

1. Dashboard — availability, metrics, workflow, current session.
2. Patient Input — reference, 1–8 photographs, free-text or five structured sections, validation.
3. CV Analysis — findings vs thresholds, all 11 scores, scope, quality flags, Grad-CAM.
4. NLP Analysis — BiomedBERT scores/findings plus separated rule-based support.
5. Multimodal Analysis — 12 families with status cards and preserved evidence.
6. Final Report — full report, PDF/JSON/Markdown downloads, save bundle.
7. Technical Information — architectures, thresholds, test metrics, provenance, hashes, limitations.

Results are cached per saved input signature; the analysis ID is stable for identical inputs.

---

## 7. Reports

- **PDF:** A4, professional layout, adaptive section numbering, provenance, thresholds, limitations.
- **JSON:** complete structured evidence, all label scores, fusion reasoning, input metadata.
- **Markdown:** human-readable equivalent.
- **Saved bundles:** `reports/dental_report_<analysis_id>.{json,md,pdf}`.

Grad-CAM binary payloads are excluded from JSON; only metadata and availability are kept.

---

## 8. Verification

| Check | Result |
|---|---|
| CV artifacts present and loadable | Pass |
| CV inference on real photographs | Pass (real scores, Grad-CAM, quality flags) |
| Scope blocking for radiograph-like input | Pass |
| Report generation (JSON/Markdown/PDF) | Pass, 3-page PDF inspected |
| Streamlit launch | Pass, all seven sections render |
| Full pytest suite | Pass — 99 passed |

See `TEST_REPORT.md` for exact commands and captured output.

---

## 9. Hosted deployment (Streamlit Community Cloud)

The app is packaged so that a plain `git clone` of this repository is enough to deploy it.

| Piece | Size | How it travels |
|---|---|---|
| CV checkpoints (image + visit) | 44.8 MB each | tracked in git (below GitHub's 100 MB limit) |
| Tokenizer, `config.json`, metrics | < 1 MB | tracked in git |
| Language-model weights, float16 | 209 MB (4 × ≈54.7 MB) | GitHub Release `nlp-model-v1`, four parts fetched once at start-up |

Start-up bootstrap (`utils/weights.py`):

- downloads `model.safetensors.part0` … `part3` and verifies each part's byte count and SHA-256;
- concatenates them into `model.safetensors.part`, then verifies the assembled file against
  `9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67` and 219,004,814 bytes
  before promoting it with `os.replace` — a dropped connection can never leave a partial checkpoint;
- the split is a workaround for the publishing uplink: GitHub closes an upload request after
  ~25–30 min, which a single 219 MB upload at ~60–90 KB/s never survives, while each 54.7 MB part
  completes in 12–16 minutes (`python -m nlp.split_asset` reproduces it);
- guards against duplicate downloads with an exclusive lock file;
- writes a marker so later restarts skip both the download and the hashing;
- never replaces an existing local export (the float32 checkpoint produced by `nlp.training`);
- degrades gracefully: if the fetch is impossible the vision model, fusion and reports still work,
  the language model is reported as unavailable, and a **Retry weight download** button appears on
  the Technical Information page.

Deployment differences, each verified locally:

| Change | Why | Evidence |
|---|---|---|
| CPU-only PyTorch wheels in both `requirements.txt` copies | no GPU on the free tier, and Cloud reads the copy next to the entrypoint first | wheel-only resolution checked for `cp312-manylinux_2_28_x86_64` |
| float16 checkpoint loaded as float16 | keeps the process under the 1 GB free-tier limit | 12-note parity: max \|Δscore\| 0.0032, **0** threshold flips, identical top label |
| `packages.txt` → `libgomp1` | OpenMP runtime needed by CPU PyTorch | required by the wheel |
| `.streamlit/config.toml` (root + app folder) | theme, 20 MB upload cap, no file watcher | matches `CV_MAX_UPLOAD_MB` |

Estimated footprint on the free tier: ≈ 350 MB idle, ≈ 550 MB after a vision analysis,
≈ 850 MB with both models resident — inside the guaranteed 1 GB.

`DEPLOY.md` contains the one-click deployment URL, the exact settings and a troubleshooting table.

---

## 10. Honest limitations

- Vision labels are check-up-level keywords inherited by photographs — not lesion annotations.
- Dental Caries CV performance is weak (AUROC ≈ 0.66).
- Only colour photographs are in scope; radiographs are blocked.
- NLP labels are regex-derived from diagnosis text, not clinician annotations.
- No true patient ID exists; grouped split uses note text, so leakage cannot be fully excluded.
- Rare NLP labels have very small test support.
- Fusion is not validated against clinician adjudication and produces no combined probability.
- No calibration, external validation, or prospective study has been performed.
- This is an educational research prototype, **not a medical device**.

---

## 11. How to run

```powershell
cd E:\Dental_Project\Multimodal_Dental_Assistant
python -m streamlit run app.py        # or scripts\run_app.cmd
python -m pytest -q                  # or scripts\run_tests.cmd
python -m nlp.training --force       # reproduce NLP training (or scripts\train_nlp.cmd)
python -m cv.training --verify       # verify CV artifacts (or scripts\verify_cv.cmd)
```

---

## 12. Preservation statement

- `E:\Dental_Project\Original_Project` remains byte-for-byte identical to the supplied project
  (all 20 files hash-identical; only transient `__pycache__` files differ).
- The original CV inference module is vendored unchanged.
- No original file was deleted, renamed, moved, or overwritten.
- All new code, artifacts, and reports live under `Multimodal_Dental_Assistant/`.




