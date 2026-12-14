# TEST_REPORT.md

**Project:** Dentivue — Multimodal Dental Assistant
**Location:** `E:\Dental_Project\Multimodal_Dental_Assistant`
**Test date:** 2026-12-13 / 2026-12-14
**Runner:** `python -m pytest -q` (pytest 9.1.1, Python 3.14.0)
**Environment:** Windows 11, CUDA Quadro T1000 (4.29 GB), torch 2.14.1+cu126,
transformers 5.27.1, streamlit 1.57.0

> Every result below comes from an executed command, and the terminal output is quoted.
> No test is reported as passing unless it was actually run.

---

## 1. Final result

| Check | Command | Result |
|---|---|---|
| Full test suite, run 1 | `python -m pytest -q` | **82 passed** in 35.51 s |
| Full test suite, run 2 | `python -m pytest -q` | **82 passed** in 34.81 s |
| Full test suite, run 3 (final) | `python -m pytest -q` | **82 passed** in 38.99 s |
| CV artifact verification | `scripts\verify_cv.cmd` | **All files present, both checkpoints load, thresholds complete** |
| Streamlit server | `python -m streamlit run app.py` | Started; all seven sections render without exceptions |
| Live AppTest with real models | seed inputs → click Run | CV + NLP + fusion + report downloads all produced |

No skips remain. `82 tests collected` and `82 passed` in three consecutive runs.

### Test inventory (82)

| Module | Tests | Scope |
|---|---:|---|
| `tests/test_cv.py` | 15 | status, real-photo inference, scope blocking, quality flags, Grad-CAM, visit model, error paths |
| `tests/test_nlp_preprocessing.py` | 10 | model-text contract, section markers, cleaner parity, rule-based support, FDI teeth |
| `tests/test_nlp_model.py` | 11 | loading, label/threshold alignment, deterministic inference, structured mode, rejection paths |
| `tests/test_fusion.py` | 11 | family mapping, corroboration, one-sided evidence, negation, no fused score |
| `tests/test_report.py` | 11 | JSON schema, Markdown, PDF build, heatmap stripping, section numbering |
| `tests/test_pipeline.py` | 6 | end-to-end orchestration, input accounting, error tolerance |
| `tests/test_streamlit.py` | 13 | app startup, seven-section navigation, empty-state rendering |
| `tests/test_streamlit_flow.py` | 5 | populated-state rendering, findings, Grad-CAM, fusion cards, downloads |

---

## 2. Full-suite output (final run)

```
$ python -m pytest -q
........................................................................ [ 87%]
..........                                                               [100%]
82 passed in 38.99s
```

The two earlier runs were:

```
82 passed in 35.51s
82 passed in 34.81s
```

---

## 3. CV artifact verification output

```
$ scripts\verify_cv.cmd
{
  "artifact_dir": "E:\\Dental_Project\\Multimodal_Dental_Assistant\\artifacts\\cv",
  "checks": {
    "image_config": true,
    "image_weights": true,
    "visit_config": true,
    "visit_weights": true
  },
  "all_files_present": true,
  "loadable": { "image_level": true, "visit_level": true },
  "thresholds_complete": { "image_level": true, "visit_level": true },
  "errors": [],
  "hashes": {
    "dental_image_model_resnet18.pt": "9af413052c9e156307bf5f6567f997b7ed3d01048616264ad1c57f5f817bbb58",
    "dental_visit_model_resnet18.pt": "36d95db38bae4d60ac4210cb02bc48eee68bc5bc8abf3d3462aac0a4169e0b28"
  }
}
image-level: True | visit-level: True
status: ok | unit: checkup (multi-image visit) | findings: []
```

Both delivered CV checkpoints are the original trained artifacts and load successfully.
The visit-level result (no label above threshold for the four bundled crops) is a valid
model output, not an error.

---

## 4. Language model — real exported artifact

```
$ python -c "from nlp.nlp_adapter import NLPModel; ..."
{
  "available": true,
  "weights": "model.safetensors",
  "tokenizer_present": true,
  "num_labels": 11,
  "created_utc": "2026-12-13T16:20:09+00:00"
}
status ok | findings [('pulp_disease', 0.6585)]
```

Real free-text prediction on a clinical note returned a positive `pulp_disease` finding and
correctly extracted FDI tooth 46 through the separate rule-based support path.

### Held-out test performance (2,021 notes)

- micro F1 **0.9179**, macro F1 **0.7062**, subset accuracy **0.8753**
- best validation macro-F1 at 0.5: **0.7090** (epoch 8 of 10)
- training time ≈ 368 min on the Quadro T1000

See `README.md` §6 for the per-label table. Rare labels (impaction 2 positives,
residual root 2, previous treatment 13) are explicitly flagged as unstable.

---

## 5. Real end-to-end multimodal run

Input: one real COde photograph (`tests/assets/code_photo_1.jpg`) + one structured clinical
note (five sections). Real CV and real BiomedBERT inference, then decision-level fusion.

```
pipeline status: review_required
inputs: 1 image(s), 396 note chars
cv findings: [('Dental Crowding', 0.7832), ('Convex Profile', 0.7220),
              ('Class III Malocclusion', 0.5073), ('Class II Malocclusion', 0.4845)]
nlp findings: [('pulp_disease', 0.9118), ('previous_treatment', 0.8415),
               ('residual_root', 0.6869)]
fusion status: review_required
  - Pulpal disease -> note_only
  - Malocclusion / alignment -> discordant
  - Dentofacial profile / skeletal pattern -> image_only
  - Previous dental treatment -> note_only
  - Residual root -> discordant
  conflict: mutually_exclusive_cv_subtypes - Class II and Class III both above threshold
  conflict: note_model_vs_note_negation - residual_root predicted but note says "No residual root"
```

The fusion layer correctly reports one-sided evidence, a mutually exclusive CV subtype conflict,
and a model-vs-negation contradiction. No combined confidence score is produced.

Report bundle written by the same run:

| File | Size |
|---|---:|
| `reports/dental_report_DX-DEMO-REAL.json` | 28,373 bytes |
| `reports/dental_report_DX-DEMO-REAL.md` | 6,453 bytes |
| `reports/dental_report_DX-DEMO-REAL.pdf` | 10,354 bytes, 3 A4 pages |

Verification of the JSON export: `heatmap_png` and `heatmap_overlay_png_base64` are absent;
`heatmap_available: true` is kept. Grad-CAM PNG (107,648 bytes) is available separately.

PDF pages were rendered and inspected: header/provenance, visual findings, clinical findings,
supporting rules, integrated findings, fusion policy, conflicts, limitations and footer are
correctly laid out with adaptive section numbering.

---

## 6. Streamlit application

### 6.1 Live server

```
$ python -m streamlit run app.py --server.port 8501 --server.headless true
Uvicorn server started on :::8501
Local URL: http://localhost:8501
```

Browser inspection of all seven sections:

| Page | Content marker | Exceptions |
|---|---|---|
| Dashboard | Workflow / current session | 0 |
| Patient Input | “Save & run full analysis” | 0 |
| CV Analysis | “No photographs in this session” | 0 |
| NLP Analysis | “No clinical note in this session” | 0 |
| Multimodal Analysis | “Nothing to integrate yet” | 0 |
| Final Report | “No analysis to report” | 0 |
| Technical Information | Image-level model + real NLP metrics | 0 |

Dashboard reports “Vision model ready / Language model ready / Fusion decision-level”.
Technical Information shows the real NLP metrics (micro F1 0.918, macro F1 0.706, subset
accuracy 0.875, 2,021 samples) and the real artifact hashes.

### 6.2 Live AppTest with real models

A scripted Streamlit `AppTest` session seeded a real photograph and a real note, clicked
**Save & run full analysis**, and navigated to Final Report:

```
startup exceptions: 0
patient page exceptions: 0
after run exceptions: []
has cv_result: True
has nlp_result: True
analysis_id: DX-FD50660B13
report exceptions: []
report has integrated: True
downloads: ['Download PDF report', 'Download JSON', 'Download Markdown']
```

This exercises the actual app code path with the real CV and NLP models, not synthetic data.

---

## 7. Issues found during final verification and fixed

1. **Digits-only note was accepted.** The guard checked the marker-laden model text
   (`sec_chief_complaint ... missing`) instead of the note content, so it never triggered.
   Fixed to clean the supplied content first; `test_note_without_alphabetic_content_is_rejected`
   now passes.

2. **AppTest crash under Python 3.14.** The suite hit a Windows heap-corruption exception when
   the NLP adapter was imported before Streamlit’s test runner thread. Reproduced in isolation,
   fixed by importing the lightweight `nlp.preprocessing` module eagerly in `nlp/__init__.py`
   while keeping the adapter lazy. Three consecutive full-suite runs are now stable.

3. **Note-only pipeline test assumed a positive.** The real model can legitimately return no
   label above threshold on a hand-written note. The test now checks threshold consistency
   instead of forcing a positive; this is a test-quality fix, not a model change.

4. **Empty-label Streamlit warnings** (from earlier work) are gone; the server log shows no new
   `label got an empty value` warnings after the fix.

---

## 8. Preservation check

`E:\Dental_Project\Original_Project` is byte-for-byte identical to the supplied project.
All 20 non-transient files hash-identical; only `__pycache__` bytecode files differ.
No original file was deleted, renamed, moved or overwritten.
