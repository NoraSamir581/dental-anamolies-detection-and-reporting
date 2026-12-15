# TEST_REPORT.md

**Project:** Dentivue — Multimodal Dental Assistant
**Location:** `E:\Dental_Project\Multimodal_Dental_Assistant`
**Test date:** 2026-12-13 … 2026-12-14 (local), plus the deployment verification of 2026-12-14
**Runner:** `python -m pytest -q` (pytest 9.1.1, Python 3.14.0)
**Environment:** Windows 11, CUDA Quadro T1000 (4.29 GB), torch 2.14.1+cu126,
transformers 5.27.1, streamlit 1.68.0, starlette 1.0.0

> Every result below comes from an executed command, and the terminal output is quoted.
> No test is reported as passing unless it was actually run.

---

## 1. Final result

| Check | Command | Result |
|---|---|---|
| Full test suite, run 1 | `python -m pytest -q` | **99 passed** in 32.15 s |
| Full test suite, run 2 | `python -m pytest -q` | **99 passed** in 35.30 s |
| Full test suite, run 3 | `python -m pytest -q` | **99 passed** in 32.00 s |
| CV artifact verification | `scripts\verify_cv.cmd` | All files present, both checkpoints load, thresholds complete |
| Streamlit server (local) | `python -m streamlit run app.py` | Started; all seven sections render without exceptions |
| Live AppTest with real models | seed inputs → click Run | CV + NLP + fusion + report downloads all produced |
| Cold start without NLP weights | simulated cloud checkout | Checkpoint downloaded, verified, loaded as float16, real prediction returned |
| Real GitHub release download | 4 parts from `nlp-model-v1` | Downloaded, per-part and assembled hash verified, float16 load, prediction, AppTest |
| Degraded start (download blocked) | simulated cloud checkout | App starts with 0 exceptions, language model reported unavailable |

No skips remain. `99 tests collected` and `99 passed` in three consecutive runs.

### Test inventory (99)

| Module | Tests | Scope |
|---|---:|---|
| `tests/test_cv.py` | 15 | status, real-photo inference, scope blocking, quality flags, Grad-CAM, visit model, error paths |
| `tests/test_nlp_preprocessing.py` | 10 | model-text contract, section markers, cleaner parity, rule-based support, FDI teeth |
| `tests/test_nlp_model.py` | 11 | loading, label/threshold alignment, deterministic inference, structured mode, rejection paths |
| `tests/test_fusion.py` | 11 | family mapping, corroboration, one-sided evidence, negation, no fused score |
| `tests/test_report.py` | 11 | JSON schema, Markdown, PDF build, heatmap stripping, section numbering |
| `tests/test_pipeline.py` | 6 | end-to-end orchestration, input accounting, error tolerance |
| `tests/test_weights.py` | 14 | single-file download, 4-part download/assembly, per-part and full SHA-256, size checks, cache marker, lock cleanup, failure paths, split tool round-trip, safetensors dtype parsing |
| `tests/test_streamlit.py` | 13 | app startup, seven-section navigation, empty-state rendering |
| `tests/test_streamlit_flow.py` | 5 | populated-state rendering, findings, Grad-CAM, fusion cards, downloads |
| `tests/test_deployment.py` | 3 | CPU-only requirements parity between the two copies, root entry-point shim, comment-free `packages.txt` |

---

## 2. Full-suite output (final three runs)

```
$ python -m pytest -q
........................................................................ [ 75%]
........................                                                 [100%]
99 passed in 32.15s

$ python -m pytest -q
99 passed in 35.30s

$ python -m pytest -q
99 passed in 32.00s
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

## 7. Deployment verification

The hosted target is Streamlit Community Cloud: CPU only, Python 3.12, 1 GB of guaranteed RAM,
and a `git clone` of the public repository as the only input. Three scenarios were reproduced
locally: two on a copy of the project that contains **no** language-model weights, and one against
the real published GitHub release assets.

### 7.1 Cold start (weights fetched and verified)

```
checkout has weights: False
tracked model files: ['config.json', 'tokenizer.json', 'tokenizer_config.json']
bootstrap: {'status': 'downloaded', 'bytes': 219004814,
            'sha256': '9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67'}
header dtype: F16
status available: True
findings: [('caries', 0.8562)]
loaded dtype: torch.float16
second call: present verified: True
app exceptions: []
weights report: {'status': 'present', 'bytes': 219004814, 'verified': True}
```

The second call was made with the source file renamed away, proving the cache marker — not the
network — satisfied it.

### 7.2 Degraded start (download blocked)

```
bootstrap error: Could not download the language-model checkpoint from
                 http://127.0.0.1:9/unreachable-model after 1 attempt
weights present: False
app exceptions: []
dashboard warning: True
weights report: unavailable
technical page exceptions: []
technical shows weights section: True
retry button: ['Retry weight download']
```

The vision path, the fusion layer and the report generator remain usable; the language model is
reported as unavailable with a retry control.

### 7.3 Float16 parity (why the hosted checkpoint is safe)

`python -m nlp.export_fp16`, 12 clinical notes, all 11 labels, thresholds from validation:

```
bytes   219004814
sha256  9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67
max |delta| 0.003170   mean |delta| 0.000260
threshold flips 0 / 132
```

Top label identical on 12/12 notes. Earlier exploratory check with a wider note set showed the
same picture (max |Δ| 0.0032, 0 flips on 110 label decisions).

### 7.4 Real published release assets (no URL override)

The bootstrap was then run against the actual `nlp-model-v1` release, not a local stand-in. The
release carries four parts because a single 219 MB upload always exceeded GitHub's ~25–30 min
request limit on the available uplink (two attempts ended with HTTP 408).

```
checkout weights present: False
url: https://github.com/omaralboghdady/dental-anamolies-detection-and-reporting/releases/download/nlp-model-v1
expected bytes: 219004814
status: downloaded
bytes: 219004814 | expected: 219004814
sha256: 9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67
sha256 matches config: True
verified: True | source: .../nlp-model-v1/model.safetensors.part0 ... model.safetensors.part3
download+verify: 163.0s  (1.28 MB/s)
header dtype: F16
status available: True
findings: [('caries', 0.8562)]
loaded dtype: torch.float16
app exceptions: []
sidebar ready: True
weights report: {'status': 'present', 'verified': True, 'bytes': 219004814}
technical exceptions: []
integrity line: True
```

Each of the four parts was verified against its own byte count and SHA-256 during the download; the
concatenated file was then verified against the full SHA-256 above. The four parts and the lock file
were removed afterwards, and the Technical Information page reports
"SHA-256 matches the published release asset".

---

## 8. Issues found during verification and fixed

1. **Digits-only note was accepted.** The guard checked the marker-laden model text
   (`sec_chief_complaint ... missing`) instead of the note content, so it never triggered.
   Fixed to clean the supplied content first; `test_note_without_alphabetic_content_is_rejected`
   now passes.

2. **AppTest crash under Python 3.14.** The suite hit a Windows heap-corruption exception when
   the NLP adapter was imported before Streamlit's test runner thread. Reproduced in isolation,
   fixed by importing the lightweight `nlp.preprocessing` module eagerly in `nlp/__init__.py`
   while keeping the adapter lazy. Three consecutive full-suite runs are now stable.

3. **Note-only pipeline test assumed a positive.** The real model can legitimately return no
   label above threshold on a hand-written note. The test now checks threshold consistency
   instead of forcing a positive; this is a test-quality fix, not a model change.

4. **`file://` downloads reported a false HTTP failure.** `urllib`'s response for a local file
   has `status = None`, which the first version treated as an error, and then read a
   non-existent `reason` attribute. Caught by `tests/test_weights.py::test_download_verifies_and_promotes`;
   the status check now accepts `None` and raises its own message for real HTTP errors.

5. **Transformers silently upcasts a float16 checkpoint.** `from_pretrained(dir)` returned
   `float32` parameters from a `F16` safetensors file, so the memory saving would have been lost
   while the download stayed 209 MB. The adapter now reads the safetensors header
   (`utils.weights.safetensors_dtype`) and passes `dtype=torch.float16` when the file is stored
   as `F16`. Verified: `loaded dtype: torch.float16`.

6. **Empty-label Streamlit warnings** (from earlier work) are gone; the server log shows no new
   `label got an empty value` warnings after the fix.

7. **A single 219 MB release upload could not complete.** Two attempts ended with HTTP 408 after
   ~26 minutes (83 KB/s, 132 MB sent) because GitHub closes the request. The checkpoint is now
   published as four parts of ~54.7 MB, each hashed on its own
   (`python -m nlp.split_asset`), and the bootstrap verifies every part before assembling them.
   The real download was then verified end-to-end (§7.4).

8. **The cache marker claimed integrity it had not checked.** A checkpoint whose marker matched
   was reported as `verified: True` regardless of which file it was, so the Technical page could
   call the local float32 export "SHA-256 verified" against the release hash. The marker path now
   compares the recorded hash with the published SHA-256 and reports
   `verified: False / local artifact` when they differ (seen live: fp32 export →
   `verified: False`, release asset → `verified: True`).

9. **Streamlit Cloud installed the CUDA wheels.** The platform looks for `requirements.txt` in the
   directory of the entrypoint *before* the repository root, so the hosted build read
   `Multimodal_Dental_Assistant/requirements.txt` — which still pinned `torch==2.14.1+cu126` with
   the CUDA index. On a GPU-less container that pulls ~3 GB of CUDA libraries and the app goes
   down. Both requirements files are now CPU-only (the GPU build is documented as an optional
   local step), `packages.txt` is mirrored next to the entrypoint as well, and
   `tests/test_deployment.py` fails if the two files drift apart.

10. **The requirements pinned a Streamlit older than the tested one.** The environment the app was
    verified on runs Streamlit 1.68.0 with `starlette 1.0.0` / `uvicorn 0.46.0`, while the shipped
    pin was 1.57.0, which lets pip choose a different (and on Community Cloud known-broken)
    starlette. The pins now name the tested versions, the static-server trio is pinned explicitly,
    and the full CPU set was resolved wheel-only for `cp312-manylinux_2_28_x86_64` with
    `pip install --dry-run --only-binary=:all: --python-version 3.12 --platform manylinux_2_28_x86_64`.

11. **`packages.txt` comments broke the apt step.** Community Cloud feeds *every line* of
    `packages.txt` to `apt-get`, so the explanatory `#` comments became package names and the
    build died with `E: Unable to locate package #` → `installer returned a non-zero exit code`,
    leaving the app at "Oh no. Error running app." (read from the Cloud build log on 2026-12-15).
    Both `packages.txt` files are now a bare `libgomp1` line, and
    `test_packages_txt_contains_only_apt_package_names` fails on any comment, blank-line payload or
    whitespace so this cannot regress.

---

## 9. Preservation check

`E:\Dental_Project\Original_Project` is byte-for-byte identical to the supplied project.
All 20 non-transient files hash-identical; only `__pycache__` bytecode files differ.
No original file was deleted, renamed, moved or overwritten.



