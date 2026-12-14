# Deploying Dentivue on Streamlit Community Cloud

Everything the hosted app needs is already in this repository. Nothing has to be
uploaded by hand.

| Item | Where it lives | Notes |
|---|---|---|
| Application code | `Multimodal_Dental_Assistant/` | main file: `Multimodal_Dental_Assistant/app.py` |
| CV checkpoints (2 × 44.8 MB) | `Multimodal_Dental_Assistant/artifacts/cv/*.pt` | tracked in git |
| Language-model tokenizer + `config.json` | `Multimodal_Dental_Assistant/artifacts/nlp/model/` | tracked in git |
| Language-model weights (209 MB, float16) | GitHub Release `nlp-model-v1` | downloaded once at start-up by `utils/weights.py` |
| Python dependencies | `requirements.txt` (repository root) | CPU-only PyTorch wheel |
| System packages | `packages.txt` (repository root) | `libgomp1` |
| Streamlit settings | `.streamlit/config.toml` (root and app folder) | theme, upload limit |

---

## 1. One-click deploy

Open this pre-filled deployment link while signed in to Streamlit:

```
https://share.streamlit.io/deploy?repository=omaralboghdady/dental-anamolies-detection-and-reporting&branch=main&mainModule=Multimodal_Dental_Assistant/app.py
```

Then:

1. Leave **Repository** and **Branch** as they are.
2. Set **Main file path** to `Multimodal_Dental_Assistant/app.py` (already filled in).
3. Open **Advanced settings → Python version** and choose **3.12**.
4. Click **Deploy**. The first build takes a few minutes (PyTorch CPU wheel ≈ 230 MB).

> The same screen is reachable from <https://share.streamlit.io> → **Create app** →
> **Deploy a public app from GitHub**.

## 2. What happens on the first page load

1. Streamlit runs `app.py`, which calls `utils.weights.ensure_nlp_weights()`.
2. The checkpoint is streamed from the release asset into
   `Multimodal_Dental_Assistant/artifacts/nlp/model/model.safetensors`
   (about 209 MB, usually 10–40 s) behind a spinner.
3. The file is promoted only after its SHA-256
   `9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67` and its exact
   byte count match, so a dropped connection can never leave a corrupt checkpoint.
4. A marker file (`.weights.json`) is written next to the checkpoint; later page
   loads and reruns skip the download and the hashing.

If the download is impossible (egress blocked, GitHub down), the app still starts:
the vision model, the fusion layer and the report generator work, and the language
model is reported as unavailable with a **Retry weight download** button on the
Technical Information page.

## 3. Resource profile on the free tier

| Resource | Value |
|---|---|
| CPU | 1–2 shared cores, no GPU (`torch.cuda.is_available()` is false) |
| RAM, idle | ≈ 350 MB (Streamlit + NumPy/pandas + PyTorch import) |
| RAM, CV analysis | ≈ 550 MB |
| RAM, CV + language model | ≈ 800–900 MB (the float16 checkpoint is loaded as float16) |
| Disk | ≈ 1.2 GB (wheels + checkpoints) |

The free tier guarantees 1 GB of RAM. To stay under it the deployment differs from
the local setup in two ways:

- PyTorch comes from the CPU-only wheel index (`requirements.txt`), not the CUDA build.
- The language model is the float16 export, loaded with `dtype=torch.float16`.
  Regression check against the float32 export on 12 clinical notes: max |Δscore| =
  0.0024, no decision-threshold flips, identical top label on every note.

## 4. Verifying a deployment

```text
Dashboard            "Vision model ready" / "Language model ready"
Technical Info       Models tab shows real thresholds, F1 and SHA-256 values
                     Runtime tab shows "Model weights: Downloaded", size 219.0 MB
Patient Input        upload a colour photograph + write a note → Save & run full analysis
Final Report         Download PDF / JSON / Markdown
```

Expected first-run numbers on the bundled test photograph
(`tests/assets/code_photo_1.jpg`):

| Modality | Example findings |
|---|---|
| Vision | Dental Crowding 0.783, Convex Profile 0.722, Class III 0.507, Class II 0.484 |
| Language | pulp_disease 0.912, previous_treatment 0.842, residual_root 0.687 (structured note) |
| Fusion | `review_required`, 5 integrated families, 2 documented conflicts, no combined score |

## 5. Updating the deployment

Streamlit Cloud redeploys automatically on every push to `main`:

```bash
git add -A
git commit -m "Update Dentivue"
git push origin main
```

## 6. Replacing the published checkpoint

```bash
# 1. rebuild the float16 export (keeps the float32 file untouched)
python -m nlp.export_fp16            # writes artifacts/nlp/model_fp16/

# 2. upload it as a new release asset, then update the two constants in config.py
#      NLP_WEIGHTS_URL, NLP_WEIGHTS_SHA256, NLP_WEIGHTS_BYTES
```

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Language model unavailable" on first load | first download failed | Technical Information → **Retry weight download** |
| App restarts after a while | 12 h of inactivity puts free apps to sleep | open the URL once; the checkpoint is re-fetched if the container was recycled |
| "This app has gone over its resource limits" | > 1 GB RSS | keep the float16 checkpoint and the CPU wheels (they are already configured) |
| Build fails on `torch==2.14.1+cpu` | Python version without a CPU wheel | use Python 3.12 in Advanced settings |
| Upload rejected | file above 20 MB | `maxUploadSize` in `.streamlit/config.toml` |
