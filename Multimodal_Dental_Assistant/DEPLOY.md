# Deploying Dentivue on Streamlit Community Cloud

Everything the hosted app needs is already in this repository. Nothing has to be
uploaded by hand.

| Item | Where it lives | Notes |
|---|---|---|
| Application code | `Multimodal_Dental_Assistant/` | main file: `Multimodal_Dental_Assistant/app.py` |
| CV checkpoints (2 × 44.8 MB) | `Multimodal_Dental_Assistant/artifacts/cv/*.pt` | tracked in git |
| Language-model tokenizer + `config.json` | `Multimodal_Dental_Assistant/artifacts/nlp/model/` | tracked in git |
| Language-model weights (209 MB, float16) | GitHub Release `nlp-model-v1`, four parts (`model.safetensors.part0` … `part3`) | downloaded once at start-up, each part verified, then the assembled file verified |
| Python dependencies | `requirements.txt` (app folder **and** repository root) | both CPU-only: the cloud build looks in the app directory first |
| System packages | `packages.txt` (app folder and repository root) | `libgomp1` — a bare list of package names only; **Streamlit passes every line to `apt-get`, so a `#` comment fails the build** |
| Streamlit settings | `.streamlit/config.toml` (root and app folder) | theme, upload limit |
| Root entry point | `streamlit_app.py` | runs `Multimodal_Dental_Assistant/app.py`, so Streamlit's default main-file path also works |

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

> If the main file path is left at Streamlit's default, the root `streamlit_app.py`
> shim starts the real app anyway. Setting it explicitly to
> `Multimodal_Dental_Assistant/app.py` is still the recommended configuration.

> The same screen is reachable from <https://share.streamlit.io> → **Create app** →
> **Deploy a public app from GitHub**.

## 2. What happens on the first page load

1. Streamlit runs `app.py`, which calls `utils.weights.ensure_nlp_weights()`.
2. The four release parts (`model.safetensors.part0` … `part3`, ≈ 54.7 MB each) are
   streamed into `artifacts/nlp/model/model.safetensors.parts/`. Each part is checked
   against its own byte count and SHA-256 as soon as it arrives.
3. The verified parts are concatenated into `model.safetensors.part`, and that file is
   promoted to `model.safetensors` only after its size (219,004,814 bytes) and full
   SHA-256 `9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67` match.
   The whole step takes about 15–20 s on the free tier behind a spinner; a dropped
   connection can never leave a corrupt checkpoint, and the four parts are deleted.
4. A marker file (`model.weights.json`) is written next to the checkpoint; later page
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
  0.0032, no decision-threshold flips, identical top label on every note.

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
python -m nlp.export_fp16            # writes artifacts/nlp/model_fp16/model.safetensors

# 2. split it into the four release parts and print their hashes
python -m nlp.split_asset            # writes artifacts/nlp/model_fp16/parts/
                                     # and prints a ready-to-paste config.py snippet

# 3. upload the parts as assets of the nlp-model-v1 release, e.g.
#      gh release upload nlp-model-v1 artifacts/nlp/model_fp16/parts/* --clobber

# 4. paste the printed NLP_WEIGHTS_PARTS / NLP_WEIGHTS_SHA256 / NLP_WEIGHTS_BYTES
#    into config.py and commit. The next deployment downloads and verifies them.
```

The split exists because GitHub closes an upload request after roughly 25–30 minutes;
at the ~60–90 KB/s uplink available here a single 219 MB upload always timed out,
while a 54.7 MB part completes in 12–16 minutes.

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Language model unavailable" on first load | first download failed | Technical Information → **Retry weight download** |
| App restarts after a while | 12 h of inactivity puts free apps to sleep | open the URL once; the checkpoint is re-fetched if the container was recycled |
| "This app has gone over its resource limits" | > 1 GB RSS | keep the float16 checkpoint and the CPU wheels (they are already configured) |
| "Oh no. Error running app." | wrong main file path, or Python version without PyTorch CPU wheels | set **Main file path** to `Multimodal_Dental_Assistant/app.py` (or leave the default and rely on `streamlit_app.py`), then **Manage app → Settings → Python 3.12** and reboot |
| App is "down" right after deploy, or the build installs CUDA wheels | the cloud build reads the `requirements.txt` **next to the entrypoint**; it used to pin `+cu126` | both requirements files are CPU-only now — redeploy with the current `main` |
| Build log shows `E: Unable to locate package #` / `installer returned a non-zero exit code` | a `packages.txt` with `#` comments: Cloud feeds every line to `apt-get`, so the comments are treated as package names | both `packages.txt` files are now a bare `libgomp1` line — keep them comment-free |
| Build fails on `torch==2.14.1+cpu` | Python version without a CPU wheel | use Python 3.12 in Advanced settings |
| Upload rejected | file above 20 MB | `maxUploadSize` in `.streamlit/config.toml` |
