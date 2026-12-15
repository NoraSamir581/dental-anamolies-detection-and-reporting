# Dental anomalies detection and reporting

Dental radiograph/clinical workflow work for the DEPI graduation project, plus a
complete multimodal assistant built on top of it.

## Contents

| Path | What it is |
|---|---|
| `dental_cv.ipynb`, `dental_cv_image_model.ipynb` | Original computer-vision notebooks |
| `dental-nlp.ipynb`, `chatbotipynb.ipynb` | Original NLP notebooks |
| `dental_cv_module.py`, `dental_image_model_config.json` | Original CV module and model config |
| `complete_dataset.csv`, `dataset.md` | Dataset description and records |
| [`Multimodal_Dental_Assistant/`](Multimodal_Dental_Assistant/) | **Delivered application**: Streamlit UI, trained vision + language models, decision-level fusion, PDF/JSON/Markdown reports, tests |

## Multimodal Dental Assistant

Dentivue reads colour dental photographs with a trained ResNet18, reads clinical
notes with a fine-tuned BiomedBERT classifier, and integrates both with an explicit
decision-level fusion layer. See [`Multimodal_Dental_Assistant/README.md`](Multimodal_Dental_Assistant/README.md)
for architecture, real held-out metrics, limitations and the test report.

**Run locally**

```bash
pip install -r requirements.txt          # repository root (CPU wheels)
streamlit run Multimodal_Dental_Assistant/app.py
```

**Deploy** — [`Multimodal_Dental_Assistant/DEPLOY.md`](Multimodal_Dental_Assistant/DEPLOY.md)
documents the Streamlit Community Cloud setup (main file path, Python 3.12, the
209 MB checkpoint split into four parts of the `nlp-model-v1` release and verified
part-by-part and as a whole before it is used). A root `streamlit_app.py` shim also
starts the app when Streamlit's default main-file path is used.

> Research and educational prototype. Model outputs are possible-finding summaries,
> not diagnoses, and must not be used to make treatment decisions. The vision model
> supports colour photographs only; radiographs are out of scope.
