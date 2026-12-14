# NLP artifact

- Base model: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`
- Architecture: BertForSequenceClassification, 11 sigmoid outputs
- Labels: `caries`, `developmental_anomaly`, `discoloration`, `impaction`, `malocclusion`, `missing_teeth`, `periodontal`, `previous_treatment`, `pulp_disease`, `residual_root`, `tooth_structure_defect`
- Load with `nlp.NLPModel()` or `AutoModelForSequenceClassification.from_pretrained('model')`.
- Thresholds are in `nlp_config.json`; they were tuned on the validation split.
- Scores are model outputs, not calibrated probabilities and not diagnoses.
