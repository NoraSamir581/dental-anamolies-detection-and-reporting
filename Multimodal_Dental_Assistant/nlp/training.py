"""Faithful BiomedBERT training + export pipeline.

Reproduces the original notebook's architecture and training logic:
- microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
- multi-label sigmoid/BCE, class weights sqrt(neg/pos)
- embeddings + first 8 encoder layers frozen
- grouped 70/15/15 split on the note text (no patient ID exists in the CSV)
- 10 epochs, best validation macro-F1, per-label threshold search on validation
and then exports every artifact needed for reloadable inference.

Usage (from the project root):
    python -m nlp.training --epochs 10 --batch-size 8 --grad-accum 2
    python -m nlp.training --smoke          # tiny 1-epoch pipeline check (separate dir)

The script refuses to overwrite an existing exported model unless --force is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Keep HF downloads inside the project before importing transformers.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

os.environ.setdefault("HF_HOME", str(config.CACHE_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nlp import preprocessing as pp  # noqa: E402


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_and_prepare(csv_path: Path, min_count: int = 30):
    df = pd.read_csv(csv_path)
    n_raw = len(df)
    df, y, labels, counts, n_before = pp.format_target(df, min_count=min_count)
    df["text_raw"] = df.apply(pp.join_columns, axis=1).apply(pp.clean_input)
    df = df.reset_index(drop=True)
    if y.shape[0] != len(df):
        raise RuntimeError("Target matrix and dataframe are misaligned")
    return df, y, labels, counts, n_raw, n_before


def grouped_split(df: pd.DataFrame, seed: int = 42):
    from sklearn.model_selection import GroupShuffleSplit

    groups = df["patient_record"].fillna("__missing_patient_record__")
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    trainval_idx, test_idx = next(g1.split(df, groups=groups))
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed)
    tr, va = next(g2.split(df.iloc[trainval_idx], groups=groups.iloc[trainval_idx]))
    train_idx, val_idx = trainval_idx[tr], trainval_idx[va]
    grp = lambda idx: set(groups.iloc[idx])
    assert not (grp(train_idx) & grp(val_idx))
    assert not (grp(train_idx) & grp(test_idx))
    assert not (grp(val_idx) & grp(test_idx))
    return train_idx, val_idx, test_idx


class MultiLabelDataset:
    def __init__(self, texts, targets, tokenizer, max_len: int):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=False)
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.targets[i]
        return item


def collate(batch, pad_id: int = 0):
    import torch

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), max_len), dtype=torch.long)
    token_type = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.tensor(np.stack([item["labels"] for item in batch]), dtype=torch.float32)
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention[i, :n] = torch.tensor(item["attention_mask"], dtype=torch.long)
        if "token_type_ids" in item:
            token_type[i, :n] = torch.tensor(item["token_type_ids"], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "token_type_ids": token_type,
        "labels": labels,
    }


def _to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def evaluate_probs(model, dataset, batch_size: int, device, collate_fn):
    import torch

    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = collate_fn([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
            batch = _to_device(batch, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs, axis=0)


def metrics_block(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray, labels: list[str]) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                                 hamming_loss, precision_score, recall_score, roc_auc_score)

    preds = (probs >= thresholds[None, :]).astype(int)
    per_label = []
    for j, label in enumerate(labels):
        yt = y_true[:, j]
        yp = preds[:, j]
        item = {
            "label": label,
            "support": int(yt.sum()),
            "predicted_positive": int(yp.sum()),
            "threshold": float(thresholds[j]),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
        }
        try:
            item["auroc"] = float(roc_auc_score(yt, probs[:, j])) if len(np.unique(yt)) > 1 else None
        except Exception:
            item["auroc"] = None
        try:
            item["average_precision"] = float(average_precision_score(yt, probs[:, j])) if yt.sum() else None
        except Exception:
            item["average_precision"] = None
        per_label.append(item)
    return {
        "per_label": per_label,
        "micro_f1": float(f1_score(y_true, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "micro_precision": float(precision_score(y_true, preds, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, preds, average="micro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, preds)),
        "hamming_accuracy": float(1.0 - hamming_loss(y_true, preds)),
        "hamming_loss": float(hamming_loss(y_true, preds)),
        "n_samples": int(len(y_true)),
    }


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray, labels: list[str]) -> np.ndarray:
    from sklearn.metrics import f1_score

    grid = np.array(config.NLP_THRESHOLD_GRID, dtype=float)
    thresholds = []
    for j in range(len(labels)):
        y = y_true[:, j]
        if y.sum() == 0:
            thresholds.append(0.5)
            continue
        scores = [f1_score(y, (probs[:, j] >= t).astype(int), zero_division=0) for t in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    return np.array(thresholds, dtype=float)


def reliability_from_f1(f1: float, support: int) -> str:
    if support < 15:
        return "insufficient_support"
    if f1 >= 0.80:
        return "good"
    if f1 >= 0.65:
        return "acceptable"
    return "weak"


def train(args) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    _log(f"loading dataset: {args.csv}")
    df, y, labels, counts, n_raw, n_before = load_and_prepare(Path(args.csv), args.min_label_count)
    _log(f"rows: {n_raw} -> {n_before} with labels -> {len(df)} kept; labels={len(labels)}")
    _log("label counts: " + json.dumps(counts))

    train_idx, val_idx, test_idx = grouped_split(df, args.seed)
    _log(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        _log(f"  {name} supports: {dict(zip(labels, y[idx].sum(axis=0).tolist()))}")

    if args.smoke:
        rng = np.random.default_rng(args.seed)
        train_idx = rng.choice(train_idx, size=min(64, len(train_idx)), replace=False)
        val_idx = rng.choice(val_idx, size=min(32, len(val_idx)), replace=False)
        test_idx = rng.choice(test_idx, size=min(32, len(test_idx)), replace=False)
        _log("SMOKE MODE: tiny subsets, 1 epoch. Never report these numbers as final.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(labels),
        problem_type="multi_label_classification",
        id2label={i: lab for i, lab in enumerate(labels)},
        label2id={lab: i for i, lab in enumerate(labels)},
    )
    for p in model.bert.embeddings.parameters():
        p.requires_grad = False
    for layer in model.bert.encoder.layer[: args.freeze_layers]:
        for p in layer.parameters():
            p.requires_grad = False
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(f"trainable parameters: {trainable/1e6:.1f}M of {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    pos = y[train_idx].sum(axis=0)
    neg = len(train_idx) - pos
    pos_weight = torch.tensor(np.sqrt(neg / np.maximum(pos, 1)), dtype=torch.float32, device=device)
    _log("pos_weight: " + json.dumps({lab: round(float(w), 3) for lab, w in zip(labels, pos_weight.cpu())}))

    train_ds = MultiLabelDataset(df["text_raw"].iloc[train_idx], y[train_idx], tokenizer, args.max_len)
    val_ds = MultiLabelDataset(df["text_raw"].iloc[val_idx], y[val_idx], tokenizer, args.max_len)
    test_ds = MultiLabelDataset(df["text_raw"].iloc[test_idx], y[test_idx], tokenizer, args.max_len)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "_best_state.pt"
    history = []
    best_macro = -1.0
    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_ds))
        running = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        epoch_start = time.time()
        for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
            idxs = order[start:start + args.batch_size]
            batch = collate([train_ds[int(i)] for i in idxs], pad_id=tokenizer.pad_token_id or 0)
            batch = _to_device(batch, device)
            yb = batch.pop("labels")
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                logits = model(**batch).logits
                loss = loss_fn(logits.float(), yb) / args.grad_accum
            scaler.scale(loss).backward()
            running += float(loss.detach().cpu()) * args.grad_accum
            n_batches += 1
            if step % args.grad_accum == 0 or step == math.ceil(len(order) / args.batch_size):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            if step % 50 == 0:
                _log(f"epoch {epoch} step {step}/{math.ceil(len(order)/args.batch_size)} loss={running/max(1,n_batches):.4f}")

        val_probs = evaluate_probs(model, val_ds, args.eval_batch_size, device, collate)
        val_thr = np.full(len(labels), 0.5)
        val_metrics = metrics_block(y[val_idx], val_probs, val_thr, labels)
        macro = val_metrics["macro_f1"]
        entry = {
            "epoch": epoch,
            "train_loss": running / max(1, n_batches),
            "val_macro_f1_at_0_5": macro,
            "val_micro_f1_at_0_5": val_metrics["micro_f1"],
            "seconds": round(time.time() - epoch_start, 1),
            "global_step": global_step,
        }
        history.append(entry)
        _log(f"epoch {epoch}: loss={entry['train_loss']:.4f} val_macro_f1@0.5={macro:.4f} ({entry['seconds']}s)")
        if macro > best_macro:
            best_macro = macro
            torch.save(model.state_dict(), best_path)
            _log(f"  saved new best state (macro_f1={macro:.4f})")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _log(f"training complete in {(time.time()-start_time)/60:.1f} min; best val macro-F1@0.5={best_macro:.4f}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    val_probs = evaluate_probs(model, val_ds, args.eval_batch_size, device, collate)
    thresholds = tune_thresholds(y[val_idx], val_probs, labels)
    _log("tuned thresholds: " + json.dumps({lab: round(float(t), 2) for lab, t in zip(labels, thresholds)}))
    val_metrics = metrics_block(y[val_idx], val_probs, thresholds, labels)
    test_probs = evaluate_probs(model, test_ds, args.eval_batch_size, device, collate)
    test_metrics = metrics_block(y[test_idx], test_probs, thresholds, labels)
    _log(f"TEST micro-F1={test_metrics['micro_f1']:.4f} macro-F1={test_metrics['macro_f1']:.4f} "
         f"subset_acc={test_metrics['subset_accuracy']:.4f}")

    # ------------------------------------------------------------------ export
    model_dir = out_dir / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir))
    _log(f"exported model + tokenizer to {model_dir}")

    label_info = {}
    for item in test_metrics["per_label"]:
        label_info[item["label"]] = {
            "threshold": item["threshold"],
            "threshold_source": "per-label threshold maximising F1 on the validation split",
            "reliability": reliability_from_f1(item["f1"], item["support"]),
            "test_f1": item["f1"],
            "test_precision": item["precision"],
            "test_recall": item["recall"],
            "test_auroc": item["auroc"],
            "test_average_precision": item["average_precision"],
            "n_test_positive": item["support"],
            "val_support": int(y[val_idx][:, labels.index(item["label"])].sum()),
        }

    try:
        import platform
        import transformers
        env = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        }
    except Exception:
        env = {}

    cfg = {
        "module_version": config.APP_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": "BertForSequenceClassification (multi-label, sigmoid)",
        "base_model": args.base_model,
        "model_available": True,
        "max_length": args.max_len,
        "labels": labels,
        "label_order": "alphabetical (MultiLabelBinarizer.classes_) - identical to training",
        "thresholds": {lab: float(t) for lab, t in zip(labels, thresholds)},
        "label_info": label_info,
        "metrics": {
            "validation": val_metrics,
            "test": test_metrics,
        },
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "freeze_layers": args.freeze_layers,
            "loss": "BCEWithLogitsLoss with pos_weight=sqrt(neg/pos)",
            "split": "GroupShuffleSplit on patient_record text, 70/15/15, random_state=42",
            "best_epoch": int(max(history, key=lambda h: h["val_macro_f1_at_0_5"])["epoch"]),
            "best_val_macro_f1_at_0_5": best_macro,
            "training_minutes": round((time.time() - start_time) / 60, 2),
            "smoke_run": bool(args.smoke),
        },
        "dataset": {
            "name": "COde clinical notes (complete_dataset.csv)",
            "n_raw_rows": n_raw,
            "n_labelled_rows": n_before,
            "n_used_rows": len(df),
            "n_patients_proxy": int(df["patient_record"].nunique()),
            "label_counts": {k: int(v) for k, v in counts.items()},
            "label_source": "regex rules over the diagnosis column (not an input feature)",
            "note": "No true patient identifier exists in the CSV; grouping uses the note text.",
        },
        "preprocessing": {
            "sections": pp.INPUT_COLS,
            "markers": "sec_<column> <text|missing>",
            "cleaner": "original clean_input: lowercase, strip URLs/emails/phones/non-ASCII/#/digits/punctuation",
            "rule_based_extraction": "separate supporting feature; never mixed into model predictions",
        },
        "environment": env,
        "limitations": [
            "Labels are keyword-derived from diagnosis text, not clinician annotations.",
            "No true patient ID: group split uses note text; patient leakage cannot be fully excluded.",
            "No external validation.",
            "Rare labels have unstable thresholds and low support.",
            "Scores are sigmoid model outputs, not calibrated clinical probabilities.",
        ],
    }

    (out_dir / "nlp_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({
        "validation": val_metrics,
        "test": test_metrics,
        "label_counts": {k: int(v) for k, v in counts.items()},
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
    }, indent=2), encoding="utf-8")
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# NLP artifact\n\n"
        f"- Base model: `{args.base_model}`\n"
        "- Architecture: BertForSequenceClassification, 11 sigmoid outputs\n"
        "- Labels: " + ", ".join(f"`{l}`" for l in labels) + "\n"
        "- Load with `nlp.NLPModel()` or `AutoModelForSequenceClassification.from_pretrained('model')`.\n"
        "- Thresholds are in `nlp_config.json`; they were tuned on the validation split.\n"
        "- Scores are model outputs, not calibrated probabilities and not diagnoses.\n",
        encoding="utf-8",
    )
    try:
        best_path.unlink()
    except OSError:
        pass
    _log(f"export complete: {out_dir}")
    return cfg


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(config.ORIGINAL_PROJECT / "complete_dataset.csv"))
    p.add_argument("--output", default=str(config.NLP_ARTIFACT_DIR))
    p.add_argument("--base-model", default=config.NLP_BASE_MODEL)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-len", type=int, default=config.NLP_MAX_LEN)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--freeze-layers", type=int, default=8)
    p.add_argument("--min-label-count", type=int, default=30)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--force", action="store_true", help="overwrite an existing export")
    p.add_argument("--smoke", action="store_true", help="tiny 1-epoch pipeline check")
    args = p.parse_args(argv)
    if args.smoke:
        args.epochs = 1
        args.output = str(Path(args.output) / "_smoke")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.output)
    if (out / "nlp_config.json").exists() and not args.force:
        print(f"Refusing to overwrite {out}. Use --force to retrain.", file=sys.stderr)
        return 2
    cfg = train(args)
    print(json.dumps({
        "output": str(out),
        "labels": cfg["labels"],
        "thresholds": cfg["thresholds"],
        "test_micro_f1": cfg["metrics"]["test"]["micro_f1"],
        "test_macro_f1": cfg["metrics"]["test"]["macro_f1"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
