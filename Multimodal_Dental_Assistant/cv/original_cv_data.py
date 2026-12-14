"""
cv_data.py -- data-side tooling for CV-01 / DATA-01 (dataset verification, leakage-safe split).

dental_cv_module.py stays the inference/preprocessing contract. This module holds what the notebook needs
*before* training and is importable/testable outside Colab. Only numpy / pandas / PIL / sklearn are
required (no torch).

Why it exists (found by inspecting the supplied Photographs.zip):
  * the ONLY metadata in the images is the filename  PPPP-CCC-NN.jpg  (patient-checkup-image);
  * 24.6 % of the 8,319 photographs are byte-identical copies filed under other checkups and, for 848
    distinct images, under *other patient IDs*. A split "by patient" therefore still leaks the same
    picture into train and test. `patient_groups` links patients that share an image and the split
    keeps each linked group together.

CLI:
    python cv_data.py inventory --photos DIR --out DIR
    python cv_data.py mapping   --photos DIR --meta complete_dataset.csv --out DIR
    python cv_data.py fallback  --photos DIR --out DIR      # writes cv_artifacts/dental_image_model_config.json (model unavailable)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image

import dental_cv_module as cv_module    # the module written in section 3.1

PHOTO_NAME = re.compile(r"^(\d{4})-(\d{3})-(\d{2})\.(?:jpe?g)$", re.IGNORECASE)
DEFAULT_FOLDS = (14, 3, 3)          # train / val / test folds out of 20 (70/15/15 of groups)
SEED = 42


# ===========================================================================
# 1. Inventory
# ===========================================================================
def parse_photo_name(name: str) -> Optional[dict]:
    """'0237-001-02.jpg' -> {patient_id: 237, checkup_no: 1, image_no: 2, checkup_id: '0237-001'}."""
    m = PHOTO_NAME.match(os.path.basename(str(name)).strip())
    if not m:
        return None
    pid, cno, ino = (int(x) for x in m.groups())
    return {"patient_id": pid, "checkup_no": cno, "image_no": ino, "checkup_id": f"{pid:04d}-{cno:03d}"}


def build_inventory(photo_dir: str | Path) -> pd.DataFrame:
    """One row per image file: parsed ids, format, size, sha256. Raises if nothing matches the naming scheme."""
    root = Path(photo_dir)
    rows, skipped = [], []
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        parsed = parse_photo_name(p.name)
        if parsed is None:
            skipped.append(p.name)
            continue
        data = p.read_bytes()
        with Image.open(p) as im:
            rows.append({"file": p.name, **parsed, "format": im.format, "mode": im.mode,
                         "width": im.width, "height": im.height, "size_bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()})
    if not rows:
        raise ValueError(f"no files named PPPP-CCC-NN.jpg found in {root}")
    inv = pd.DataFrame(rows)
    inv.attrs["skipped_files"] = skipped
    return inv


def duplicate_summary(inv: pd.DataFrame) -> dict:
    g = inv.groupby("sha256").agg(n=("file", "size"), patients=("patient_id", "nunique"),
                                  checkups=("checkup_id", "nunique"))
    dup = g[g.n > 1]
    return {
        "unique_images": int(len(g)),
        "files": int(len(inv)),
        "redundant_copies": int(len(inv) - len(g)),
        "files_in_exact_duplicate_groups": int(dup.n.sum()),
        "duplicate_groups": int(len(dup)),
        "groups_same_checkup_only": int(((dup.checkups == 1)).sum()),
        "groups_across_checkups_same_patient": int(((dup.checkups > 1) & (dup.patients == 1)).sum()),
        "groups_across_patients": int((dup.patients > 1).sum()),
        "files_in_cross_patient_groups": int(dup[dup.patients > 1].n.sum()),
        "largest_group": int(dup.n.max()) if len(dup) else 1,
    }


# ===========================================================================
# 2. Leakage-safe grouping and split
# ===========================================================================
def patient_groups(inv: pd.DataFrame) -> pd.Series:
    """patient_id -> group_id. Patients that share a byte-identical image end up in the same group
    (connected components, union-find). Patients without shared images are singleton groups."""
    parent = {int(p): int(p) for p in inv.patient_id.unique()}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, pats in inv.groupby("sha256").patient_id.unique().items():
        pats = [int(p) for p in pats]
        for other in pats[1:]:
            ra, rb = find(pats[0]), find(other)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return pd.Series({p: find(p) for p in parent}, name="group_id").sort_index()


def grouped_folds(groups: pd.Series, patient_stratum: Optional[pd.Series] = None, n_folds: int = 20,
                  seed: int = SEED, stratum_rank: Optional[Callable[[str], int]] = None) -> pd.Series:
    """patient_id -> fold (0..n_folds-1), assigning whole groups to folds.

    patient_stratum (optional, patient_id -> str) is aggregated per group (rarest member stratum by
    `stratum_rank`, else alphabetical) and used to stratify, so rare labels are spread over folds.
    Strata too small for `n_folds` are pooled into 'other' (same rule as the original notebook).
    """
    from sklearn.model_selection import KFold, StratifiedKFold
    ginfo = pd.DataFrame({"group_id": groups})
    gids = np.array(sorted(ginfo.group_id.unique()))
    if patient_stratum is None:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        pairs = splitter.split(gids)
    else:
        rank = stratum_rank or (lambda s: 0)
        per = pd.DataFrame({"group_id": groups, "stratum": patient_stratum.reindex(groups.index).fillna("none")})
        gs = per.groupby("group_id").stratum.apply(lambda s: sorted(s, key=lambda x: (rank(x), x))[0]).reindex(gids)
        gs = gs.where(gs.map(gs.value_counts()) >= n_folds, "other")
        pairs = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(gids, gs.values)
    gfold = pd.Series(-1, index=gids)
    for k, (_, idx) in enumerate(pairs):
        gfold.iloc[idx] = k
    out = groups.map(gfold).astype(int)
    out.name = "fold"
    return out


def fold_to_split(fold: pd.Series, split_folds: tuple[int, int, int] = DEFAULT_FOLDS) -> pd.Series:
    n_tr, n_va, _ = split_folds
    return fold.map(lambda k: "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")).rename("split")


def assert_no_leakage(inv: pd.DataFrame, patient_split: pd.Series) -> dict:
    """Raise AssertionError if a patient OR a byte-identical image appears in more than one split."""
    d = inv.assign(split=inv.patient_id.map(patient_split))
    assert d.split.notna().all(), "some images have no split"
    per_patient = d.groupby("patient_id").split.nunique()
    assert (per_patient == 1).all(), "patient present in >1 split"
    per_image = d.groupby("sha256").split.nunique()
    assert (per_image == 1).all(), f"{int((per_image > 1).sum())} identical images present in >1 split"
    return {"patients_in_multiple_splits": 0, "identical_images_in_multiple_splits": 0,
            "images_by_split": d.split.value_counts().to_dict(),
            "patients_by_split": d.groupby("split").patient_id.nunique().to_dict()}


# ===========================================================================
# 3. Label mapping verification (needs complete_dataset.csv)
# ===========================================================================
def verify_label_mapping(meta: pd.DataFrame, inv: pd.DataFrame, min_coverage: float = 0.90) -> dict:
    """Can the photographs on disk be mapped to the metadata rows that carry the labels?

    meta needs: checkup_id, patient_id, photographs (comma-separated file names, optionally with a folder
    prefix) and, optionally, anomalies_en. Matching is by file *basename*. Nothing is guessed: files that do
    not match are reported, not repaired.
    """
    need = {"checkup_id", "patient_id", "photographs"}
    if not need <= set(meta.columns):
        raise ValueError(f"metadata is missing columns: {sorted(need - set(meta.columns))}")
    on_disk = set(inv.file)
    refs = []
    for r in meta.itertuples(index=False):
        names = [] if pd.isna(r.photographs) else [os.path.basename(x.strip()) for x in str(r.photographs).split(",") if x.strip()]
        for n in names:
            refs.append((r.checkup_id, int(r.patient_id), n))
    ref_df = pd.DataFrame(refs, columns=["checkup_id", "patient_id", "file"])
    ref_df["found"] = ref_df.file.isin(on_disk)

    def ck(c):  # '0001-001' or '1-1' -> (1, 1)
        a, b = str(c).split("-")[:2]
        return int(a), int(b)

    parsed = ref_df.file.map(parse_photo_name)
    name_ok = parsed.notna()
    name_matches_ids = pd.Series(False, index=ref_df.index)
    for i in ref_df.index[name_ok]:
        pr = parsed[i]
        name_matches_ids[i] = (pr["patient_id"] == ref_df.at[i, "patient_id"]) and \
                              ((pr["patient_id"], pr["checkup_no"]) == ck(ref_df.at[i, "checkup_id"]))
    referenced = set(ref_df.file)
    labelled = meta[meta.anomalies_en.notna()] if "anomalies_en" in meta.columns else None
    cov = float(ref_df.found.mean()) if len(ref_df) else 0.0
    res = {
        "meta_checkups": int(len(meta)),
        "photo_references_in_meta": int(len(ref_df)),
        "references_found_on_disk": int(ref_df.found.sum()),
        "reference_coverage": round(cov, 4),
        "references_not_on_disk": int((~ref_df.found).sum()),
        "disk_files_not_referenced_by_meta": int(len(on_disk - referenced)),
        "referenced_names_not_following_PPPP-CCC-NN": int((~name_ok).sum()),
        "referenced_names_whose_ids_disagree_with_meta": int((name_ok & ~name_matches_ids).sum()),
        "coverage_threshold": min_coverage,
        "mapping_ok": bool(cov >= min_coverage and int((name_ok & ~name_matches_ids).sum()) == 0),
    }
    if labelled is not None:
        lab_ids = set(labelled.checkup_id)
        sub = ref_df[ref_df.checkup_id.isin(lab_ids)]
        have = sub[sub.found].checkup_id.nunique()
        res.update({"labelled_checkups": int(len(lab_ids)), "labelled_checkups_with_>=1_photo_on_disk": int(have),
                    "labelled_checkups_with_no_photo_on_disk": int(len(lab_ids) - have)})
    return res


# ===========================================================================
# 4. Quality table + fallback config (no labels, no torch)
# ===========================================================================
def quality_table(inv: pd.DataFrame, photo_dir: str | Path) -> pd.DataFrame:
    rows = []
    for f in inv.file:
        img, info = cv_module.load_image(Path(photo_dir) / f)
        q = cv_module.compute_quality(img, None, (info["original_width"], info["original_height"]))
        rows.append({"file": f, **q["metrics"]})
    return inv.merge(pd.DataFrame(rows), on="file")


def build_fallback_config(inv: pd.DataFrame, qual: pd.DataFrame, split: pd.Series, reason: str) -> dict:
    """dental_image_model_config.json for the explicitly-labelled 'model unavailable' state (A1 fallback)."""
    d = qual.assign(split=qual.patient_id.map(split))
    qt = cv_module.derive_quality_thresholds(d[d.split == "train"])
    dups = duplicate_summary(inv)
    return {
        "module_version": cv_module.MODULE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_available": False,
        "unavailable_reason": reason,
        "backbone": None,
        "labels": [],
        "candidate_labels": [],
        "label_info": {},
        "preprocessing": cv_module.PREPROCESSING,
        "quality_thresholds": qt,
        "input_scope": {"supported_modalities": list(cv_module.DEFAULT_SUPPORTED_MODALITIES),
                        "grayscale_chroma_p95_max": cv_module.GRAYSCALE_CHROMA_P95_MAX,
                        "basis": "only colour photographs were supplied; radiographs unverified"},
        "training": {"seed": SEED, "trained": False,
                     "quality_threshold_split": "duplicate-aware patient-group split, folds %s of %d; thresholds from train only"
                                                % (DEFAULT_FOLDS, sum(DEFAULT_FOLDS)),
                     "debug_subset": False},
        "dataset": {"name": "Casangels Oro-dental Dataset (COde) - photographs only",
                    "n_photographs": int(len(inv)), "n_patients": int(inv.patient_id.nunique()),
                    "n_checkups_with_photos": int(inv.checkup_id.nunique()),
                    "duplicates": dups,
                    "label_provenance": "no label file was supplied with the photographs",
                    "license_note": "NOT YET VERIFIED (DS-01)"},
    }


# ===========================================================================
# CLI
# ===========================================================================
def _write_inventory(inv: pd.DataFrame, out: Path, write: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    groups = patient_groups(inv)
    folds = grouped_folds(groups, None, sum(DEFAULT_FOLDS), SEED)
    split = fold_to_split(folds)
    inv = inv.assign(group_id=inv.patient_id.map(groups), split=inv.patient_id.map(split))
    if write:
        out.mkdir(parents=True, exist_ok=True)
        inv.to_csv(out / "photo_inventory.csv", index=False)
    return inv, split


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inventory", "mapping", "fallback"):
        sp = sub.add_parser(name)
        sp.add_argument("--photos", required=True)
        sp.add_argument("--out", required=True)
        if name == "mapping":
            sp.add_argument("--meta", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    inv = build_inventory(a.photos)
    inv, split = _write_inventory(inv, out, write=a.cmd != "fallback")   # fallback: artifact dir gets the config only
    leak = assert_no_leakage(inv, split)
    if a.cmd == "inventory":
        rep = {"files": len(inv), "patients": int(inv.patient_id.nunique()), "checkups": int(inv.checkup_id.nunique()),
               "formats": inv.format.value_counts().to_dict(), "modes": inv["mode"].value_counts().to_dict(),
               "max_side_px": int(inv[["width", "height"]].max().max()), "skipped_files": inv.attrs.get("skipped_files", []),
               "duplicates": duplicate_summary(inv), "split_leakage_check": leak,
               "n_groups": int(inv.group_id.nunique())}
        (out / "dataset_verification.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif a.cmd == "mapping":
        meta = pd.read_csv(a.meta)
        rep = verify_label_mapping(meta, inv)
        (out / "label_mapping_verification.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["mapping_ok"] else 2
    else:
        qual = quality_table(inv, a.photos)
        reason = ("classifier not trained: no label file (complete_dataset.csv) was available to map the supplied "
                  "photographs to labels, so no supervised training or evaluation was possible; image validation "
                  "and quality checks only")
        cfg = build_fallback_config(inv, qual, split, reason)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dental_image_model_config.json").write_text(json.dumps(cfg, indent=2, default=float), encoding="utf-8")
        print("wrote", out / "dental_image_model_config.json", "| model_available =", cfg["model_available"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
