#!/usr/bin/env python
"""
S3 — Shortcut ablations (LR and IndicBERTv2, S1 folds of repeat 0):
(a) Format-only model (no words)
(b) All placeholders deleted in train and test
(c) Raw `text` instead of `text_normalized`
(d) Top 5 highest-weight LR tokens per language masked in test only
Run: python scripts/s3_ablation.py
"""
import os, sys, re, warnings, time
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, TEXT_COL, TEXT_RAW_COL, LABEL_COL,
    PREDS_DIR, TABLES_DIR, LOG_FILE, PLACEHOLDERS, LANGUAGES
)
from src.evaluate import compute_metrics, save_preds, aggregate_metrics
from src.models_classical import FormatXGB, LRModel

EXP = "s3"
os.makedirs(os.path.join(PREDS_DIR, EXP), exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
rep = 0
fold_col = f"fold_r{rep}"

ablation_metrics = []

# ─── (a) Format-only model ──────────────────────────────────────────────────
print("\n[S3a] Format-only model ...")
for fold in range(N_FOLDS):
    val_col = f"val_r{rep}_f{fold}"
    test_mask = df[fold_col] == fold
    train_mask = (~test_mask) & (df[val_col] == 0)
    val_mask = (~test_mask) & (df[val_col] == 1)

    train = df[train_mask]
    val = df[val_mask]
    test = df[test_mask]

    for seed in SEEDS:
        model = FormatXGB(seed=seed)
        model.fit(train[TEXT_COL], train[LABEL_COL].values, val[TEXT_COL], val[LABEL_COL].values)
        y_pred = model.predict(test[TEXT_COL])
        y_prob = model.predict_proba(test[TEXT_COL])
        m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
        m.update({"ablation": "format_only", "model": "format_xgb", "fold": fold, "seed": seed})
        ablation_metrics.append(m)

# ─── (b) No placeholders ────────────────────────────────────────────────────
print("\n[S3b] Placeholders deleted ...")
def remove_placeholders(text):
    for ph in PLACEHOLDERS:
        text = text.replace(ph, "")
    return re.sub(r"\s+", " ", text).strip()

df_no_ph = df.copy()
df_no_ph["text_no_ph"] = df_no_ph[TEXT_COL].apply(remove_placeholders)

for fold in range(N_FOLDS):
    val_col = f"val_r{rep}_f{fold}"
    test_mask = df_no_ph[fold_col] == fold
    train_mask = (~test_mask) & (df_no_ph[val_col] == 0)
    val_mask = (~test_mask) & (df_no_ph[val_col] == 1)

    train = df_no_ph[train_mask]
    val = df_no_ph[val_mask]
    test = df_no_ph[test_mask]

    for seed in SEEDS:
        model = LRModel(seed=seed)
        model.fit(train["text_no_ph"].tolist(), train[LABEL_COL].values,
                  val["text_no_ph"].tolist(), val[LABEL_COL].values)
        y_pred = model.predict(test["text_no_ph"].tolist())
        y_prob = model.predict_proba(test["text_no_ph"].tolist())
        m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
        m.update({"ablation": "no_placeholders", "model": "lr", "fold": fold, "seed": seed})
        ablation_metrics.append(m)

# ─── (c) Raw text instead of text_normalized ────────────────────────────────
print("\n[S3c] Raw text ablation ...")
for fold in range(N_FOLDS):
    val_col = f"val_r{rep}_f{fold}"
    test_mask = df[fold_col] == fold
    train_mask = (~test_mask) & (df[val_col] == 0)
    val_mask = (~test_mask) & (df[val_col] == 1)

    train = df[train_mask]
    val = df[val_mask]
    test = df[test_mask]

    for seed in SEEDS:
        model = LRModel(seed=seed)
        model.fit(train[TEXT_RAW_COL].tolist(), train[LABEL_COL].values,
                  val[TEXT_RAW_COL].tolist(), val[LABEL_COL].values)
        y_pred = model.predict(test[TEXT_RAW_COL].tolist())
        y_prob = model.predict_proba(test[TEXT_RAW_COL].tolist())
        m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
        m.update({"ablation": "raw_text", "model": "lr", "fold": fold, "seed": seed})
        ablation_metrics.append(m)

# ─── (d) Top 5 highest-weight tokens masked in test only ────────────────────
print("\n[S3d] Top-5 tokens masked in test ...")
for fold in range(N_FOLDS):
    val_col = f"val_r{rep}_f{fold}"
    test_mask = df[fold_col] == fold
    train_mask = (~test_mask) & (df[val_col] == 0)
    val_mask = (~test_mask) & (df[val_col] == 1)

    train = df[train_mask]
    val = df[val_mask]
    test = df[test_mask]

    for seed in SEEDS:
        model = LRModel(seed=seed)
        model.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                  val[TEXT_COL].tolist(), val[LABEL_COL].values)
        
        # Identify top 5 positive tokens once per trained model
        pos_feats, _ = model.top_features(n=50)
        top_tokens = [w for w, _ in pos_feats if len(w) > 2][:5]
        
        masked_test_texts = []
        for txt in test[TEXT_COL]:
            for tok in top_tokens:
                txt = txt.replace(tok, " ")
            masked_test_texts.append(re.sub(r"\s+", " ", txt).strip())

        y_pred = model.predict(masked_test_texts)
        y_prob = model.predict_proba(masked_test_texts)
        m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
        m.update({"ablation": "mask_top5_tokens", "model": "lr", "fold": fold, "seed": seed})
        ablation_metrics.append(m)

res_df = pd.DataFrame(ablation_metrics)
res_df.to_csv(os.path.join(TABLES_DIR, "s3_ablation_all_runs.csv"), index=False)

summary = res_df.groupby(["ablation", "model"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
summary.to_csv(os.path.join(TABLES_DIR, "s3_ablation_summary.csv"), index=False)
print("\n=== S3 Summary ===")
print(summary.to_string(index=False))

with open(LOG_FILE, "a") as f:
    f.write("\n## S3 — Shortcut Ablations\n")
    f.write(summary.to_string(index=False))
    f.write("\n")

print("\n[DONE] S3 complete.")
