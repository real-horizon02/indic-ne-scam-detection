#!/usr/bin/env python
"""
S7 — Error and feature analysis:
All errors of LR (and IndicBERTv2 if available) on S1 and S2a with language, category, text;
summary by category and placeholder presence;
top 20 positive/negative LR coefficients per language.
Run: python scripts/s7_errors.py
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from src.config import PREDS_DIR, TABLES_DIR, DIAG_DIR, LANGUAGES, PLACEHOLDERS
from src.models_classical import LRModel
from src.features import build_tfidf

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(DIAG_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
text_map = dict(zip(df["row_id"], df["text_normalized"]))

# 1. Error analysis from S1 LR seed 42 predictions
lr_preds_s1 = glob.glob(os.path.join(PREDS_DIR, "s1", "lr_seed42_r0_fold*.csv"))
if lr_preds_s1:
    dfs = [pd.read_csv(f) for f in lr_preds_s1]
    all_s1 = pd.concat(dfs, ignore_index=True)
    
    # Identify errors
    errors = all_s1[all_s1["y_true"] != all_s1["y_pred"]].copy()
    errors["text"] = errors["row_id"].map(text_map)
    errors["error_type"] = np.where((errors["y_true"] == 0) & (errors["y_pred"] == 1), "False_Positive", "False_Negative")
    
    # Check placeholders presence in error texts
    for ph in PLACEHOLDERS:
        errors[f"has_{ph.strip('<>')}"] = errors["text"].astype(str).str.contains(ph)
    errors["has_any_placeholder"] = errors[[f"has_{ph.strip('<>')}" for ph in PLACEHOLDERS]].any(axis=1)

    errors.to_csv(os.path.join(TABLES_DIR, "s7_s1_lr_errors.csv"), index=False)
    print(f"Total S1 LR errors: {len(errors)} / {len(all_s1)} ({len(errors)/len(all_s1)*100:.2f}%)")
    
    # Error breakdown by category
    err_cat = errors.groupby(["language_code", "category", "error_type"]).size().reset_index(name="error_count")
    err_cat.to_csv(os.path.join(TABLES_DIR, "s7_s1_errors_by_category.csv"), index=False)
    print("\nErrors by category:")
    print(err_cat.head(15).to_string(index=False))

    # Error breakdown by placeholder presence
    err_ph = errors.groupby(["error_type", "has_any_placeholder"]).size().reset_index(name="count")
    err_ph.to_csv(os.path.join(TABLES_DIR, "s7_s1_errors_by_placeholder.csv"), index=False)
    print("\nErrors by placeholder presence:")
    print(err_ph.to_string(index=False))

# 2. Top 20 positive and negative LR features per language
print("\nComputing top 20 LR features per language ...")
feature_records = []
for lang in LANGUAGES:
    sub = df[df["language_code"] == lang]
    if len(sub) == 0:
        continue
    lr = LRModel(seed=42)
    # fit on full language data to inspect global features for that language
    val_sz = max(1, int(len(sub) * 0.15))
    tr = sub.iloc[val_sz:]
    va = sub.iloc[:val_sz]
    lr.fit(tr["text_normalized"].tolist(), tr["label_binary"].values,
           va["text_normalized"].tolist(), va["label_binary"].values)
    pos, neg = lr.top_features(n=20)
    for rank, (tok, coef) in enumerate(pos):
        feature_records.append({"language": lang, "type": "positive (fraud)", "rank": rank+1, "token": tok, "weight": coef})
    for rank, (tok, coef) in enumerate(neg):
        feature_records.append({"language": lang, "type": "negative (legit)", "rank": rank+1, "token": tok, "weight": coef})

df_feats = pd.DataFrame(feature_records)
df_feats.to_csv(os.path.join(TABLES_DIR, "s7_top20_lr_features_per_lang.csv"), index=False)
print("Top features per language saved to results/tables/s7_top20_lr_features_per_lang.csv")

print("\n[DONE] S7 complete.")
