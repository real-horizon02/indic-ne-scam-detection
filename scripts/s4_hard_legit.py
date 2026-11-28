#!/usr/bin/env python
"""
S4 — Hard legit evaluation.
Re-score predictions from S1 and S2a on fraud rows + only non-chat legit rows
(police_advisory, personal_money_legit, bank_alert).
Reports false-alarm rate on police_advisory separately.
If a language has < 30 such legit test rows in a fold set, report 'not evaluable (n = ...)'.
Run: python scripts/s4_hard_legit.py
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from src.config import PREDS_DIR, TABLES_DIR, LEGIT_HARD, LANGUAGES, LOG_FILE
from src.evaluate import compute_metrics

os.makedirs(TABLES_DIR, exist_ok=True)

print("Starting S4 Hard Legit Evaluation ...", flush=True)

# ─── 1. Re-score S1 predictions ─────────────────────────────────────────────
s1_files = glob.glob(os.path.join(PREDS_DIR, "s1", "*.csv"))
print(f"Found {len(s1_files)} S1 prediction files.")

s1_hard_metrics = []
police_fa_records = []

for f in s1_files:
    pdf = pd.read_csv(f)
    fname = os.path.basename(f)
    parts = fname.replace(".csv", "").split("_")
    model = parts[0]
    
    # Filter: fraud OR category in LEGIT_HARD
    is_fraud = pdf["y_true"] == 1
    is_hard_legit = pdf["category"].isin(LEGIT_HARD)
    hard_mask = is_fraud | is_hard_legit
    
    sub = pdf[hard_mask]
    n_hard_legit = is_hard_legit.sum()
    
    # Overall hard legit evaluation
    if len(sub) > 0 and len(sub["y_true"].unique()) > 1:
        m = compute_metrics(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
        m.update({"file": fname, "model": model, "eval_type": "s1_pooled_hard_legit", "n_hard_legit": n_hard_legit})
        s1_hard_metrics.append(m)

    # Per-language check
    for lang in LANGUAGES:
        lang_sub = pdf[pdf["language_code"] == lang]
        lang_hard_legit = lang_sub[lang_sub["category"].isin(LEGIT_HARD)]
        n_legit_lang = len(lang_hard_legit)
        
        if n_legit_lang < 30:
            status = f"not evaluable (n = {n_legit_lang})"
            s1_hard_metrics.append({
                "file": fname, "model": model, "language": lang,
                "eval_type": "s1_per_lang_hard_legit",
                "status": status, "n_hard_legit": n_legit_lang, "macro_f1": np.nan
            })
        else:
            lang_hard = lang_sub[(lang_sub["y_true"] == 1) | (lang_sub["category"].isin(LEGIT_HARD))]
            m = compute_metrics(lang_hard["y_true"].values, lang_hard["y_pred"].values, lang_hard["y_prob"].values)
            m.update({
                "file": fname, "model": model, "language": lang,
                "eval_type": "s1_per_lang_hard_legit",
                "status": "evaluable", "n_hard_legit": n_legit_lang
            })
            s1_hard_metrics.append(m)

    # Police advisory false-alarm rate (FAR = FP / total police advisory)
    police = pdf[pdf["category"] == "police_advisory"]
    if len(police) > 0:
        # Ground truth is legit (0). If pred == 1, it's a false alarm (FP)
        fa_count = (police["y_pred"] == 1).sum()
        fa_rate = fa_count / len(police)
        police_fa_records.append({
            "file": fname, "model": model,
            "n_police": len(police), "fa_count": fa_count, "fa_rate": fa_rate
        })

df_hard = pd.DataFrame(s1_hard_metrics)
df_hard.to_csv(os.path.join(TABLES_DIR, "s4_hard_legit_metrics.csv"), index=False)

df_fa = pd.DataFrame(police_fa_records)
if len(df_fa) > 0:
    df_fa.to_csv(os.path.join(TABLES_DIR, "s4_police_advisory_fa_rate.csv"), index=False)
    fa_summary = df_fa.groupby("model")["fa_rate"].agg(["mean", "std", "count"]).reset_index()
    print("\n=== Police Advisory False Alarm Rates ===")
    print(fa_summary.to_string(index=False))

print("\n[DONE] S4 complete.")
