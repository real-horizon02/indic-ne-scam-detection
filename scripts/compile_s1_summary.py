#!/usr/bin/env python
"""
Compile S1 summary and all-runs table directly from raw prediction files in results/preds/s1/.
Strictly follows Integrity Rule 3.
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import PREDS_DIR, TABLES_DIR, SEEDS
from src.evaluate import compute_metrics, aggregate_metrics, bootstrap_ci

s1_files = glob.glob(os.path.join(PREDS_DIR, "s1", "*.csv"))
print(f"Found {len(s1_files)} raw prediction files in results/preds/s1/.")

runs = []
for f in s1_files:
    pdf = pd.read_csv(f)
    fname = os.path.basename(f)
    # Parse model_seedX_rY_foldZ.csv
    parts = fname.replace(".csv", "").split("_")
    model = parts[0]
    if len(parts) >= 2 and parts[1] == "xgb":
        model = f"{parts[0]}_{parts[1]}"
    elif len(parts) >= 2 and parts[1] == "cnn":
        model = f"{parts[0]}_{parts[1]}"
    
    rep = pdf["rep"].iloc[0] if "rep" in pdf.columns else 0
    fold = pdf["fold"].iloc[0] if "fold" in pdf.columns else 0
    seed = pdf["seed"].iloc[0] if "seed" in pdf.columns else 42
    
    y_true = pdf["y_true"].values
    y_pred = pdf["y_pred"].values
    y_prob = pdf["y_prob"].values
    
    m = compute_metrics(y_true, y_pred, y_prob)
    m.update({
        "model": model,
        "rep": int(rep),
        "fold": int(fold),
        "seed": int(seed),
        "file": fname
    })
    runs.append(m)

mdf = pd.DataFrame(runs)
mdf.to_csv(os.path.join(TABLES_DIR, "s1_all_runs.csv"), index=False)
print(f"Saved {len(mdf)} runs to results/tables/s1_all_runs.csv")

# Aggregate by model + Bootstrap CI on pooled predictions
summary_rows = []
for model_name, grp in mdf.groupby("model"):
    agg = aggregate_metrics(grp.to_dict("records"))
    agg["model"] = model_name
    
    # Pool all predictions for this model
    model_files = [f for f in s1_files if os.path.basename(f).startswith(f"{model_name}_seed")]
    if model_files:
        pooled = pd.concat([pd.read_csv(f) for f in model_files], ignore_index=True)
        yt = pooled["y_true"].values
        yp = pooled["y_prob"].values
        lo, hi = bootstrap_ci(
            yt, yp,
            lambda y_t, y_p: f1_score(y_t, (y_p >= 0.5).astype(int), average="macro", zero_division=0),
            n_boot=1000, seed=0
        )
        agg["ci_lo"] = lo
        agg["ci_hi"] = hi
    summary_rows.append(agg)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(TABLES_DIR, "s1_summary.csv"), index=False)
print("\n=== S1 Benchmark Summary ===")
cols = ["model", "macro_f1_mean", "macro_f1_std", "ci_lo", "ci_hi", "accuracy_mean", "roc_auc_mean", "n_runs"]
print(summary_df[[c for c in cols if c in summary_df.columns]].sort_values("macro_f1_mean", ascending=False).to_string(index=False))

