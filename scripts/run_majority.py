#!/usr/bin/env python
"""
Run Majority-class baseline across all 15 folds × 3 seeds.
Saves predictions to results/preds/s1/majority_seed<N>_r<R>_fold<K>.csv
and appends to results/tables/s1_all_runs.csv.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from src.config import SEEDS, N_FOLDS, N_REPEATS, TEXT_COL, LABEL_COL, PREDS_DIR, TABLES_DIR
from src.evaluate import compute_metrics, save_preds
from src.models_classical import MajorityBaseline

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
os.makedirs(os.path.join(PREDS_DIR, "s1"), exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

metrics_list = []
for rep in range(N_REPEATS):
    fold_col = f"fold_r{rep}"
    for fold in range(N_FOLDS):
        val_col = f"val_r{rep}_f{fold}"
        test_mask = df[fold_col] == fold
        train_mask = (~test_mask) & (df[val_col] == 0)
        
        train = df[train_mask]
        test = df[test_mask]
        
        for seed in SEEDS:
            model = MajorityBaseline(seed=seed)
            model.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values)
            y_pred = model.predict(test[TEXT_COL].tolist())
            y_prob = model.predict_proba(test[TEXT_COL].tolist())
            
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m.update({
                "model": "majority", "seed": seed, "rep": rep, "fold": fold, "elapsed_s": 0.01
            })
            metrics_list.append(m)
            
            preds_df = pd.DataFrame({
                "row_id": test["row_id"].values,
                "rep": rep, "fold": fold, "seed": seed,
                "language_code": test["language_code"].values,
                "label": test["label"].values,
                "y_true": test[LABEL_COL].values,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "category": test["category"].values,
            })
            save_preds(preds_df, "s1", "majority", seed, fold, rep)

mdf = pd.DataFrame(metrics_list)
runs_path = os.path.join(TABLES_DIR, "s1_all_runs.csv")
if os.path.exists(runs_path):
    existing = pd.read_csv(runs_path)
    combined = pd.concat([existing, mdf], ignore_index=True)
    combined.to_csv(runs_path, index=False)
else:
    mdf.to_csv(runs_path, index=False)

print(f"Majority baseline completed: {len(metrics_list)} runs saved.")
print(f"Mean Macro-F1: {mdf['macro_f1'].mean():.4f}")

