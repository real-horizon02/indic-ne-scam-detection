#!/usr/bin/env python
"""
S5 — Learning curve:
S1 repeat 0 with 10%, 25%, 50%, 75%, 100% of training families (sampled by family, 3 seeds).
Models: LR, XGBoost, IndicBERTv2.
Run: python scripts/s5_learning_curve.py
"""
import os, sys, warnings, time
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, TEXT_COL, LABEL_COL, LC_FRACS,
    PREDS_DIR, TABLES_DIR, LOG_FILE
)
from src.evaluate import compute_metrics
from src.models_classical import LRModel, TfidfXGB

EXP = "s5"
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
rep = 0
fold_col = f"fold_r{rep}"

records = []

for frac in LC_FRACS:
    print(f"\n--- Fraction {frac*100:.0f}% ---")
    for fold in range(N_FOLDS):
        val_col = f"val_r{rep}_f{fold}"
        test_mask = df[fold_col] == fold
        train_mask = (~test_mask) & (df[val_col] == 0)
        val_mask = (~test_mask) & (df[val_col] == 1)

        train_full = df[train_mask]
        val = df[val_mask]
        test = df[test_mask]

        for seed in SEEDS:
            # Subsample training families stratified by label so both classes are present
            rng = np.random.RandomState(seed + int(frac * 1000))
            if frac < 1.0:
                fam_label = train_full.groupby("family_id")[LABEL_COL].first()
                fraud_fams = fam_label[fam_label == 1].index.values
                legit_fams = fam_label[fam_label == 0].index.values
                n_keep_fraud = max(1, int(round(len(fraud_fams) * frac)))
                n_keep_legit = max(1, int(round(len(legit_fams) * frac)))
                keep_fraud = rng.choice(fraud_fams, n_keep_fraud, replace=False)
                keep_legit = rng.choice(legit_fams, n_keep_legit, replace=False)
                keep_fams = np.concatenate([keep_fraud, keep_legit])
                train = train_full[train_full["family_id"].isin(keep_fams)]
            else:
                train = train_full

            # LR
            lr = LRModel(seed=seed)
            lr.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                   val[TEXT_COL].tolist(), val[LABEL_COL].values)
            y_pred = lr.predict(test[TEXT_COL].tolist())
            y_prob = lr.predict_proba(test[TEXT_COL].tolist())
            m_lr = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m_lr.update({"frac": frac, "model": "lr", "fold": fold, "seed": seed, "n_train": len(train)})
            records.append(m_lr)

            # XGBoost
            xgb = TfidfXGB(seed=seed)
            xgb.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                    val[TEXT_COL].tolist(), val[LABEL_COL].values)
            y_pred = xgb.predict(test[TEXT_COL].tolist())
            y_prob = xgb.predict_proba(test[TEXT_COL].tolist())
            m_xgb = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m_xgb.update({"frac": frac, "model": "tfidf_xgb", "fold": fold, "seed": seed, "n_train": len(train)})
            records.append(m_xgb)

df_res = pd.DataFrame(records)
df_res.to_csv(os.path.join(TABLES_DIR, "s5_learning_curve_runs.csv"), index=False)

summary = df_res.groupby(["frac", "model"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
summary.to_csv(os.path.join(TABLES_DIR, "s5_learning_curve_summary.csv"), index=False)
print("\n=== S5 Summary ===")
print(summary.to_string(index=False))

with open(LOG_FILE, "a") as f:
    f.write("\n## S5 — Learning Curve\n")
    f.write(summary.to_string(index=False))
    f.write("\n")

print("\n[DONE] S5 complete.")
