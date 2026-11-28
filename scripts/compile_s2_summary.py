#!/usr/bin/env python
"""
Compile S2 (S2a and S2b) summaries and all-runs tables directly from raw prediction files
in results/preds/s2a_*/ and results/preds/s2b_*/.
Strictly follows Integrity Rule 3.
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import PREDS_DIR, TABLES_DIR, LANGUAGES
from src.evaluate import compute_metrics, aggregate_metrics, bootstrap_ci

def compile_s2_exp(exp_prefix):
    dirs = glob.glob(os.path.join(PREDS_DIR, f"{exp_prefix}_*"))
    runs = []
    all_files = []
    for d in dirs:
        held_out = os.path.basename(d).replace(f"{exp_prefix}_", "")
        files = glob.glob(os.path.join(d, "*.csv"))
        all_files.extend(files)
        for f in files:
            pdf = pd.read_csv(f)
            fname = os.path.basename(f)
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
                "held_out": held_out,
                "rep": int(rep),
                "fold": int(fold),
                "seed": int(seed),
                "file": fname
            })
            runs.append(m)

    if not runs:
        print(f"No runs found for {exp_prefix}")
        return

    mdf = pd.DataFrame(runs)
    mdf.to_csv(os.path.join(TABLES_DIR, f"s2_{exp_prefix}_all_runs.csv"), index=False)
    print(f"Saved {len(mdf)} runs to results/tables/s2_{exp_prefix}_all_runs.csv")

    summary_rows = []
    for (held_out, model_name), grp in mdf.groupby(["held_out", "model"]):
        agg = aggregate_metrics(grp.to_dict("records"))
        agg["held_out"] = held_out
        agg["model"] = model_name

        # Pool predictions for bootstrap CI
        model_files = [f for f in all_files if os.path.basename(f).startswith(f"{model_name}_seed") and f"{exp_prefix}_{held_out}" in f]
        if model_files:
            pooled = pd.concat([pd.read_csv(f) for f in model_files], ignore_index=True)
            yt = pooled["y_true"].values
            yp = pooled["y_prob"].values
            if len(np.unique(yt)) > 1:
                lo, hi = bootstrap_ci(
                    yt, yp,
                    lambda y_t, y_p: f1_score(y_t, (y_p >= 0.5).astype(int), average="macro", zero_division=0),
                    n_boot=1000, seed=0
                )
            else:
                lo, hi = np.nan, np.nan
            agg["ci_lo"] = lo
            agg["ci_hi"] = hi
        summary_rows.append(agg)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(TABLES_DIR, f"s2_{exp_prefix}_summary.csv"), index=False)
    print(f"\n=== S2 ({exp_prefix}) Summary ===")
    cols = ["held_out", "model", "macro_f1_mean", "macro_f1_std", "ci_lo", "ci_hi", "accuracy_mean", "roc_auc_mean", "n_runs"]
    print(summary_df[[c for c in cols if c in summary_df.columns]].sort_values(["held_out", "model"]).to_string(index=False))

if __name__ == "__main__":
    compile_s2_exp("s2a")
    compile_s2_exp("s2b")

