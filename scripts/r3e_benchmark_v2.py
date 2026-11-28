#!/usr/bin/env python
"""
Parts D/E — Main benchmark on new 10×5 partitions.
Validation fix: every val split has ≥2 fraud families (enforced by make_folds_v2).
Identical repeats are not counted independently.
Models: majority, format_xgb, lr, tfidf_xgb (once per partition),
        char_cnn (seeds 42/43/44 per partition).

Run: python scripts/r3e_benchmark_v2.py [--models classical|cnn|all]
Outputs:
  results/preds/s1_v2/<model>_seed<S>_r<R>_fold<K>.csv
  results/tables/s1_v2_all_runs.csv
  results/tables/s1_v2_summary.csv
"""
import os, sys, argparse, time
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, TEXT_COL, LABEL_COL,
    PREDS_DIR, TABLES_DIR, LOG_FILE, DIAG_DIR,
)
from src.evaluate import compute_metrics, save_preds
from src.models_classical import (
    make_majority_baseline, FormatXGB, LRModel, TfidfXGB
)
from src.models_cnn import CharCNNModel
from src.split_v2 import N_REPEATS_V2

EXP = "s1_v2"
# Deterministic models: run once per partition (seed=42), not 3×
DETERMINISTIC_MODELS = {"majority", "format_xgb", "lr", "tfidf_xgb"}
# Note: "majority" and "format_xgb" are entirely deterministic given the data;
# "lr" is deterministic for a fixed seed; "tfidf_xgb" likewise.
# Running them with 3 seeds would yield identical outputs — counted as 1 run.


def run_fold(model_factory, model_name, df, rep, fold, seed, exp=EXP):
    """Train and evaluate one (model, rep, fold, seed) combination."""
    fold_col = f"fold_v2_r{rep}"
    val_col  = f"val_v2_r{rep}_f{fold}"

    test_mask  = df[fold_col] == fold
    train_mask = (~test_mask) & (df[val_col] == 0)
    val_mask   = (~test_mask) & (df[val_col] == 1)

    train = df[train_mask]
    val   = df[val_mask]
    test  = df[test_mask]

    if len(train) < 10 or len(val) < 5 or len(test) < 5:
        print(f"  SKIPPED (train={len(train)}, val={len(val)}, test={len(test)})")
        return None

    t0 = time.time()
    model = model_factory(seed)
    model.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
              val[TEXT_COL].tolist(),   val[LABEL_COL].values)
    y_pred = model.predict(test[TEXT_COL].tolist())
    y_prob = model.predict_proba(test[TEXT_COL].tolist()) \
             if hasattr(model, "predict_proba") else y_pred.astype(float)
    elapsed = time.time() - t0

    m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
    m.update({"model": model_name, "seed": seed, "rep": rep,
               "fold": fold, "elapsed_s": elapsed})

    preds_df = pd.DataFrame({
        "row_id":        test["row_id"].values,
        "rep":           rep, "fold": fold, "seed": seed,
        "language_code": test["language_code"].values,
        "label":         test["label"].values,
        "family_id":     test["family_id"].values,
        "y_true":        test[LABEL_COL].values,
        "y_pred":        y_pred,
        "y_prob":        y_prob,
        "category":      test["category"].values,
    })
    out_dir = os.path.join(PREDS_DIR, exp)
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{model_name}_seed{seed}_r{rep}_fold{fold}.csv"
    preds_df.to_csv(os.path.join(out_dir, fname), index=False)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="classical",
                        choices=["classical", "cnn", "all"])
    parser.add_argument("--reps", nargs="+", type=int,
                        default=list(range(N_REPEATS_V2)),
                        help="Which repeats to run (default: all 10)")
    args = parser.parse_args()

    print("Loading deduplicated_v2 dataset ...", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup_v2.parquet"))
    print(f"  Shape: {df.shape}")

    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(os.path.join(PREDS_DIR, EXP), exist_ok=True)

    factories = {
        "majority":   lambda seed: make_majority_baseline(),
        "format_xgb": FormatXGB,
        "lr":         LRModel,
        "tfidf_xgb":  TfidfXGB,
        "char_cnn":   CharCNNModel,
    }

    if args.models in ("classical", "all"):
        model_names = ["majority", "format_xgb", "lr", "tfidf_xgb"]
    else:
        model_names = []
    if args.models in ("cnn", "all"):
        model_names.append("char_cnn")

    all_metrics = []

    for model_name in model_names:
        factory = factories[model_name]
        # Deterministic models: single seed run
        seeds = [42] if model_name in DETERMINISTIC_MODELS else SEEDS
        note = "1 seed (deterministic)" if model_name in DETERMINISTIC_MODELS \
               else f"{len(seeds)} seeds"
        print(f"\n=== {model_name} ({note}) ===")

        for rep in args.reps:
            for fold in range(N_FOLDS):
                for seed in seeds:
                    print(f"  r{rep}_f{fold} seed={seed} ...", end=" ", flush=True)
                    m = run_fold(factory, model_name, df, rep, fold, seed)
                    if m is not None:
                        print(f"MF1={m['macro_f1']:.3f} recall={m['fraud_r']:.3f} "
                              f"({m['elapsed_s']:.1f}s)")
                        all_metrics.append(m)
                    # Note: for deterministic models, only seed=42 is run.
                    # Identical runs at seed=43/44 would not add independent information.

    # Save all runs (merge with existing runs from other models if present)
    all_runs_path = os.path.join(TABLES_DIR, "s1_v2_all_runs.csv")
    new_runs_df = pd.DataFrame(all_metrics)
    if os.path.exists(all_runs_path):
        prev_df = pd.read_csv(all_runs_path)
        # Drop previous runs of the currently executed models to overwrite with fresh runs
        prev_df = prev_df[~prev_df["model"].isin(model_names)]
        df_runs = pd.concat([prev_df, new_runs_df], ignore_index=True)
    else:
        df_runs = new_runs_df
    df_runs.to_csv(all_runs_path, index=False)

    # Summary per model
    summary_rows = []
    for model_name, grp in df_runs.groupby("model"):
        # Variance decomposition for char_cnn
        if model_name == "char_cnn":
            # Partition variance: mean per (rep, fold) first, then var
            part_means = grp.groupby(["rep", "fold"])["macro_f1"].mean()
            partition_var = float(part_means.var())
            # Seed variance: within each (rep, fold), var across seeds
            seed_vars = grp.groupby(["rep", "fold"])["macro_f1"].var()
            seed_var = float(seed_vars.mean())
        else:
            partition_var = float(grp["macro_f1"].var())
            seed_var = 0.0

        row = {
            "model": model_name,
            "macro_f1_mean":   grp["macro_f1"].mean(),
            "macro_f1_std":    grp["macro_f1"].std(),
            "macro_f1_median": grp["macro_f1"].median(),
            "macro_f1_min":    grp["macro_f1"].min(),
            "macro_f1_max":    grp["macro_f1"].max(),
            "fraud_r_mean":    grp["fraud_r"].mean(),
            "fraud_r_std":     grp["fraud_r"].std(),
            "roc_auc_mean":    grp["roc_auc"].mean(),
            "roc_auc_std":     grp["roc_auc"].std(),
            "partition_var":   partition_var,
            "seed_var":        seed_var,
            "n_runs":          len(grp),
            "n_partitions":    grp.groupby(["rep", "fold"]).ngroups,
        }
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(TABLES_DIR, "s1_v2_summary.csv"), index=False)
    print(f"\nS1 v2 summary:")
    display_cols = ["model", "macro_f1_mean", "macro_f1_std", "macro_f1_median",
                    "macro_f1_min", "macro_f1_max", "n_partitions"]
    print(summary[[c for c in display_cols if c in summary.columns]].to_string(index=False))
    print(f"\n[DONE] Benchmark v2 complete. Results in {TABLES_DIR}/s1_v2_summary.csv")
