#!/usr/bin/env python
"""
Part C — Leave-One-Fraud-Category-Out (LOFC).

16 runs: each holds out one fraud family as test.
Remaining families = train+val, using 5 fixed legit partitions for val groups.
Models: majority, format_xgb, lr, tfidf_xgb, char_cnn (seeds 42/43/44).
Metrics: recall (fraud), FPR, macro-F1 per held-out category.

Run: python scripts/r3c_lofc.py [--models majority format_xgb lr tfidf_xgb char_cnn]
Outputs:
  results/tables/lofc_all_runs.csv
  results/tables/lofc_summary.csv
  results/tables/lofc_summary.tex
"""
import os, sys, json, argparse, time
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, TEXT_COL, LABEL_COL, PREDS_DIR, TABLES_DIR, LOG_FILE, DIAG_DIR
)
from src.evaluate import compute_metrics, save_preds
from src.models_classical import (
    make_majority_baseline, FormatXGB, LRModel, TfidfXGB
)
from src.models_cnn import CharCNNModel

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(os.path.join(PREDS_DIR, "lofc"), exist_ok=True)

EXP = "lofc"

# Deterministic models only need one seed
DETERMINISTIC_MODELS = {"majority", "format_xgb", "lr", "tfidf_xgb"}


def get_factories():
    return {
        "majority":   lambda seed: make_majority_baseline(),
        "format_xgb": FormatXGB,
        "lr":         LRModel,
        "tfidf_xgb":  TfidfXGB,
        "char_cnn":   CharCNNModel,
    }


def run_lofc_one(model_factory, model_name, df, held_out_fam_id,
                 held_out_legit_fams: list, all_fraud_fams: list,
                 all_legit_fams: list, seed: int):
    """
    One LOFC run:
      Test = held-out fraud family + held-out legit group (from fixed rule).
      Non-test pool = remaining 15 fraud families + remaining legit families.
      Val = selected from non-test (>=2 fraud, >=2 legit).
      Train = non-test minus val.
    """
    test_fraud_set = {held_out_fam_id}
    test_legit_set = set(held_out_legit_fams)
    test_fams = test_fraud_set | test_legit_set

    test_df = df[df["family_id"].isin(test_fams)].copy()
    if len(test_df) == 0:
        return None, None

    non_test_fraud = [f for f in all_fraud_fams if f not in test_fraud_set]
    non_test_legit = [f for f in all_legit_fams if f not in test_legit_set]

    # Deterministic validation selection per seed + family
    rng = np.random.RandomState(seed * 1000 + held_out_fam_id)
    n_vf = max(2, int(len(non_test_fraud) * 0.20))
    n_vl = max(2, int(len(non_test_legit) * 0.15))
    val_fraud = list(rng.choice(non_test_fraud, size=n_vf, replace=False))
    val_legit = list(rng.choice(non_test_legit, size=n_vl, replace=False))
    val_fams = set(val_fraud) | set(val_legit)

    train_fams = (set(non_test_fraud) | set(non_test_legit)) - val_fams
    train_df = df[df["family_id"].isin(train_fams)].copy()
    val_df   = df[df["family_id"].isin(val_fams)].copy()

    if len(train_df) < 10 or len(val_df) < 5:
        return None, None

    t0 = time.time()
    model = model_factory(seed)
    model.fit(
        train_df[TEXT_COL].tolist(), train_df[LABEL_COL].values,
        val_df[TEXT_COL].tolist(),   val_df[LABEL_COL].values,
    )
    y_pred = model.predict(test_df[TEXT_COL].tolist())
    y_prob = model.predict_proba(test_df[TEXT_COL].tolist()) \
             if hasattr(model, "predict_proba") else y_pred.astype(float)
    elapsed = time.time() - t0

    m = compute_metrics(test_df[LABEL_COL].values, y_pred, y_prob)

    # Compute False Positive Rate directly on the held-out legitimate test samples:
    # FPR = FP / (FP + TN)
    cm_fp = m.get("cm_fp", 0)
    cm_tn = m.get("cm_tn", 0)
    fpr = cm_fp / (cm_fp + cm_tn) if (cm_fp + cm_tn) > 0 else float("nan")

    m["fpr_on_legit"] = fpr
    m["model"] = model_name
    m["seed"] = seed
    m["held_out_family_id"] = int(held_out_fam_id)
    m["elapsed_s"] = elapsed

    preds_df = pd.DataFrame({
        "row_id": test_df["row_id"].values,
        "family_id": test_df["family_id"].values,
        "held_out_fraud_family": held_out_fam_id,
        "seed": seed,
        "y_true": test_df[LABEL_COL].values,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "language_code": test_df["language_code"].values,
        "category": test_df["category"].values,
    })
    fname = f"lofc_{model_name}_fam{held_out_fam_id}_seed{seed}.csv"
    preds_df.to_csv(os.path.join(PREDS_DIR, "lofc", fname), index=False)

    return m, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["majority", "format_xgb", "lr", "tfidf_xgb", "char_cnn"])
    args = parser.parse_args()

    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup_v2.parquet"))
    print(f"Loaded: {df.shape[0]} rows")

    # Load legit partitions
    with open(os.path.join(DIAG_DIR, "lofc_legit_partitions.json")) as fh:
        legit_parts_data = json.load(fh)["partitions"]
    # legit_parts_data: {partition_idx_str: {group_idx_str: [fam_ids]}}

    # Fraud family metadata
    fam_label = df.groupby("family_id")["label"].first()
    fam_cat = df.groupby("family_id")["category"].first()
    fraud_fam_ids = sorted(fam_label[fam_label == "fraud"].index.tolist())
    all_legit_fams = sorted(fam_label[fam_label == "legit"].index.tolist())
    n_fraud_fams = len(fraud_fam_ids)
    print(f"Fraud families to hold out: {n_fraud_fams}")

    factories = get_factories()
    all_metrics = []

    for model_name in args.models:
        if model_name not in factories:
            print(f"Unknown model: {model_name}"); continue
        factory = factories[model_name]
        # Deterministic models: run once per partition (seed=42 only)
        seeds_to_run = [42] if model_name in DETERMINISTIC_MODELS else SEEDS

        print(f"\n=== {model_name} ===")
        for held_out_fam_id in fraud_fam_ids:
            cat = fam_cat.get(held_out_fam_id, "unknown")

            # 5 legit partitions: each holds out a fixed subset of legit families
            for part_idx in range(5):
                held_out_legit_grp = legit_parts_data[str(part_idx)][str(part_idx % 5)]

                for seed in seeds_to_run:
                    print(f"  held={cat}(fam{held_out_fam_id}) part={part_idx} seed={seed} ...",
                          end=" ", flush=True)
                    m, _ = run_lofc_one(factory, model_name, df,
                                        held_out_fam_id, held_out_legit_grp,
                                        fraud_fam_ids, all_legit_fams, seed)
                    if m is None:
                        print("SKIPPED (insufficient data)")
                        continue
                    m["category"] = cat
                    m["legit_partition"] = part_idx
                    all_metrics.append(m)
                    print(f"recall={m['fraud_r']:.3f} fpr={m['fpr_on_legit']:.3f} "
                          f"macro_f1={m['macro_f1']:.3f} ({m['elapsed_s']:.1f}s)")

    # Save all runs (merge with existing if present)
    lofc_runs_path = os.path.join(TABLES_DIR, "lofc_all_runs.csv")
    new_runs_df = pd.DataFrame(all_metrics)
    if os.path.exists(lofc_runs_path):
        prev_df = pd.read_csv(lofc_runs_path)
        prev_df = prev_df[~prev_df["model"].isin(args.models)]
        df_runs = pd.concat([prev_df, new_runs_df], ignore_index=True)
    else:
        df_runs = new_runs_df
    df_runs.to_csv(lofc_runs_path, index=False)

    # Summary per category
    grp_cols = ["category", "model"]
    summary_rows = []
    for (cat, model_name), grp in df_runs.groupby(grp_cols):
        row = {
            "category": cat,
            "model": model_name,
            "recall_mean": grp["fraud_r"].mean(),
            "recall_std":  grp["fraud_r"].std(),
            "fpr_mean":    grp["fpr_on_legit"].mean(),
            "fpr_std":     grp["fpr_on_legit"].std(),
            "macro_f1_mean": grp["macro_f1"].mean(),
            "macro_f1_std":  grp["macro_f1"].std(),
            "n_runs": len(grp),
        }
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(TABLES_DIR, "lofc_summary.csv"), index=False)

    # LaTeX table
    tex_cols = ["category", "model", "recall_mean", "recall_std",
                "fpr_mean", "fpr_std", "macro_f1_mean", "macro_f1_std"]
    tex = summary[tex_cols].copy()
    tex_str = tex.to_latex(index=False, float_format="%.3f",
                           caption="Leave-one-fraud-category-out results. "
                                   "Mean \\pm SD over 5 legit partitions.",
                           label="tab:lofc",
                           escape=False)
    with open(os.path.join(TABLES_DIR, "lofc_summary.tex"), "w", encoding="utf-8") as f:
        f.write(tex_str)

    print("\n=== LOFC Summary ===")
    print(summary.to_string(index=False))
    print(f"\n[DONE] LOFC complete. Saved to {TABLES_DIR}/lofc_summary.csv")

