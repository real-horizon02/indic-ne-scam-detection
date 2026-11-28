#!/usr/bin/env python
"""
Part G — Grouping sensitivity analysis.

Rebuilds family assignments at LaBSE thresholds {0.75, 0.80, 0.85, 0.90}
and char TF-IDF thresholds {0.80, 0.85, 0.90}, reports family counts for all,
and reruns LR + format_xgb on the new 10×5 CV for each setting.

NOTE: Family counts cannot exceed 69 without new data (the original
grouping at thresholds used in the paper produces 69 families). Lower
thresholds merge more families (fewer total); higher thresholds split more
(fewer merges, more families up to the number of unique templates). This
limit is recorded as a limitation.

Run: python scripts/r3g_sensitivity.py [--labse_only] [--tfidf_only]
Outputs:
  results/tables/sensitivity_family_counts.csv
  results/tables/sensitivity_family_counts.tex
  results/tables/sensitivity_lr_results.csv
  results/tables/sensitivity_lr_results.tex
  results/tables/sensitivity_format_results.csv
"""
import os, sys, argparse, time
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    TEXT_COL, LABEL_COL, TABLES_DIR, DIAG_DIR, N_FOLDS,
    LABSE_FAMILY_THRESHOLD, TFIDF_SIM_THRESHOLD,
)
from src.evaluate import compute_metrics
from src.models_classical import LRModel, FormatXGB
from src.split_v2 import make_folds_v2, N_REPEATS_V2

os.makedirs(TABLES_DIR, exist_ok=True)

LABSE_THRESHOLDS  = [0.75, 0.80, 0.85, 0.90]
TFIDF_THRESHOLDS  = [0.80, 0.85, 0.90]

# Original thresholds (baseline)
ORIG_LABSE  = LABSE_FAMILY_THRESHOLD   # 0.80
ORIG_TFIDF  = TFIDF_SIM_THRESHOLD      # 0.85


def rebuild_families(df_dedup: pd.DataFrame,
                     labse_threshold: float,
                     tfidf_threshold: float,
                     legit_tmpl_pairs: list) -> np.ndarray:
    """Rebuild family IDs with new thresholds using same union-find logic."""
    from src.split import UnionFind, _tfidf_merge
    N = len(df_dedup)
    uf = UnionFind(N)
    tmpl_to_rows = df_dedup.groupby("template_id").indices

    # Rule 1: same template_id
    for tid, idxs in tmpl_to_rows.items():
        for i in range(1, len(idxs)):
            uf.union(idxs[0], idxs[i])

    # Rule 2: fraud same category
    from src.config import LABEL_COL
    fraud_df = df_dedup[df_dedup[LABEL_COL] == 1]
    for cat, grp in fraud_df.groupby("category"):
        idxs = grp.index.tolist()
        for i in range(1, len(idxs)):
            uf.union(idxs[0], idxs[i])

    # Rule 3: legit cross-language template pairs >= labse_threshold
    for t1, t2 in legit_tmpl_pairs:
        if t1 in tmpl_to_rows and t2 in tmpl_to_rows:
            uf.union(tmpl_to_rows[t1][0], tmpl_to_rows[t2][0])

    # Rule 4: char TF-IDF cosine >= tfidf_threshold
    _tfidf_merge(df_dedup, uf, threshold=tfidf_threshold)

    root_to_fid = {}
    family_ids = np.empty(N, dtype=np.int64)
    fid = 0
    for i in range(N):
        r = uf.find(i)
        if r not in root_to_fid:
            root_to_fid[r] = fid
            fid += 1
        family_ids[i] = root_to_fid[r]
    return family_ids


def run_models_on_df(df_v2, model_name, model_factory, label, reps=None):
    """Run one model on partitions. Returns list of metric dicts."""
    if reps is None:
        reps = list(range(N_REPEATS_V2))
    metrics = []
    for rep in reps:
        fold_col = f"fold_v2_r{rep}"
        for fold in range(N_FOLDS):
            val_col = f"val_v2_r{rep}_f{fold}"
            if fold_col not in df_v2.columns or val_col not in df_v2.columns:
                continue
            test_mask  = df_v2[fold_col] == fold
            train_mask = (~test_mask) & (df_v2[val_col] == 0)
            val_mask   = (~test_mask) & (df_v2[val_col] == 1)
            train, val, test = df_v2[train_mask], df_v2[val_mask], df_v2[test_mask]
            if len(train) < 10 or len(val) < 5 or len(test) < 5:
                continue
            try:
                m = model_factory(42)
                m.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_COL].tolist(),   val[LABEL_COL].values)
                y_pred = m.predict(test[TEXT_COL].tolist())
                y_prob = m.predict_proba(test[TEXT_COL].tolist())
                met = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
                met.update({"setting": label, "model": model_name,
                            "rep": rep, "fold": fold})
                metrics.append(met)
            except Exception as e:
                print(f"    ERROR {label} rep{rep} fold{fold}: {e}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labse_only", action="store_true")
    parser.add_argument("--tfidf_only", action="store_true")
    parser.add_argument("--reps", nargs="+", type=int, default=list(range(N_REPEATS_V2)))
    args = parser.parse_args()

    # Load base data (before family assignment)
    df_base = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
    # Strip old fold columns — we'll reassign
    fold_cols = [c for c in df_base.columns
                 if c.startswith("fold_") or c.startswith("val_")]
    df_base_clean = df_base.drop(columns=fold_cols)

    # Load legit template pairs from Phase 0
    pairs_path = os.path.join(DIAG_DIR, "legit_labse_family_pairs.csv")
    if os.path.exists(pairs_path):
        pairs_df = pd.read_csv(pairs_path)
        all_pairs = list(zip(pairs_df["tmpl_i"], pairs_df["tmpl_j"]))
        print(f"Loaded {len(all_pairs)} LaBSE template pairs from Phase 0.")
    else:
        all_pairs = []
        print("WARNING: legit_labse_family_pairs.csv not found. LaBSE rule disabled.")

    # Load cross-language template similarity scores from Phase 0
    labse_sim_path = os.path.join(DIAG_DIR, "cross_lang_template_sim.csv")
    if os.path.exists(labse_sim_path):
        pairs_sim_df = pd.read_csv(labse_sim_path)
        # Filter to cross-lang legit template pairs
        legit_sim_df = pairs_sim_df[
            (pairs_sim_df["label_i"] == "legit") &
            (pairs_sim_df["label_j"] == "legit") &
            (pairs_sim_df["lang_i"] != pairs_sim_df["lang_j"])
        ]
        has_sim = True
        print(f"Loaded {len(legit_sim_df)} cross-language legit template pairs from Phase 0.")
    else:
        has_sim = False
        print("WARNING: cross_lang_template_sim.csv not found.")

    # Build settings list
    settings = []
    if not args.tfidf_only:
        for lt in LABSE_THRESHOLDS:
            settings.append({"labse": lt, "tfidf": ORIG_TFIDF, "type": "labse"})
    if not args.labse_only:
        for tt in TFIDF_THRESHOLDS:
            if tt != ORIG_TFIDF:  # skip duplicate
                settings.append({"labse": ORIG_LABSE, "tfidf": tt, "type": "tfidf"})

    family_count_rows = []
    all_metrics = []

    for s in settings:
        lt, tt = s["labse"], s["tfidf"]
        label = f"LaBSE={lt:.2f}_TfIdf={tt:.2f}"
        print(f"\n=== Setting: {label} ===")

        # Filter LaBSE pairs by threshold
        if has_sim:
            pairs_filtered = [
                (row["tmpl_i"], row["tmpl_j"])
                for _, row in legit_sim_df.iterrows()
                if row["mean_cosine"] >= lt
            ]
        else:
            pairs_filtered = all_pairs  # use all

        # Rebuild families
        df_w = df_base_clean.copy()
        df_w["row_id"] = range(len(df_w))
        new_fams = rebuild_families(df_w, lt, tt, pairs_filtered)
        df_w["family_id"] = new_fams

        n_fams = int(np.unique(new_fams).shape[0])
        fraud_fams = df_w[df_w[LABEL_COL] == 1]["family_id"].nunique()
        legit_fams = df_w[df_w[LABEL_COL] == 0]["family_id"].nunique()
        print(f"  Families: {n_fams} total, {fraud_fams} fraud, {legit_fams} legit")
        if n_fams > 69:
            print(f"  NOTE: family count ({n_fams}) > 69. This requires new data or "
                  "higher thresholds — recorded as a limitation.")

        family_count_rows.append({
            "setting": label,
            "labse_threshold": lt,
            "tfidf_threshold": tt,
            "n_families": n_fams,
            "n_fraud_fams": fraud_fams,
            "n_legit_fams": legit_fams,
            "exceeds_original_69": n_fams > 69,
        })

        # Only run models if we have enough families for 5-fold CV with constraints
        if fraud_fams < 10 or legit_fams < 10:
            print(f"  SKIPPING model runs (insufficient families).")
            continue

        # Build 10×5 partitions for this family assignment
        try:
            df_w_v2 = make_folds_v2(df_w, verbose=False)
        except Exception as e:
            print(f"  make_folds_v2 failed: {e}. Skipping model runs.")
            continue

        # Run LR and format_xgb
        for model_name, factory in [("lr", LRModel), ("format_xgb", FormatXGB)]:
            print(f"  Running {model_name} ...", end=" ", flush=True)
            t0 = time.time()
            mets = run_models_on_df(df_w_v2, model_name, factory, label, reps=args.reps)
            elapsed = time.time() - t0
            if mets:
                mean_f1 = np.mean([m["macro_f1"] for m in mets])
                print(f"mean_f1={mean_f1:.4f} ({len(mets)} runs, {elapsed:.1f}s)")
                all_metrics.extend(mets)
            else:
                print("no valid runs")

    # Save family count table
    fam_df = pd.DataFrame(family_count_rows)
    fam_df.to_csv(os.path.join(TABLES_DIR, "sensitivity_family_counts.csv"), index=False)
    tex_fam = fam_df.to_latex(
        index=False, float_format="%.2f",
        caption="Family counts under different grouping thresholds. "
                "The number of families cannot exceed 69 without new data "
                "(recorded as a limitation).",
        label="tab:sensitivity_families", escape=False,
    )
    with open(os.path.join(TABLES_DIR, "sensitivity_family_counts.tex"), "w") as f:
        f.write(tex_fam)

    print("\n=== Family Count Summary ===")
    print(fam_df[["setting", "n_families", "n_fraud_fams", "n_legit_fams",
                   "exceeds_original_69"]].to_string(index=False))

    if all_metrics:
        met_df = pd.DataFrame(all_metrics)
        met_df.to_csv(os.path.join(TABLES_DIR, "sensitivity_lr_results.csv"), index=False)

        # Aggregate per setting × model
        agg = met_df.groupby(["setting", "model"])["macro_f1"].agg(
            ["mean", "std", "count"]
        ).reset_index()
        agg.columns = ["setting", "model", "macro_f1_mean", "macro_f1_std", "n_runs"]
        agg.to_csv(os.path.join(TABLES_DIR, "sensitivity_summary.csv"), index=False)
        tex_res = agg.to_latex(
            index=False, float_format="%.4f",
            caption="LR and format-only XGBoost macro-F1 under different grouping thresholds. "
                    "Mean $\\pm$ SD over $10\\times5$ partitions.",
            label="tab:sensitivity_results", escape=False,
        )
        with open(os.path.join(TABLES_DIR, "sensitivity_summary.tex"), "w") as f:
            f.write(tex_res)
        print("\n=== Sensitivity Results ===")
        print(agg.to_string(index=False))

    # Limitation note
    limit_note = (
        "LIMITATION: The number of template families in this dataset is bounded "
        "by the number of distinct text templates (69 at the reference thresholds). "
        "Increasing grouping thresholds (less merging) produces more fine-grained "
        "families but cannot create families that did not exist as separate templates "
        "in the original data. Decreasing thresholds (more merging) reduces family "
        "count. Neither direction can exceed 69 families without collecting new data. "
        "This bound is acknowledged as a limitation of the grouping sensitivity analysis."
    )
    with open(os.path.join(TABLES_DIR, "sensitivity_limitation.txt"), "w") as f:
        f.write(limit_note)
    print(f"\nLimitation note: {limit_note}")

    print(f"\n[DONE] Part G complete.")

