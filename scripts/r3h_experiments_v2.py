#!/usr/bin/env python
"""
Part H — Re-run leave-one-language-out (S2a/S2b) and surface-cue ablations (S3)
on the new 10×5 partitions.

Run: python scripts/r3h_experiments_v2.py [--exp s2a|s2b|s3|all] [--models lr format_xgb]
Outputs:
  results/tables/s2a_v2_summary.csv
  results/tables/s2b_v2_summary.csv
  results/tables/s3_v2_summary.csv
  results/tables/s2a_v2_summary.tex
  results/tables/s3_v2_summary.tex
"""
import os, sys, argparse, re, time
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, TEXT_COL, TEXT_RAW_COL, LABEL_COL,
    TABLES_DIR, PREDS_DIR, LOG_FILE, LANGUAGES, PLACEHOLDERS,
)
from src.evaluate import compute_metrics
from src.models_classical import LRModel, FormatXGB
from src.split_v2 import N_REPEATS_V2

os.makedirs(TABLES_DIR, exist_ok=True)

DETERMINISTIC = {"lr", "format_xgb"}


def save_preds_v2(preds_df, exp, model_name, rep, fold, seed=42):
    out_dir = os.path.join(PREDS_DIR, f"{exp}_v2")
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{model_name}_seed{seed}_r{rep}_fold{fold}.csv"
    preds_df.to_csv(os.path.join(out_dir, fname), index=False)


# ── S2a v2: leave-one-language-out (simple) ───────────────────────────────

def run_s2a_v2(df, model_name, model_factory):
    """Train on 4 langs, test on 5th. Val: 15% family sample from train."""
    all_metrics = []
    seeds = [42] if model_name in DETERMINISTIC else SEEDS
    for held_lang in LANGUAGES:
        train_df = df[df["language_code"] != held_lang]
        test_df  = df[df["language_code"] == held_lang]
        for seed in seeds:
            rng = np.random.RandomState(seed)
            train_fraud_fams = train_df[train_df[LABEL_COL] == 1]["family_id"].unique()
            train_legit_fams = train_df[train_df[LABEL_COL] == 0]["family_id"].unique()
            val_fraud = rng.choice(train_fraud_fams, size=max(2, int(len(train_fraud_fams)*0.20)), replace=False)
            val_legit = rng.choice(train_legit_fams, size=max(2, int(len(train_legit_fams)*0.15)), replace=False)
            val_fams = set(val_fraud) | set(val_legit)
            val   = train_df[train_df["family_id"].isin(val_fams)]
            train = train_df[~train_df["family_id"].isin(val_fams)]
            t0 = time.time()
            m_obj = model_factory(seed)
            m_obj.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_COL].tolist(),   val[LABEL_COL].values)
            y_pred = m_obj.predict(test_df[TEXT_COL].tolist())
            y_prob = m_obj.predict_proba(test_df[TEXT_COL].tolist())
            m = compute_metrics(test_df[LABEL_COL].values, y_pred, y_prob)
            m.update({"model": model_name, "seed": seed,
                      "held_out": held_lang, "elapsed_s": time.time() - t0})
            all_metrics.append(m)
            print(f"    S2a_v2 {model_name} held={held_lang} seed={seed}  "
                  f"MF1={m['macro_f1']:.3f}")
    return all_metrics


# ── S2b v2: leave-one-language-out (fold-aware) ───────────────────────────

def run_s2b_v2(df, model_name, model_factory):
    """For each (rep, fold, lang): test = held lang in test fold,
       train = other langs not in test-fold families."""
    all_metrics = []
    seeds = [42] if model_name in DETERMINISTIC else SEEDS
    rep = 0  # Use first repeat for S2b
    fold_col = f"fold_v2_r{rep}"
    for held_lang in LANGUAGES:
        for fold in range(N_FOLDS):
            val_col = f"val_v2_r{rep}_f{fold}"
            test_df = df[(df["language_code"] == held_lang) & (df[fold_col] == fold)]
            if len(test_df) == 0:
                continue
            test_fam = set(test_df["family_id"].tolist())
            train_df = df[
                (df["language_code"] != held_lang) &
                (~df["family_id"].isin(test_fam)) &
                (df[fold_col] != fold) &
                (df[val_col] == 0)
            ]
            val_df = df[
                (df["language_code"] != held_lang) &
                (~df["family_id"].isin(test_fam)) &
                (df[val_col] == 1)
            ]
            if len(train_df) < 10 or len(val_df) < 5 or len(test_df) < 5:
                continue
            for seed in seeds:
                t0 = time.time()
                m_obj = model_factory(seed)
                m_obj.fit(train_df[TEXT_COL].tolist(), train_df[LABEL_COL].values,
                          val_df[TEXT_COL].tolist(),   val_df[LABEL_COL].values)
                y_pred = m_obj.predict(test_df[TEXT_COL].tolist())
                y_prob = m_obj.predict_proba(test_df[TEXT_COL].tolist())
                m = compute_metrics(test_df[LABEL_COL].values, y_pred, y_prob)
                m.update({"model": model_name, "seed": seed,
                          "held_out": held_lang, "fold": fold,
                          "elapsed_s": time.time() - t0})
                all_metrics.append(m)
            print(f"    S2b_v2 {model_name} held={held_lang} fold={fold}  "
                  f"MF1={m['macro_f1']:.3f}")
    return all_metrics


# ── S3 v2: Surface-cue ablations on new partitions ────────────────────────

def remove_placeholders(text, placeholders=PLACEHOLDERS):
    for ph in placeholders:
        text = text.replace(ph, "")
    return re.sub(r"\s+", " ", text).strip()


def run_s3_v2(df):
    """Run all 4 S3 ablations on the new 10×5 partitions (rep 0 only for speed)."""
    all_metrics = []
    rep = 0
    fold_col = f"fold_v2_r{rep}"

    # (a) format-only
    print("\n[S3a_v2] Format-only ...")
    for fold in range(N_FOLDS):
        val_col = f"val_v2_r{rep}_f{fold}"
        test_mask  = df[fold_col] == fold
        train_mask = (~test_mask) & (df[val_col] == 0)
        val_mask   = (~test_mask) & (df[val_col] == 1)
        train, val, test = df[train_mask], df[val_mask], df[test_mask]
        for seed in [42]:
            m_obj = FormatXGB(seed=seed)
            m_obj.fit(train[TEXT_COL], train[LABEL_COL].values,
                      val[TEXT_COL], val[LABEL_COL].values)
            y_pred = m_obj.predict(test[TEXT_COL])
            y_prob = m_obj.predict_proba(test[TEXT_COL])
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m.update({"ablation": "format_only", "model": "format_xgb",
                      "fold": fold, "seed": seed, "rep": rep})
            all_metrics.append(m)

    # (b) no placeholders (LR)
    print("\n[S3b_v2] No placeholders ...")
    df_noph = df.copy()
    df_noph["text_no_ph"] = df_noph[TEXT_COL].apply(remove_placeholders)
    for fold in range(N_FOLDS):
        val_col = f"val_v2_r{rep}_f{fold}"
        test_mask  = df_noph[fold_col] == fold
        train_mask = (~test_mask) & (df_noph[val_col] == 0)
        val_mask   = (~test_mask) & (df_noph[val_col] == 1)
        train, val, test = df_noph[train_mask], df_noph[val_mask], df_noph[test_mask]
        for seed in [42]:
            m_obj = LRModel(seed=seed)
            m_obj.fit(train["text_no_ph"].tolist(), train[LABEL_COL].values,
                      val["text_no_ph"].tolist(),   val[LABEL_COL].values)
            y_pred = m_obj.predict(test["text_no_ph"].tolist())
            y_prob = m_obj.predict_proba(test["text_no_ph"].tolist())
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m.update({"ablation": "no_placeholders", "model": "lr",
                      "fold": fold, "seed": seed, "rep": rep})
            all_metrics.append(m)

    # (c) raw text (LR)
    print("\n[S3c_v2] Raw text ...")
    for fold in range(N_FOLDS):
        val_col = f"val_v2_r{rep}_f{fold}"
        test_mask  = df[fold_col] == fold
        train_mask = (~test_mask) & (df[val_col] == 0)
        val_mask   = (~test_mask) & (df[val_col] == 1)
        train, val, test = df[train_mask], df[val_mask], df[test_mask]
        for seed in [42]:
            m_obj = LRModel(seed=seed)
            m_obj.fit(train[TEXT_RAW_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_RAW_COL].tolist(),   val[LABEL_COL].values)
            y_pred = m_obj.predict(test[TEXT_RAW_COL].tolist())
            y_prob = m_obj.predict_proba(test[TEXT_RAW_COL].tolist())
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m.update({"ablation": "raw_text", "model": "lr",
                      "fold": fold, "seed": seed, "rep": rep})
            all_metrics.append(m)

    # (d) top-5 tokens masked (LR)
    print("\n[S3d_v2] Top-5 tokens masked ...")
    for fold in range(N_FOLDS):
        val_col = f"val_v2_r{rep}_f{fold}"
        test_mask  = df[fold_col] == fold
        train_mask = (~test_mask) & (df[val_col] == 0)
        val_mask   = (~test_mask) & (df[val_col] == 1)
        train, val, test = df[train_mask], df[val_mask], df[test_mask]
        for seed in [42]:
            m_obj = LRModel(seed=seed)
            m_obj.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_COL].tolist(),   val[LABEL_COL].values)
            pos_feats, _ = m_obj.top_features(n=50)
            top_tokens = [w for w, _ in pos_feats if len(w) > 2][:5]
            masked = []
            for txt in test[TEXT_COL]:
                for tok in top_tokens:
                    txt = txt.replace(tok, " ")
                masked.append(re.sub(r"\s+", " ", txt).strip())
            y_pred = m_obj.predict(masked)
            y_prob = m_obj.predict_proba(masked)
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m.update({"ablation": "mask_top5_tokens", "model": "lr",
                      "fold": fold, "seed": seed, "rep": rep})
            all_metrics.append(m)

    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="all", choices=["s2a", "s2b", "s3", "all"])
    parser.add_argument("--models", nargs="+", default=["lr", "format_xgb"])
    args = parser.parse_args()

    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup_v2.parquet"))
    print(f"Loaded: {df.shape}")

    factories = {"lr": LRModel, "format_xgb": FormatXGB}

    # ── S2a ──
    if args.exp in ("s2a", "all"):
        print("\n=== S2a v2: Leave-one-language-out ===")
        s2a_metrics = []
        for mname in args.models:
            if mname not in factories:
                continue
            s2a_metrics += run_s2a_v2(df, mname, factories[mname])
        df_s2a = pd.DataFrame(s2a_metrics)
        df_s2a.to_csv(os.path.join(TABLES_DIR, "s2a_v2_all_runs.csv"), index=False)
        s2a_sum = df_s2a.groupby(["held_out", "model"])["macro_f1"].agg(
            ["mean", "std", "count"]
        ).reset_index()
        s2a_sum.to_csv(os.path.join(TABLES_DIR, "s2a_v2_summary.csv"), index=False)
        tex_s2a = s2a_sum.to_latex(index=False, float_format="%.4f",
                                    caption="Leave-one-language-out (S2a) on new partitions.",
                                    label="tab:s2a_v2", escape=False)
        with open(os.path.join(TABLES_DIR, "s2a_v2_summary.tex"), "w") as f:
            f.write(tex_s2a)
        print("\nS2a v2 summary:")
        print(s2a_sum.to_string(index=False))

    # ── S2b ──
    if args.exp in ("s2b", "all"):
        print("\n=== S2b v2: Leave-one-language-out (fold-aware) ===")
        s2b_metrics = []
        for mname in args.models:
            if mname not in factories:
                continue
            s2b_metrics += run_s2b_v2(df, mname, factories[mname])
        df_s2b = pd.DataFrame(s2b_metrics)
        df_s2b.to_csv(os.path.join(TABLES_DIR, "s2b_v2_all_runs.csv"), index=False)
        s2b_sum = df_s2b.groupby(["held_out", "model"])["macro_f1"].agg(
            ["mean", "std", "count"]
        ).reset_index()
        s2b_sum.to_csv(os.path.join(TABLES_DIR, "s2b_v2_summary.csv"), index=False)
        tex_s2b = s2b_sum.to_latex(index=False, float_format="%.4f",
                                    caption="Leave-one-language-out fold-aware (S2b) on new partitions.",
                                    label="tab:s2b_v2", escape=False)
        with open(os.path.join(TABLES_DIR, "s2b_v2_summary.tex"), "w") as f:
            f.write(tex_s2b)
        print("\nS2b v2 summary:")
        print(s2b_sum.to_string(index=False))

    # ── S3 ──
    if args.exp in ("s3", "all"):
        print("\n=== S3 v2: Surface-cue ablations on new partitions ===")
        s3_metrics = run_s3_v2(df)
        df_s3 = pd.DataFrame(s3_metrics)
        df_s3.to_csv(os.path.join(TABLES_DIR, "s3_v2_all_runs.csv"), index=False)
        s3_sum = df_s3.groupby(["ablation", "model"])["macro_f1"].agg(
            ["mean", "std", "count"]
        ).reset_index()
        s3_sum.to_csv(os.path.join(TABLES_DIR, "s3_v2_summary.csv"), index=False)
        tex_s3 = s3_sum.to_latex(index=False, float_format="%.4f",
                                   caption="Surface-cue ablations (S3) on new partitions.",
                                   label="tab:s3_v2", escape=False)
        with open(os.path.join(TABLES_DIR, "s3_v2_summary.tex"), "w") as f:
            f.write(tex_s3)
        print("\nS3 v2 summary:")
        print(s3_sum.to_string(index=False))

    print("\n[DONE] Part H complete.")

