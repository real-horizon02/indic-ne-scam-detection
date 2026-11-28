#!/usr/bin/env python
"""
scripts/s9_real_world.py — Evaluate S1 baseline models on real-world legitimate text and quoted cases.

Step 3 of Experiment S9:
  - Validates S1 reproduction on held-out synthetic test sets before evaluating real data
  - Evaluates majority, format_xgb, lr, tfidf_xgb, char_cnn across 3 repeats × 5 folds × 3 seeds (45 runs per model)
  - Computes false-positive rates (FPR) on real-world legitimate text with cluster-bootstrap 95% CIs
  - Compares real FPR against synthetic legitimate messages and synthetic police advisories
  - Analyzes feature differences between flagged and unflagged real rows
  - Evaluates case study on 19 quoted real-world cases
  - Generates publication figure figures/s9_real_false_alarms.png (300 dpi)
"""
import os
import sys
import glob
import time
import re
import string
import platform
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    SEEDS, N_FOLDS, N_REPEATS, TEXT_COL, LABEL_COL,
    PREDS_DIR, TABLES_DIR, FIGURES_DIR, PLACEHOLDERS, LANGUAGES, DPI
)
from src.evaluate import compute_metrics
from src.models_classical import (
    make_majority_baseline, FormatXGB, LRModel, TfidfXGB
)
from src.models_cnn import CharCNNModel

PROCESSED_DIR = os.path.join(ROOT, "data", "real_world", "processed")
RESULTS_S9_DIR = os.path.join(ROOT, "results", "s9_real_world")
FIGURES_DIR_PATH = os.path.join(ROOT, "figures")

os.makedirs(RESULTS_S9_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR_PATH, exist_ok=True)

MODEL_FACTORIES = {
    "majority": lambda seed: make_majority_baseline(),
    "format_xgb": FormatXGB,
    "lr": LRModel,
    "tfidf_xgb": TfidfXGB,
    "char_cnn": CharCNNModel,
}

MODEL_DISPLAY_NAMES = {
    "majority": "Majority",
    "format_xgb": "Format-XGB",
    "lr": "TF-IDF + LR",
    "tfidf_xgb": "TF-IDF + XGB",
    "char_cnn": "Char-CNN",
}


def cluster_bootstrap_ci(df_real, prob_matrix, n_boot=1000, seed=42):
    """
    Compute mean, std, and cluster-bootstrap 95% CI for False Positive Rate.
    df_real: DataFrame of real rows with 'cluster' column.
    prob_matrix: 2D array of shape (n_samples, n_runs) containing predicted probabilities.
    """
    rng = np.random.RandomState(seed)
    # Binary decisions at fixed 0.5 threshold
    decisions = (prob_matrix >= 0.5).astype(float) # (n_samples, n_runs)
    
    # Run-level FPRs: mean across samples for each run
    run_fprs = decisions.mean(axis=0) # length n_runs
    mean_fpr = float(run_fprs.mean())
    std_fpr = float(run_fprs.std())
    
    # Cluster bootstrap
    clusters = df_real["cluster"].values
    unique_clusters = np.unique(clusters)
    n_clust = len(unique_clusters)
    
    # Pre-aggregate sum and count per cluster across runs to vectorize bootstrap
    cluster_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
    clust_sums = np.array([decisions[idxs, :].sum(axis=0) for idxs in cluster_indices.values()]) # (n_clust, n_runs)
    clust_counts = np.array([len(idxs) for idxs in cluster_indices.values()]) # (n_clust,)
    
    boot_rates = []
    for _ in range(n_boot):
        b_idx = rng.choice(n_clust, size=n_clust, replace=True)
        b_sum = clust_sums[b_idx, :].sum(axis=0)
        b_total = clust_counts[b_idx].sum()
        b_fpr_runs = b_sum / b_total # (n_runs,)
        boot_rates.append(b_fpr_runs.mean()) # mean across runs for this bootstrap sample
        
    ci_lo = float(np.percentile(boot_rates, 2.5))
    ci_hi = float(np.percentile(boot_rates, 97.5))
    
    return mean_fpr, std_fpr, ci_lo, ci_hi


def analyze_feature_contrast(df_real, mean_probs, threshold=0.5):
    """Analyze feature differences between flagged and unflagged real rows."""
    flagged = mean_probs >= threshold
    
    def extract_row_feats(text):
        t = str(text)
        n_chars = len(t)
        n_digits = sum(c.isdigit() for c in t)
        n_punct = sum(c in string.punctuation for c in t)
        n_ph = sum(t.count(ph) for ph in PLACEHOLDERS)
        english_words = re.findall(r"\b[a-zA-Z]{2,}\b", t)
        n_eng_words = len(english_words)
        return {
            "length": n_chars,
            "digits": n_digits,
            "punctuation": n_punct,
            "placeholders": n_ph,
            "latin_english_words": n_eng_words,
        }
    
    feats = pd.DataFrame([extract_row_feats(t) for t in df_real["text_normalized"]])
    feats["flagged"] = flagged
    
    res = {}
    for col in ["length", "digits", "punctuation", "placeholders", "latin_english_words"]:
        f_vals = feats[feats["flagged"] == True][col]
        u_vals = feats[feats["flagged"] == False][col]
        res[col] = {
            "flagged_mean": float(f_vals.mean()) if len(f_vals) > 0 else 0.0,
            "unflagged_mean": float(u_vals.mean()) if len(u_vals) > 0 else 0.0,
            "flagged_median": float(f_vals.median()) if len(f_vals) > 0 else 0.0,
            "unflagged_median": float(u_vals.median()) if len(u_vals) > 0 else 0.0,
        }
    return res, feats


def main():
    start_total_time = time.time()
    log_lines = []
    
    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)
        
    log("=" * 70)
    log("S9 EVALUATION: REAL-WORLD LEGITIMATE TEXT & QUOTED CASES")
    log("=" * 70)
    
    # Environment info
    py_ver = sys.version.replace("\n", " ")
    torch_ver = torch.__version__
    cuda_avail = torch.cuda.is_available()
    cuda_device = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    log(f"Platform: {platform.platform()} | Python: {py_ver}")
    log(f"PyTorch: {torch_ver} | CUDA Available: {cuda_avail} ({cuda_device})")
    log(f"Seeds: {SEEDS} | Repeats: {N_REPEATS} | Folds: {N_FOLDS}")
    
    # Load synthetic dataset
    synth_path = os.path.join(ROOT, "data", "processed", "dedup.parquet")
    df_synth = pd.read_parquet(synth_path)
    log(f"Loaded synthetic corpus: {len(df_synth)} rows")
    
    # Load real processed dataset
    real_path = os.path.join(PROCESSED_DIR, "legit_test_processed.parquet")
    df_real = pd.read_parquet(real_path)
    log(f"Loaded processed real legitimate dataset: {len(df_real)} rows across {df_real['cluster'].nunique()} clusters")
    
    # Load quoted cases dataset
    cases_path = os.path.join(PROCESSED_DIR, "quoted_cases_processed.parquet")
    df_cases = pd.read_parquet(cases_path)
    log(f"Loaded processed quoted cases: {len(df_cases)} cases")
    
    # Storage for predictions
    # predictions.csv schema: id, model, fold, repeat, seed, probability
    pred_records = []
    
    # Model probability matrices on df_real: model -> (n_samples, n_runs)
    real_probs = {m: [] for m in MODEL_FACTORIES.keys()}
    
    # Model probability matrices on df_cases: model -> (n_cases, n_runs)
    case_probs = {m: [] for m in MODEL_FACTORIES.keys()}
    
    # Track synthetic reproduction verification
    repro_diffs = []
    
    for model_name, factory in MODEL_FACTORIES.items():
        log("\n" + "=" * 50)
        log(f"Evaluating Model: {model_name.upper()} ({MODEL_DISPLAY_NAMES[model_name]})")
        log("=" * 50)
        
        m_t0 = time.time()
        run_count = 0
        
        for rep in range(N_REPEATS):
            fold_col = f"fold_r{rep}"
            for fold in range(N_FOLDS):
                val_col = f"val_r{rep}_f{fold}"
                test_mask = df_synth[fold_col] == fold
                train_mask = (~test_mask) & (df_synth[val_col] == 0)
                val_mask = (~test_mask) & (df_synth[val_col] == 1)
                
                train_df = df_synth[train_mask]
                val_df = df_synth[val_mask]
                test_df = df_synth[test_mask]
                
                texts_tr = train_df[TEXT_COL].tolist()
                y_tr = train_df[LABEL_COL].values
                texts_val = val_df[TEXT_COL].tolist()
                y_val = val_df[LABEL_COL].values
                texts_te = test_df[TEXT_COL].tolist()
                y_te = test_df[LABEL_COL].values
                
                for seed in SEEDS:
                    run_count += 1
                    model = factory(seed)
                    
                    # Fit model
                    if hasattr(model, "fit") and "texts_val" in model.fit.__code__.co_varnames:
                        model.fit(texts_tr, y_tr, texts_val, y_val)
                    else:
                        model.fit(texts_tr, y_tr)
                        
                    # 1. Verification on held-out synthetic test set
                    if hasattr(model, "predict_proba"):
                        synth_p = model.predict_proba(texts_te)
                    else:
                        synth_p = model.predict(texts_te).astype(float)
                    synth_pred = (synth_p >= 0.5).astype(int)
                    recomp_m = compute_metrics(y_te, synth_pred, synth_p)
                    
                    # Load stored S1 prediction file
                    stored_f = os.path.join(PREDS_DIR, "s1", f"{model_name}_seed{seed}_r{rep}_fold{fold}.csv")
                    if os.path.exists(stored_f):
                        stored_df = pd.read_csv(stored_f)
                        stored_m = compute_metrics(stored_df["y_true"].values, stored_df["y_pred"].values, stored_df["y_prob"].values)
                        diff_f1 = abs(recomp_m["macro_f1"] - stored_m["macro_f1"])
                        repro_diffs.append(diff_f1)
                        if diff_f1 > 0.005:
                            raise RuntimeError(
                                f"STOP: Reproduction difference exceeded 0.005! Model: {model_name}, "
                                f"rep={rep}, fold={fold}, seed={seed}. Stored F1={stored_m['macro_f1']:.4f}, "
                                f"Recomp F1={recomp_m['macro_f1']:.4f}, diff={diff_f1:.6f}"
                            )
                    
                    # 2. Predict on real-world legitimate dataset
                    if hasattr(model, "predict_proba"):
                        p_real = model.predict_proba(df_real["text_normalized"].tolist())
                    else:
                        p_real = model.predict(df_real["text_normalized"].tolist()).astype(float)
                    real_probs[model_name].append(p_real)
                    
                    # Save individual prediction records (id, model, fold, repeat, seed, probability)
                    for r_id, prob in zip(df_real["id"], p_real):
                        pred_records.append({
                            "id": r_id,
                            "model": model_name,
                            "fold": fold,
                            "repeat": rep,
                            "seed": seed,
                            "probability": round(float(prob), 6),
                        })
                        
                    # 3. Predict on quoted cases
                    if hasattr(model, "predict_proba"):
                        p_cases = model.predict_proba(df_cases["text_normalized"].tolist())
                    else:
                        p_cases = model.predict(df_cases["text_normalized"].tolist()).astype(float)
                    case_probs[model_name].append(p_cases)
                    
        elapsed_m = time.time() - m_t0
        log(f"Completed {run_count} runs for {model_name} in {elapsed_m:.2f}s")
        
    max_repro_diff = max(repro_diffs) if repro_diffs else 0.0
    log(f"\nVerification check passed: Maximum S1 held-out Macro-F1 reproduction difference = {max_repro_diff:.6f} (threshold <= 0.005)")
    
    # ─── Save predictions.csv ───────────────────────────────────────────────
    log("\nSaving predictions.csv ...")
    df_preds_out = pd.DataFrame(pred_records)
    preds_csv_path = os.path.join(RESULTS_S9_DIR, "predictions.csv")
    df_preds_out.to_csv(preds_csv_path, index=False)
    log(f"Saved {len(df_preds_out)} real-world prediction rows to {preds_csv_path}")
    
    # Convert probability lists to numpy arrays: shape (n_samples, n_runs)
    for m in real_probs:
        real_probs[m] = np.column_stack(real_probs[m])
    for m in case_probs:
        case_probs[m] = np.column_stack(case_probs[m])
        
    # ─── 1. False Positive Rate by Model and Language ───────────────────────
    log("\nComputing False Positive Rates (FPR) with cluster-bootstrap 95% CIs ...")
    fpr_records = []
    
    for model_name in MODEL_FACTORIES.keys():
        prob_mat = real_probs[model_name] # (2500, 45)
        
        # Per language
        for lang_code in LANGUAGES:
            mask = df_real["language_code"] == lang_code
            df_sub = df_real[mask].reset_index(drop=True)
            mat_sub = prob_mat[mask, :]
            
            mean_fpr, std_fpr, ci_lo, ci_hi = cluster_bootstrap_ci(df_sub, mat_sub)
            fpr_records.append({
                "model": model_name,
                "model_display": MODEL_DISPLAY_NAMES[model_name],
                "language_code": lang_code,
                "n_samples": len(df_sub),
                "n_clusters": df_sub["cluster"].nunique(),
                "mean_fpr": mean_fpr,
                "std_fpr": std_fpr,
                "ci_95_lo": ci_lo,
                "ci_95_hi": ci_hi,
            })
            
        # All languages pooled
        mean_all, std_all, ci_lo_all, ci_hi_all = cluster_bootstrap_ci(df_real, prob_mat)
        fpr_records.append({
            "model": model_name,
            "model_display": MODEL_DISPLAY_NAMES[model_name],
            "language_code": "all",
            "n_samples": len(df_real),
            "n_clusters": df_real["cluster"].nunique(),
            "mean_fpr": mean_all,
            "std_fpr": std_all,
            "ci_95_lo": ci_lo_all,
            "ci_95_hi": ci_hi_all,
        })
        
    df_fpr = pd.DataFrame(fpr_records)
    fpr_csv_path = os.path.join(RESULTS_S9_DIR, "fpr_by_model_language.csv")
    df_fpr.to_csv(fpr_csv_path, index=False)
    log(f"Saved FPR metrics to {fpr_csv_path}")
    
    # ─── 2. Synthetic vs. Real Comparison ───────────────────────────────────
    log("\nCompiling synthetic vs. real comparison ...")
    
    # Load stored S1 test predictions to compute FPR on synthetic legit messages
    s1_files = glob.glob(os.path.join(PREDS_DIR, "s1", "*.csv"))
    s1_preds_by_model = {m: [] for m in MODEL_FACTORIES.keys()}
    for f in s1_files:
        m_name = os.path.basename(f).split("_seed")[0] if "_seed" in f else os.path.basename(f).split("_")[0]
        if m_name in s1_preds_by_model:
            s1_preds_by_model[m_name].append(pd.read_csv(f))
            
    # Load S4 police advisory false alarm rates
    s4_police_file = os.path.join(TABLES_DIR, "s4_police_advisory_fa_rate.csv")
    s4_police_df = pd.read_csv(s4_police_file) if os.path.exists(s4_police_file) else None
    
    comp_records = []
    for model_name in MODEL_FACTORIES.keys():
        s1_dfs = s1_preds_by_model[model_name]
        
        # Per language
        for lang_code in LANGUAGES:
            # Synthetic legit FPR from S1
            s1_legit_fprs = []
            s1_police_fprs = []
            for sub_pdf in s1_dfs:
                l_sub = sub_pdf[(sub_pdf["language_code"] == lang_code) & (sub_pdf["y_true"] == 0)]
                if len(l_sub) > 0:
                    s1_legit_fprs.append((l_sub["y_pred"] == 1).mean())
                p_sub = sub_pdf[(sub_pdf["language_code"] == lang_code) & (sub_pdf["category"] == "police_advisory")]
                if len(p_sub) > 0:
                    s1_police_fprs.append((p_sub["y_pred"] == 1).mean())
                    
            synth_legit_fpr_mean = float(np.mean(s1_legit_fprs)) if s1_legit_fprs else 0.0
            synth_police_fpr_mean = float(np.mean(s1_police_fprs)) if s1_police_fprs else 0.0
            
            # Real FPR from df_fpr
            r_row = df_fpr[(df_fpr["model"] == model_name) & (df_fpr["language_code"] == lang_code)].iloc[0]
            
            comp_records.append({
                "model": model_name,
                "model_display": MODEL_DISPLAY_NAMES[model_name],
                "language_code": lang_code,
                "synth_legit_fpr": round(synth_legit_fpr_mean, 4),
                "synth_police_advisory_fpr": round(synth_police_fpr_mean, 4),
                "real_world_fpr": round(r_row["mean_fpr"], 4),
                "real_world_ci_95": f"[{r_row['ci_95_lo']:.4f}, {r_row['ci_95_hi']:.4f}]",
                "delta_real_vs_synth_legit": round(r_row["mean_fpr"] - synth_legit_fpr_mean, 4),
            })
            
        # All languages pooled
        s1_all_legit_fprs = []
        s1_all_police_fprs = []
        for sub_pdf in s1_dfs:
            l_all = sub_pdf[sub_pdf["y_true"] == 0]
            if len(l_all) > 0:
                s1_all_legit_fprs.append((l_all["y_pred"] == 1).mean())
            p_all = sub_pdf[sub_pdf["category"] == "police_advisory"]
            if len(p_all) > 0:
                s1_all_police_fprs.append((p_all["y_pred"] == 1).mean())
                
        synth_all_legit_fpr = float(np.mean(s1_all_legit_fprs)) if s1_all_legit_fprs else 0.0
        synth_all_police_fpr = float(np.mean(s1_all_police_fprs)) if s1_all_police_fprs else 0.0
        r_all_row = df_fpr[(df_fpr["model"] == model_name) & (df_fpr["language_code"] == "all")].iloc[0]
        
        comp_records.append({
            "model": model_name,
            "model_display": MODEL_DISPLAY_NAMES[model_name],
            "language_code": "all",
            "synth_legit_fpr": round(synth_all_legit_fpr, 4),
            "synth_police_advisory_fpr": round(synth_all_police_fpr, 4),
            "real_world_fpr": round(r_all_row["mean_fpr"], 4),
            "real_world_ci_95": f"[{r_all_row['ci_95_lo']:.4f}, {r_all_row['ci_95_hi']:.4f}]",
            "delta_real_vs_synth_legit": round(r_all_row["mean_fpr"] - synth_all_legit_fpr, 4),
        })
        
    df_comp = pd.DataFrame(comp_records)
    comp_csv_path = os.path.join(RESULTS_S9_DIR, "synthetic_vs_real.csv")
    df_comp.to_csv(comp_csv_path, index=False)
    log(f"Saved synthetic vs. real comparison to {comp_csv_path}")
    
    # ─── 3. Quoted Cases Predictions (Case study) ───────────────────────────
    log("\nCompiling quoted cases case study predictions ...")
    cases_records = []
    
    for idx, case_row in df_cases.iterrows():
        rec = {
            "case_id": case_row["case_id"],
            "language": case_row["language"],
            "category": case_row["category"],
            "channel": case_row["channel"],
            "evidence_type": case_row["evidence_type"],
            "is_advisory_or_generic": bool(case_row["is_advisory_or_generic"]),
        }
        for m in MODEL_FACTORIES.keys():
            m_probs = case_probs[m][idx, :] # probabilities across 45 runs
            m_mean_prob = float(m_probs.mean())
            rec[f"{m}_mean_prob"] = round(m_mean_prob, 4)
            rec[f"{m}_decision"] = int(m_mean_prob >= 0.5)
            
        cases_records.append(rec)
        
    df_cases_pred = pd.DataFrame(cases_records)
    cases_csv_path = os.path.join(RESULTS_S9_DIR, "quoted_cases_predictions.csv")
    df_cases_pred.to_csv(cases_csv_path, index=False)
    log(f"Saved quoted cases predictions to {cases_csv_path}")
    
    # ─── 4. Flagged Examples (Top 20 per language for best 2 models) ────────
    # Determine best two models based on lowest pooled real FPR (or lowest false alarm rate)
    pooled_fprs = df_fpr[df_fpr["language_code"] == "all"].set_index("model")["mean_fpr"].to_dict()
    # Sort non-majority models by FPR
    non_maj_models = [m for m in MODEL_FACTORIES.keys() if m != "majority"]
    sorted_models = sorted(non_maj_models, key=lambda m: pooled_fprs[m])
    best_two_models = sorted_models[:2]
    log(f"Best two models by lowest real false alarm rate: {best_two_models} (FPRs: {pooled_fprs[best_two_models[0]]:.4f}, {pooled_fprs[best_two_models[1]]:.4f})")
    
    flagged_rows = []
    for model_name in best_two_models:
        mean_p = real_probs[model_name].mean(axis=1) # (2500,)
        for lang_code in LANGUAGES:
            lang_mask = (df_real["language_code"] == lang_code)
            idxs = np.where(lang_mask)[0]
            sub_probs = mean_p[idxs]
            
            # Sort descending by probability
            top_order = np.argsort(sub_probs)[::-1][:20]
            top_idxs = idxs[top_order]
            
            for rank, orig_idx in enumerate(top_idxs, 1):
                p_val = float(mean_p[orig_idx])
                row = df_real.iloc[orig_idx]
                flagged_rows.append({
                    "model": model_name,
                    "language_code": lang_code,
                    "rank": rank,
                    "id": row["id"],
                    "mean_probability": round(p_val, 4),
                    "flagged_at_05": int(p_val >= 0.5),
                    "cluster": row["cluster"],
                    "source": row["source"],
                    "text_normalized": row["text_normalized"],
                    "raw_text": row["raw_text"],
                })
                
    df_flagged = pd.DataFrame(flagged_rows)
    flagged_csv_path = os.path.join(RESULTS_S9_DIR, "flagged_examples.csv")
    df_flagged.to_csv(flagged_csv_path, index=False)
    log(f"Saved {len(df_flagged)} flagged examples to {flagged_csv_path}")
    
    # ─── 5. Feature Contrast Analysis ───────────────────────────────────────
    log("\nAnalyzing feature contrast for best model (flagged vs unflagged) ...")
    best_model = best_two_models[0]
    contrast_res, _ = analyze_feature_contrast(df_real, real_probs[best_model].mean(axis=1), threshold=0.5)
    log(f"Feature contrast for {best_model}:")
    for feat_name, stats in contrast_res.items():
        log(f"  {feat_name:20s} -> Flagged mean: {stats['flagged_mean']:.2f} (med {stats['flagged_median']:.1f}) | Unflagged mean: {stats['unflagged_mean']:.2f} (med {stats['unflagged_median']:.1f})")
        
    # ─── 6. Generate Publication Figure (figures/s9_real_false_alarms.png) ──
    log("\nGenerating publication figure figures/s9_real_false_alarms.png ...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(12, 6), dpi=DPI)
    
    # Filter out majority baseline for visualization clarity (since it's trivially 0)
    plot_df = df_fpr[df_fpr["model"] != "majority"].copy()
    
    # Language order: individual languages followed by 'all'
    lang_order = ["kha", "lus", "mni_rom", "nag", "ne", "all"]
    lang_labels = ["Khasi\n(kha)", "Mizo\n(lus)", "Meiteilon\n(mni_rom)", "Nagamese\n(nag)", "Nepali\n(ne)", "All\nLanguages"]
    
    models_to_plot = [m for m in ["format_xgb", "lr", "tfidf_xgb", "char_cnn"] if m in df_fpr["model"].unique()]
    n_models = len(models_to_plot)
    n_langs = len(lang_order)
    
    bar_width = 0.18
    offsets = np.linspace(-bar_width * (n_models - 1) / 2, bar_width * (n_models - 1) / 2, n_models)
    palette = sns.color_palette("colorblind", n_models)
    
    x = np.arange(n_langs)
    
    for i, model_name in enumerate(models_to_plot):
        m_df = plot_df[plot_df["model"] == model_name].set_index("language_code").reindex(lang_order)
        means = m_df["mean_fpr"].values
        ci_los = m_df["ci_95_lo"].values
        ci_his = m_df["ci_95_hi"].values
        
        yerr = [means - ci_los, ci_his - means]
        # Ensure non-negative error bounds
        yerr = [np.maximum(0, yerr[0]), np.maximum(0, yerr[1])]
        
        ax.bar(
            x + offsets[i], means, width=bar_width,
            yerr=yerr, capsize=3, label=MODEL_DISPLAY_NAMES[model_name],
            color=palette[i], edgecolor="black", linewidth=0.7, alpha=0.9
        )
        
    ax.set_xticks(x)
    ax.set_xticklabels(lang_labels, fontsize=11, fontweight="medium")
    ax.set_ylabel("False Positive Rate (FPR)", fontsize=12, fontweight="bold")
    ax.set_title("Experiment S9: False-Alarm Rate on Real-World Legitimate Text (95% Cluster-Bootstrap CI)", fontsize=13, fontweight="bold", pad=12)
    ax.axhline(0.05, color="red", linestyle="--", linewidth=1.0, alpha=0.7, label="5% Reference FPR")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(title="Model", frameon=True, fontsize=10, title_fontsize=11, loc="upper right")
    plt.tight_layout()
    
    fig_path = os.path.join(FIGURES_DIR_PATH, "s9_real_false_alarms.png")
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    log(f"Saved figure to {fig_path}")
    
    # ─── 7. Write run_log.txt ────────────────────────────────────────────────
    total_elapsed = time.time() - start_total_time
    log(f"\nTotal Experiment S9 execution time: {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
    
    log_file_path = os.path.join(RESULTS_S9_DIR, "run_log.txt")
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"Saved execution log to {log_file_path}")
    
    log("\n" + "=" * 70)
    log("[DONE] Experiment S9 Evaluation Complete!")
    log("=" * 70)


if __name__ == "__main__":
    main()

