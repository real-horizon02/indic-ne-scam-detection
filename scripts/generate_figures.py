#!/usr/bin/env python
"""
scripts/generate_figures.py — Generate all Phase 4 figures from result files.
Run after all experiments are complete.
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    FIGURES_DIR, FIGDATA_DIR, TABLES_DIR, DIAG_DIR, PREDS_DIR,
    LANGUAGES, DPI, SEEDS, N_FOLDS
)
from src.plots import (
    fig1_row_counts, fig2_category_heatmap, fig3_placeholder_prevalence,
    fig5_leakage_bars, fig6_s1_macro_f1, fig8_s2_lolo, fig9_s3_ablations,
    fig10_s4_hard_legit, fig12_s8_efficiency, _save, _save_data, CB_PALETTE
)

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(FIGDATA_DIR, exist_ok=True)

CAPTIONS = os.path.join(FIGURES_DIR, "captions.md")
with open(CAPTIONS, "w") as f:
    f.write("# Figure Captions\n\n")
    f.write("> All data in this study are **synthetic and template-generated**.\n")
    f.write("> No real-world messages were used. kha, lus, mni_rom, nag are **provisional**\n")
    f.write("> (no native-speaker review). ne is author-checked.\n\n")

print("Loading data ...", flush=True)
df_full  = pd.read_parquet(os.path.join(ROOT, "data", "processed", "full.parquet"))
df_dedup = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))

# ── Fig 1: Row counts ──────────────────────────────────────────────────────
print("Fig 1 ...", flush=True)
fig1_row_counts(df_full, df_dedup)

# ── Fig 2: Category heatmap ────────────────────────────────────────────────
print("Fig 2 ...", flush=True)
fig2_category_heatmap(df_dedup)

# ── Fig 3: Placeholder prevalence ─────────────────────────────────────────
print("Fig 3 ...", flush=True)
from src.data import format_features
feat_df = format_features(df_dedup["text_normalized"])
feat_df["language_code"] = df_dedup["language_code"].values
feat_df["label"] = df_dedup["label"].values
ph_cols = [c for c in feat_df.columns if c.startswith("cnt_")]
fig3_placeholder_prevalence(feat_df, ph_cols)

# ── Fig 4: Cross-language LaBSE template similarity matrix ────────────────
print("Fig 4 ...", flush=True)
lang_sim_path = os.path.join(DIAG_DIR, "lang_labse_similarity.csv")
if os.path.exists(lang_sim_path):
    lang_sim = pd.read_csv(lang_sim_path, index_col=0)
    _save_data(lang_sim.reset_index(), "fig4_lang_labse_sim")
    fig, ax = plt.subplots(figsize=(7, 6))
    mask = None
    sns.heatmap(lang_sim.astype(float), annot=True, fmt=".3f", cmap="Blues",
                ax=ax, vmin=0, vmax=1, linewidths=0.5,
                cbar_kws={"label": "Mean LaBSE cosine"})
    ax.set_title("Figure 4: Cross-language LaBSE similarity matrix (deduplicated texts)\n"
                 "Provisional: kha, lus, mni_rom, nag — synthetic data", fontsize=10)
    fig.tight_layout()
    _save(fig, "fig4_lang_labse_sim",
          "Mean LaBSE cosine similarity between languages computed on all unique texts. "
          "Synthetic data. Provisional: kha, lus, mni_rom, nag.")
else:
    print("  lang_labse_similarity.csv not found — Fig 4 skipped (run phase0_labse.py first)")

# ── Fig 5: S0 leakage bars ────────────────────────────────────────────────
print("Fig 5 ...", flush=True)
leakage_path = os.path.join(FIGDATA_DIR, "fig5_leakage_bars.csv")
if os.path.exists(leakage_path):
    scores = pd.read_csv(leakage_path)
    fig5_leakage_bars(scores)
else:
    print("  S0 leakage data not found — run s0_leakage.py first")

# ── Fig 6: S1 Macro-F1 ────────────────────────────────────────────────────
print("Fig 6 ...", flush=True)
s1_summary = os.path.join(TABLES_DIR, "s1_summary.csv")
if os.path.exists(s1_summary):
    results_df = pd.read_csv(s1_summary)
    fig6_s1_macro_f1(results_df)
else:
    print("  S1 summary not found — run s1_benchmark.py first")

# ── Fig 7: S1 per-language Macro-F1 heatmap ──────────────────────────────
print("Fig 7 ...", flush=True)
s1_preds_dir = os.path.join(PREDS_DIR, "s1")
if os.path.isdir(s1_preds_dir):
    files = glob.glob(os.path.join(s1_preds_dir, "*.csv"))
    if files:
        all_preds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        from sklearn.metrics import f1_score
        rows = []
        for model_name, m_grp in all_preds.groupby("y_prob" if "model" not in all_preds.columns else "model" if "model" in all_preds.columns else "y_prob"):
            pass
        
        # Re-read with model extracted from filename
        all_data = []
        for f in files:
            pdf = pd.read_csv(f)
            model_name = os.path.basename(f).split("_seed")[0]
            pdf["model"] = model_name
            all_data.append(pdf)
        all_preds = pd.concat(all_data, ignore_index=True)
        
        rows = []
        for (model_name, lang), grp in all_preds.groupby(["model", "language_code"]):
            f1 = f1_score(grp["y_true"], grp["y_pred"], average="macro", zero_division=0)
            rows.append({"model": model_name, "language": lang, "macro_f1": f1})
        heat_df = pd.DataFrame(rows)
        pivot = heat_df.pivot(index="model", columns="language", values="macro_f1")
        _save_data(heat_df, "fig7_s1_per_lang_heatmap")
        
        fig, ax = plt.subplots(figsize=(9, max(4, len(pivot) * 0.7)))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Blues", ax=ax,
                    vmin=0.5, vmax=1.0, linewidths=0.5,
                    cbar_kws={"label": "Macro-F1"})
        ax.set_title("Figure 7 (S1): Per-language Macro-F1 for each model\n"
                     "Pooled test predictions — synthetic data\n"
                     "Provisional: kha, lus, mni_rom, nag", fontsize=9)
        ax.set_xlabel("Language code")
        ax.set_ylabel("Model")
        fig.tight_layout()
        _save(fig, "fig7_s1_per_lang_heatmap",
              "S1 per-language Macro-F1 heatmap. Synthetic data. "
              "Provisional: kha, lus, mni_rom, nag.")

# ── Fig 8: S2 LOLO (S2a vs S2b) ──────────────────────────────────────────
print("Fig 8 ...", flush=True)
s2a_summary = os.path.join(TABLES_DIR, "s2_s2a_summary.csv")
s2b_summary = os.path.join(TABLES_DIR, "s2_s2b_summary.csv")
if os.path.exists(s2a_summary) and os.path.exists(s2b_summary):
    df_s2a = pd.read_csv(s2a_summary)
    df_s2b = pd.read_csv(s2b_summary)
    fig8_s2_lolo(df_s2a, df_s2b)
else:
    print("  S2 summaries not found — skipping Fig 8")

# ── Fig 9: S3 Shortcut ablations ──────────────────────────────────────────
print("Fig 9 ...", flush=True)
s3_summary = os.path.join(TABLES_DIR, "s3_ablation_summary.csv")
if os.path.exists(s3_summary):
    df_s3 = pd.read_csv(s3_summary)
    fig9_s3_ablations(df_s3)
else:
    print("  S3 summary not found — skipping Fig 9")

# ── Fig 10: S4 Hard legit evaluation ──────────────────────────────────────
print("Fig 10 ...", flush=True)
s4_fa = os.path.join(TABLES_DIR, "s4_police_advisory_fa_rate.csv")
if os.path.exists(s4_fa):
    df_s4 = pd.read_csv(s4_fa)
    fig10_s4_hard_legit(df_s4)
else:
    print("  S4 police advisory false alarm rate not found — skipping Fig 10")

# ── Fig 11: S5 Learning curves ────────────────────────────────────────────
print("Fig 11 ...", flush=True)
lc_path = os.path.join(TABLES_DIR, "s5_learning_curve_summary.csv")
if os.path.exists(lc_path):
    lc = pd.read_csv(lc_path)
    _save_data(lc, "fig11_learning_curves")
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (model_name, grp) in enumerate(lc.groupby("model")):
        grp = grp.sort_values("frac")
        ax.plot(grp["frac"] * 100, grp["mean"], marker="o",
                label=model_name, color=CB_PALETTE[i % len(CB_PALETTE)])
        ax.fill_between(grp["frac"] * 100,
                        grp["mean"] - grp["std"],
                        grp["mean"] + grp["std"],
                        alpha=0.2, color=CB_PALETTE[i % len(CB_PALETTE)])
    ax.set_xlabel("Training families used (%)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Figure 11 (S5): Learning curves by training data fraction\n"
                 "Family-grouped CV, repeat 0 — synthetic data", fontsize=10)
    ax.legend()
    fig.tight_layout()
    _save(fig, "fig11_learning_curves",
          "S5 learning curves: Macro-F1 vs training fraction. "
          "Shaded band = ±1 std over 3 seeds × 5 folds. Synthetic data.")

# ── Fig 12: S8 Efficiency tradeoff ────────────────────────────────────────
print("Fig 12 ...", flush=True)
eff_path = os.path.join(TABLES_DIR, "s8_efficiency.csv")
if os.path.exists(eff_path) and os.path.exists(s1_summary):
    df_eff = pd.read_csv(eff_path)
    df_s1 = pd.read_csv(s1_summary)
    fig12_s8_efficiency(df_eff, df_s1)
else:
    print("  S8 efficiency data not found — skipping Fig 12")

print("\n[DONE] Figure generation complete.")
print(f"Figures saved to {FIGURES_DIR}")

