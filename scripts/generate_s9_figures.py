#!/usr/bin/env python
"""
scripts/generate_s9_figures.py — Generate comprehensive diagnostic figures for Experiment S9.

Produces:
  1. figures/s9_real_false_alarms.png & figures/data/fig_s9_real_false_alarms.csv
  2. figures/s9_synthetic_vs_real_comparison.png & figures/data/fig_s9_synthetic_vs_real.csv
  3. figures/s9_feature_contrast_and_distribution.png & figures/data/fig_s9_feature_contrast.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import DPI

FIGURES_DIR = os.path.join(ROOT, "figures")
FIGDATA_DIR = os.path.join(FIGURES_DIR, "data")
RESULTS_S9_DIR = os.path.join(ROOT, "results", "s9_real_world")
PROCESSED_DIR = os.path.join(ROOT, "data", "real_world", "processed")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(FIGDATA_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def generate_figure1_export():
    """Export data for Figure 1 (s9_real_false_alarms.png)."""
    fpr_path = os.path.join(RESULTS_S9_DIR, "fpr_by_model_language.csv")
    df_fpr = pd.read_csv(fpr_path)
    out_csv = os.path.join(FIGDATA_DIR, "fig_s9_real_false_alarms.csv")
    df_fpr.to_csv(out_csv, index=False)
    print(f"Exported {out_csv}")


def generate_figure2_synthetic_vs_real():
    """
    Figure 2: Multi-panel comparative visualization of False Positive Rates:
    Synthetic Legit (S1) vs Synthetic Police Advisory (S4) vs Real-World Legit (S9)
    """
    comp_path = os.path.join(RESULTS_S9_DIR, "synthetic_vs_real.csv")
    df_comp = pd.read_csv(comp_path)
    
    # Save figure data
    out_csv = os.path.join(FIGDATA_DIR, "fig_s9_synthetic_vs_real.csv")
    df_comp.to_csv(out_csv, index=False)
    print(f"Exported {out_csv}")
    
    # Exclude majority baseline
    df_plot = df_comp[df_comp["model"] != "majority"].copy()
    
    models = ["char_cnn", "lr", "format_xgb", "tfidf_xgb"]
    model_titles = {
        "char_cnn": "Char-CNN (Neural Baseline)",
        "lr": "TF-IDF + LR (Linear Baseline)",
        "format_xgb": "Format-XGB (Surface Baseline)",
        "tfidf_xgb": "TF-IDF + XGB (Tree Baseline)",
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=DPI, sharey=True)
    axes = axes.flatten()
    
    lang_order = ["kha", "lus", "mni_rom", "nag", "ne", "all"]
    lang_labels = ["Khasi\n(kha)", "Mizo\n(lus)", "Meiteilon\n(mni_rom)", "Nagamese\n(nag)", "Nepali\n(ne)", "All\nPooled"]
    
    domain_cols = [
        ("synth_legit_fpr", "Synthetic Legit (S1)", "#4c72b0"),
        ("synth_police_advisory_fpr", "Police Advisory (S4)", "#dd8452"),
        ("real_world_fpr", "Real-World Out-of-Domain (S9)", "#55a868"),
    ]
    
    x = np.arange(len(lang_order))
    bar_width = 0.25
    offsets = [-bar_width, 0, bar_width]
    
    for ax_idx, m_name in enumerate(models):
        ax = axes[ax_idx]
        sub = df_plot[df_plot["model"] == m_name].set_index("language_code").reindex(lang_order)
        
        for d_idx, (col, label, color) in enumerate(domain_cols):
            vals = sub[col].values * 100.0 # percentage
            bars = ax.bar(
                x + offsets[d_idx], vals, width=bar_width,
                label=label if ax_idx == 0 else None,
                color=color, edgecolor="black", linewidth=0.6, alpha=0.9
            )
            
        ax.set_title(model_titles[m_name], fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(lang_labels, fontsize=9.5)
        ax.axhline(5.0, color="red", linestyle=":", linewidth=0.9, alpha=0.7)
        if ax_idx % 2 == 0:
            ax.set_ylabel("False Positive Rate (%)", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 75)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        
    fig.suptitle(
        "Domain Generalization: False-Alarm Rate on Synthetic vs. Police Advisories vs. Real-World Text",
        fontsize=14, fontweight="bold", y=0.98
    )
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=True, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    
    out_fig = os.path.join(FIGURES_DIR, "s9_synthetic_vs_real_comparison.png")
    plt.savefig(out_fig, dpi=DPI)
    plt.close()
    print(f"Generated {out_fig}")


def generate_figure3_feature_contrast_and_distribution():
    """
    Figure 3: Multi-panel explanatory diagnostic figure:
      Panel A: Text Length Distribution Shift (Synthetic Legit vs Real Legit)
      Panel B: Predicted Probability Distribution (Char-CNN vs Format-XGB vs LR)
      Panel C: Normalized Feature Contrast between Flagged and Unflagged Real Rows
    """
    # Load data
    real_path = os.path.join(PROCESSED_DIR, "legit_test_processed.parquet")
    df_real = pd.read_parquet(real_path)
    
    synth_path = os.path.join(ROOT, "data", "processed", "dedup.parquet")
    df_synth = pd.read_parquet(synth_path)
    df_synth_legit = df_synth[df_synth["label_binary"] == 0]
    
    preds_path = os.path.join(RESULTS_S9_DIR, "predictions.csv")
    df_preds = pd.read_csv(preds_path)
    
    # Save underlying data CSV
    # Aggregate mean predictions per row for models
    mean_preds_per_row = df_preds.groupby(["id", "model"])["probability"].mean().unstack().reset_index()
    df_merged = pd.merge(df_real, mean_preds_per_row, on="id", how="left")
    
    # Feature calculation for real
    import string
    from src.config import PLACEHOLDERS
    df_merged["char_len"] = df_merged["text_normalized"].str.len()
    df_merged["n_digits"] = df_merged["text_normalized"].apply(lambda t: sum(c.isdigit() for c in str(t)))
    df_merged["n_punct"] = df_merged["text_normalized"].apply(lambda t: sum(c in string.punctuation for c in str(t)))
    df_merged["n_ph"] = df_merged["text_normalized"].apply(lambda t: sum(str(t).count(ph) for ph in PLACEHOLDERS))
    df_merged["n_eng"] = df_merged["text_normalized"].apply(lambda t: len(str(t).split()))
    
    fig_data_out = os.path.join(FIGDATA_DIR, "fig_s9_feature_contrast.csv")
    df_merged[["id", "language_code", "char_len", "n_digits", "n_punct", "n_ph", "n_eng", "char_cnn", "lr", "format_xgb", "tfidf_xgb"]].to_csv(fig_data_out, index=False)
    print(f"Exported {fig_data_out}")
    
    # Create Figure
    fig = plt.figure(figsize=(16, 5.5), dpi=DPI)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.2])
    
    # ── Panel A: Text Length Distribution Shift ─────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    synth_lens = df_synth_legit["text_normalized"].str.len()
    real_lens = df_real["text_normalized"].str.len()
    
    sns.kdeplot(synth_lens, ax=ax0, fill=True, color="#4c72b0", label="Synthetic Legit (Chat)", alpha=0.5, clip=(0, 300))
    sns.kdeplot(real_lens, ax=ax0, fill=True, color="#55a868", label="Real-World Legit (News/Corpus)", alpha=0.5, clip=(0, 300))
    ax0.axvline(synth_lens.median(), color="#4c72b0", linestyle="--", linewidth=1.2, label=f"Synth Med: {synth_lens.median():.0f}c")
    ax0.axvline(real_lens.median(), color="#55a868", linestyle="--", linewidth=1.2, label=f"Real Med: {real_lens.median():.0f}c")
    ax0.set_title("(A) Length Distribution Shift", fontsize=12, fontweight="bold")
    ax0.set_xlabel("Message Length (Characters)", fontsize=11, fontweight="bold")
    ax0.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax0.set_xlim(0, 300)
    ax0.legend(frameon=True, fontsize=9.5, loc="upper right")
    
    # ── Panel B: Predicted Fraud Probability Distribution ───────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    p_cnn = df_merged["char_cnn"].values
    p_lr = df_merged["lr"].values
    p_fxgb = df_merged["format_xgb"].values
    
    sns.kdeplot(p_cnn, ax=ax1, fill=True, color="#55a868", label="Char-CNN (Peak at 0)", alpha=0.45, clip=(0, 1))
    sns.kdeplot(p_lr, ax=ax1, fill=True, color="#4c72b0", label="TF-IDF + LR", alpha=0.45, clip=(0, 1))
    sns.kdeplot(p_fxgb, ax=ax1, fill=True, color="#c44e52", label="Format-XGB (Bimodal / Shifted)", alpha=0.45, clip=(0, 1))
    ax1.axvline(0.5, color="black", linestyle=":", linewidth=1.2, label="Decision Threshold (0.5)")
    ax1.set_title("(B) Predicted Scam Probability on Real Text", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Predicted Scam Probability P(Scam)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax1.set_xlim(-0.02, 1.02)
    ax1.legend(frameon=True, fontsize=9.5, loc="upper center")
    
    # ── Panel C: Feature Contrast for Flagged vs Unflagged ───────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    # Define flagged under Char-CNN
    flagged = df_merged["char_cnn"] >= 0.5
    
    feats_to_show = [
        ("char_len", "Length (chars / 20)"),
        ("n_punct", "Punctuation Marks"),
        ("n_digits", "Digit Count"),
        ("n_ph", "Placeholder Count"),
        ("n_eng", "Word Count"),
    ]
    
    bar_y = np.arange(len(feats_to_show))
    b_h = 0.35
    
    flagged_means = []
    unflagged_means = []
    labels = []
    
    for col, lbl in feats_to_show:
        scale = 20.0 if col == "char_len" else 1.0
        f_m = df_merged[flagged][col].mean() / scale
        u_m = df_merged[~flagged][col].mean() / scale
        flagged_means.append(f_m)
        unflagged_means.append(u_m)
        labels.append(lbl)
        
    ax2.barh(bar_y - b_h/2, unflagged_means, height=b_h, color="#55a868", edgecolor="black", label=f"Unflagged Benign (n={sum(~flagged)})", alpha=0.85)
    ax2.barh(bar_y + b_h/2, flagged_means, height=b_h, color="#c44e52", edgecolor="black", label=f"False Alarms (n={sum(flagged)})", alpha=0.85)
    ax2.set_yticks(bar_y)
    ax2.set_yticklabels(labels, fontsize=10, fontweight="medium")
    ax2.set_xlabel("Mean Feature Value", fontsize=11, fontweight="bold")
    ax2.set_title("(C) Feature Contrast: Flagged vs. Unflagged", fontsize=12, fontweight="bold")
    ax2.legend(frameon=True, fontsize=9.5, loc="lower right")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    out_fig = os.path.join(FIGURES_DIR, "s9_feature_contrast_and_distribution.png")
    plt.savefig(out_fig, dpi=DPI)
    plt.close()
    print(f"Generated {out_fig}")


def main():
    print("=" * 70)
    print("GENERATING S9 DIAGNOSTIC AND COMPARATIVE FIGURES")
    print("=" * 70)
    generate_figure1_export()
    generate_figure2_synthetic_vs_real()
    generate_figure3_feature_contrast_and_distribution()
    print("\n[DONE] All S9 figures and underlying CSVs generated successfully.")


if __name__ == "__main__":
    main()
