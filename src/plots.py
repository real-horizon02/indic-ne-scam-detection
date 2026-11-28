"""
src/plots.py — All figure generation. Every figure reads from results/ or figures/data/.
Colour-blind-safe palette. 300 dpi. Captions written to figures/captions.md.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import DPI, PALETTE, FIG_EXT, FIGURES_DIR, FIGDATA_DIR

sns.set_theme(style="whitegrid")
CB_PALETTE = sns.color_palette("colorblind")


def _save(fig, name: str, caption: str = ""):
    """Save figure as PNG + PDF and append caption."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    for ext in FIG_EXT:
        fig.savefig(os.path.join(FIGURES_DIR, f"{name}.{ext}"),
                    dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    if caption:
        cap_path = os.path.join(FIGURES_DIR, "captions.md")
        with open(cap_path, "a", encoding="utf-8") as f:
            f.write(f"\n## {name}\n{caption}\n")


def _save_data(df: pd.DataFrame, name: str):
    os.makedirs(FIGDATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(FIGDATA_DIR, f"{name}.csv"), index=False)


# ─── Figure 1: Row counts before/after dedup ───────────────────────────────────

def fig1_row_counts(df_full: pd.DataFrame, df_dedup: pd.DataFrame):
    data = []
    for lang in df_full["language_code"].unique():
        for label in ["fraud", "legit"]:
            n_full  = ((df_full["language_code"] == lang) & (df_full["label"] == label)).sum()
            n_dedup = ((df_dedup["language_code"] == lang) & (df_dedup["label"] == label)).sum()
            data.append({"language": lang, "label": label, "stage": "full",  "count": n_full})
            data.append({"language": lang, "label": label, "stage": "dedup", "count": n_dedup})
    df_plot = pd.DataFrame(data)
    _save_data(df_plot, "fig1_row_counts")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax, lbl in zip(axes, ["fraud", "legit"]):
        sub = df_plot[df_plot["label"] == lbl]
        pivot = sub.pivot(index="language", columns="stage", values="count")
        pivot.plot(kind="bar", ax=ax, color=[CB_PALETTE[0], CB_PALETTE[1]], edgecolor="black")
        ax.set_title(f"{lbl.capitalize()} rows (full vs. deduplicated)")
        ax.set_xlabel("Language code")
        ax.set_ylabel("Row count")
        ax.legend(title="Stage")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 1: Row counts per language × label, before and after deduplication\n"
                 "(synthetic data; kha, lus, mni_rom, nag: provisional; ne: author-checked)",
                 fontsize=10)
    fig.tight_layout()
    _save(fig, "fig1_row_counts",
          "Row counts per language × label before and after deduplication. "
          "All data are synthetic and template-generated. "
          "kha, lus, mni_rom, nag are provisional (no native-speaker review). "
          "ne is author-checked.")


# ─── Figure 2: Category × language heatmap ─────────────────────────────────────

def fig2_category_heatmap(df: pd.DataFrame):
    for label in ["fraud", "legit"]:
        sub = df[df["label"] == label]
        pivot = sub.groupby(["category", "language_code"]).size().unstack(fill_value=0)
        _save_data(pivot.reset_index(), f"fig2_cat_heatmap_{label}")

        fig, ax = plt.subplots(figsize=(10, max(6, len(pivot) * 0.45)))
        sns.heatmap(pivot, annot=True, fmt="d", cmap="Blues", ax=ax,
                    linewidths=0.5, cbar_kws={"label": "Row count"})
        ax.set_title(f"Figure 2 ({label}): Category × language row counts (synthetic, deduplicated)\n"
                     "Provisional languages: kha, lus, mni_rom, nag", fontsize=10)
        ax.set_xlabel("Language code")
        ax.set_ylabel("Category")
        fig.tight_layout()
        _save(fig, f"fig2_category_heatmap_{label}",
              f"Category × language heatmap ({label}). All data synthetic. "
              "Provisional: kha, lus, mni_rom, nag.")


# ─── Figure 3: Placeholder prevalence ──────────────────────────────────────────

def fig3_placeholder_prevalence(df: pd.DataFrame, ph_cols: list):
    data = df.groupby(["language_code", "label"])[ph_cols].mean().reset_index()
    _save_data(data, "fig3_placeholder_prev")

    fig, axes = plt.subplots(1, len(ph_cols), figsize=(4 * len(ph_cols), 5), sharey=False)
    if len(ph_cols) == 1:
        axes = [axes]
    for ax, ph in zip(axes, ph_cols):
        pivot = data.pivot(index="language_code", columns="label", values=ph)
        pivot.plot(kind="bar", ax=ax, color=[CB_PALETTE[2], CB_PALETTE[3]], edgecolor="black")
        ax.set_title(ph, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Mean count")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="label", fontsize=7)
    fig.suptitle("Figure 3: Placeholder prevalence by language × label (synthetic data)",
                 fontsize=10)
    fig.tight_layout()
    _save(fig, "fig3_placeholder_prevalence",
          "Mean placeholder counts per row, by language and label. Synthetic data.")


# ─── Figure 5: S0 leakage bars ─────────────────────────────────────────────────

def fig5_leakage_bars(scores: pd.DataFrame):
    """scores: columns condition, macro_f1."""
    _save_data(scores, "fig5_leakage_bars")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [CB_PALETTE[i] for i in range(len(scores))]
    bars = ax.bar(scores["condition"], scores["macro_f1"], color=colors, edgecolor="black")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Figure 5 (S0): Leakage demonstration — LR Macro-F1 under three conditions\n"
                 "(synthetic data)", fontsize=10)
    for bar, val in zip(bars, scores["macro_f1"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, "fig5_leakage_bars",
          "S0 leakage demonstration. LR Macro-F1 under random split (with duplicates), "
          "random split (deduplicated), and family-grouped CV. Synthetic data.")


# ─── Figure 6: S1 Macro-F1 with CI and fold points ────────────────────────────

def fig6_s1_macro_f1(results_df: pd.DataFrame):
    """results_df: model, macro_f1_mean, macro_f1_std, ci_lo, ci_hi, + fold-level rows."""
    _save_data(results_df, "fig6_s1_macro_f1")
    fig, ax = plt.subplots(figsize=(10, 5))
    models = results_df["model"].unique()
    means  = results_df.groupby("model")["macro_f1_mean"].first()
    ci_lo  = results_df.groupby("model")["ci_lo"].first()
    ci_hi  = results_df.groupby("model")["ci_hi"].first()
    x = np.arange(len(models))
    m_vals = means[models].values
    err_lo = np.clip(m_vals - ci_lo[models].values, 0, None)
    err_hi = np.clip(ci_hi[models].values - m_vals, 0, None)
    ax.bar(x, m_vals, color=CB_PALETTE[:len(models)], alpha=0.7, edgecolor="black")
    ax.errorbar(x, m_vals, yerr=[err_lo, err_hi],
                fmt="none", color="black", capsize=5, linewidth=2)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Chance level (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.legend(loc="lower right")
    ax.set_title("Figure 6 (S1): Macro-F1 per model with 95% CI (bootstrap)\n"
                 "Family-grouped 5-fold CV, 3 seeds — synthetic data", fontsize=10)
    fig.tight_layout()
    _save(fig, "fig6_s1_macro_f1",
          "S1 main benchmark: Macro-F1 per model with 95% bootstrap CI. "
          "Family-grouped CV, all 5 languages pooled. Synthetic data. "
          "Provisional: kha, lus, mni_rom, nag.")


# ─── Figure 8: S2 LOLO (S2a vs S2b comparison) ─────────────────────────────────

def fig8_s2_lolo(df_s2a: pd.DataFrame, df_s2b: pd.DataFrame):
    """Compare S2a (seen scam types in train) vs S2b (unseen scam types)."""
    df_s2a = df_s2a.copy()
    df_s2b = df_s2b.copy()
    df_s2a["setting"] = "S2a (seen scam types)"
    df_s2b["setting"] = "S2b (unseen scam types)"
    combined = pd.concat([df_s2a, df_s2b], ignore_index=True)
    _save_data(combined, "fig8_s2_lolo")

    y_col = "macro_f1_mean" if "macro_f1_mean" in combined.columns else "mean"
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=combined, x="held_out", y=y_col, hue="setting",
                palette=[CB_PALETTE[0], CB_PALETTE[1]], ax=ax, edgecolor="black")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Held-out Language")
    ax.set_ylabel("Macro-F1 (mean over models & seeds)")
    ax.set_title("Figure 8 (S2): Leave-one-language-out transfer performance\n"
                 "Impact of unseen scam types (S2b) vs seen scam types (S2a)\n"
                 "Provisional: kha, lus, mni_rom, nag — synthetic data", fontsize=10)
    ax.legend(title="Setting")
    fig.tight_layout()
    _save(fig, "fig8_s2_lolo",
          "S2 leave-one-language-out transfer: S2a (seen scam types) vs S2b (unseen scam types). "
          "Synthetic data. Provisional: kha, lus, mni_rom, nag.")


# ─── Figure 9: S3 Shortcut ablations ──────────────────────────────────────────

def fig9_s3_ablations(df_s3: pd.DataFrame):
    """Bar plot of S3 shortcut ablations."""
    _save_data(df_s3, "fig9_s3_ablations")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df_s3))
    colors = [CB_PALETTE[i % len(CB_PALETTE)] for i in range(len(df_s3))]
    val_col = "macro_f1_mean" if "macro_f1_mean" in df_s3.columns else "mean"
    std_col = "macro_f1_std" if "macro_f1_std" in df_s3.columns else "std"
    bars = ax.bar(x, df_s3[val_col], color=colors, edgecolor="black", width=0.6)
    if std_col in df_s3.columns:
        ax.errorbar(x, df_s3[val_col], yerr=df_s3[std_col],
                    fmt="none", color="black", capsize=4, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df_s3["ablation"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Figure 9 (S3): Shortcut ablations (family-grouped CV, repeat 0)\n"
                 "Synthetic data", fontsize=10)
    for bar, val in zip(bars, df_s3[val_col]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig9_s3_ablations",
          "S3 shortcut ablations Macro-F1 across format-only, raw-text, top-5 token masking, "
          "and placeholder stripping. Synthetic data.")


# ─── Figure 10: S4 Hard legit evaluation ──────────────────────────────────────

def fig10_s4_hard_legit(df_fa: pd.DataFrame):
    """Police advisory false alarm rate by model."""
    if "fa_rate_mean" not in df_fa.columns and "fa_rate" in df_fa.columns:
        df_fa = df_fa.groupby("model")["fa_rate"].agg(["mean", "std"]).reset_index()
        df_fa.rename(columns={"mean": "fa_rate_mean", "std": "fa_rate_std"}, inplace=True)
    _save_data(df_fa, "fig10_s4_hard_legit")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df_fa))
    bars = ax.bar(x, df_fa["fa_rate_mean"] * 100, color=CB_PALETTE[:len(df_fa)], edgecolor="black", width=0.5)
    if "fa_rate_std" in df_fa.columns:
        ax.errorbar(x, df_fa["fa_rate_mean"] * 100, yerr=df_fa["fa_rate_std"].fillna(0) * 100,
                    fmt="none", color="black", capsize=4, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df_fa["model"], rotation=20, ha="right")
    ax.set_ylabel("False Alarm Rate on Police Advisories (%)")
    ax.set_title("Figure 10 (S4): Hard legit test — Police advisory false alarm rate\n"
                 "Synthetic data — non-chat official advisories mistaken for fraud", fontsize=10)
    for bar, val in zip(bars, df_fa["fa_rate_mean"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig10_s4_hard_legit",
          "S4 hard legit evaluation: False alarm rate on police advisory messages. "
          "Advisories cite scam warnings and keywords; naive models flag them as fraud. "
          "Synthetic data.")


# ─── Figure 12: S8 Efficiency vs Performance ──────────────────────────────────

def fig12_s8_efficiency(df_eff: pd.DataFrame, df_s1: pd.DataFrame):
    """Throughput vs Macro-F1 tradeoff."""
    eff_b256 = df_eff[df_eff["batch_size"] == 256].copy()
    merged = pd.merge(eff_b256, df_s1[["model", "macro_f1_mean"]], on="model", how="inner")
    _save_data(merged, "fig12_s8_efficiency")

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, row in merged.iterrows():
        ax.scatter(row["msg_per_sec"], row["macro_f1_mean"], s=120,
                   color=CB_PALETTE[i % len(CB_PALETTE)], edgecolor="black", label=row["model"])
        ax.annotate(row["model"], (row["msg_per_sec"], row["macro_f1_mean"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (msg/s, log scale, batch size 256)")
    ax.set_ylabel("S1 Macro-F1 (family-grouped CV)")
    ax.set_title("Figure 12 (S8): Throughput vs Detection Performance Tradeoff\n"
                 "RTX 5090 GPU — Synthetic data", fontsize=10)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.tight_layout()
    _save(fig, "fig12_s8_efficiency",
          "S8 efficiency tradeoff: Inference throughput (msg/s) vs S1 Macro-F1. "
          "Measured on NVIDIA RTX 5090 at batch size 256. Synthetic data.")


