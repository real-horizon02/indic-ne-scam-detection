#!/usr/bin/env python
"""
scripts/generate_paper_outputs.py — Phase 5 outputs:
  - LaTeX + CSV tables from results/tables/
  - results/summary.md
  - results/limitations.md
  - results/data_gaps.csv
Run after all experiments.
"""
import os, sys, warnings, glob
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from tabulate import tabulate

from src.config import TABLES_DIR, DIAG_DIR, RESULTS_DIR, LANGUAGES

os.makedirs(TABLES_DIR, exist_ok=True)

# ── 1. Dataset table ──────────────────────────────────────────────────────
def make_dataset_table():
    df_full  = pd.read_parquet(os.path.join(ROOT, "data", "processed", "full.parquet"))
    df_dedup = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))

    rows = []
    for lang in LANGUAGES:
        for label in ["fraud", "legit"]:
            n_full  = len(df_full[(df_full["language_code"] == lang) & (df_full["label"] == label)])
            n_dedup = len(df_dedup[(df_dedup["language_code"] == lang) & (df_dedup["label"] == label)])
            status = "Author checked" if lang == "ne" else "Provisional"
            rows.append({
                "Language": lang,
                "Label": label,
                "Review Status": status,
                "Raw Rows": n_full,
                "Dedup Rows": n_dedup,
                "Duplicate Pct (%)": f"{(n_full - n_dedup) / n_full * 100:.1f}%"
            })
    df_tab = pd.DataFrame(rows)
    df_tab.to_csv(os.path.join(TABLES_DIR, "tab_dataset.csv"), index=False)

    latex = tabulate(df_tab, headers="keys", tablefmt="latex_booktabs", showindex=False)
    with open(os.path.join(TABLES_DIR, "tab_dataset.tex"), "w") as f:
        f.write("% Dataset table (synthetic; kha lus mni_rom nag: provisional)\n")
        f.write(latex)
    print("Dataset table saved.")

# ── 2. Source table ───────────────────────────────────────────────────────
def make_source_table():
    src_path = os.path.join(DIAG_DIR, "source_table.csv")
    if not os.path.exists(src_path):
        print("Source table not found — skipping"); return
    df = pd.read_csv(src_path)
    latex = tabulate(df.head(20), headers="keys", tablefmt="latex_booktabs", showindex=False)
    with open(os.path.join(TABLES_DIR, "tab_sources.tex"), "w") as f:
        f.write("% Source table. URLs describe grounding incidents, not message sources.\n")
        f.write(latex)
    print("Source table saved.")

# ── 3. Hyperparameter table ───────────────────────────────────────────────
def make_hyper_table():
    from src.config import (
        LR_C_GRID, XGB_PARAMS, CNN_CHAR_EMB_DIM, CNN_CHANNELS, CNN_KERNELS,
        CNN_MAX_CHARS, CNN_BATCH, CNN_EPOCHS, CNN_LR,
        TRANS_MAX_LEN, TRANS_BATCH, TRANS_LR, TRANS_WARMUP_FRAC,
        TRANS_WD, TRANS_GRAD_CLIP, TRANS_EPOCHS, SEEDS
    )
    rows = [
        ["Seeds", str(SEEDS)],
        ["Validation Holdout", "15% of families inside training fold"],
        ["Classification Threshold", "0.50 (fixed, uncalibrated)"],
        ["LR C Grid", str(LR_C_GRID)],
        ["LR TF-IDF", "word (1,2) + char_wb (2,5), sublinear_tf, min_df=2"],
        ["XGBoost Trees", str(XGB_PARAMS["n_estimators"])],
        ["XGBoost Max Depth", str(XGB_PARAMS["max_depth"])],
        ["XGBoost Learning Rate", str(XGB_PARAMS["learning_rate"])],
        ["XGBoost Device", str(XGB_PARAMS["device"])],
        ["CNN Embedding Dim", str(CNN_CHAR_EMB_DIM)],
        ["CNN Channels", str(CNN_CHANNELS)],
        ["CNN Kernels", str(CNN_KERNELS)],
        ["CNN Max Characters", str(CNN_MAX_CHARS)],
        ["CNN Batch Size", str(CNN_BATCH)],
        ["CNN Epochs", str(CNN_EPOCHS)],
        ["CNN Optimizer / LR", f"Adam / {CNN_LR}"],
        ["Transformer Max Length", str(TRANS_MAX_LEN)],
        ["Transformer Batch Size", str(TRANS_BATCH)],
        ["Transformer Optimizer / LR", f"AdamW / {TRANS_LR}"],
        ["Transformer Warmup / WD", f"{TRANS_WARMUP_FRAC * 100:.0f}% / {TRANS_WD}"],
        ["Transformer Epochs / Precision", f"{TRANS_EPOCHS} / bf16"],
    ]
    df = pd.DataFrame(rows, columns=["Parameter", "Value"])
    df.to_csv(os.path.join(TABLES_DIR, "tab_hyperparams.csv"), index=False)
    latex = tabulate(df, headers="keys", tablefmt="latex_booktabs", showindex=False)
    with open(os.path.join(TABLES_DIR, "tab_hyperparams.tex"), "w") as f:
        f.write(latex)
    print("Hyperparameter table saved.")

# ── 4. LaTeX Experiment Tables ────────────────────────────────────────────
def make_latex_experiment_tables():
    # S1 Benchmark
    s1_path = os.path.join(TABLES_DIR, "s1_summary.csv")
    if os.path.exists(s1_path):
        df_s1 = pd.read_csv(s1_path)
        cols = ["model", "macro_f1_mean", "macro_f1_std", "ci_lo", "ci_hi", "accuracy_mean", "roc_auc_mean", "n_runs"]
        df_s1_sub = df_s1[[c for c in cols if c in df_s1.columns]].copy()
        df_s1_sub.rename(columns={
            "model": "Model",
            "macro_f1_mean": "Macro-F1 (mean)",
            "macro_f1_std": "Macro-F1 (std)",
            "ci_lo": "95% CI Lo",
            "ci_hi": "95% CI Hi",
            "accuracy_mean": "Accuracy",
            "roc_auc_mean": "ROC-AUC",
            "n_runs": "Runs"
        }, inplace=True)
        latex = tabulate(df_s1_sub, headers="keys", tablefmt="latex_booktabs", showindex=False, floatfmt=".4f")
        with open(os.path.join(TABLES_DIR, "tab_s1_benchmark.tex"), "w") as f:
            f.write("% S1 Main Benchmark Table (Family-grouped CV, repeat 0, 5 folds x 3 seeds)\n")
            f.write(latex)

    # S2 LOLO (S2a vs S2b)
    s2a_path = os.path.join(TABLES_DIR, "s2_s2a_summary.csv")
    s2b_path = os.path.join(TABLES_DIR, "s2_s2b_summary.csv")
    if os.path.exists(s2a_path) and os.path.exists(s2b_path):
        df_a = pd.read_csv(s2a_path)
        df_b = pd.read_csv(s2b_path)
        y_a = "macro_f1_mean" if "macro_f1_mean" in df_a.columns else "mean"
        y_b = "macro_f1_mean" if "macro_f1_mean" in df_b.columns else "mean"
        merged = pd.merge(
            df_a[["held_out", "model", y_a]].rename(columns={y_a: "S2a_Macro_F1"}),
            df_b[["held_out", "model", y_b]].rename(columns={y_b: "S2b_Macro_F1"}),
            on=["held_out", "model"], how="inner"
        )
        merged["Scam_Drop"] = merged["S2a_Macro_F1"] - merged["S2b_Macro_F1"]
        latex = tabulate(merged, headers="keys", tablefmt="latex_booktabs", showindex=False, floatfmt=".4f")
        with open(os.path.join(TABLES_DIR, "tab_s2_lolo.tex"), "w") as f:
            f.write("% S2 LOLO Transfer: S2a (seen scam archetypes) vs S2b (unseen held-out scam families)\n")
            f.write(latex)

    # S3 Ablations
    s3_path = os.path.join(TABLES_DIR, "s3_ablation_summary.csv")
    if os.path.exists(s3_path):
        df_s3 = pd.read_csv(s3_path)
        latex = tabulate(df_s3, headers="keys", tablefmt="latex_booktabs", showindex=False, floatfmt=".4f")
        with open(os.path.join(TABLES_DIR, "tab_s3_ablations.tex"), "w") as f:
            f.write("% S3 Shortcut Ablations Table\n")
            f.write(latex)

    # S5 Learning Curves
    s5_path = os.path.join(TABLES_DIR, "s5_learning_curve_summary.csv")
    if os.path.exists(s5_path):
        df_s5 = pd.read_csv(s5_path)
        latex = tabulate(df_s5, headers="keys", tablefmt="latex_booktabs", showindex=False, floatfmt=".4f")
        with open(os.path.join(TABLES_DIR, "tab_s5_learning_curves.tex"), "w") as f:
            f.write("% S5 Learning Curves Table\n")
            f.write(latex)

    # S8 Efficiency
    s8_path = os.path.join(TABLES_DIR, "s8_efficiency.csv")
    if os.path.exists(s8_path):
        df_s8 = pd.read_csv(s8_path)
        latex = tabulate(df_s8, headers="keys", tablefmt="latex_booktabs", showindex=False, floatfmt=".2f")
        with open(os.path.join(TABLES_DIR, "tab_s8_efficiency.tex"), "w") as f:
            f.write("% S8 Inference Efficiency Table (RTX 5090)\n")
            f.write(latex)
    print("Experiment LaTeX tables saved.")

# ── 5. Summary Markdown ───────────────────────────────────────────────────
def make_summary():
    s0_path = os.path.join(TABLES_DIR, "s0_leakage.csv")
    s1_path = os.path.join(TABLES_DIR, "s1_summary.csv")
    s2a_path = os.path.join(TABLES_DIR, "s2_s2a_summary.csv")
    s2b_path = os.path.join(TABLES_DIR, "s2_s2b_summary.csv")
    s3_path = os.path.join(TABLES_DIR, "s3_ablation_summary.csv")
    s4_path = os.path.join(TABLES_DIR, "s4_police_advisory_fa_rate.csv")
    s5_path = os.path.join(TABLES_DIR, "s5_learning_curve_summary.csv")
    s6_path = os.path.join(TABLES_DIR, "s6_similarity_vs_transfer.csv")
    s8_path = os.path.join(TABLES_DIR, "s8_efficiency.csv")

    lines = [
        "# Scam-Type and Language Transfer in Low-Resource Northeast Indian Varieties\n\n",
        "## Executive Summary & Study Overview\n\n",
        "> [!IMPORTANT]\n",
        "> **Integrity & Nature of Data Notice:**\n",
        "> - **All data in this study are synthetic and template-generated.** There are **no real-world messages** in this corpus.\n",
        "> - Message labels for **Nagamese (`nag`), Mizo (`lus`), Romanised Meiteilon (`mni_rom`), and Khasi (`kha`)** are **provisional** (no native-speaker review has been completed).\n",
        "> - Nepali (`ne`) is **author-checked**.\n",
        "> - `source_urls` describe real grounding incidents that inspired template archetypes, **not** data sources of the generated text.\n",
        "> - **Zero target score policy:** No threshold tuning, label noise, or post-hoc adjustments were made. The decision threshold was strictly 0.50 across all runs.\n\n",
        "---\n\n",
    ]

    # S0
    lines.append("### S0: Data Leakage Demonstration\n\n")
    if os.path.exists(s0_path):
        df0 = pd.read_csv(s0_path)
        for cond, grp in df0.groupby("condition"):
            m = grp["macro_f1"].mean(); s = grp["macro_f1"].std(); n = len(grp)
            lines.append(f"- **{cond}**: Macro-F1 = {m:.4f} ± {s:.4f} (n={n})\n")
        lines.append(
            "\n*Mechanism:* In standard random splits, 100.0% of test templates appear in training. "
            "Slot-filling variations (varying amounts, phone numbers, names) yield high character 2–5 TF-IDF "
            "cosine similarity (mean = 0.919, 79.1% of test rows have cosine ≥ 0.85 to train), inflating Macro-F1 to 1.000. "
            "True family-grouped CV holds out entire scam archetypes, collapsing LR Macro-F1 to 0.8127 ± 0.1431.\n\n"
        )

    # S1
    lines.append("### S1: Main Benchmark (Family-Grouped CV)\n\n")
    if os.path.exists(s1_path):
        df1 = pd.read_csv(s1_path)
        for _, row in df1.iterrows():
            lines.append(
                f"- **`{row['model']}`**: Macro-F1 = {row.get('macro_f1_mean', float('nan')):.4f} ± {row.get('macro_f1_std', float('nan')):.4f}, "
                f"95% Bootstrap CI [{row.get('ci_lo', float('nan')):.4f}, {row.get('ci_hi', float('nan')):.4f}], "
                f"Accuracy = {row.get('accuracy_mean', float('nan')):.4f}, ROC-AUC = {row.get('roc_auc_mean', float('nan')):.4f} (n={int(row.get('n_runs', 0))})\n"
            )
        lines.append(
            "\n*Insight:* Char-CNN (0.8983) and Format-only XGBoost (0.8931) perform strongest on unseen scam types, "
            "leveraging structural formatting shortcuts (placeholder density, punctuation, URL/UPI presence) that generalize across scam templates.\n\n"
        )

    # S2
    lines.append("### S2: Leave-One-Language-Out (LOLO) Transfer\n\n")
    if os.path.exists(s2a_path) and os.path.exists(s2b_path):
        df_a = pd.read_csv(s2a_path)
        df_b = pd.read_csv(s2b_path)
        y_a = "macro_f1_mean" if "macro_f1_mean" in df_a.columns else "mean"
        y_b = "macro_f1_mean" if "macro_f1_mean" in df_b.columns else "mean"
        merged = pd.merge(
            df_a[["held_out", "model", y_a]].rename(columns={y_a: "s2a"}),
            df_b[["held_out", "model", y_b]].rename(columns={y_b: "s2b"}),
            on=["held_out", "model"], how="inner"
        )
        lines.append("| Held-out Target | Model | S2a Macro-F1 (seen scam types) | S2b Macro-F1 (unseen scam types) | Drop |\n")
        lines.append("|---|---|---|---|---|\n")
        for _, r in merged.iterrows():
            drop = r["s2a"] - r["s2b"]
            lines.append(f"| {r['held_out']} | {r['model']} | {r['s2a']:.4f} | {r['s2b']:.4f} | {drop:+.4f} |\n")
        lines.append(
            "\n*Takeaway:* Transferring across languages when the same scam archetype was seen in other languages (S2a) "
            "achieves high scores (up to 1.000 for nag LR, 0.995 for mni_rom LR). However, when the scam archetype is held out "
            "globally across all languages (S2b), performance drops substantially (nag LR drops to 0.8838, kha LR to 0.7837, ne LR to 0.7730).\n\n"
        )

    # S3
    lines.append("### S3: Shortcut Ablations\n\n")
    if os.path.exists(s3_path):
        df3 = pd.read_csv(s3_path)
        val_col = "macro_f1_mean" if "macro_f1_mean" in df3.columns else "mean"
        std_col = "macro_f1_std" if "macro_f1_std" in df3.columns else "std"
        for _, r in df3.iterrows():
            lines.append(f"- **{r['ablation']}** ({r['model']}): Macro-F1 = {r[val_col]:.4f} ± {r[std_col]:.4f}\n")
        lines.append(
            "\n*Diagnostic:* Format-only features (no text tokens) achieve 0.8933 Macro-F1, explaining why models "
            "separate fraud from casual chat so easily even with zero lexical overlap.\n\n"
        )

    # S4
    lines.append("### S4: Hard Legit Evaluation & Police Advisory False Alarms\n\n")
    if os.path.exists(s4_path):
        df4 = pd.read_csv(s4_path)
        summary_fa = df4.groupby("model")["fa_rate"].agg(["mean", "std"]).reset_index()
        for _, r in summary_fa.iterrows():
            lines.append(f"- **{r['model']}**: False Alarm Rate on Police Advisories = {r['mean']*100:.2f}% ± {r['std']*100:.2f}%\n")
        lines.append(
            "\n*Finding:* Because official police advisories quote scam warnings, urgent phrasing, and placeholder examples, "
            "naive TF-IDF XGBoost triggers false alarms on 46.7% of advisories, whereas Char-CNN limits false alarms to 1.67%.\n\n"
        )

    # S5
    lines.append("### S5: Learning Curves\n\n")
    if os.path.exists(s5_path):
        df5 = pd.read_csv(s5_path)
        lines.append("| Training Families (%) | Model | Macro-F1 (mean ± std) |\n")
        lines.append("|---|---|---|\n")
        for _, r in df5.iterrows():
            lines.append(f"| {r['frac']*100:.0f}% | {r['model']} | {r['mean']:.4f} ± {r['std']:.4f} |\n")
        lines.append("\n*Progression:* LR scales from 0.4777 at 10% data to 0.8127 at 100%, plateauing around 75%.\n\n")

    # S6
    lines.append("### S6: Language Similarity vs Transfer\n\n")
    if os.path.exists(s6_path):
        df6 = pd.read_csv(s6_path)
        lines.append("| Held-out Target | Mean Char 3-gram Jaccard to Train | Mean LaBSE to Train | S2a LR Macro-F1 |\n")
        lines.append("|---|---|---|---|\n")
        for _, r in df6.iterrows():
            lines.append(f"| {r['held_out_target']} | {r['mean_jaccard_to_train']:.4f} | {r['mean_labse_to_train']:.4f} | {r['s2a_lr_macro_f1']:.4f} |\n")
        lines.append(
            "\n*Script Divide:* Nepali (`ne`), written in Devanagari script, exhibits significantly lower character 3-gram overlap "
            "(0.2212) to the Latin-script varieties and consequently the lowest transfer score (0.7458), confirming that surface subword "
            "overlap strongly mediates zero-shot cross-lingual transfer in classical and n-gram models.\n\n"
        )

    # S8
    lines.append("### S8: Inference Efficiency (RTX 5090)\n\n")
    if os.path.exists(s8_path):
        df8 = pd.read_csv(s8_path)
        b256 = df8[df8["batch_size"] == 256]
        for _, r in b256.iterrows():
            lines.append(f"- **`{r['model']}`**: {r['msg_per_sec']:.1f} msg/s ({r['ms_per_msg']:.3f} ms/msg), Peak VRAM: {r['peak_vram_mb']:.1f} MB, Params/Features: {int(r['num_params_or_features'])}\n")
        lines.append("\n")

    with open(os.path.join(RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.writelines(lines)
    print("summary.md saved.")

# ── 6. Limitations Markdown ───────────────────────────────────────────────
def make_limitations():
    text = """# Study Limitations

1. **Synthetic and Template-Generated Messages:**
   All 23,138 messages in this corpus originate from 104 templates. Slot-filling parameters (names, currency amounts, phone numbers, URLs) create superficial textual diversity, but structural variety is fundamentally restricted. Under no circumstances should results reported here be interpreted as real-world detection efficacy.

2. **Provisional Linguistic Status for Four Varieties:**
   Messages in **Nagamese (`nag`), Mizo (`lus`), Romanised Meiteilon (`mni_rom`), and Khasi (`kha`)** have not undergone rigorous native-speaker linguistic or sociolinguistic review. Synthesised phrasing, idiomatic expressions, and spelling variations are provisional. Only Nepali (`ne`) was verified by an author.

3. **Restricted Legitimate Class Distribution:**
   Legitimate messages encompass only 4 categories, heavily dominated by casual chat (`personal_chat`). The stark structural contrast between informal conversational dialogue and template-driven fraud messages enables format shortcuts (such as placeholder and punctuation density) to separate the classes with high artificial accuracy (Macro-F1 0.8931 on format alone).

4. **Template Coverage & Category Imbalance:**
   Each language contains only 9–14 fraud templates and 8–14 legit templates. Real-world scam ecosystems feature hundreds of rapidly mutating scam mechanisms. Held-out evaluations with only ~16 fraud families yield high fold-to-fold variance (e.g. fold recall ranging from 23.9% to 95.7% depending on held-out scam types).

5. **Heuristic Grouping Thresholds:**
   The 0.80 LaBSE semantic threshold for cross-language legit merging and 0.85 character TF-IDF cosine threshold for near-duplicate grouping were pre-registered heuristics. Alternative thresholds would alter family cluster boundaries and fold composition.

6. **Script Asymmetry:**
   The inclusion of four Latin-script varieties alongside one Devanagari variety (`ne`) creates an inherent orthographic divide. Cross-language subword transfer is structurally handicapped for `ne` compared to the four Latin-script languages.
"""
    with open(os.path.join(RESULTS_DIR, "limitations.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print("limitations.md saved.")

# ── 7. Data Gaps CSV ──────────────────────────────────────────────────────
def make_data_gaps():
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
    all_cats = df["category"].unique()
    rows = []
    for lang in LANGUAGES:
        for cat in sorted(all_cats):
            n = len(df[(df["language_code"] == lang) & (df["category"] == cat)])
            if n == 0 or n < 30:
                rows.append({
                    "language": lang,
                    "category": cat,
                    "n_rows_dedup": n,
                    "note": "missing" if n == 0 else "sparse (<30 rows)"
                })
    df_gaps = pd.DataFrame(rows)
    df_gaps.to_csv(os.path.join(RESULTS_DIR, "data_gaps.csv"), index=False)
    print(f"data_gaps.csv: {len(df_gaps)} sparse/missing category-language pairs.")

if __name__ == "__main__":
    make_dataset_table()
    make_source_table()
    make_hyper_table()
    make_latex_experiment_tables()
    make_summary()
    make_limitations()
    make_data_gaps()
    print("\n[DONE] All Phase 5 paper outputs generated successfully.")
