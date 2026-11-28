#!/usr/bin/env python
"""
S6 — Language similarity:
Char 3-gram Jaccard and mean LaBSE similarity between each pair of the five languages;
relate to S2a scores (descriptive only, n = 5, no significance claim).
Run: python scripts/s6_similarity.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from src.config import DIAG_DIR, TABLES_DIR, LANGUAGES

os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))

# 1. Char 3-gram Jaccard similarity
def get_char_3grams(texts):
    grams = set()
    for t in texts:
        t = f"  {t}  "
        for i in range(len(t) - 2):
            grams.add(t[i:i+3])
    return grams

lang_grams = {}
for lang in LANGUAGES:
    texts = df[df["language_code"] == lang]["canon"].tolist()
    lang_grams[lang] = get_char_3grams(texts)

jaccard_matrix = pd.DataFrame(index=LANGUAGES, columns=LANGUAGES, dtype=float)
for l1 in LANGUAGES:
    for l2 in LANGUAGES:
        s1 = lang_grams[l1]
        s2 = lang_grams[l2]
        union = len(s1 | s2)
        inter = len(s1 & s2)
        jaccard_matrix.loc[l1, l2] = inter / union if union > 0 else 0.0

jaccard_matrix.to_csv(os.path.join(TABLES_DIR, "s6_char_jaccard_similarity.csv"))
print("Char 3-gram Jaccard Similarity:")
print(jaccard_matrix.round(4))

# 2. LaBSE similarity matrix (from Phase 0 diagnostics)
labse_sim_path = os.path.join(DIAG_DIR, "lang_labse_similarity.csv")
if os.path.exists(labse_sim_path):
    labse_matrix = pd.read_csv(labse_sim_path, index_col=0)
    print("\nLaBSE Semantic Similarity:")
    print(labse_matrix.round(4))
    labse_matrix.to_csv(os.path.join(TABLES_DIR, "s6_labse_similarity.csv"))

# 3. Combine pair metrics with S2a cross-language transfer scores
s2a_summary_path = os.path.join(TABLES_DIR, "s2_s2a_summary.csv")
if os.path.exists(s2a_summary_path):
    s2a_df = pd.read_csv(s2a_summary_path)
    # Match average training languages similarity to held-out target
    pairs_list = []
    for held_out in LANGUAGES:
        train_langs = [l for l in LANGUAGES if l != held_out]
        mean_jaccard = np.mean([jaccard_matrix.loc[held_out, tl] for tl in train_langs])
        mean_labse = np.nan
        if os.path.exists(labse_sim_path):
            mean_labse = np.mean([labse_matrix.loc[held_out, tl] for tl in train_langs])
        
        col = "macro_f1_mean" if "macro_f1_mean" in s2a_df.columns else "mean"
        lr_f1 = s2a_df[(s2a_df["held_out"] == held_out) & (s2a_df["model"] == "lr")][col].values
        lr_val = lr_f1[0] if len(lr_f1) > 0 else np.nan

        pairs_list.append({
            "held_out_target": held_out,
            "mean_jaccard_to_train": mean_jaccard,
            "mean_labse_to_train": mean_labse,
            "s2a_lr_macro_f1": lr_val
        })
    df_corr = pd.DataFrame(pairs_list)
    df_corr.to_csv(os.path.join(TABLES_DIR, "s6_similarity_vs_transfer.csv"), index=False)
    print("\nSimilarity vs S2a Transfer:")
    print(df_corr.to_string(index=False))

print("\n[DONE] S6 complete.")
