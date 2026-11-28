#!/usr/bin/env python
"""
Phase 0 (step 5) — Multilingual cross-language template similarity (mean-centered).
Run: python scripts/phase0_labse.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src.config import DIAG_DIR, LABSE_FAMILY_THRESHOLD, LABSE_SIM_THRESHOLD, LABSE_BATCH
from src.features import embed_texts, cosine_matrix

os.makedirs(DIAG_DIR, exist_ok=True)

print("Loading parquet ...", flush=True)
df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "full.parquet"))

# Only unique canonical texts
unique_df = df.drop_duplicates(subset=["canon"]).reset_index(drop=True)
print(f"Unique texts: {len(unique_df)}", flush=True)

emb_path = os.path.join(DIAG_DIR, "labse_embeddings.npy")
if os.path.exists(emb_path):
    print("Loading cached embeddings ...", flush=True)
    raw_embs = np.load(emb_path)
else:
    print("Embedding unique texts ...", flush=True)
    raw_embs = embed_texts(unique_df["canon"].tolist(), batch_size=LABSE_BATCH)

# Standard representation centering (removes common anisotropic offset across tokens)
mean_vec = raw_embs.mean(axis=0, keepdims=True)
centered = raw_embs - mean_vec
embs = (centered / np.linalg.norm(centered, axis=1, keepdims=True)).astype(np.float32)
np.save(emb_path, embs)
unique_df[["row_id","language_code","label","category","template_id","canon"]].to_parquet(
    os.path.join(DIAG_DIR, "labse_index.parquet"), index=False)

print(f"Centered embeddings saved. Shape: {embs.shape}", flush=True)

# ─── Cross-language template similarity ─────────────────────────────────────
print("\nComputing cross-language template cosine ...", flush=True)
templates = unique_df.groupby("template_id")
tmpl_embs = {}
tmpl_meta = {}
for tid, grp in templates:
    row_indices = grp.index.tolist()
    mean_v = embs[row_indices].mean(axis=0)
    norm = np.linalg.norm(mean_v)
    tmpl_embs[tid] = mean_v / (norm + 1e-12)
    tmpl_meta[tid] = {
        "language_code": grp["language_code"].iloc[0],
        "label": grp["label"].iloc[0],
        "category": grp["category"].iloc[0],
        "n": len(grp),
    }

tmpl_ids = list(tmpl_embs.keys())
tmpl_mat = np.stack([tmpl_embs[t] for t in tmpl_ids])

sim_mat = cosine_matrix(tmpl_mat, tmpl_mat)

# Cross-language pairs
cross_lang_rows = []
for i, ti in enumerate(tmpl_ids):
    for j, tj in enumerate(tmpl_ids):
        if i >= j:
            continue
        mi = tmpl_meta[ti]
        mj = tmpl_meta[tj]
        if mi["language_code"] == mj["language_code"]:
            continue
        cross_lang_rows.append({
            "tmpl_i": ti, "lang_i": mi["language_code"],
            "label_i": mi["label"], "cat_i": mi["category"],
            "tmpl_j": tj, "lang_j": mj["language_code"],
            "label_j": mj["label"], "cat_j": mj["category"],
            "mean_cosine": float(sim_mat[i, j]),
            "same_category": mi["category"] == mj["category"],
        })

cross_df = pd.DataFrame(cross_lang_rows)
cross_df.to_csv(os.path.join(DIAG_DIR, "cross_lang_template_sim.csv"), index=False)

# Same-category fraud pairs
fraud_same_cat = cross_df[cross_df["same_category"] & (cross_df["label_i"] == "fraud")]
if len(fraud_same_cat):
    med = fraud_same_cat["mean_cosine"].median()
    hi  = (fraud_same_cat["mean_cosine"] >= 0.80).mean()
    print(f"\nFraud same-category cross-lang pairs: {len(fraud_same_cat)}")
    print(f"  Median cosine: {med:.3f}")
    print(f"  Fraction >= 0.80: {hi:.3f}")
else:
    print("No cross-language fraud same-category pairs found.")

# Legit cross-language template pairs >= LABSE_FAMILY_THRESHOLD
legit_pairs_df = cross_df[
    (cross_df["label_i"] == "legit") &
    (cross_df["label_j"] == "legit") &
    (cross_df["mean_cosine"] >= LABSE_FAMILY_THRESHOLD)
]
legit_pairs_df.to_csv(os.path.join(DIAG_DIR, "legit_labse_family_pairs.csv"), index=False)
print(f"\nLegit cross-lang template pairs >= {LABSE_FAMILY_THRESHOLD}: {len(legit_pairs_df)}")

# ─── Language-level similarity matrix ─────────────────────────────────────────
print("\nBuilding language-level similarity matrix ...", flush=True)
langs = sorted(unique_df["language_code"].unique())
lang_vecs = {}
for lang in langs:
    idx = unique_df.index[unique_df["language_code"] == lang].tolist()
    vec = embs[idx].mean(axis=0)
    lang_vecs[lang] = vec / (np.linalg.norm(vec) + 1e-12)

lang_mat = np.stack([lang_vecs[l] for l in langs])
lang_sim_arr = lang_mat @ lang_mat.T
lang_sim = pd.DataFrame(lang_sim_arr, index=langs, columns=langs)
lang_sim.to_csv(os.path.join(DIAG_DIR, "lang_labse_similarity.csv"))
print(f"Language similarity matrix:\n{lang_sim.round(4)}")

# Update audit.md
audit_path = os.path.join(DIAG_DIR, "audit.md")
with open(audit_path, "a", encoding="utf-8") as f:
    f.write("\n## 0.5 Multilingual Cross-language Template Similarity\n")
    if len(fraud_same_cat):
        f.write(f"- Fraud same-category cross-lang template pairs: {len(fraud_same_cat)}\n")
        f.write(f"- Median mean-cosine: {med:.3f}\n")
        f.write(f"- Fraction with mean cosine >= 0.80: {hi:.3f}\n")
    f.write(f"- Legit cross-lang template pairs >= {LABSE_FAMILY_THRESHOLD}: {len(legit_pairs_df)}\n")
    f.write("See `diagnostics/cross_lang_template_sim.csv` and `lang_labse_similarity.csv`.\n")

print("\n[DONE] Phase 0 LaBSE step complete.")
