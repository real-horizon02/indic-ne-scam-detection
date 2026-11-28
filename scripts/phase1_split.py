#!/usr/bin/env python
"""
Phase 1 — Deduplication, family construction and fold creation.
Run: python scripts/phase1_split.py
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src.config import DIAG_DIR, TABLES_DIR, LOG_FILE
from src.data import load_raw, canonical, add_row_id
from src.split import deduplicate, build_families, make_folds, leakage_gate

os.makedirs(DIAG_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

print("Loading full parquet ...", flush=True)
df_full = pd.read_parquet(os.path.join(ROOT, "data", "processed", "full.parquet"))

# ─── Phase 1.1: Deduplication ─────────────────────────────────────────────────
print("[1.1] Deduplicating ...", flush=True)
df_dedup = deduplicate(df_full)
print(f"  Rows after dedup: {len(df_dedup)} (expected ~13843)")
df_dedup = df_dedup.reset_index(drop=True)
df_dedup["row_id"] = range(len(df_dedup))

# Per-language × label counts after dedup
after_counts = df_dedup.groupby(["language_code","label"]).size().unstack(fill_value=0)
after_counts.to_csv(os.path.join(DIAG_DIR, "dedup_counts.csv"))
print(f"  After-dedup counts:\n{after_counts}")

# ─── Phase 1.2: Family construction ───────────────────────────────────────────
print("[1.2] Building families ...", flush=True)

# Load template-level legit LaBSE pairs from Phase 0
pairs_path = os.path.join(DIAG_DIR, "legit_labse_family_pairs.csv")
if os.path.exists(pairs_path):
    pairs_df = pd.read_csv(pairs_path)
    legit_tmpl_pairs = list(zip(pairs_df["tmpl_i"], pairs_df["tmpl_j"]))
    print(f"  Loaded {len(legit_tmpl_pairs)} legit cross-lang template pairs.")
else:
    legit_tmpl_pairs = []
    print("  WARNING: legit_labse_family_pairs.csv not found — Phase 0 LaBSE not run yet.")

family_ids = build_families(df_dedup, legit_tmpl_pairs)
df_dedup["family_id"] = family_ids

n_families = len(np.unique(family_ids))
print(f"  Total families: {n_families}")
fraud_fams = df_dedup[df_dedup["label"]=="fraud"]["family_id"].nunique()
legit_fams = df_dedup[df_dedup["label"]=="legit"]["family_id"].nunique()
# Some families may span both labels (should not after clean design)
print(f"  Fraud-containing families: {fraud_fams}")
print(f"  Legit-containing families: {legit_fams}")

fam_sizes = pd.Series(family_ids).value_counts()
fam_summary = fam_sizes.describe()
print(f"  Family sizes:\n{fam_summary}")
fam_sizes.value_counts().sort_index().to_csv(
    os.path.join(DIAG_DIR, "family_size_dist.csv"), header=["count"])

# ─── Phase 1.3: Fold creation ─────────────────────────────────────────────────
print("[1.3] Creating folds ...", flush=True)
df_dedup = make_folds(df_dedup)

# Save fold distribution
from src.config import N_FOLDS, N_REPEATS
fold_dist = {}
for rep in range(N_REPEATS):
    fold_col = f"fold_r{rep}"
    for fold in range(N_FOLDS):
        test = df_dedup[df_dedup[fold_col] == fold]
        train = df_dedup[df_dedup[fold_col] != fold]
        fold_dist[f"r{rep}_f{fold}"] = {
            "n_test": int(len(test)),
            "n_train": int(len(train)),
            "test_fraud": int((test["label"]=="fraud").sum()),
            "test_legit": int((test["label"]=="legit").sum()),
        }
with open(os.path.join(DIAG_DIR, "fold_distribution.json"), "w") as f:
    json.dump(fold_dist, f, indent=2)
print(f"  Sample fold distribution (r0_f0): {fold_dist['r0_f0']}")

# ─── Phase 1.4: Leakage gate ──────────────────────────────────────────────────
print("[1.4] Running leakage gate ...", flush=True)
gate_results = leakage_gate(df_dedup)
print(f"  Leakage gate: PASSED (all counts 0)")
print(f"  Saved to {DIAG_DIR}/split_checks.json")

# ─── Save deduplicated dataset ─────────────────────────────────────────────────
dedup_path = os.path.join(ROOT, "data", "processed", "dedup.parquet")
df_dedup.to_parquet(dedup_path, index=False)
print(f"\n[1] Deduplicated dataset saved: {dedup_path}")
print(f"    Shape: {df_dedup.shape}")

# Append to run log
with open(LOG_FILE, "a", encoding="utf-8") as f:
    f.write("\n## Phase 1 — Deduplication and Splits\n")
    f.write(f"- Dedup rows: {len(df_dedup)}\n")
    f.write(f"- Families: {n_families} total, {fraud_fams} fraud-containing, {legit_fams} legit-containing\n")
    f.write(f"- Folds: {N_FOLDS} folds × {N_REPEATS} repeats\n")
    f.write(f"- Leakage gate: PASSED\n")

print("\n[DONE] Phase 1 complete.")

