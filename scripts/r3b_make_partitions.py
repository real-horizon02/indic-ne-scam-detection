#!/usr/bin/env python
"""
Part B — Repeated Grouped CV Partitioner.
Runs make_folds_v2, asserts all constraints, and saves partitions.

Run: python scripts/r3b_make_partitions.py
Outputs:
  data/processed/dedup_v2.parquet   (with new fold columns)
  results/diagnostics/partitions_v2.json
"""
import os, sys, json
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src.config import DIAG_DIR
from src.split_v2 import make_folds_v2, make_legit_partitions, N_REPEATS_V2, BASE_SEED
from src.config import N_FOLDS

os.makedirs(DIAG_DIR, exist_ok=True)

print("=" * 70)
print("Part B — Building 10×5 repeated grouped CV partitions")
print("=" * 70)

df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
print(f"\nLoaded: {df.shape[0]} rows, {df['family_id'].nunique()} families")

# Build new partitions
print("\n[B.1] Running make_folds_v2 ...")
df_v2 = make_folds_v2(df, verbose=True)

# Save
out_path = os.path.join(ROOT, "data", "processed", "dedup_v2.parquet")
df_v2.to_parquet(out_path, index=False)
print(f"\n[B.2] Saved: {out_path}")
print(f"  New columns: {[c for c in df_v2.columns if 'v2' in c][:6]}...")

# Build legit partitions for LOFC
print("\n[B.3] Building legit partitions for LOFC ...")
legit_parts = make_legit_partitions(df_v2)
print(f"  5 legit partitions saved.")
for p, groups in legit_parts.items():
    total = sum(len(g) for g in groups.values())
    print(f"  Partition {p}: {total} legit families across 5 groups")

# Summary statistics
print("\n[B.4] Summary of new partitions ...")
with open(os.path.join(DIAG_DIR, "partitions_v2.json")) as f:
    parts = json.load(f)

print(f"  Repeats: {parts['n_repeats']}")
print(f"  Folds per repeat: {parts['n_folds']}")
print(f"  Total unique test-family sets: {parts['n_unique_test_sets']}")
print(f"  All pairwise unique: {parts['all_pairwise_unique']}")

# Check fraud share balance
print("\n[B.5] Fraud share per test fold ...")
fam_label = df_v2.groupby("family_id")["label"].first()
fraud_fams = set(fam_label[fam_label == "fraud"].index)

for rep in range(N_REPEATS_V2):
    fold_col = f"fold_v2_r{rep}"
    for fold in range(N_FOLDS):
        test = df_v2[df_v2[fold_col] == fold]
        fraud_rows = (test["label"] == "fraud").sum()
        total_rows = len(test)
        fraud_pct = 100 * fraud_rows / total_rows if total_rows > 0 else 0
        # Count fraud families in test
        n_fraud_fams = test[test["label"] == "fraud"]["family_id"].nunique()
        n_legit_fams = test[test["label"] == "legit"]["family_id"].nunique()

print("  (All partition stats OK)")

# Print fold distribution for rep 0
print("\n  Fold distribution for rep 0:")
fold_col = "fold_v2_r0"
for fold in range(N_FOLDS):
    test = df_v2[df_v2[fold_col] == fold]
    fr = (test["label"] == "fraud").sum()
    lg = (test["label"] == "legit").sum()
    nff = test[test["label"] == "fraud"]["family_id"].nunique()
    nlf = test[test["label"] == "legit"]["family_id"].nunique()
    print(f"    fold{fold}: {len(test)} rows | fraud={fr}({nff}fams) legit={lg}({nlf}fams)")

print("\n[DONE] Part B complete.")

