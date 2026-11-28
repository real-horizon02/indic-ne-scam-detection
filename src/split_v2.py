"""
src/split_v2.py — Corrected partitioner for Reviewer Point 3.

Provides:
  make_folds_v2()  — 10 repeats × 5 folds, pairwise unique test-family sets,
                     val guaranteed ≥2 fraud + ≥2 legit families.
  make_legit_partitions() — 5 fixed legit partitions for LOFC experiment.

Design:
  - Fraud families (16) are assigned to 5 bins using stratified round-robin
    so each test fold gets ≥2 fraud families.
  - Legit families (53) are size-sorted and assigned to 5 bins using
    round-robin interleaving (approximates equal-row balance).
  - Validation is carved from the remaining (non-test) families:
    pick val_fraud_fams (≥2) and val_legit_fams (≥2) randomly from non-test.
  - Pairwise uniqueness of test-family sets is asserted across all 50 splits.
  - Leakage gate checks no family appears in train/val/test simultaneously.
"""
import os, json, hashlib
import numpy as np
import pandas as pd
from src.config import (
    N_FOLDS, LABEL_COL, DIAG_DIR,
)

# New constants
N_REPEATS_V2 = 10
MIN_FRAUD_VAL = 2   # min fraud families required in val
MIN_LEGIT_VAL = 2   # min legit families required in val
VAL_LEGIT_FRAC = 0.15   # target fraction of legit families for val
VAL_FRAUD_FRAC = 0.20   # target fraction of fraud families for val
BASE_SEED = 1000        # seeds are BASE_SEED + repeat


def _size_sorted_roundrobin(fam_sizes: dict, n_bins: int, rng: np.random.RandomState) -> dict:
    """
    Assign families to n_bins using size-sorted round-robin (snake order)
    to balance total row counts across bins.
    Returns {family_id: bin_index}.
    """
    fams = list(fam_sizes.keys())
    sizes = [fam_sizes[f] for f in fams]
    # Shuffle to break ties, then sort by size descending
    order = np.argsort(sizes)[::-1]
    fams_sorted = [fams[i] for i in order]

    assignment = {}
    bin_loads = [0] * n_bins
    for fam in fams_sorted:
        # Assign to the least-loaded bin
        b = int(np.argmin(bin_loads))
        assignment[fam] = b
        bin_loads[b] += fam_sizes[fam]
    return assignment


def _assign_fraud_families(fraud_fams: list, n_bins: int, rng: np.random.RandomState) -> list:
    """
    Assign 16 fraud families to 5 bins ensuring each bin gets ≥2.
    Uses round-robin on shuffled list (since 16 / 5 = 3 remainder 1,
    all bins get 3 and one gets 4 → minimum 3 ≥ 2).
    Returns list of length len(fraud_fams) with bin assignments.
    """
    perm = rng.permutation(len(fraud_fams))
    assignment = {}
    for i, fam_idx in enumerate(perm):
        assignment[fraud_fams[fam_idx]] = i % n_bins
    # Verify minimum
    for b in range(n_bins):
        count = sum(1 for v in assignment.values() if v == b)
        if count < 2:
            raise ValueError(f"Bin {b} has only {count} fraud families (need ≥2). "
                             "Increase N_FOLDS or N_FRAUD_FAMS.")
    return assignment


def _select_val(non_test_fraud: list, non_test_legit: list,
                rng: np.random.RandomState,
                min_fraud: int = MIN_FRAUD_VAL,
                min_legit: int = MIN_LEGIT_VAL) -> tuple:
    """
    Select validation families from non-test pool.
    Returns (val_fraud_fams, val_legit_fams).
    """
    n_vf = max(min_fraud, int(len(non_test_fraud) * VAL_FRAUD_FRAC))
    n_vl = max(min_legit, int(len(non_test_legit) * VAL_LEGIT_FRAC))
    n_vf = min(n_vf, len(non_test_fraud) - min_fraud)  # keep ≥min_fraud for train
    n_vl = min(n_vl, len(non_test_legit) - min_legit)  # keep ≥min_legit for train
    n_vf = max(n_vf, min_fraud)
    n_vl = max(n_vl, min_legit)

    val_fraud = list(rng.choice(non_test_fraud, size=n_vf, replace=False))
    val_legit = list(rng.choice(non_test_legit, size=n_vl, replace=False))
    return val_fraud, val_legit


def make_folds_v2(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    10 repeats × 5 folds grouped CV with guaranteed constraints.

    Adds columns:
      fold_v2_r{rep}          : test fold index (0–4) or -1 for unassigned
      val_v2_r{rep}_f{fold}   : 1 if validation row for this rep/fold

    Saves assignments to DIAG_DIR/partitions_v2.json.
    Asserts:
      1) No family in both train and test.
      2) No family in both val and test.
      3) No exact text in both train and test.
      4) Each test fold has ≥2 fraud and ≥2 legit families.
      5) Each val has ≥2 fraud and ≥2 legit families.
      6) All 50 test-family sets are pairwise unique.
    """
    df = df.copy()

    # Family metadata
    fam_label = df.groupby("family_id")["label"].first()
    fam_size = df.groupby("family_id").size()
    fraud_fams = sorted(fam_label[fam_label == "fraud"].index.tolist())
    legit_fams = sorted(fam_label[fam_label == "legit"].index.tolist())
    n_fraud = len(fraud_fams)
    n_legit = len(legit_fams)
    if verbose:
        print(f"  Fraud families: {n_fraud}, Legit families: {n_legit}")

    # Collect all test-family-set hashes to enforce uniqueness
    all_test_hashes = {}
    assignments = {}

    for rep in range(N_REPEATS_V2):
        rng = np.random.RandomState(BASE_SEED + rep)
        fold_col = f"fold_v2_r{rep}"
        df[fold_col] = -1

        # Assign fraud families to 5 bins
        fraud_perm = list(rng.permutation(n_fraud))
        fraud_bin = {}
        for i, fi in enumerate(fraud_perm):
            fraud_bin[fraud_fams[fi]] = i % N_FOLDS

        # Assign legit families to 5 bins via size-sorted load balancing
        legit_perm = list(rng.permutation(n_legit))
        legit_shuffled = [legit_fams[i] for i in legit_perm]
        legit_sizes_shuffled = [int(fam_size[f]) for f in legit_shuffled]
        order = list(np.argsort(legit_sizes_shuffled)[::-1])
        bin_loads = [0] * N_FOLDS
        legit_bin = {}
        for idx in order:
            fam = legit_shuffled[idx]
            b = int(np.argmin(bin_loads))
            legit_bin[fam] = b
            bin_loads[b] += legit_sizes_shuffled[idx]

        # Write fold column
        for fam, b in fraud_bin.items():
            df.loc[df["family_id"] == fam, fold_col] = b
        for fam, b in legit_bin.items():
            df.loc[df["family_id"] == fam, fold_col] = b

        # Validate and add val columns
        rep_assignments = {}
        for fold in range(N_FOLDS):
            val_col = f"val_v2_r{rep}_f{fold}"
            df[val_col] = 0

            test_fraud_fams = [f for f, b in fraud_bin.items() if b == fold]
            test_legit_fams = [f for f, b in legit_bin.items() if b == fold]
            non_test_fraud = [f for f in fraud_fams if f not in test_fraud_fams]
            non_test_legit = [f for f in legit_fams if f not in test_legit_fams]

            # Assert test has ≥2 fraud + ≥2 legit
            assert len(test_fraud_fams) >= 2, (
                f"rep{rep} fold{fold}: test has only {len(test_fraud_fams)} fraud families"
            )
            assert len(test_legit_fams) >= 2, (
                f"rep{rep} fold{fold}: test has only {len(test_legit_fams)} legit families"
            )

            # Select val from non-test
            val_fraud_fams, val_legit_fams = _select_val(
                non_test_fraud, non_test_legit, rng
            )

            # Mark val rows
            val_fams = set(val_fraud_fams + val_legit_fams)
            test_fams = set(test_fraud_fams + test_legit_fams)
            df.loc[(df["family_id"].isin(val_fams)) & (df[fold_col] != fold), val_col] = 1

            # Assert val has ≥2 fraud + ≥2 legit
            val_data = df[(df[fold_col] != fold) & (df[val_col] == 1)]
            actual_val_fraud = val_data[val_data["label"] == "fraud"]["family_id"].nunique()
            actual_val_legit = val_data[val_data["label"] == "legit"]["family_id"].nunique()
            assert actual_val_fraud >= 2, (
                f"rep{rep} fold{fold}: val has {actual_val_fraud} fraud families"
            )
            assert actual_val_legit >= 2, (
                f"rep{rep} fold{fold}: val has {actual_val_legit} legit families"
            )

            # Leakage gate: no family in both test and val
            assert len(test_fams & val_fams) == 0, (
                f"rep{rep} fold{fold}: families in both test and val: {test_fams & val_fams}"
            )

            # Leakage gate: no exact canon in both test and train
            test_df = df[df[fold_col] == fold]
            train_df = df[(df[fold_col] != fold) & (df[val_col] == 0)]
            shared_canon = set(test_df["canon"]) & set(train_df["canon"])
            assert len(shared_canon) == 0, (
                f"rep{rep} fold{fold}: {len(shared_canon)} exact duplicates between test and train"
            )

            # Test-family-set hash for uniqueness check
            test_fam_hash = hashlib.md5(
                str(sorted(test_fraud_fams + test_legit_fams)).encode()
            ).hexdigest()
            key = f"r{rep}_f{fold}"
            assert test_fam_hash not in all_test_hashes, (
                f"rep{rep} fold{fold}: test-family set is IDENTICAL to {all_test_hashes[test_fam_hash]}"
            )
            all_test_hashes[test_fam_hash] = key

            rep_assignments[f"fold{fold}"] = {
                "test_fraud_fams": [int(x) for x in sorted(test_fraud_fams)],
                "test_legit_fams": [int(x) for x in sorted(test_legit_fams)],
                "val_fraud_fams": [int(x) for x in sorted(val_fraud_fams)],
                "val_legit_fams": [int(x) for x in sorted(val_legit_fams)],
                "test_fam_hash": test_fam_hash,
                "n_test_rows": int((df[fold_col] == fold).sum()),
                "n_val_rows": int(((df[fold_col] != fold) & (df[val_col] == 1)).sum()),
            }

            if verbose:
                n_test = int((df[fold_col] == fold).sum())
                n_val = int(((df[fold_col] != fold) & (df[val_col] == 1)).sum())
                print(f"    r{rep}_f{fold}: test={n_test} rows "
                      f"({len(test_fraud_fams)}F+{len(test_legit_fams)}L fams), "
                      f"val={n_val} rows ({len(val_fraud_fams)}F+{len(val_legit_fams)}L fams)")

        assignments[f"rep{rep}"] = rep_assignments

    # Save assignments
    out = {
        "n_repeats": N_REPEATS_V2,
        "n_folds": N_FOLDS,
        "n_unique_test_sets": len(all_test_hashes),
        "all_pairwise_unique": True,  # asserted above
        "base_seed": BASE_SEED,
        "constraints": {
            "min_fraud_fams_test": 2,
            "min_legit_fams_test": 2,
            "min_fraud_fams_val": MIN_FRAUD_VAL,
            "min_legit_fams_val": MIN_LEGIT_VAL,
            "no_test_val_overlap": True,
            "no_test_train_canon_overlap": True,
        },
        "assignments": assignments,
    }
    os.makedirs(DIAG_DIR, exist_ok=True)
    with open(os.path.join(DIAG_DIR, "partitions_v2.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    if verbose:
        print(f"\n  [OK] All {N_REPEATS_V2 * N_FOLDS} test-family sets are pairwise unique.")
        print(f"  [OK] All val splits have >={MIN_FRAUD_VAL} fraud + >={MIN_LEGIT_VAL} legit families.")
        print(f"  [OK] No leakage (test/train/val family overlap = 0, exact-canon overlap = 0).")

    return df


def make_legit_partitions(df: pd.DataFrame, n_parts: int = 5) -> dict:
    """
    5 fixed legit partitions for leave-one-fraud-category-out.
    Each partition splits the 53 legit families into 5 groups (for val selection).
    Returns dict: {partition_idx: {group_idx: [legit_family_ids]}}
    Saved to DIAG_DIR/lofc_legit_partitions.json.
    """
    fam_label = df.groupby("family_id")["label"].first()
    legit_fams = sorted(fam_label[fam_label == "legit"].index.tolist())

    partitions = {}
    for p in range(n_parts):
        rng = np.random.RandomState(2000 + p)
        perm = rng.permutation(len(legit_fams))
        groups = {g: [] for g in range(5)}
        for i, li in enumerate(perm):
            groups[i % 5].append(legit_fams[li])
        partitions[p] = {g: sorted(fams) for g, fams in groups.items()}

    os.makedirs(DIAG_DIR, exist_ok=True)
    with open(os.path.join(DIAG_DIR, "lofc_legit_partitions.json"), "w") as fh:
        json.dump({"n_partitions": n_parts, "partitions": partitions}, fh, indent=2)

    return partitions
