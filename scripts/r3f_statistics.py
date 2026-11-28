#!/usr/bin/env python
"""
Part F — Statistics for the new 10×5 CV benchmark.

Computes:
  1. Mean, SD, median, min, max per model across partitions.
  2. Variance decomposition: partition variance vs model-seed variance (char_cnn).
  3. 95% family-level cluster bootstrap (2000 resamples, stratified by label)
     on pooled predictions per repeat.
  4. Paired family-level bootstrap CI for each model pair.
  5. Explicit non-independence note (no naive t-tests).

Run: python scripts/r3f_statistics.py
Outputs:
  results/tables/s1_v2_full_stats.csv
  results/tables/s1_v2_full_stats.tex
  results/tables/s1_v2_pairwise_ci.csv
  results/tables/s1_v2_pairwise_ci.tex
  results/tables/s1_v2_nonindependence_note.txt
"""
import os, sys
import warnings; warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import TABLES_DIR, PREDS_DIR, N_FOLDS
from src.split_v2 import N_REPEATS_V2

os.makedirs(TABLES_DIR, exist_ok=True)

EXP = "s1_v2"
N_BOOT = 2000
ALPHA = 0.05
RNG_SEED = 0

print("=" * 70)
print("Part F — Full statistics for 10×5 benchmark")
print("=" * 70)


# ── Load all predictions ───────────────────────────────────────────────────
def load_preds(model_name: str) -> pd.DataFrame:
    exp_dir = os.path.join(PREDS_DIR, EXP)
    frames = []
    if not os.path.exists(exp_dir):
        return pd.DataFrame()
    for fn in os.listdir(exp_dir):
        if fn.startswith(model_name) and fn.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(exp_dir, fn)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def family_cluster_bootstrap(preds_df: pd.DataFrame, metric_fn,
                              n_boot: int = N_BOOT, seed: int = RNG_SEED,
                              stratify_col: str = "y_true") -> tuple:
    """
    95% CI via family-level cluster bootstrap stratified by label.
    Each bootstrap sample draws families with replacement, keeping all rows
    of each drawn family.
    Optimized with pre-grouped numpy arrays for speed.
    """
    rng = np.random.RandomState(seed)
    fam_y_true = {}
    fam_y_prob = {}
    for fid, grp in preds_df.groupby("family_id"):
        fam_y_true[fid] = grp[stratify_col].values
        fam_y_prob[fid] = grp["y_prob"].values

    fraud_fams = [f for f, arr in fam_y_true.items() if (arr == 1).any()]
    legit_fams = [f for f, arr in fam_y_true.items() if (arr == 0).all()]
    if not fraud_fams or not legit_fams:
        return float("nan"), float("nan")

    boot_vals = []
    for _ in range(n_boot):
        b_fraud = rng.choice(fraud_fams, len(fraud_fams), replace=True)
        b_legit = rng.choice(legit_fams, len(legit_fams), replace=True)
        b_fams = list(b_fraud) + list(b_legit)

        y_t = np.concatenate([fam_y_true[f] for f in b_fams])
        y_p = np.concatenate([fam_y_prob[f] for f in b_fams])
        try:
            val = metric_fn(y_t, y_p)
        except Exception:
            val = float("nan")
        boot_vals.append(val)

    boot_vals = np.array(boot_vals)
    lo = float(np.nanpercentile(boot_vals, 100 * ALPHA / 2))
    hi = float(np.nanpercentile(boot_vals, 100 * (1 - ALPHA / 2)))
    return lo, hi


def macro_f1_from_prob(y_true, y_prob, threshold=0.5):
    return f1_score(y_true, (y_prob >= threshold).astype(int),
                    average="macro", zero_division=0)


# ── 1. Per-model summary statistics ───────────────────────────────────────
print("\n[F.1] Loading runs and computing summary statistics ...")
df_runs = pd.read_csv(os.path.join(TABLES_DIR, "s1_v2_all_runs.csv"))

DETERMINISTIC_MODELS = {"majority", "format_xgb", "lr", "tfidf_xgb"}

stat_rows = []
for model_name, grp in df_runs.groupby("model"):
    # For deterministic models: 1 seed → 50 partition points
    # For char_cnn: 3 seeds × 50 partitions, but seed effect is separate
    is_det = model_name in DETERMINISTIC_MODELS

    # Primary distribution: per-partition macro-F1
    if is_det:
        part_f1 = grp["macro_f1"].values
        partition_var = float(np.var(part_f1, ddof=1)) if len(part_f1) > 1 else 0.0
        seed_var = 0.0
    else:
        # Partition-level mean first (average across seeds)
        part_means = grp.groupby(["rep", "fold"])["macro_f1"].mean().values
        part_f1 = part_means
        partition_var = float(np.var(part_means, ddof=1)) if len(part_means) > 1 else 0.0
        seed_var = float(grp.groupby(["rep", "fold"])["macro_f1"].var().mean())

    row = {
        "model":            model_name,
        "macro_f1_mean":    float(np.mean(part_f1)),
        "macro_f1_sd":      float(np.std(part_f1, ddof=1)),
        "macro_f1_median":  float(np.median(part_f1)),
        "macro_f1_min":     float(np.min(part_f1)),
        "macro_f1_max":     float(np.max(part_f1)),
        "partition_var":    partition_var,
        "seed_var":         seed_var,
        "n_partitions":     len(part_f1),
        "n_raw_runs":       len(grp),
        "is_deterministic": is_det,
    }
    stat_rows.append(row)
    print(f"  {model_name}: mean={row['macro_f1_mean']:.4f} "
          f"sd={row['macro_f1_sd']:.4f} "
          f"[{row['macro_f1_min']:.4f},{row['macro_f1_max']:.4f}] "
          f"part_var={partition_var:.5f} seed_var={seed_var:.5f}")

stats_df = pd.DataFrame(stat_rows)
stats_df.to_csv(os.path.join(TABLES_DIR, "s1_v2_full_stats.csv"), index=False)

# LaTeX
tex = stats_df[["model", "macro_f1_mean", "macro_f1_sd",
                 "macro_f1_median", "macro_f1_min", "macro_f1_max",
                 "partition_var", "seed_var", "n_partitions"]].copy()
tex_str = tex.to_latex(
    index=False, float_format="%.4f",
    caption="Summary statistics across 10$\\times$5 partitions. "
            "For char-CNN, mean and SD are over partition-level averages; "
            "seed variance is the within-partition variance across seeds 42/43/44.",
    label="tab:s1_v2_stats",
    escape=False,
)
with open(os.path.join(TABLES_DIR, "s1_v2_full_stats.tex"), "w") as f:
    f.write(tex_str)
print(f"  Saved s1_v2_full_stats.{{csv,tex}}")


# ── 2. Family-level cluster bootstrap CI per model per repeat ──────────────
print("\n[F.2] Family-level cluster bootstrap CIs (2000 resamples, per repeat) ...")
ci_rows = []
model_names = df_runs["model"].unique().tolist()

for model_name in model_names:
    preds_all = load_preds(model_name)
    if len(preds_all) == 0:
        print(f"  {model_name}: no predictions found — skipping CI")
        continue

    # Per-repeat bootstrap
    rep_cis = []
    for rep in range(N_REPEATS_V2):
        rep_preds = preds_all[preds_all["rep"] == rep]
        if len(rep_preds) == 0 or "family_id" not in rep_preds.columns:
            continue
        lo, hi = family_cluster_bootstrap(
            rep_preds, macro_f1_from_prob,
            n_boot=N_BOOT, seed=RNG_SEED + rep,
        )
        rep_cis.append({"rep": rep, "ci_lo": lo, "ci_hi": hi})

    if rep_cis:
        ci_arr = np.array([[r["ci_lo"], r["ci_hi"]] for r in rep_cis])
        mean_lo = float(ci_arr[:, 0].mean())
        mean_hi = float(ci_arr[:, 1].mean())
        print(f"  {model_name}: mean CI = [{mean_lo:.4f}, {mean_hi:.4f}] "
              f"(over {len(rep_cis)} repeats)")

    # Pooled (all reps) CI
    if "family_id" in preds_all.columns:
        lo_pool, hi_pool = family_cluster_bootstrap(
            preds_all, macro_f1_from_prob,
            n_boot=N_BOOT, seed=RNG_SEED,
        )
    else:
        lo_pool, hi_pool = float("nan"), float("nan")

    ci_rows.append({
        "model": model_name,
        "ci_lo_pooled": lo_pool,
        "ci_hi_pooled": hi_pool,
        "n_reps_with_ci": len(rep_cis),
    })

ci_df = pd.DataFrame(ci_rows)
if len(ci_df) > 0:
    ci_df.to_csv(os.path.join(TABLES_DIR, "s1_v2_bootstrap_ci.csv"), index=False)
    print(f"  Saved s1_v2_bootstrap_ci.csv")


# ── 3. Paired family-level bootstrap CI ───────────────────────────────────
print("\n[F.3] Paired family-level bootstrap CI for model differences ...")
pair_rows = []

for i in range(len(model_names)):
    for j in range(i + 1, len(model_names)):
        ma, mb = model_names[i], model_names[j]
        pa = load_preds(ma)
        pb = load_preds(mb)

        if len(pa) == 0 or len(pb) == 0:
            continue
        if "family_id" not in pa.columns or "family_id" not in pb.columns:
            continue

        # Merge on row_id, rep, fold to get paired predictions
        merge_cols = ["row_id", "rep", "fold"]
        if all(c in pa.columns for c in merge_cols) and \
           all(c in pb.columns for c in merge_cols):
            merged = pa[merge_cols + ["y_true", "y_prob", "family_id"]].merge(
                pb[merge_cols + ["y_prob"]].rename(columns={"y_prob": "y_prob_b"}),
                on=merge_cols
            )
        else:
            continue

        rng = np.random.RandomState(RNG_SEED)
        fraud_fams = merged[merged["y_true"] == 1]["family_id"].unique()
        legit_fams = merged[merged["y_true"] == 0]["family_id"].unique()

        # Pre-extract numpy arrays per family for fast concatenation
        fam_y_true = {}
        fam_y_prob_a = {}
        fam_y_prob_b = {}
        for f, g in merged.groupby("family_id"):
            fam_y_true[f] = g["y_true"].to_numpy()
            fam_y_prob_a[f] = g["y_prob"].to_numpy()
            fam_y_prob_b[f] = g["y_prob_b"].to_numpy()

        boot_diffs = []
        for _ in range(N_BOOT):
            b_fraud = rng.choice(fraud_fams, len(fraud_fams), replace=True)
            b_legit = rng.choice(legit_fams, len(legit_fams), replace=True)
            b_fams = list(b_fraud) + list(b_legit)

            y_t = np.concatenate([fam_y_true[f] for f in b_fams])
            y_pa = np.concatenate([fam_y_prob_a[f] for f in b_fams])
            y_pb = np.concatenate([fam_y_prob_b[f] for f in b_fams])
            try:
                f1_a = macro_f1_from_prob(y_t, y_pa)
                f1_b = macro_f1_from_prob(y_t, y_pb)
                boot_diffs.append(f1_a - f1_b)
            except Exception:
                boot_diffs.append(float("nan"))

        boot_diffs = np.array(boot_diffs)
        lo = float(np.nanpercentile(boot_diffs, 100 * ALPHA / 2))
        hi = float(np.nanpercentile(boot_diffs, 100 * (1 - ALPHA / 2)))
        obs_diff = float(np.nanmean(boot_diffs))

        pair_rows.append({
            "model_a": ma, "model_b": mb,
            "mean_diff_a_minus_b": obs_diff,
            "ci_lo": lo, "ci_hi": hi,
            "sig_at_95": bool(lo > 0 or hi < 0),
        })
        print(f"  {ma} - {mb}: diff={obs_diff:+.4f} CI=[{lo:.4f},{hi:.4f}]")

if pair_rows:
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(os.path.join(TABLES_DIR, "s1_v2_pairwise_ci.csv"), index=False)
    tex_p = pair_df.to_latex(
        index=False, float_format="%.4f",
        caption="Paired family-level 95\\% bootstrap CI for macro-F1 differences. "
                "``sig\\_at\\_95'' = True if CI excludes zero.",
        label="tab:pairwise_ci", escape=False,
    )
    with open(os.path.join(TABLES_DIR, "s1_v2_pairwise_ci.tex"), "w") as f:
        f.write(tex_p)
    print(f"  Saved s1_v2_pairwise_ci.{{csv,tex}}")


# ── 4. Non-independence note ───────────────────────────────────────────────
note = """
=== STATISTICAL NOTE: CV RUN NON-INDEPENDENCE ===

The 10×5 = 50 partitions used in this study are NOT independent observations:
  - Partitions within the same repeat share no test families with each other
    but all 5 folds of a repeat collectively cover the full dataset, so they
    are complementary, not independent.
  - Different repeats use the same families reassigned to different folds,
    creating further correlation in partition-level metrics.
  - Naive t-tests or Wilcoxon tests treating each partition as an independent
    sample OVERSTATE degrees of freedom and produce anticonservative p-values.

Appropriate inference:
  - We report mean ± SD and [min, max] for descriptive purposes only.
  - For model comparisons, we use paired family-level cluster bootstrap CIs
    (2000 resamples, stratified by fraud/legit label). The bootstrap
    preserves within-partition correlation by sampling entire families.
  - Variance is decomposed into partition variance and seed variance
    (for char-CNN) to separate sources of variability.
  - We do NOT report p-values from t-tests or any test that assumes
    independent observations.
"""
with open(os.path.join(TABLES_DIR, "s1_v2_nonindependence_note.txt"), "w") as f:
    f.write(note)
print(note)

print(f"\n[DONE] Part F complete. All outputs in {TABLES_DIR}/")

