#!/usr/bin/env python
"""
S0 — Leakage demonstration.
LR with (a) random 70/30 on full non-dedup, (b) random 70/30 on dedup,
(c) family-grouped CV on dedup.
Run: python scripts/s0_leakage.py
"""
import os, sys, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from src.config import SEEDS, TEXT_COL, LABEL_COL, PREDS_DIR, TABLES_DIR, LOG_FILE
from src.models_classical import LRModel
from src.evaluate import compute_metrics, save_preds

EXP = "s0"
os.makedirs(os.path.join(PREDS_DIR, EXP), exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

def run_lr_random_split(texts, y, ids, lang_codes, labels, cats, seed, tag):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30,
                                       random_state=seed, stratify=y)
    texts_tr = [texts[i] for i in tr_idx]
    texts_te = [texts[i] for i in te_idx]
    y_tr = y[tr_idx]; y_te = y[te_idx]

    # Simple val split within train
    val_size = max(1, int(len(tr_idx) * 0.15))
    tr2, val2 = tr_idx[val_size:], tr_idx[:val_size]
    texts_val = [texts[i] for i in val2]
    y_val     = y[val2]
    texts_tr2 = [texts[i] for i in tr2]
    y_tr2     = y[tr2]

    model = LRModel(seed=seed)
    model.fit(texts_tr2, y_tr2, texts_val, y_val)
    y_pred = model.predict(texts_te)
    y_prob = model.predict_proba(texts_te)
    metrics = compute_metrics(y_te, y_pred, y_prob)

    preds_df = pd.DataFrame({
        "row_id":       ids[te_idx],
        "rep":          0, "fold": 0, "seed": seed,
        "language_code":lang_codes[te_idx],
        "label":        labels[te_idx],
        "y_true":       y_te, "y_pred": y_pred, "y_prob": y_prob,
        "category":     cats[te_idx],
    })
    fname_tag = tag.replace(" ", "_").replace("/", "-")
    preds_df.to_csv(os.path.join(PREDS_DIR, EXP, f"lr_{fname_tag}_seed{seed}.csv"), index=False)
    return metrics


print("Loading datasets ...", flush=True)
df_full  = pd.read_parquet(os.path.join(ROOT, "data", "processed", "full.parquet"))
df_dedup = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))

rows = []

# ─── (a) Random 70/30 on full (non-dedup) ─────────────────────────────────────
print("\n[S0a] Random split on FULL (non-deduplicated) dataset ...")
texts_f = df_full[TEXT_COL].tolist()
y_f     = df_full[LABEL_COL].values
ids_f   = df_full["row_id"].values
lang_f  = df_full["language_code"].values
lbl_f   = df_full["label"].values
cat_f   = df_full["category"].values

for seed in SEEDS:
    m = run_lr_random_split(texts_f, y_f, ids_f, lang_f, lbl_f, cat_f, seed,
                             tag=f"full_random_s{seed}")
    m["condition"] = "random_full_nodedup"
    m["seed"] = seed
    print(f"  seed={seed}  Macro-F1={m['macro_f1']:.4f}")
    rows.append(m)

# ─── (b) Random 70/30 on dedup ─────────────────────────────────────────────────
print("\n[S0b] Random split on DEDUPLICATED dataset ...")
texts_d = df_dedup[TEXT_COL].tolist()
y_d     = df_dedup[LABEL_COL].values
ids_d   = df_dedup["row_id"].values
lang_d  = df_dedup["language_code"].values
lbl_d   = df_dedup["label"].values
cat_d   = df_dedup["category"].values

for seed in SEEDS:
    m = run_lr_random_split(texts_d, y_d, ids_d, lang_d, lbl_d, cat_d, seed,
                             tag=f"dedup_random_s{seed}")
    m["condition"] = "random_dedup"
    m["seed"] = seed
    print(f"  seed={seed}  Macro-F1={m['macro_f1']:.4f}")
    rows.append(m)

# ─── (c) Family-grouped CV ─────────────────────────────────────────────────────
print("\n[S0c] Family-grouped CV on DEDUPLICATED dataset ...")
from src.models_classical import LRModel
from src.config import N_FOLDS, N_REPEATS

for rep in range(1):  # just one repeat for S0
    fold_col = f"fold_r{rep}"
    for fold in range(N_FOLDS):
        val_col   = f"val_r{rep}_f{fold}"
        test_mask  = df_dedup[fold_col] == fold
        train_mask = (~test_mask) & (df_dedup[val_col] == 0)
        val_mask   = (~test_mask) & (df_dedup[val_col] == 1)
        for seed in SEEDS:
            train = df_dedup[train_mask]
            val   = df_dedup[val_mask]
            test  = df_dedup[test_mask]
            model = LRModel(seed=seed)
            model.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_COL].tolist(),   val[LABEL_COL].values)
            y_pred = model.predict(test[TEXT_COL].tolist())
            y_prob = model.predict_proba(test[TEXT_COL].tolist())
            m = compute_metrics(test[LABEL_COL].values, y_pred, y_prob)
            m["condition"] = "family_grouped_cv"
            m["seed"] = seed
            rows.append(m)
            print(f"  r={rep} f={fold} s={seed}  Macro-F1={m['macro_f1']:.4f}")

# ─── Summary ───────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(TABLES_DIR, "s0_leakage.csv"), index=False)

for cond, grp in results_df.groupby("condition"):
    mean_f1 = grp["macro_f1"].mean()
    std_f1  = grp["macro_f1"].std()
    print(f"\n  {cond}: Macro-F1 = {mean_f1:.4f} ± {std_f1:.4f} (n={len(grp)})")

# Leakage figure data
leakage_fig = results_df.groupby("condition")["macro_f1"].mean().reset_index()
leakage_fig.columns = ["condition", "macro_f1"]
# Reorder
order = ["random_full_nodedup", "random_dedup", "family_grouped_cv"]
labels_map = {
    "random_full_nodedup": "Random\n(full, w/ dups)",
    "random_dedup":        "Random\n(deduplicated)",
    "family_grouped_cv":   "Family-grouped\nCV",
}
leakage_fig = leakage_fig.set_index("condition").reindex(order).reset_index()
leakage_fig["condition"] = leakage_fig["condition"].map(labels_map)
leakage_fig.to_csv(os.path.join(ROOT, "figures", "data", "fig5_leakage_bars.csv"), index=False)

from src.plots import fig5_leakage_bars
fig5_leakage_bars(leakage_fig)
print("\nFigure 5 saved.")

with open(LOG_FILE, "a") as f:
    f.write("\n## S0 — Leakage demonstration\n")
    f.write(results_df.groupby("condition")["macro_f1"].agg(["mean","std"]).to_string())
    f.write("\n")

print("\n[DONE] S0 complete.")

