"""
src/evaluate.py — Metrics, bootstrap CIs, confusion matrices, and result saving.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix,
)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """All metrics for a single run."""
    metrics = {
        "accuracy":    accuracy_score(y_true, y_pred),
        "macro_f1":    f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fraud_p":     precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "fraud_r":     recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "fraud_f1":    f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "legit_p":     precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "legit_r":     recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "legit_f1":    f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "roc_auc":     roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc":      average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier":       brier_score_loss(y_true, y_prob),
        "n":           len(y_true),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["cm_tn"] = int(cm[0, 0])
    metrics["cm_fp"] = int(cm[0, 1])
    metrics["cm_fn"] = int(cm[1, 0])
    metrics["cm_tp"] = int(cm[1, 1])
    return metrics


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=1000, seed=0, alpha=0.05):
    """95% CI via bootstrap resampling of pooled predictions."""
    rng = np.random.RandomState(seed)
    boot_vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            val = metric_fn(y_true[idx], y_prob[idx])
        except Exception:
            val = float("nan")
        boot_vals.append(val)
    boot_vals = np.array(boot_vals)
    lo = np.nanpercentile(boot_vals, 100 * alpha / 2)
    hi = np.nanpercentile(boot_vals, 100 * (1 - alpha / 2))
    return lo, hi


def aggregate_metrics(runs: list[dict]) -> dict:
    """Mean ± std over multiple runs for numeric metrics."""
    agg = {}
    if not runs:
        return agg
    for k in runs[0]:
        if k in ("cm_tn", "cm_fp", "cm_fn", "cm_tp", "n", "rep", "fold", "seed"):
            continue
        vals = []
        for r in runs:
            v = r.get(k)
            if isinstance(v, (int, float, np.number)) and not np.isnan(v):
                vals.append(float(v))
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"]  = float(np.std(vals))
    agg["n_runs"] = len(runs)
    return agg


def save_preds(preds_df: pd.DataFrame, exp: str, model: str,
               seed: int, fold: int, repeat: int = 0):
    """Save raw predictions to results/preds/<exp>/<model>_seed<N>_r<R>_fold<K>.csv"""
    from src.config import PREDS_DIR
    out_dir = os.path.join(PREDS_DIR, exp)
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{model}_seed{seed}_r{repeat}_fold{fold}.csv"
    preds_df.to_csv(os.path.join(out_dir, fname), index=False)


def load_all_preds(exp: str, model: str) -> pd.DataFrame:
    """Load all prediction files for an experiment × model."""
    from src.config import PREDS_DIR
    exp_dir = os.path.join(PREDS_DIR, exp)
    frames = []
    for f in os.listdir(exp_dir):
        if f.startswith(model) and f.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(exp_dir, f)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

