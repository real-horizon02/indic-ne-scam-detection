#!/usr/bin/env python
"""
Phase 2 / S1 — Main benchmark: family-grouped CV, all classical models + transformers.
Run: python scripts/s1_benchmark.py [--models all|classical|transformers]
"""
import os, sys, argparse, warnings, time
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, N_REPEATS, TEXT_COL, LABEL_COL,
    PREDS_DIR, TABLES_DIR, LOG_FILE, DIAG_DIR, LANGUAGES,
)
from src.evaluate import compute_metrics, save_preds, aggregate_metrics, bootstrap_ci
from src.models_classical import (
    make_majority_baseline, FormatXGB, LRModel, TfidfXGB
)
from src.models_cnn import CharCNNModel

EXP = "s1"

def run_fold(model_factory, model_name, df, rep, fold, seed,
             text_col=TEXT_COL, exp=EXP):
    """Train and evaluate one model for one fold × seed."""
    fold_col = f"fold_r{rep}"
    val_col  = f"val_r{rep}_f{fold}"

    test_mask  = df[fold_col] == fold
    train_mask = (~test_mask) & (df[val_col] == 0)
    val_mask   = (~test_mask) & (df[val_col] == 1)

    train = df[train_mask]
    val   = df[val_mask]
    test  = df[test_mask]

    texts_train = train[text_col].tolist()
    texts_val   = val[text_col].tolist()
    texts_test  = test[text_col].tolist()
    y_train = train[LABEL_COL].values
    y_val   = val[LABEL_COL].values
    y_test  = test[LABEL_COL].values

    t0 = time.time()
    model = model_factory(seed)
    if hasattr(model, "fit") and "texts_val" in model.fit.__code__.co_varnames:
        model.fit(texts_train, y_train, texts_val, y_val)
    else:
        model.fit(texts_train, y_train)

    y_pred = model.predict(texts_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(texts_test)
    else:
        y_prob = y_pred.astype(float)
    elapsed = time.time() - t0

    metrics = compute_metrics(y_test, y_pred, y_prob)
    metrics["model"] = model_name
    metrics["seed"]  = seed
    metrics["rep"]   = rep
    metrics["fold"]  = fold
    metrics["elapsed_s"] = elapsed

    preds_df = pd.DataFrame({
        "row_id":       test["row_id"].values,
        "rep":          rep,
        "fold":         fold,
        "seed":         seed,
        "language_code":test["language_code"].values,
        "label":        test["label"].values,
        "y_true":       y_test,
        "y_pred":       y_pred,
        "y_prob":       y_prob,
        "category":     test["category"].values,
    })
    save_preds(preds_df, exp, model_name, seed, fold, rep)

    return metrics, model


def run_classical(df, args):
    model_factories = {
        "majority":   lambda seed: make_majority_baseline(),
        "format_xgb": FormatXGB,
        "lr":         LRModel,
        "tfidf_xgb":  TfidfXGB,
        "char_cnn":   CharCNNModel,
    }

    all_metrics = []
    for model_name, factory in model_factories.items():
        print(f"\n  === {model_name} ===")
        for rep in range(N_REPEATS):
            for fold in range(N_FOLDS):
                for seed in SEEDS:
                    print(f"    rep={rep} fold={fold} seed={seed} ...", end=" ", flush=True)
                    try:
                        metrics, _ = run_fold(factory, model_name, df, rep, fold, seed)
                        print(f"Macro-F1={metrics['macro_f1']:.3f}  elapsed={metrics['elapsed_s']:.1f}s")
                        all_metrics.append(metrics)
                    except Exception as e:
                        print(f"ERROR: {e}")
                        with open(LOG_FILE, "a") as f:
                            f.write(f"\nERROR in {model_name} rep={rep} fold={fold} seed={seed}: {e}\n")

    return all_metrics


def run_transformers(df, model_names=None):
    from src.models_transformer import TransformerModel

    if model_names is None:
        model_names = ["muril", "indicbert", "xlmr"]

    all_metrics = []
    rep = 0  # transformers: repeat 0 only by default
    for model_name in model_names:
        print(f"\n  === {model_name} ===")
        for fold in range(N_FOLDS):
            for seed in SEEDS:
                print(f"    fold={fold} seed={seed} ...", end=" ", flush=True)
                try:
                    fold_col = f"fold_r{rep}"
                    val_col  = f"val_r{rep}_f{fold}"
                    test_mask  = df[fold_col] == fold
                    train_mask = (~test_mask) & (df[val_col] == 0)
                    val_mask   = (~test_mask) & (df[val_col] == 1)

                    train = df[train_mask]
                    val   = df[val_mask]
                    test  = df[test_mask]

                    texts_train = train[TEXT_COL].tolist()
                    texts_val   = val[TEXT_COL].tolist()
                    texts_test  = test[TEXT_COL].tolist()
                    y_train = train[LABEL_COL].values
                    y_val   = val[LABEL_COL].values
                    y_test  = test[LABEL_COL].values

                    import time
                    t0 = time.time()
                    model = TransformerModel(model_name, seed=seed)
                    model.fit(texts_train, y_train, texts_val, y_val,
                              output_subdir=f"s1_r{rep}_f{fold}_s{seed}")
                    y_pred = model.predict(pd.Series(texts_test))
                    y_prob = model.predict_proba(pd.Series(texts_test))
                    elapsed = time.time() - t0

                    metrics = compute_metrics(y_test, y_pred, y_prob)
                    metrics["model"]     = model_name
                    metrics["seed"]      = seed
                    metrics["rep"]       = rep
                    metrics["fold"]      = fold
                    metrics["elapsed_s"] = elapsed

                    preds_df = pd.DataFrame({
                        "row_id":        test["row_id"].values,
                        "rep":           rep, "fold": fold, "seed": seed,
                        "language_code": test["language_code"].values,
                        "label":         test["label"].values,
                        "y_true":        y_test, "y_pred": y_pred, "y_prob": y_prob,
                        "category":      test["category"].values,
                    })
                    save_preds(preds_df, EXP, model_name, seed, fold, rep)

                    print(f"Macro-F1={metrics['macro_f1']:.3f}  elapsed={elapsed:.1f}s")
                    all_metrics.append(metrics)
                except Exception as e:
                    print(f"ERROR: {e}")
                    with open(LOG_FILE, "a") as f:
                        f.write(f"\nERROR in {model_name} fold={fold} seed={seed}: {e}\n")

    return all_metrics


def summarise_and_save(all_metrics):
    mdf = pd.DataFrame(all_metrics)
    mdf.to_csv(os.path.join(TABLES_DIR, "s1_all_runs.csv"), index=False)

    rows = []
    for model_name, grp in mdf.groupby("model"):
        runs = grp.to_dict("records")
        agg  = aggregate_metrics(runs)
        agg["model"] = model_name
        # Bootstrap CI on pooled predictions
        from src.evaluate import load_all_preds
        pooled = load_all_preds(EXP, model_name)
        if len(pooled) > 0:
            y_true = pooled["y_true"].values
            y_prob = pooled["y_prob"].values
            from sklearn.metrics import f1_score
            lo, hi = bootstrap_ci(
                y_true, y_prob,
                lambda yt, yp: f1_score(yt, (yp >= 0.5).astype(int),
                                        average="macro", zero_division=0),
                n_boot=1000, seed=0,
            )
            agg["ci_lo"] = lo
            agg["ci_hi"] = hi
        rows.append(agg)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(TABLES_DIR, "s1_summary.csv"), index=False)
    print(f"\nS1 summary saved to {TABLES_DIR}/s1_summary.csv")
    cols = ["model","macro_f1_mean","macro_f1_std","ci_lo","ci_hi","n_runs"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="classical",
                        choices=["all","classical","transformers"])
    parser.add_argument("--trans", nargs="+",
                        default=["muril","indicbert","xlmr"])
    args = parser.parse_args()

    print("Loading deduplicated dataset ...", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))
    print(f"  Shape: {df.shape}")

    all_metrics = []
    if args.models in ("all", "classical"):
        print("\n[S1] Running classical models ...")
        all_metrics += run_classical(df, args)

    if args.models in ("all", "transformers"):
        print("\n[S1] Running transformer models ...")
        all_metrics += run_transformers(df, args.trans)

    summarise_and_save(all_metrics)
    print("\n[DONE] S1 benchmark complete.")

