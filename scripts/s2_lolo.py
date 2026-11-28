#!/usr/bin/env python
"""
S2 — Leave-one-language-out experiments.
S2a: train on 4 langs, test on 5th (all unique rows, seen scam types possible).
S2b: train on 4 langs' rows outside fold-k families, test on 5th lang's fold-k families.
Run: python scripts/s2_lolo.py [--exp s2a|s2b] [--models lr xgb cnn indicbert xlmr]
"""
import os, sys, argparse, warnings, time
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import pandas as pd

from src.config import (
    SEEDS, N_FOLDS, TEXT_COL, LABEL_COL, PREDS_DIR, TABLES_DIR, LOG_FILE, LANGUAGES
)
from src.evaluate import compute_metrics, save_preds, aggregate_metrics, bootstrap_ci
from src.models_classical import LRModel, TfidfXGB
from src.models_cnn import CharCNNModel

def run_s2a(df, model_name, model_factory):
    """Train on 4 langs, test on 5th, one pass per seed."""
    all_metrics = []
    for held_out_lang in LANGUAGES:
        train_df = df[df["language_code"] != held_out_lang]
        test_df  = df[df["language_code"] == held_out_lang]
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            # Simple 15% family-stratified val within train
            train_fams = train_df["family_id"].unique()
            n_val_fams = max(1, int(len(train_fams) * 0.15))
            val_fams   = rng.choice(train_fams, n_val_fams, replace=False)
            val_mask   = train_df["family_id"].isin(val_fams)
            val   = train_df[val_mask]
            train = train_df[~val_mask]

            t0 = time.time()
            model = model_factory(seed)
            model.fit(train[TEXT_COL].tolist(), train[LABEL_COL].values,
                      val[TEXT_COL].tolist(),   val[LABEL_COL].values)
            y_pred = model.predict(test_df[TEXT_COL].tolist())
            y_prob = model.predict_proba(test_df[TEXT_COL].tolist())
            elapsed = time.time() - t0

            m = compute_metrics(test_df[LABEL_COL].values, y_pred, y_prob)
            m.update({"model":model_name,"seed":seed,"held_out":held_out_lang,"elapsed_s":elapsed})
            preds_df = pd.DataFrame({
                "row_id":test_df["row_id"].values,"rep":0,"fold":0,"seed":seed,
                "language_code":test_df["language_code"].values,"label":test_df["label"].values,
                "y_true":test_df[LABEL_COL].values,"y_pred":y_pred,"y_prob":y_prob,
                "category":test_df["category"].values,
            })
            save_preds(preds_df, f"s2a_{held_out_lang}", model_name, seed, fold=0, repeat=0)
            print(f"    S2a {model_name} held={held_out_lang} seed={seed}  MF1={m['macro_f1']:.3f}  {elapsed:.1f}s")
            all_metrics.append(m)
    return all_metrics


def run_s2b(df, model_name, model_factory):
    """For each fold k, train on other 4 langs' rows outside fold-k families."""
    all_metrics = []
    rep = 0
    fold_col = f"fold_r{rep}"
    for held_out_lang in LANGUAGES:
        for fold in range(N_FOLDS):
            val_col   = f"val_r{rep}_f{fold}"
            # test: held-out lang rows that are in fold k
            test_df  = df[(df["language_code"] == held_out_lang) & (df[fold_col] == fold)]
            if len(test_df) == 0:
                continue
            test_fam = set(test_df["family_id"].tolist())
            # train: other langs, not in fold-k families, excluding val
            train_df = df[
                (df["language_code"] != held_out_lang) &
                (~df["family_id"].isin(test_fam)) &
                (df[fold_col] != fold) &
                (df[val_col] == 0)
            ]
            val_df   = df[
                (df["language_code"] != held_out_lang) &
                (~df["family_id"].isin(test_fam)) &
                (df[val_col] == 1)
            ]
            if len(train_df) < 10 or len(val_df) < 5 or len(test_df) < 5:
                continue
            for seed in SEEDS:
                t0 = time.time()
                model = model_factory(seed)
                model.fit(train_df[TEXT_COL].tolist(), train_df[LABEL_COL].values,
                          val_df[TEXT_COL].tolist(),   val_df[LABEL_COL].values)
                y_pred = model.predict(test_df[TEXT_COL].tolist())
                y_prob = model.predict_proba(test_df[TEXT_COL].tolist())
                elapsed = time.time() - t0

                m = compute_metrics(test_df[LABEL_COL].values, y_pred, y_prob)
                m.update({"model":model_name,"seed":seed,"held_out":held_out_lang,
                           "fold":fold,"elapsed_s":elapsed})
                preds_df = pd.DataFrame({
                    "row_id":test_df["row_id"].values,"rep":rep,"fold":fold,"seed":seed,
                    "language_code":test_df["language_code"].values,"label":test_df["label"].values,
                    "y_true":test_df[LABEL_COL].values,"y_pred":y_pred,"y_prob":y_prob,
                    "category":test_df["category"].values,
                })
                save_preds(preds_df, f"s2b_{held_out_lang}", model_name, seed, fold, rep)
                print(f"    S2b {model_name} held={held_out_lang} fold={fold} seed={seed}  MF1={m['macro_f1']:.3f}")
                all_metrics.append(m)
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="s2a", choices=["s2a","s2b","both"])
    parser.add_argument("--models", nargs="+", default=["lr","tfidf_xgb","cnn"])
    args = parser.parse_args()

    print("Loading deduplicated dataset ...", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "dedup.parquet"))

    factories = {"lr": LRModel, "tfidf_xgb": TfidfXGB, "cnn": CharCNNModel}
    if "indicbert" in args.models or "xlmr" in args.models:
        from src.models_transformer import TransformerModel
        factories["indicbert"] = lambda seed: TransformerModel("indicbert", seed=seed)
        factories["xlmr"]      = lambda seed: TransformerModel("xlmr", seed=seed)

    all_metrics = []
    for model_name in args.models:
        if model_name not in factories:
            print(f"Unknown model {model_name}"); continue
        factory = factories[model_name]
        if args.exp in ("s2a","both"):
            all_metrics += run_s2a(df, model_name, factory)
        if args.exp in ("s2b","both"):
            all_metrics += run_s2b(df, model_name, factory)

    df_out = pd.DataFrame(all_metrics)
    df_out.to_csv(os.path.join(TABLES_DIR, f"s2_{args.exp}_all_runs.csv"), index=False)

    # Summary per held-out lang × model
    grp = df_out.groupby(["held_out","model"])["macro_f1"]
    summary = grp.agg(["mean","std","count"]).reset_index()
    summary.to_csv(os.path.join(TABLES_DIR, f"s2_{args.exp}_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\n[DONE] S2 ({args.exp}) complete.")

