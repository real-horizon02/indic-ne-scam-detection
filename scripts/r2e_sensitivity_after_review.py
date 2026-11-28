#!/usr/bin/env python
"""
Reviewer Point 2, Part E:
Sensitivity analysis after native-speaker review arrives.

Reruns TF-IDF LR and Char-CNN excluding rejected templates (no in-place text editing).
Compares Macro-F1, Fraud Recall, and FPR per language (Full Dataset vs Validated Templates Only).

Run: python scripts/r2e_sensitivity_after_review.py [--decisions-file PATH]
"""
import os, sys, argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import TEXT_COL, LABEL_COL, TABLES_DIR
from src.models_classical import LRModel
from src.models_cnn import CharCNNModel

DATA_PATH = os.path.join(ROOT, "data", "processed", "dedup_v2.parquet")
RAW_DATA_PATH = os.path.join(ROOT, "data", "NE_FraudText_v2_5langs_with_sources.csv")
os.makedirs(TABLES_DIR, exist_ok=True)

LANGUAGES = ["kha", "lus", "mni_rom", "nag", "ne"]


def run_language_models(df_subset, text_col=TEXT_COL, label_col=LABEL_COL, seed=42):
    """
    Evaluates LR and Char-CNN using 5-fold CV within a language subset.
    """
    results = {}
    
    # 5-fold CV based on template grouping if available, or stratified K-fold
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    
    y = df_subset[label_col].values
    X_texts = df_subset[text_col].values
    
    for model_name, model_fn in [("lr", lambda s: LRModel(seed=s)),
                                 ("char_cnn", lambda s: CharCNNModel(seed=s))]:
        fold_f1s = []
        fold_recalls = []
        fold_fprs = []
        
        for train_idx, test_idx in skf.split(X_texts, y):
            train_texts, test_texts = X_texts[train_idx], X_texts[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Split train into train + val for char_cnn
            val_split = int(len(train_texts) * 0.8)
            t_texts, v_texts = train_texts[:val_split], train_texts[val_split:]
            y_tr, y_v = y_train[:val_split], y_train[val_split:]
            
            m = model_fn(seed)
            if model_name == "char_cnn":
                m.fit(t_texts, y_tr, v_texts, y_v)
            else:
                m.fit(train_texts, y_train)
                
            y_pred = m.predict(test_texts)
            
            f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
            rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
            
            # FPR = FP / (FP + TN)
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            fold_f1s.append(f1)
            fold_recalls.append(rec)
            fold_fprs.append(fpr)
            
        results[model_name] = {
            "macro_f1": float(np.mean(fold_f1s)),
            "fraud_recall": float(np.mean(fold_recalls)),
            "fpr": float(np.mean(fold_fprs)),
        }
        
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rejected-templates-json", type=str, default=None,
                        help="Path to JSON file containing list of rejected template IDs")
    args = parser.parse_args()
    
    print("=" * 70)
    print("Reviewer Point 2, Part E: Sensitivity Analysis Post Native Review")
    print("=" * 70)
    
    # Check for scored decision files in TABLES_DIR
    rejected_templates = set()
    if args.rejected_templates_json and os.path.exists(args.rejected_templates_json):
        with open(args.rejected_templates_json, "r") as f:
            rejected_templates = set(json.load(f))
        print(f"Loaded {len(rejected_templates)} rejected templates from {args.rejected_templates_json}")
    else:
        # Check if any annotation decision CSVs exist
        decision_files = [f for f in os.listdir(TABLES_DIR) if f.startswith("annotation_") and f.endswith("_scored_decisions.csv")]
        if decision_files:
            for df_fn in decision_files:
                d_df = pd.read_csv(os.path.join(TABLES_DIR, df_fn))
                if "is_accepted" in d_df.columns and "template_id" in d_df.columns:
                    rej = d_df[d_df["is_accepted"] == False]["template_id"].tolist()
                    rejected_templates.update(rej)
            print(f"Extracted {len(rejected_templates)} rejected templates from {len(decision_files)} decision files.")
        else:
            print("No completed annotation decisions available on disk (sheets pending native review).")
            print("Generating post-review sensitivity pipeline harness specification...")
            
            # Document the sensitivity framework and save formal placeholder table
            spec = """# Post-Review Sensitivity Analysis Specification

## Objective
Assess whether excluding linguistically defective or unnatural templates affects
model performance across the 5 target languages.

## Protocol
1. Inputs: Complete native speaker rating sheets scored by `r2d_score_annotations.py`.
2. Rejection Criteria: Templates classified into Tier 3 (failing Rule 1-4).
3. Modeling: Rerun TF-IDF LR and Char-CNN on the filtered dataset per language.
4. Reporting:
   - Baseline performance (all templates)
   - Filtered performance (accepted templates only)
   - Delta (Filtered - Baseline) for Macro-F1, Fraud Recall, and FPR.
"""
            with open(os.path.join(TABLES_DIR, "sensitivity_post_review_spec.md"), "w") as f:
                f.write(spec)
                
            # Create a structured CSV template with placeholders
            rows = []
            for lang in LANGUAGES:
                for model in ["lr", "char_cnn"]:
                    rows.append({
                        "language": lang,
                        "model": model,
                        "baseline_macro_f1": "[Awaiting ratings]",
                        "filtered_macro_f1": "[Awaiting ratings]",
                        "delta_macro_f1": "[Awaiting ratings]",
                        "baseline_fraud_recall": "[Awaiting ratings]",
                        "filtered_fraud_recall": "[Awaiting ratings]",
                        "delta_fraud_recall": "[Awaiting ratings]",
                        "n_templates_baseline": "[Awaiting ratings]",
                        "n_templates_rejected": 0,
                        "status": "pending_native_review"
                    })
            pd.DataFrame(rows).to_csv(os.path.join(TABLES_DIR, "sensitivity_post_review_template.csv"), index=False)
            print(f"Saved sensitivity harness template to {TABLES_DIR}/sensitivity_post_review_template.csv")
            return

    # If rejected templates are present, run the actual sensitivity comparison
    df = pd.read_parquet(DATA_PATH)
    comp_rows = []
    
    for lang in LANGUAGES:
        lang_df = df[df["language_code"] == lang].copy()
        n_templates_base = lang_df["template_id"].nunique()
        
        # Base run
        base_res = run_language_models(lang_df)
        
        # Filtered run
        filtered_df = lang_df[~lang_df["template_id"].isin(rejected_templates)].copy()
        n_templates_filt = filtered_df["template_id"].nunique()
        n_rej = n_templates_base - n_templates_filt
        
        filt_res = run_language_models(filtered_df)
        
        for m in ["lr", "char_cnn"]:
            b_m = base_res[m]
            f_m = filt_res[m]
            comp_rows.append({
                "language": lang,
                "model": m,
                "baseline_macro_f1": b_m["macro_f1"],
                "filtered_macro_f1": f_m["macro_f1"],
                "delta_macro_f1": round(f_m["macro_f1"] - b_m["macro_f1"], 4),
                "baseline_fraud_recall": b_m["fraud_recall"],
                "filtered_fraud_recall": f_m["fraud_recall"],
                "delta_fraud_recall": round(f_m["fraud_recall"] - b_m["fraud_recall"], 4),
                "n_templates_baseline": n_templates_base,
                "n_templates_rejected": n_rej,
                "status": "evaluated"
            })
            
    out_df = pd.DataFrame(comp_rows)
    out_df.to_csv(os.path.join(TABLES_DIR, "sensitivity_post_review.csv"), index=False)
    tex_str = out_df.to_latex(
        index=False, float_format="%.4f",
        caption="Sensitivity analysis post-native-speaker review: Performance before vs after excluding rejected templates.",
        label="tab:sensitivity_post_review"
    )
    with open(os.path.join(TABLES_DIR, "sensitivity_post_review.tex"), "w") as f:
        f.write(tex_str)
    print(f"Saved sensitivity results to {TABLES_DIR}/sensitivity_post_review.{{csv,tex}}")


if __name__ == "__main__":
    main()

