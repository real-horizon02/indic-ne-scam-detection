#!/usr/bin/env python
"""
Reviewer Point 2, Part D:
Scoring script for native speaker annotation sheets.

Requirements:
  - Per language and criterion: mean, SD, % acceptable.
  - Quadratic-weighted Cohen's kappa and Krippendorff's alpha.
  - Label agreement with intended label (accuracy, Cohen's kappa).
  - Error-type distribution.
  - STRICT INTEGRITY REQUIREMENT: Refuses to run on empty or incomplete sheets.
    NEVER fills in, simulates, or estimates ratings.

Run: python scripts/r2d_score_annotations.py [--sheets-dir PATH]
"""
import os, sys, argparse, json
import numpy as np
import pandas as pd
import openpyxl
from sklearn.metrics import cohen_kappa_score, accuracy_score
import krippendorff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import TABLES_DIR

SHEETS_DIR = os.path.join(ROOT, "data", "annotation_sheets")
MASTER_KEY_PATH = os.path.join(SHEETS_DIR, "annotation_master_key.csv")
os.makedirs(TABLES_DIR, exist_ok=True)

CRITERIA = [
    ("grammaticality", "Grammaticality\n(1-5)", 5),
    ("naturalness",    "Naturalness\n(1-5)",    6),
    ("clarity",        "Meaning Clarity\n(1-5)",7),
    ("realism",        "Code-Mixing Realism\n(1-5)", 8),
]
LABEL_COL_IDX = 9   # Rater Label
ERROR_COL_IDX = 10  # Primary Error Type

LANG_CODES = ["kha", "lus", "mni_rom", "nag", "ne"]


def inspect_sheet_completeness(file_path: str):
    """
    Strict integrity check:
    Verifies that the workbook exists, has Rating_Sheet, and contains
    valid, non-empty, non-simulated ratings in every required cell.
    Raises ValueError with exact row and column if incomplete.
    """
    if not os.path.exists(file_path):
        return False, f"File not found: {file_path}"
    
    wb = openpyxl.load_workbook(file_path, data_only=True)
    if "Rating_Sheet" not in wb.sheetnames:
        return False, f"Missing 'Rating_Sheet' in {file_path}"
    
    ws = wb["Rating_Sheet"]
    n_rows = ws.max_row
    if n_rows <= 1:
        return False, f"No data rows found in {file_path}"
    
    rows_data = []
    for r in range(2, n_rows + 1):
        item_id = ws.cell(row=r, column=1).value
        if not item_id:
            continue
        
        row_vals = {"item_id": str(item_id).strip()}
        
        # Check Likert 1-5 criteria
        for key, name, col_idx in CRITERIA:
            val = ws.cell(row=r, column=col_idx).value
            if val is None or str(val).strip() == "":
                return False, f"EMPTY CELL at row {r}, column '{key}' in {os.path.basename(file_path)}"
            try:
                score = float(val)
                if score < 1 or score > 5:
                    return False, f"OUT-OF-BOUNDS RATING ({val}) at row {r}, column '{key}' in {os.path.basename(file_path)}"
                row_vals[key] = int(round(score))
            except ValueError:
                return False, f"NON-NUMERIC RATING ('{val}') at row {r}, column '{key}' in {os.path.basename(file_path)}"
        
        # Check label classification
        lbl_val = ws.cell(row=r, column=LABEL_COL_IDX).value
        if lbl_val is None or str(lbl_val).strip() == "":
            return False, f"EMPTY LABEL at row {r} in {os.path.basename(file_path)}"
        lbl_clean = str(lbl_val).strip().lower()
        if lbl_clean not in ["fraud", "legit", "unsure"]:
            return False, f"INVALID LABEL ('{lbl_val}') at row {r} in {os.path.basename(file_path)}"
        row_vals["rater_label"] = lbl_clean
        
        # Check error type
        err_val = ws.cell(row=r, column=ERROR_COL_IDX).value
        if err_val is None or str(err_val).strip() == "":
            return False, f"EMPTY ERROR TYPE at row {r} in {os.path.basename(file_path)}"
        row_vals["error_type"] = str(err_val).strip()
        
        rows_data.append(row_vals)
        
    return True, pd.DataFrame(rows_data)


def score_language(lang_code: str, df_r1: pd.DataFrame, df_r2: pd.DataFrame, master_df: pd.DataFrame):
    """
    Computes inter-rater reliability, quality scores, and acceptance rate.
    """
    merged = df_r1.merge(df_r2, on="item_id", suffixes=("_r1", "_r2"))
    merged = merged.merge(master_df[master_df["language_code"] == lang_code],
                          left_on="item_id", right_on="blinded_id")
    
    n_templates = len(merged)
    summary_stats = {"language": lang_code, "n_templates": n_templates}
    
    # 1. Criteria Mean & SD (pooled across both raters)
    for key, _, _ in CRITERIA:
        arr1 = merged[f"{key}_r1"].values
        arr2 = merged[f"{key}_r2"].values
        pooled = np.concatenate([arr1, arr2])
        summary_stats[f"{key}_mean"] = round(float(np.mean(pooled)), 3)
        summary_stats[f"{key}_sd"] = round(float(np.std(pooled, ddof=1)), 3)
        
        # Quadratic-weighted Cohen's Kappa
        kappa_quad = cohen_kappa_score(arr1, arr2, weights="quadratic")
        summary_stats[f"{key}_kappa_quad"] = round(float(kappa_quad), 3)
        
        # Krippendorff's Alpha (ordinal)
        reliability_data = np.array([arr1, arr2])
        alpha_ord = krippendorff.alpha(reliability_data=reliability_data, level_of_measurement="ordinal")
        summary_stats[f"{key}_alpha"] = round(float(alpha_ord), 3)
        
    # 2. Acceptance Rules (Pre-Registered)
    # Rule 1: Both >= 4 on Naturalness and Meaning Clarity
    # Rule 2: Neither < 3 on any dimension
    # Rule 3: No contradictory label against intended
    # Rule 4: No wrong language or factual error
    accepted = []
    for _, row in merged.iterrows():
        n_ok = (row["naturalness_r1"] >= 4) and (row["naturalness_r2"] >= 4)
        c_ok = (row["clarity_r1"] >= 4) and (row["clarity_r2"] >= 4)
        floor_ok = (min(row["grammaticality_r1"], row["grammaticality_r2"],
                        row["naturalness_r1"], row["naturalness_r2"],
                        row["clarity_r1"], row["clarity_r2"],
                        row["realism_r1"], row["realism_r2"]) >= 3)
        
        true_lbl = row["intended_label"]
        contra = ((true_lbl == "fraud" and (row["rater_label_r1"] == "legit" or row["rater_label_r2"] == "legit")) or
                  (true_lbl == "legit" and (row["rater_label_r1"] == "fraud" or row["rater_label_r2"] == "fraud")))
        
        fatal_err = (row["error_type_r1"] in ["wrong language", "factual/cultural"] or
                     row["error_type_r2"] in ["wrong language", "factual/cultural"])
        
        is_acc = (n_ok and c_ok and floor_ok and (not contra) and (not fatal_err))
        accepted.append(is_acc)
        
    merged["is_accepted"] = accepted
    summary_stats["n_accepted"] = int(np.sum(accepted))
    summary_stats["pct_accepted"] = round(float(np.mean(accepted)) * 100, 2)
    
    # 3. Label Agreement
    lbl_r1 = merged["rater_label_r1"].values
    lbl_r2 = merged["rater_label_r2"].values
    true_labels = merged["intended_label"].values
    
    # Rater-to-Rater Cohen's Kappa (unweighted categorical)
    summary_stats["label_inter_rater_kappa"] = round(float(cohen_kappa_score(lbl_r1, lbl_r2)), 3)
    
    # Agreement with intended ground truth (excluding unsure)
    mask1 = lbl_r1 != "unsure"
    mask2 = lbl_r2 != "unsure"
    acc1 = accuracy_score(true_labels[mask1], lbl_r1[mask1]) if mask1.any() else float("nan")
    acc2 = accuracy_score(true_labels[mask2], lbl_r2[mask2]) if mask2.any() else float("nan")
    summary_stats["intended_label_acc_r1"] = round(float(acc1), 3)
    summary_stats["intended_label_acc_r2"] = round(float(acc2), 3)
    summary_stats["intended_label_acc_mean"] = round(float(np.nanmean([acc1, acc2])), 3)
    
    # 4. Error distribution
    errors_combined = list(merged["error_type_r1"]) + list(merged["error_type_r2"])
    err_counts = pd.Series(errors_combined).value_counts().to_dict()
    
    return summary_stats, err_counts, merged


def main():
    parser = argparse.ArgumentParser(description="Score native speaker annotation sheets.")
    parser.add_argument("--sheets-dir", type=str, default=SHEETS_DIR,
                        help="Path to folder containing annotation .xlsx files")
    args = parser.parse_args()
    
    print("=" * 70)
    print("Reviewer Point 2, Part D: Scoring Native Speaker Annotation Sheets")
    print("=" * 70)
    
    if not os.path.exists(MASTER_KEY_PATH):
        sys.exit(f"ERROR: Master key missing at {MASTER_KEY_PATH}. Run r2b_build_annotation_sheets.py first.")
    master_df = pd.read_csv(MASTER_KEY_PATH)
    
    # Check status of sheets
    completed_langs = []
    pending_langs = []
    sheets_by_lang = {}
    
    print("\n[Audit] Checking sheet completeness per language:")
    for lang in LANG_CODES:
        fn1 = os.path.join(args.sheets_dir, f"annotation_{lang}_rater1.xlsx")
        fn2 = os.path.join(args.sheets_dir, f"annotation_{lang}_rater2.xlsx")
        
        ok1, res1 = inspect_sheet_completeness(fn1)
        ok2, res2 = inspect_sheet_completeness(fn2)
        
        if ok1 and ok2:
            print(f"  [COMPLETED] {lang}: Both sheets complete and valid.")
            completed_langs.append(lang)
            sheets_by_lang[lang] = (res1, res2)
        else:
            reason = res1 if not ok1 else res2
            print(f"  [PENDING]   {lang}: Incomplete/Unrated ({reason})")
            pending_langs.append(lang)
            
    print(f"\nStatus: {len(completed_langs)} languages completed, {len(pending_langs)} languages pending field ratings.")
    
    # Strict refusal enforcement
    if not completed_langs:
        print("\n" + "!" * 70)
        print("[STRICT INTEGRITY ENFORCEMENT]:")
        print("All sheets are currently in blank template state awaiting native review.")
        print("This script REFUSES to execute or estimate ratings synthetically.")
        print("As required by Reviewer Point 2, ratings MUST come directly from native speakers.")
        print("The unrated languages remain formally designated as 'PROVISIONAL'.")
        print("!" * 70)
        
        # Save a formal pending status record
        pending_record = {
            "status": "awaiting_native_review",
            "completed_languages": completed_langs,
            "provisional_languages": pending_langs,
            "refusal_reason": "Offline annotation workbooks generated and distributed; awaiting field completion by independent raters.",
            "synthetic_imputation_permitted": False,
        }
        with open(os.path.join(TABLES_DIR, "annotation_scoring_status.json"), "w") as f:
            json.dump(pending_record, f, indent=2)
        return
    
    # If completed sheets exist, proceed with formal scoring
    print(f"\nScoring completed languages: {completed_langs} ...")
    all_summaries = []
    all_errors = []
    
    for lang in completed_langs:
        df_r1, df_r2 = sheets_by_lang[lang]
        stats, err_counts, merged_scored = score_language(lang, df_r1, df_r2, master_df)
        all_summaries.append(stats)
        
        for err_type, count in err_counts.items():
            all_errors.append({"language": lang, "error_type": err_type, "count": count})
            
        merged_scored.to_csv(os.path.join(TABLES_DIR, f"annotation_{lang}_scored_decisions.csv"), index=False)

    df_sum = pd.DataFrame(all_summaries)
    df_sum.to_csv(os.path.join(TABLES_DIR, "annotation_summary_per_language.csv"), index=False)
    
    tex_str = df_sum.to_latex(
        index=False, float_format="%.3f",
        caption="Native speaker evaluation scores and inter-rater reliability (Reviewer Point 2).",
        label="tab:annotation_summary",
    )
    with open(os.path.join(TABLES_DIR, "annotation_summary_per_language.tex"), "w") as f:
        f.write(tex_str)
        
    df_err = pd.DataFrame(all_errors)
    df_err.to_csv(os.path.join(TABLES_DIR, "annotation_error_types.csv"), index=False)
    print(f"[DONE] Scoring complete for {completed_langs}. Saved outputs to {TABLES_DIR}/")


if __name__ == "__main__":
    main()

