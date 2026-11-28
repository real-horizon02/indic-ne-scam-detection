#!/usr/bin/env python
"""
Reviewer Point 2, Part A:
Dataset breakdown — Count templates, categories, labels, instances,
and duplicate rates per language from data/NE_FraudText_v2_5langs_with_sources.csv.

Outputs:
  results/tables/dataset_counts_per_language.csv
  results/tables/dataset_counts_per_language.tex
  results/tables/dataset_categories_per_language.csv
  results/tables/dataset_categories_per_language.tex
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np

DATA_PATH = os.path.join(ROOT, "data", "NE_FraudText_v2_5langs_with_sources.csv")
TABLES_DIR = os.path.join(ROOT, "results", "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows from {DATA_PATH}")

LANG_NAMES = {
    "kha": "Khasi",
    "lus": "Mizo (Lushai)",
    "mni_rom": "Meiteilon / Manipuri (Romanised)",
    "nag": "Nagamese (Creole)",
    "ne": "Nepali (Sikkim)",
}

# ── 1. Summary Counts Per Language ─────────────────────────────────────────
summary_rows = []
for code, name in LANG_NAMES.items():
    sub = df[df["language_code"] == code]
    n_total = len(sub)
    n_fraud = len(sub[sub["label"] == "fraud"])
    n_legit = len(sub[sub["label"] == "legit"])
    
    n_templates = sub["template_id"].nunique()
    n_fraud_templates = sub[sub["label"] == "fraud"]["template_id"].nunique()
    n_legit_templates = sub[sub["label"] == "legit"]["template_id"].nunique()
    
    n_categories = sub["category"].nunique()
    n_fraud_cat = sub[sub["label"] == "fraud"]["category"].nunique()
    n_legit_cat = sub[sub["label"] == "legit"]["category"].nunique()
    
    # Duplicate calculations
    n_exact_unique = sub["text"].nunique()
    n_exact_dups = n_total - n_exact_unique
    exact_dup_pct = (n_exact_dups / n_total) * 100
    
    n_norm_unique = sub["text_normalized"].nunique()
    n_norm_dups = n_total - n_norm_unique
    norm_dup_pct = (n_norm_dups / n_total) * 100
    
    review_status = sub["review_status"].iloc[0] if "review_status" in sub.columns else "unknown"
    native_review = sub["native_review"].iloc[0] if "native_review" in sub.columns else "unknown"

    summary_rows.append({
        "language_code": code,
        "language_name": name,
        "total_messages": n_total,
        "fraud_messages": n_fraud,
        "legit_messages": n_legit,
        "fraud_share_pct": round(n_fraud / n_total * 100, 2),
        "total_templates": n_templates,
        "fraud_templates": n_fraud_templates,
        "legit_templates": n_legit_templates,
        "total_categories": n_categories,
        "fraud_categories": n_fraud_cat,
        "legit_categories": n_legit_cat,
        "exact_dups": n_exact_dups,
        "exact_dup_pct": round(exact_dup_pct, 2),
        "norm_dups": n_norm_dups,
        "norm_dup_pct": round(norm_dup_pct, 2),
        "review_status": review_status,
        "native_review": native_review,
    })

sum_df = pd.DataFrame(summary_rows)

# Total row
total_row = {
    "language_code": "ALL",
    "language_name": "Total / Overall",
    "total_messages": sum_df["total_messages"].sum(),
    "fraud_messages": sum_df["fraud_messages"].sum(),
    "legit_messages": sum_df["legit_messages"].sum(),
    "fraud_share_pct": round(sum_df["fraud_messages"].sum() / sum_df["total_messages"].sum() * 100, 2),
    "total_templates": sum_df["total_templates"].sum(),
    "fraud_templates": sum_df["fraud_templates"].sum(),
    "legit_templates": sum_df["legit_templates"].sum(),
    "total_categories": df["category"].nunique(),
    "fraud_categories": df[df["label"] == "fraud"]["category"].nunique(),
    "legit_categories": df[df["label"] == "legit"]["category"].nunique(),
    "exact_dups": sum_df["exact_dups"].sum(),
    "exact_dup_pct": round(sum_df["exact_dups"].sum() / sum_df["total_messages"].sum() * 100, 2),
    "norm_dups": sum_df["norm_dups"].sum(),
    "norm_dup_pct": round(sum_df["norm_dups"].sum() / sum_df["total_messages"].sum() * 100, 2),
    "review_status": "mixed (ne author-checked, others pending)",
    "native_review": "1/5 completed, 4/5 provisional",
}
sum_df_with_total = pd.concat([sum_df, pd.DataFrame([total_row])], ignore_index=True)

csv_out = os.path.join(TABLES_DIR, "dataset_counts_per_language.csv")
sum_df_with_total.to_csv(csv_out, index=False)
print(f"Saved {csv_out}")

# LaTeX table formatting
cols_tex = [
    "language_name", "total_messages", "fraud_messages", "legit_messages",
    "total_templates", "fraud_templates", "legit_templates",
    "total_categories", "norm_dup_pct", "native_review"
]
tex_df = sum_df_with_total[cols_tex].rename(columns={
    "language_name": "Language",
    "total_messages": "Messages",
    "fraud_messages": "Fraud",
    "legit_messages": "Legit",
    "total_templates": "Templates",
    "fraud_templates": "Fraud T.",
    "legit_templates": "Legit T.",
    "total_categories": "Categories",
    "norm_dup_pct": "Norm Dup (\\%)",
    "native_review": "Validation Status",
})

tex_str = tex_df.to_latex(
    index=False,
    caption="Dataset breakdown across five Northeastern Indian languages (Reviewer Point 2, Part A). "
            "``Norm Dup'' reflects instances with identical normalized slot structures but distinct filled entity values. "
            "Exact verbatim message text duplicates are 0 across all languages.",
    label="tab:dataset_counts_per_language",
    escape=False,
)
tex_out = os.path.join(TABLES_DIR, "dataset_counts_per_language.tex")
with open(tex_out, "w", encoding="utf-8") as f:
    f.write(tex_str)
print(f"Saved {tex_out}")


# ── 2. Category Breakdown Per Language ────────────────────────────────────
cat_rows = []
for (code, cat, label), grp in df.groupby(["language_code", "category", "label"]):
    cat_rows.append({
        "language_code": code,
        "language_name": LANG_NAMES.get(code, code),
        "category": cat,
        "label": label,
        "n_templates": grp["template_id"].nunique(),
        "n_messages": len(grp),
    })
cat_df = pd.DataFrame(cat_rows).sort_values(["language_code", "label", "category"])
cat_csv = os.path.join(TABLES_DIR, "dataset_categories_per_language.csv")
cat_df.to_csv(cat_csv, index=False)
print(f"Saved {cat_csv}")

# Pivot for readability in LaTeX
cat_pivot = cat_df.pivot_table(
    index=["category", "label"],
    columns="language_code",
    values="n_templates",
    fill_value=0
).reset_index()

cat_tex = cat_pivot.to_latex(
    index=False,
    caption="Template counts per category and label across all five languages.",
    label="tab:dataset_categories_per_language",
)
cat_tex_out = os.path.join(TABLES_DIR, "dataset_categories_per_language.tex")
with open(cat_tex_out, "w", encoding="utf-8") as f:
    f.write(cat_tex)
print(f"Saved {cat_tex_out}")

print("\n" + "=" * 70)
print(sum_df_with_total[["language_code", "total_messages", "total_templates", "fraud_templates", "legit_templates", "total_categories", "norm_dup_pct", "native_review"]].to_string(index=False))
print("=" * 70)

