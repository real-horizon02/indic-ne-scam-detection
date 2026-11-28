#!/usr/bin/env python
"""
Phase 0 — Data audit.
Writes results/diagnostics/audit.md and supporting CSVs.
Run: python scripts/phase0_audit.py
"""
import os, sys, re, unicodedata, hashlib, warnings
warnings.filterwarnings("ignore")

# Make src importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np

from src.config import (
    DATA_RAW, DIAG_DIR, TABLES_DIR, FIGURES_DIR, FIGDATA_DIR,
    PLACEHOLDERS, LANGUAGES, LABSE_FAMILY_THRESHOLD,
)
from src.data import load_raw, canonical, text_hash, add_row_id, format_features

os.makedirs(DIAG_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(FIGDATA_DIR, exist_ok=True)

LOG_LINES = []
def log(msg):
    print(msg, flush=True)
    LOG_LINES.append(msg)

log("=" * 70)
log("PHASE 0 — DATA AUDIT")
log("=" * 70)

# ─── Load ──────────────────────────────────────────────────────────────────────
df = load_raw()
log(f"\n[0.1] Raw shape: {df.shape}")
assert df.shape == (23138, 19), f"STOP: shape mismatch {df.shape}"
df = add_row_id(df)
assert set(df.columns) >= {
    "language_code","language","text","text_normalized","label","label_binary",
    "category","channel","state","template_id","split_grouped","review_status",
    "native_review","grounding_incident_ids","source_urls","source_outlets",
    "source_dates","data_origin","source_note"
}, "STOP: missing columns"
log("[0.1] Shape and columns: OK")

# ─── 0.1 Counts ────────────────────────────────────────────────────────────────
lang_label = df.groupby(["language_code","label"]).size().unstack(fill_value=0)
lang_label.to_csv(os.path.join(DIAG_DIR, "lang_label_counts.csv"))
log(f"\n[0.1] Language × label counts:\n{lang_label}")

# Expected counts from spec
expected = {
    "kha":     {"fraud":2430,"legit":1756},
    "lus":     {"fraud":2514,"legit":2502},
    "mni_rom": {"fraud":2244,"legit":1951},
    "nag":     {"fraud":2514,"legit":2664},
    "ne":      {"fraud":2514,"legit":2049},
}
for lang, cnts in expected.items():
    for lbl, exp_n in cnts.items():
        got = lang_label.loc[lang, lbl] if lang in lang_label.index and lbl in lang_label.columns else -1
        if got != exp_n:
            log(f"  WARNING: {lang}/{lbl} expected {exp_n}, got {got}")
        else:
            log(f"  OK: {lang}/{lbl} = {got}")

# Total fraud/legit
total_fraud = (df["label"] == "fraud").sum()
total_legit = (df["label"] == "legit").sum()
log(f"\n  Total fraud: {total_fraud} (expected 12216)")
log(f"  Total legit: {total_legit} (expected 10922)")
assert total_fraud == 12216 and total_legit == 10922, f"STOP: label counts wrong"

# native_review
nr = df.groupby(["language_code","native_review"]).size()
log(f"\n[0.1] native_review:\n{nr}")

# ─── 0.2 Crosstabs ─────────────────────────────────────────────────────────────
log("\n[0.2] Crosstabs ...")
cat_lang_fraud = df[df["label"]=="fraud"].groupby(["category","language_code"]).size().unstack(fill_value=0)
cat_lang_legit = df[df["label"]=="legit"].groupby(["category","language_code"]).size().unstack(fill_value=0)
cat_lang_fraud.to_csv(os.path.join(DIAG_DIR, "crosstab_fraud_cat_lang.csv"))
cat_lang_legit.to_csv(os.path.join(DIAG_DIR, "crosstab_legit_cat_lang.csv"))

# Templates per language × label
tmpl_lang_label = df.groupby(["language_code","label"])["template_id"].nunique().unstack(fill_value=0)
tmpl_lang_label.to_csv(os.path.join(DIAG_DIR, "templates_per_lang_label.csv"))
log(f"  Templates per language × label:\n{tmpl_lang_label}")

n_templates_total = df["template_id"].nunique()
log(f"  Total unique templates: {n_templates_total} (expected ~104)")

# Rows per template
rows_per_tmpl = df.groupby("template_id").size().describe()
log(f"  Rows per template:\n{rows_per_tmpl}")
rows_per_tmpl_full = df.groupby("template_id").size().reset_index(name="n_rows")
rows_per_tmpl_full.to_csv(os.path.join(DIAG_DIR, "rows_per_template.csv"), index=False)

# ─── 0.3 Placeholder + emoji prevalence ───────────────────────────────────────
log("\n[0.3] Placeholder & emoji prevalence ...")
feat_df = format_features(df["text_normalized"])
feat_df["language_code"] = df["language_code"].values
feat_df["label"]         = df["label"].values

ph_ph_cols = [f"cnt_{ph.strip('<>')}" for ph in PLACEHOLDERS]
ph_summary = feat_df.groupby(["language_code","label"])[ph_ph_cols + ["n_emoji","n_exclaim"]].mean()
ph_summary.to_csv(os.path.join(DIAG_DIR, "placeholder_emoji_rates.csv"))
log(f"  Placeholder/emoji rates (mean per row):\n{ph_summary.round(3)}")

# ─── 0.4 Canonical deduplication ──────────────────────────────────────────────
log("\n[0.4] Canonical deduplication ...")
df["canon"] = df["text_normalized"].apply(canonical)
n_unique = df["canon"].nunique()
log(f"  Unique canonical texts: {n_unique} (expected 13843 or similar)")

dup_check = df.groupby("canon")["label_binary"].nunique()
conflicted = (dup_check > 1).sum()
log(f"  Canonical texts with conflicting labels: {conflicted} (expected 0)")
assert conflicted == 0, f"STOP: {conflicted} canonical texts have conflicting labels"

# Duplicates per language × label × template
dup_summary = []
for (lang, lbl, tmpl), grp in df.groupby(["language_code","label","template_id"]):
    n_total  = len(grp)
    n_unique = grp["canon"].nunique()
    n_dups   = n_total - n_unique
    dup_summary.append({"language_code":lang,"label":lbl,"template_id":tmpl,
                         "n_total":n_total,"n_unique_canon":n_unique,"n_dups":n_dups})
dup_df = pd.DataFrame(dup_summary)
dup_df.to_csv(os.path.join(DIAG_DIR, "dups_per_template.csv"), index=False)
log(f"  Total duplicate rows: {dup_df['n_dups'].sum()}")

# ─── 0.6 Source table ─────────────────────────────────────────────────────────
log("\n[0.6] Source table ...")
fraud_df = df[df["label"] == "fraud"].copy()
source_rows = []
SEP = "|"
for _, row in fraud_df.iterrows():
    urls    = [u.strip() for u in str(row.get("source_urls","")).split(SEP) if pd.notna(row.get("source_urls","")) and u.strip()]
    outlets = [o.strip() for o in str(row.get("source_outlets","")).split(SEP) if pd.notna(row.get("source_outlets","")) and o.strip()]
    dates   = [d.strip() for d in str(row.get("source_dates","")).split(SEP) if pd.notna(row.get("source_dates","")) and d.strip()]
    for i, u in enumerate(urls):
        o = outlets[i] if i < len(outlets) else ""
        d = dates[i]   if i < len(dates)   else ""
        source_rows.append({
            "url": u, "outlet": o, "date": d,
            "category": row["category"], "language_code": row["language_code"]
        })

if source_rows:
    src_df = pd.DataFrame(source_rows)
    src_summary = src_df.groupby("url").agg(
        outlet=("outlet","first"),
        date=("date","first"),
        categories=("category", lambda x: "|".join(sorted(set(x)))),
        languages=("language_code", lambda x: "|".join(sorted(set(x)))),
        n_rows=("category","count"),
    ).reset_index()
    src_summary.to_csv(os.path.join(DIAG_DIR, "source_table.csv"), index=False)
    log(f"  Distinct URLs: {src_df['url'].nunique()}")
    log(f"  Distinct outlets: {src_df['outlet'].nunique()}")
else:
    log("  WARNING: No source rows found — check source_urls column")

# ─── Save full CSV for dedup step ─────────────────────────────────────────────
log("\n[0.4b] Saving full processed CSV with canon column ...")
proc_path = os.path.join(os.path.dirname(DATA_RAW), "processed")
os.makedirs(proc_path, exist_ok=True)
df.to_parquet(os.path.join(proc_path, "full.parquet"), index=False)
log(f"  Saved: {proc_path}/full.parquet")

# ─── Write audit.md ────────────────────────────────────────────────────────────
audit_lines = [
    "# Phase 0 — Data Audit\n",
    "> **All data are synthetic and template-generated.**\n",
    "> Languages kha, lus, mni_rom, nag are **provisional** (no native-speaker review).\n",
    "> ne is author-checked. No real-world messages were used.\n\n",
    f"## 0.1 Shape and counts\n",
    f"- Raw shape: {df.shape}\n",
    f"- Unique canonical texts: {n_unique}\n",
    f"- Total fraud rows: {total_fraud} | Total legit rows: {total_legit}\n",
    f"- Conflicting-label duplicates: {conflicted}\n\n",
    "## 0.2 Templates\n",
    f"- Unique templates: {n_templates_total}\n",
    f"- Rows per template (mean): {rows_per_tmpl['mean']:.1f}, "
    f"min: {rows_per_tmpl['min']:.0f}, max: {rows_per_tmpl['max']:.0f}\n\n",
    "## 0.3 Placeholder prevalence\n",
    "See `diagnostics/placeholder_emoji_rates.csv`.\n\n",
    "## 0.4 Deduplication\n",
    f"- Duplicate rows (canon repeat): {dup_df['n_dups'].sum()}\n\n",
    "## 0.6 Sources\n",
    "See `diagnostics/source_table.csv`.\n",
    "Source URLs describe the real incidents the templates were modelled on,\n",
    "**not** the source of the synthetic messages.\n\n",
    "## Integrity\n",
    "- No conflicting labels on duplicate canonical texts.\n",
    "- LaBSE cross-language similarity (Phase 0-5): run in phase0_labse.py after embedding.\n",
]

audit_path = os.path.join(DIAG_DIR, "audit.md")
with open(audit_path, "w", encoding="utf-8") as f:
    f.writelines(audit_lines)
log(f"\nAudit written to {audit_path}")

# ─── Append run log ────────────────────────────────────────────────────────────
run_log = os.path.join(ROOT, "results", "run_log.md")
os.makedirs(os.path.dirname(run_log), exist_ok=True)
with open(run_log, "a", encoding="utf-8") as f:
    f.write("\n## Phase 0 — Audit\n")
    f.write("\n".join(LOG_LINES))
    f.write("\n\n")

log("\n[DONE] Phase 0 audit complete.")

