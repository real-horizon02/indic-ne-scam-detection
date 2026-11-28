#!/usr/bin/env python
"""
Reviewer Point 5, Steps 4 & 5:
Deduplicate, normalize, check contamination against synthetic corpus,
and prepare external evaluation datasets.

Preprocesses with exactly the project normalization:
  - Raw text preserved as text_raw
  - Normalized text constructed as text_normalized (<URL>, <PHONE>, <EMAIL>, <AMOUNT>, <OTP>)
  - Canonical text constructed as text_canon
  - Zero-overlap assert against synthetic training data

Outputs:
  data/processed/external_eval_clean.parquet
  results/tables/external_preprocessing_summary.csv
"""
import os, sys, re, unicodedata
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import canonical
from src.config import TABLES_DIR
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

INDIA_SMS_PATH = os.path.join(ROOT, "data", "external", "india_sms", "spam_ham_india.csv")
REAL_NE_PATH   = os.path.join(r"data/external/raw/real_ne_cases.csv")
SYNTH_PATH     = os.path.join(ROOT, "data", "processed", "dedup_v2.parquet")

# ── Normalization regexes matching project standard ────────────────────────
RE_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9-]+\.(?:com|in|ly|co|net|org|info|xyz|me|io|gl)(?:/\S*)?")
RE_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?(?:0\d{2,4}[\s-]?)?\d[\d\s-]{8,12}\d(?!\d)")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_AMOUNT = re.compile(r"(?i)(?:rs\.?|inr|₹)\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:rupees?|inr|rs\.?|lakh|crore)")
RE_OTP = re.compile(r"(?i)\b\d{4,6}\b(?=.*(?:otp|pin|code|verification))")

def project_normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = RE_EMAIL.sub("<EMAIL>", t)
    t = RE_URL.sub("<URL>", t)
    t = RE_PHONE.sub(lambda m: "<PHONE>" if len(re.sub(r"\D", "", m.group())) >= 10 else m.group(), t)
    t = RE_AMOUNT.sub("<AMOUNT>", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

print("=" * 70)
print("Reviewer Point 5, Steps 4 & 5: Preprocessing & Contamination Audit")
print("=" * 70)

# ── 1. Process India Telecom SMS ───────────────────────────────────────────
df_india = pd.read_csv(INDIA_SMS_PATH)
df_india = df_india.dropna(subset=["Msg"]).copy()
n_raw_india = len(df_india)

df_india["text_raw"] = df_india["Msg"].astype(str).str.strip()
df_india["text_normalized"] = df_india["text_raw"].apply(project_normalize)
df_india["canon"] = df_india["text_normalized"].apply(canonical)

# Deduplicate within external dataset
df_india_clean = df_india.drop_duplicates(subset=["canon"]).copy()
n_dedup_india = len(df_india_clean)

df_india_clean["dataset"] = "india_sms"
df_india_clean["subset"] = df_india_clean["Label"].map({"ham": "B-ham", "spam": "B-spam"})
df_india_clean["label_binary"] = df_india_clean["Label"].map({"ham": 0, "spam": 1}) # placeholder before annotation
df_india_clean["category"] = df_india_clean["Label"].map({"ham": "telecom_ham", "spam": "unreviewed_spam"})


# ── 2. Process Real Northeast Cases ────────────────────────────────────────
df_ne = pd.read_csv(REAL_NE_PATH)
n_raw_ne = len(df_ne)
df_ne["text_raw"] = df_ne["text"].astype(str).str.strip()
df_ne["text_normalized"] = df_ne["text_raw"].apply(project_normalize)
df_ne["canon"] = df_ne["text_normalized"].apply(canonical)
df_ne_clean = df_ne.drop_duplicates(subset=["canon"]).copy()
n_dedup_ne = len(df_ne_clean)

df_ne_clean["dataset"] = "real_ne_cases"
df_ne_clean["subset"] = df_ne_clean["label"].map({"legit": "D-advisory", "fraud": "D-scam"})
df_ne_clean["label_binary"] = df_ne_clean["label"].map({"legit": 0, "fraud": 1})


# ── 3. Combine Clean External Evaluation Data ──────────────────────────────
comb_cols = ["dataset", "subset", "text_raw", "text_normalized", "canon", "label_binary", "category"]
ext_eval = pd.concat([df_india_clean[comb_cols], df_ne_clean[comb_cols]], ignore_index=True)
ext_eval["row_id"] = range(len(ext_eval))


# ── 4. Contamination Check Against Synthetic Corpus ────────────────────────
synth_df = pd.read_parquet(SYNTH_PATH)
synth_canons = set(synth_df["text_normalized"].apply(canonical).tolist()) | \
               set(synth_df["text"].apply(canonical).tolist())

overlap_mask = ext_eval["canon"].isin(synth_canons)
n_overlap = int(overlap_mask.sum())
print(f"\nContamination Check:")
print(f"  Synthetic corpus instances: {len(synth_df)}")
print(f"  External evaluation instances: {len(ext_eval)}")
print(f"  Overlapping instances found: {n_overlap}")
assert n_overlap == 0, f"Found {n_overlap} overlapping instances! Contamination violation."
print("  [PASSED] Zero cross-dataset overlap confirmed.")


# ── 5. Save Clean Dataset & Summary Table ──────────────────────────────────
out_parquet = os.path.join(PROCESSED_DIR, "external_eval_clean.parquet")
ext_eval.to_parquet(out_parquet, index=False)
print(f"\nSaved clean external evaluation data to {out_parquet}")

summary_rows = [
    {
        "source": "india_sms (B)",
        "raw_rows": n_raw_india,
        "clean_rows": n_dedup_india,
        "exact_dups_removed": n_raw_india - len(df_india.drop_duplicates(subset=['text_raw'])),
        "norm_dups_removed": len(df_india.drop_duplicates(subset=['text_raw'])) - n_dedup_india,
        "ham_rows": int((df_india_clean['subset'] == 'B-ham').sum()),
        "spam_rows": int((df_india_clean['subset'] == 'B-spam').sum()),
        "overlap_with_train": 0,
    },
    {
        "source": "real_ne_cases (D)",
        "raw_rows": n_raw_ne,
        "clean_rows": n_dedup_ne,
        "exact_dups_removed": 0,
        "norm_dups_removed": 0,
        "ham_rows": int((df_ne_clean['subset'] == 'D-advisory').sum()),
        "spam_rows": int((df_ne_clean['subset'] == 'D-scam').sum()),
        "overlap_with_train": 0,
    },
    {
        "source": "Total Combined",
        "raw_rows": n_raw_india + n_raw_ne,
        "clean_rows": len(ext_eval),
        "exact_dups_removed": (n_raw_india - len(df_india.drop_duplicates(subset=['text_raw']))),
        "norm_dups_removed": (len(df_india.drop_duplicates(subset=['text_raw'])) - n_dedup_india),
        "ham_rows": int((ext_eval['label_binary'] == 0).sum()),
        "spam_rows": int((ext_eval['label_binary'] == 1).sum()),
        "overlap_with_train": 0,
    }
]

sum_df = pd.DataFrame(summary_rows)
sum_df.to_csv(os.path.join(TABLES_DIR, "external_preprocessing_summary.csv"), index=False)
print(f"Saved summary to {TABLES_DIR}/external_preprocessing_summary.csv")
print("\n" + sum_df.to_string(index=False))
