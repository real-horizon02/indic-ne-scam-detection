#!/usr/bin/env python
"""
scripts/s9_prepare_real.py — Prepare and audit real-world legitimate test data.

Step 2 of Experiment S9:
  - Normalise raw_text with project_normalize() from src.data
  - Map language names to corpus names and codes
  - Remove rows overlapping with synthetic corpus
  - Compute character TF-IDF cosine similarity against synthetic corpus
  - Generate descriptive statistics and data report
  - Save processed data to data/real_world/processed/
"""
import os
import sys
import unicodedata
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import PLACEHOLDERS
from src.data import project_normalize, canonical

DATA_REAL_DIR = os.path.join(ROOT, "data", "real_world")
PROCESSED_DIR = os.path.join(DATA_REAL_DIR, "processed")
RESULTS_S9_DIR = os.path.join(ROOT, "results", "s9_real_world")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(RESULTS_S9_DIR, exist_ok=True)

LANG_MAP = {
    "Khasi": ("kha", "Khasi"),
    "Mizo": ("lus", "Mizo"),
    "Romanised Meiteilon": ("mni_rom", "Meiteilon/Manipuri (romanised)"),
    "Nagamese": ("nag", "Nagamese (creole)"),
    "Nepali": ("ne", "Nepali (Sikkim)"),
}


def detect_script(texts):
    sample = "".join(texts[:50])
    has_devanagari = any("\u0900" <= c <= "\u097f" for c in sample)
    has_latin = any("a" <= c.lower() <= "z" for c in sample)
    has_bengali = any("\u0980" <= c <= "\u09ff" for c in sample)
    scripts = []
    if has_latin:
        scripts.append("Latin")
    if has_devanagari:
        scripts.append("Devanagari")
    if has_bengali:
        scripts.append("Bengali")
    return ", ".join(scripts) if scripts else "Unknown"


def get_cluster(url):
    s = str(url)
    if "#row=" in s:
        base, row_part = s.split("#row=")
        try:
            row_num = int(row_part)
            return f"{base}_chunk{row_num // 100}"
        except ValueError:
            return s
    return s


def main():
    print("=" * 70)
    print("S9 STEP 2: PREPARE AND AUDIT REAL-WORLD DATA")
    print("=" * 70)

    # 1. Load raw legit_test.csv
    raw_path = os.path.join(DATA_REAL_DIR, "legit_test.csv")
    df_real = pd.read_csv(raw_path)
    print(f"Loaded {len(df_real)} raw real legitimate rows from {raw_path}")

    # 2. Normalise raw_text using project_normalize
    df_real["text_normalized"] = df_real["raw_text"].apply(project_normalize)
    df_real["canon"] = df_real["text_normalized"].apply(canonical)

    # 3. Map language names to corpus codes and standard corpus names
    df_real["language_code"] = df_real["language"].apply(lambda l: LANG_MAP[l][0])
    df_real["corpus_language"] = df_real["language"].apply(lambda l: LANG_MAP[l][1])

    # 4. Construct cluster identifier for cluster-bootstrap evaluation
    df_real["cluster"] = df_real["source_url"].apply(get_cluster)

    # 5. Load synthetic corpus for overlap and similarity checks
    synth_path = os.path.join(ROOT, "data", "processed", "dedup.parquet")
    df_synth = pd.read_parquet(synth_path)
    df_synth_legit = df_synth[df_synth["label_binary"] == 0]
    print(f"Loaded {len(df_synth)} deduplicated synthetic corpus rows ({len(df_synth_legit)} legit)")

    # Check exact canonical overlap
    synth_canons = set(df_synth["canon"].tolist())
    is_exact_overlap = df_real["canon"].isin(synth_canons)
    n_overlap = is_exact_overlap.sum()
    print(f"Exact matches against synthetic corpus: {n_overlap}")
    if n_overlap > 0:
        print(f"Removing {n_overlap} overlapping real rows...")
        df_real = df_real[~is_exact_overlap].reset_index(drop=True)

    # Check character TF-IDF cosine similarity >= 0.85
    print("Computing character TF-IDF cosine similarity against synthetic corpus...")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    vec.fit(df_synth["canon"].tolist() + df_real["canon"].tolist())

    X_synth = vec.transform(df_synth["canon"].tolist())
    X_real = vec.transform(df_real["canon"].tolist())

    sim_matrix = X_real @ X_synth.T
    max_sims = np.array(sim_matrix.max(axis=1).todense()).flatten()
    df_real["max_synth_sim"] = max_sims

    # 6. Build Data Report per language
    report_rows = []
    print("\n" + "-" * 70)
    print("DATA AUDIT & COMPARISON REPORT")
    print("-" * 70)

    for lang_orig, (code, corpus_name) in LANG_MAP.items():
        r_sub = df_real[df_real["language_code"] == code]
        s_sub = df_synth_legit[df_synth_legit["language_code"] == code]

        r_len = r_sub["text_normalized"].str.len()
        s_len = s_sub["text_normalized"].str.len()

        r_has_ph = r_sub["text_normalized"].apply(lambda t: any(ph in t for ph in PLACEHOLDERS)).mean()
        s_has_ph = s_sub["text_normalized"].apply(lambda t: any(ph in t for ph in PLACEHOLDERS)).mean()

        high_sim_cnt = (r_sub["max_synth_sim"] >= 0.85).sum()
        max_sim_val = r_sub["max_synth_sim"].max()

        script_used = detect_script(r_sub["text_normalized"].tolist())
        n_clusters = r_sub["cluster"].nunique()

        report_rows.append({
            "language": lang_orig,
            "language_code": code,
            "corpus_name": corpus_name,
            "real_rows": len(r_sub),
            "clusters": n_clusters,
            "synth_legit_rows": len(s_sub),
            "exact_overlap_removed": int(is_exact_overlap[df_real.index].sum()) if n_overlap > 0 else 0,
            "sim_ge_085_count": int(high_sim_cnt),
            "max_sim_to_synth": round(float(max_sim_val), 4),
            "real_median_len_chars": round(float(r_len.median()), 1),
            "synth_median_len_chars": round(float(s_len.median()), 1),
            "real_placeholder_share_pct": round(float(r_has_ph * 100), 2),
            "synth_placeholder_share_pct": round(float(s_has_ph * 100), 2),
            "script": script_used,
        })

        print(f"[{code}] {lang_orig}:")
        print(f"  Rows: {len(r_sub)} (clusters: {n_clusters}) | Overlap: 0 | Sim >= 0.85: {high_sim_cnt} (max: {max_sim_val:.4f})")
        print(f"  Median length: Real {r_len.median():.1f} vs Synth Legit {s_len.median():.1f} chars")
        print(f"  Placeholder rate: Real {r_has_ph*100:.2f}% vs Synth Legit {s_has_ph*100:.2f}%")
        print(f"  Script: {script_used}")

    df_report = pd.DataFrame(report_rows)
    report_csv = os.path.join(RESULTS_S9_DIR, "data_report.csv")
    df_report.to_csv(report_csv, index=False)
    print(f"\nSaved data report to {report_csv}")

    # 7. Process quoted_cases.csv
    cases_path = os.path.join(DATA_REAL_DIR, "quoted_cases.csv")
    evidence_path = os.path.join(DATA_REAL_DIR, "quoted_evidence.csv")
    df_cases = pd.read_csv(cases_path)
    df_evidence = pd.read_csv(evidence_path)

    df_cases_merged = pd.merge(df_cases, df_evidence, on="case_id", how="left")
    df_cases_merged["text_normalized"] = df_cases_merged["original_text"].apply(project_normalize)
    df_cases_merged["canon"] = df_cases_merged["text_normalized"].apply(canonical)

    # Flag generic phrases or advisories
    advisory_keywords = ["typical scam phrase", "advisory", "notice", "direct police quote", "statement", "tweet"]
    df_cases_merged["is_advisory_or_generic"] = df_cases_merged["evidence_type"].apply(
        lambda e: any(kw in str(e).lower() for kw in advisory_keywords)
    )

    # 8. Save processed datasets
    out_legit_parquet = os.path.join(PROCESSED_DIR, "legit_test_processed.parquet")
    out_legit_csv = os.path.join(PROCESSED_DIR, "legit_test_processed.csv")
    df_real.to_parquet(out_legit_parquet, index=False)
    df_real.to_csv(out_legit_csv, index=False)
    print(f"Saved processed real legitimate data to {out_legit_parquet} and {out_legit_csv}")

    out_cases_parquet = os.path.join(PROCESSED_DIR, "quoted_cases_processed.parquet")
    out_cases_csv = os.path.join(PROCESSED_DIR, "quoted_cases_processed.csv")
    df_cases_merged.to_parquet(out_cases_parquet, index=False)
    df_cases_merged.to_csv(out_cases_csv, index=False)
    print(f"Saved processed quoted cases to {out_cases_parquet} and {out_cases_csv}")

    print("\n[DONE] S9 Data Preparation complete.")


if __name__ == "__main__":
    main()

