# indic-ne-scam-detection: Scam Detection in Low-Resource Northeast Indian Languages

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-yellow.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](requirements.txt)

This repository contains the dataset, code, experimental pipelines, diagnostic audits, and baseline evaluation results for scam detection in five low-resource Northeast Indian language varieties.

> [!IMPORTANT]
> **Synthetic Data & Responsible Use Notice:**
> All message texts in the primary training corpus are synthetic, template-generated examples modelled after publicly documented cybercrime advisories, police alerts, and financial fraud incident reports. No real-world private communications or personal data were harvested or redistributed.
> 
> - **Grounding Incident Sources:** URLs provided in `data/SOURCES.csv` document the real-world advisories used to model fraud templates, not direct message texts.
> - **Language Review Status:** Nepali (`ne`) text has been author-checked. The remaining four language varieties—Khasi (`kha`), Mizo (`lus`), Romanised Meiteilon (`mni_rom`), and Nagamese (`nag`)—are marked **provisional** pending formal community review. Note that author-checked is not the same as independent rating; formal evaluation by independent native raters is awaiting field completion across all five varieties (tracked in `results/tables/annotation_scoring_status.json`).
> - **Defensive Research Scope:** This dataset and benchmark suite are released exclusively for academic research into low-resource NLP robustness, transfer learning, and fraud detection defenses.

---

## Repository Structure

```text
.
├── data/
│   ├── NE_FraudText_v2_5langs_with_sources.csv  # Full synthetic corpus
│   ├── SOURCES.csv                              # Grounding advisory sources
│   ├── processed/
│   │   └── dedup_v2.parquet                     # Deduplicated evaluation corpus (13,843 samples)
│   ├── annotation_sheets/                       # Blank and review sheets for native rating
│   ├── real_world/                              # Real-world evaluation data (reproducible via scripts)
│   └── DATASHEET.md                             # Comprehensive dataset documentation
├── figures/                                     # Publication figures (PNG, 300 DPI)
│   ├── fig1_study_design.png                    # End-to-end experimental study design flowchart
│   └── data/                                    # Underlying CSV data for all figures
├── notebooks/
│   └── 5lang_study.ipynb                        # End-to-end interactive exploration notebook
├── results/
│   ├── original_protocol/                       # Results reported in the research paper (5 folds x 3 repeats x 3 seeds, 45 runs)
│   │   ├── tables/                              # Metric summaries, benchmark tables, and LaTeX tables (S0-S8)
│   │   └── preds/                               # Full out-of-fold predictions (S0, S1, S2a, S2b, LOFC)
│   ├── preds/                                   # Out-of-fold prediction files
│   ├── tables/                                  # Metric summaries, bootstrap CIs, and benchmark tables
│   ├── diagnostics/                             # Split validation, audit summaries, and LaBSE embeddings
│   └── s9_real_world/                           # Real-world test predictions, FPRs, and data reports
├── scripts/                                     # Standalone reproducible execution scripts (S0-S9, data builders)
├── supplementary/                               # Supplementary materials (Tables S1 and S2 in DOCX format)
│   ├── Table_S1_sources.docx                    # Complete inventory of N = 42 grounding incident sources
│   └── Table_S2_examples.docx                   # Verbatim representative synthetic examples across 20 categories
├── src/                                         # Core library (models, features, data loaders, evaluation)
├── .gitignore                                   # Release exclusions
├── CHECKSUMS.txt                                # SHA-256 verification hashes for all data and prediction files
├── CITATION.cff                                 # Machine-readable citation metadata (CFF 1.2.0)
├── LICENSE                                      # MIT License for codebase
├── LICENSE-DATA                                 # CC BY 4.0 License for dataset and artifacts
├── REFERENCES.md                                # Citations for foundational models and tools
├── requirements.txt                             # Pinned Python package dependencies
└── README.md
```

---

## Dataset Summary

The deduplicated release corpus (`data/processed/dedup_v2.parquet`) contains **13,843 instances** across five language varieties and four communication channels:

| Language Variety | Code | Script | Review Status | Samples | Legit (0) | Fraud (1) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Khasi** | `kha` | Latin | Provisional | 2,200 | 1,189 | 1,011 |
| **Mizo** | `lus` | Latin | Provisional | 3,308 | 2,158 | 1,150 |
| **Meiteilon** | `mni_rom` | Latin / Romanised | Provisional | 2,429 | 1,459 | 970 |
| **Nagamese** | `nag` | Latin / Romanised | Provisional | 3,237 | 2,076 | 1,161 |
| **Nepali** | `ne` | Devanagari | Author-checked* | 2,669 | 1,788 | 881 |
| **Total** | | | | **13,843** | **8,670** | **5,173** |

\* *Author-checked indicates internal inspection by the authors; it is not the same as independent rating, which is awaiting field completion across all varieties (tracked in `results/tables/annotation_scoring_status.json`).*

- **Channel Distribution:** WhatsApp (10,047), SMS (3,207), Call Transcript (336), Social Media Post (253).
- For complete column definitions, label semantics, template families, and potential confounders, see [data/DATASHEET.md](data/DATASHEET.md).

---

## Setup & Installation

### Environment Requirements
- Python 3.11
- NVIDIA GPU with CUDA 12.8 support (developed and verified on an RTX 5090)

### Quick Start

```bash
# Clone the repository
git clone https://github.com/real-horizon02/indic-ne-scam-detection-.git
cd indic-ne-scam-detection-

# Create and activate environment
conda create -n torchgpu python=3.11 -y
conda activate torchgpu

# Install core dependencies
pip install -r requirements.txt
```

---

## Reproduction Pipeline

All experiments can be reproduced sequentially from clean data using the standalone scripts in `scripts/`:

```powershell
# 1. Phase 0: Data audit & semantic similarity indexing
python scripts/phase0_audit.py
python scripts/phase0_labse.py

# 2. Phase 1: Deduplication and grouped partition generation
python scripts/phase1_split.py

# 3. Experiment S0: Cross-template family leakage verification
python scripts/s0_leakage.py

# 4. Experiment S1: Main benchmark (Classical & Deep Learning baselines)
python scripts/s1_benchmark.py --models classical
python scripts/s1_benchmark.py --models transformers

# 5. Experiment S2: Leave-One-Language-Out cross-lingual transfer
python scripts/s2_lolo.py --exp s2a
python scripts/s2_lolo.py --exp s2b

# 6. Experiment S3: Confounder & feature shortcut ablations
python scripts/s3_ablation.py

# 7. Experiment S4: Hard negative / legit discrimination
python scripts/s4_hard_legit.py

# 8. Experiment S5: Few-shot sample efficiency & learning curves
python scripts/s5_learning_curve.py

# 9. Experiment S6: Pairwise language similarity analysis
python scripts/s6_similarity.py

# 10. Experiment S7: Error typology and qualitative misclassifications
python scripts/s7_errors.py

# 11. Experiment S8: Computational efficiency & inference throughput
python scripts/s8_efficiency.py

# 12. Experiment S9: Real-world out-of-domain false-alarm audit & quoted incident cases
# (Sampling was conducted using scripts/s9_build_real_legit.py; evaluation uses processed data)
python scripts/s9_prepare_real.py
python scripts/s9_real_world.py
python scripts/generate_s9_figures.py

# 13. Generate all publication figures and summary tables
python scripts/generate_fig1_design.py
python scripts/generate_figures.py
python scripts/generate_paper_outputs.py

# 14. Generate supplementary materials (DOCX tables)
python scripts/make_supplementary.py
```

---

## Real-World Out-of-Domain Testing (Experiment S9)

To assess model vulnerability to false alarms in practical deployments, Experiment S9 evaluates models trained on synthetic data against **2,500 real out-of-domain legitimate sentences** (500 per language across 395 document clusters from regional news and community corpora) and **19 quoted incident cases** from press reports:

- **High Specificity Models:** The Character-level CNN (`Char-CNN`) and Regularised Linear Model (`TF-IDF + LR`) generalize robustly to real-world legitimate text, achieving low pooled false-positive rates of **1.66% $\pm$ 1.17%** (95% cluster CI: [1.24%, 2.14%]) and **1.67% $\pm$ 1.43%** (95% cluster CI: [1.19%, 2.20%]) at the fixed 0.5 decision threshold.
- **Shortcut Failure:** Surface formatting models (`Format-XGB`) collapse on real text (FPR **38.75% $\pm$ 21.35%**), demonstrating that real-world sentences are substantially longer (median 80–143 chars vs. 32–49 in synthetic chat) and carry normal punctuation that shallow models confuse with scam formatting.
- **Quoted Incident Case Study:** Of 4 fraud passages quoted as messages or examples (`REAL_NE_001`–`003`, `005`), flagged: CNN 1, LR 3, Format-XGB 2, TF-IDF XGB 2. Of 5 partial or generic fraud passages (`004`, `006`–`009`): CNN 2, LR 2, Format-XGB 1, TF-IDF XGB 0. Of 10 advisories (`010`–`019`): CNN 0, LR 1, Format-XGB 9, TF-IDF XGB 7. The sample set is too small to estimate recall, and models cannot be claimed to reliably detect real scams or preserve advisories across all architectures.

### Real-World Data Sampling Script (`scripts/s9_build_real_legit.py`)

The 2,500 real legitimate sentences evaluated in Experiment S9 were sampled using `scripts/s9_build_real_legit.py` with the command:

```bash
python scripts/s9_build_real_legit.py --per-language 500 --seed 42 --out data/real_world/legit_test.csv
```

- **Data Sources:**
  - **Nagamese:** *Nagamese Khobor* (`https://nagamesekhobor.com`, regional news)
  - **Khasi:** *Mawphor* (`https://mawphor.com`, regional news)
  - **Nepali:** *Online Khabar* (`https://www.onlinekhabar.com`, regional news)
  - **Mizo:** *MWirelabs/mizo-language-corpus-4M* (Hugging Face, CC BY 4.0)
  - **Romanised Meiteilon:** *MWirelabs/meitei-monolingual-corpus* (Hugging Face, CC BY-SA 4.0; romanised from Bengali script via rule-based transliteration)
- **Provenance & Sampling Caveats:**
  - **Dynamic Web Corpora:** News sites change continuously over time; a rerun of this script may not return the exact same 2,500 sentences harvested for this benchmark.
  - **Meiteilon Romanisation:** The rule-based Bengali-to-Latin transliteration is an algorithmic approximation and has not yet been verified by a native Meiteilon speaker.
  - **Quoted Incident Passages:** The 19 press-quoted incident passages (`quoted_cases.csv`) are copyright-protected, are not redistributed with this repository, and `s9_build_real_legit.py` does not harvest or rebuild them (they were curated separately for qualitative exploratory case analysis).

---

## Paper Results Protocol vs. Supplementary Analyses

- **Reported Paper Results (`results/original_protocol/`):** The empirical results reported in the research paper (including Table 3 benchmark figures: Char-CNN Macro-F1 0.898, Format-XGB 0.893, LR 0.841, TF-IDF XGB 0.676; and S4 police advisory false alarms: CNN 314, LR 852, Format-XGB 1,788, TF-IDF XGB 5,148 of 8,829) follow the original experimental protocol: **5 grouped folds $\times$ 3 repeats $\times$ 3 seeds (45 runs per model)**. All corresponding metrics, summary tables, LaTeX tables, and out-of-fold prediction CSVs are preserved under `results/original_protocol/`.
- **Supplementary Analysis (`results/tables/s1_v2_*`):** Files marked `_v2` (e.g. `s1_v2_all_runs.csv`, `s1_v2_summary.csv`, evaluating 50 folds) represent an extended exploratory sensitivity analysis across finer-grained partitionings, and are **not reported in the published paper**.

---

## Evaluation Integrity Protocols

The benchmarking pipelines adhere to non-negotiable scientific integrity protocols:
1. **Fixed Decision Threshold:** All classification metrics (Macro F1, Precision, Recall, Accuracy, False Positive Rate) are evaluated at a fixed default threshold of 0.5 without post-hoc tuning.
2. **Strict Validation-Only Selection:** Model selection and hyperparameter tuning are conducted strictly on internal validation splits within training folds; test folds and out-of-domain sets remain completely unobserved during training.
3. **Leakage Gate:** Split generation enforces union-find disjoint partitioning across template families to prevent synthetic template overlap between train and test sets.
4. **Reproducibility & Variance Reporting:** All stochastic models are evaluated across fixed pre-registered random seeds (42, 43, 44), reporting mean $\pm$ standard deviation and non-parametric bootstrap confidence intervals (1,000 resamples).

---

## Licenses

- **Code:** Licensed under the [MIT License](LICENSE).
- **Dataset, Results, Figures & Documentation:** Licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA).

---

## Citation

If you use this dataset, benchmark suite, or methodology in your research, please cite our release:

```bibtex
@misc{nefs2026scamdetection,
  author    = {Singh, Hariom and Chandel, Kshitij and Devi, Maibam Debina},
  title     = {NEFS: Code and Synthetic Dataset for Scam Detection in Low-Resource Northeast Indian Languages},
  year      = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/real-horizon02/indic-ne-scam-detection-}},
  note      = {Version 1.0.0, Department of Cyber Security and Digital Forensics, National Forensic Sciences University, Tripura Campus, India}
}
```
