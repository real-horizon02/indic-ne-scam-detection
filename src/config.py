"""
src/config.py — Central configuration for the 5-language scam-detection study.
All hyperparameters are set here; nothing is tuned post-hoc.
"""

import os

# ─── Reproducibility ───────────────────────────────────────────────────────────
SEEDS = [42, 43, 44]
PYTHON_HASH_SEED = "0"          # set via env before import
TORCH_DETERMINISTIC = True

# ─── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW      = os.path.join(ROOT, "data", "NE_FraudText_v2_5langs_with_sources.csv")
DATA_PROC     = os.path.join(ROOT, "data", "processed")
RESULTS_DIR   = os.path.join(ROOT, "results")
PREDS_DIR     = os.path.join(RESULTS_DIR, "preds")
TABLES_DIR    = os.path.join(RESULTS_DIR, "tables")
DIAG_DIR      = os.path.join(RESULTS_DIR, "diagnostics")
FIGURES_DIR   = os.path.join(ROOT, "figures")
FIGDATA_DIR   = os.path.join(FIGURES_DIR, "data")
MODELS_DIR    = os.path.join(ROOT, "models")
LOG_FILE      = os.path.join(RESULTS_DIR, "run_log.md")

# ─── Data ──────────────────────────────────────────────────────────────────────
TEXT_COL      = "text_normalized"    # primary input (except ablation S3c)
TEXT_RAW_COL  = "text"               # S3c ablation only
LABEL_COL     = "label_binary"
LANGUAGES     = ["kha", "lus", "mni_rom", "nag", "ne"]
LEGIT_HARD    = ["police_advisory", "personal_money_legit", "bank_alert"]
LEGIT_SOFT    = ["personal_chat"]

# ─── Dedup / Split ─────────────────────────────────────────────────────────────
N_FOLDS       = 5
N_REPEATS     = 3
VAL_FRAC      = 0.15               # within-train holdout for model selection
TFIDF_SIM_THRESHOLD   = 0.85      # char TF-IDF cosine leakage gate
LABSE_SIM_THRESHOLD   = 0.90      # cross-lang LaBSE leakage gate
LABSE_FAMILY_THRESHOLD= 0.80      # legit family merging

# ─── LR ────────────────────────────────────────────────────────────────────────
LR_C_GRID     = [0.1, 1.0, 10.0]
LR_TFIDF_PARAMS = dict(
    word_ngram_range=(1, 2),
    char_ngram_range=(2, 5),
    sublinear_tf=True,
    min_df=2,
)

# ─── XGBoost ───────────────────────────────────────────────────────────────────
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    device="cuda",
    eval_metric="logloss",
)

# ─── Char-CNN ──────────────────────────────────────────────────────────────────
CNN_CHAR_EMB_DIM  = 64
CNN_CHANNELS      = 256
CNN_KERNELS       = [3, 4, 5]
CNN_MAX_CHARS     = 256
CNN_BATCH         = 256
CNN_EPOCHS        = 15
CNN_LR            = 1e-3

# ─── Transformers ──────────────────────────────────────────────────────────────
TRANSFORMER_MODELS = {
    "muril":      "google/muril-base-cased",
    "indicbert":  "ai4bharat/IndicBERTv2-MLM-only",
    "xlmr":       "xlm-roberta-base",
}
TRANS_MAX_LEN     = 128
TRANS_BATCH       = 32
TRANS_LR          = 2e-5
TRANS_WARMUP_FRAC = 0.06
TRANS_WD          = 0.01
TRANS_GRAD_CLIP   = 1.0
TRANS_EPOCHS      = 5
TRANS_BF16        = True           # RTX 5090 supports bf16

# ─── LaBSE ─────────────────────────────────────────────────────────────────────
LABSE_MODEL       = "sentence-transformers/LaBSE"
LABSE_BATCH       = 256

# ─── Format-only features ──────────────────────────────────────────────────────
PLACEHOLDERS = ["<URL>", "<PHONE>", "<UPI_ID>", "<AMOUNT>", "<OTP>", "<ACCT>", "<AADHAAR>"]

# ─── Learning curve ────────────────────────────────────────────────────────────
LC_FRACS      = [0.10, 0.25, 0.50, 0.75, 1.00]
LC_SEEDS      = SEEDS

# ─── Figure style ──────────────────────────────────────────────────────────────
DPI           = 300
PALETTE       = "colorblind"       # seaborn colour-blind-safe palette
FIG_EXT       = ["png", "pdf"]

