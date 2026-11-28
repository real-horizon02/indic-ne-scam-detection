#!/usr/bin/env python
"""
Reviewer Point 2, Part F:
Automated descriptive diagnostics across the 5 languages:
  1. Script ratio (Latin, Devanagari, digits, punctuation, other)
  2. English-token share (loanword / code-mixing estimation)
  3. Lexical diversity (TTR, Root TTR, Hapax ratio)
  4. Duplicate rates (exact verbatim duplicate rate, normalized template duplicate rate)

MANDATORY LABEL:
  Clearly labelled: "Descriptive, not linguistic validation".

Outputs:
  results/tables/descriptive_diagnostics_per_language.csv
  results/tables/descriptive_diagnostics_per_language.tex
"""
import os, sys, re, unicodedata
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import TABLES_DIR

DATA_PATH = os.path.join(ROOT, "data", "NE_FraudText_v2_5langs_with_sources.csv")
os.makedirs(TABLES_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

LANG_MAP = {
    "kha": "Khasi",
    "lus": "Mizo",
    "mni_rom": "Meiteilon (Romanised)",
    "nag": "Nagamese",
    "ne": "Nepali",
}

# Common English vocabulary wordlist for SMS/banking context
COMMON_ENGLISH_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up",
    "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time",
    "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think",
    "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
    "new", "want", "because", "any", "these", "give", "day", "most", "us", "bank", "account", "otp",
    "call", "dear", "customer", "urgent", "update", "verify", "link", "click", "pan", "kyc", "card",
    "credit", "debit", "loan", "approved", "rs", "inr", "free", "gift", "winner", "congratulations",
    "offer", "limited", "police", "cyber", "crime", "advisory", "share", "number", "pin", "password",
    "blocked", "suspended", "service", "immediate", "immediately", "send", "receive", "payment",
    "bill", "electricity", "power", "officer", "helpdesk", "support", "online", "trading", "invest",
    "profit", "daily", "guaranteed", "job", "work", "part", "salary", "bonus", "hostel", "fee", "receipt",
    "mom", "dad", "friend", "money", "transfer", "wrong", "refund", "sim", "upgrade", "4g", "5g", "aadhaar",
    "customs", "parcel", "delivery", "arrest", "court", "cbi", "rbi", "sbi", "hdfc", "icici", "pnb"
}

def analyze_script(text: str) -> dict:
    total_chars = len(text)
    if total_chars == 0:
        return {"latin": 0.0, "devanagari": 0.0, "digits": 0.0, "punct": 0.0, "other": 0.0}
    
    latin = 0
    deva = 0
    digits = 0
    punct = 0
    other = 0
    
    for ch in text:
        if ch.isspace():
            continue
        code = ord(ch)
        cat = unicodedata.category(ch)
        if (65 <= code <= 90) or (97 <= code <= 122) or (0x00C0 <= code <= 0x024F):
            latin += 1
        elif 0x0900 <= code <= 0x097F:
            deva += 1
        elif ch.isdigit() or (0x0966 <= code <= 0x096F):
            digits += 1
        elif cat.startswith("P") or cat.startswith("S"):
            punct += 1
        else:
            other += 1
            
    non_space = latin + deva + digits + punct + other
    if non_space == 0:
        return {"latin": 0.0, "devanagari": 0.0, "digits": 0.0, "punct": 0.0, "other": 0.0}
    return {
        "latin": latin / non_space,
        "devanagari": deva / non_space,
        "digits": digits / non_space,
        "punct": punct / non_space,
        "other": other / non_space,
    }


def tokenize(text: str):
    # Split on whitespace and punctuation, lowercased
    tokens = re.findall(r"\b\w+\b", text.lower())
    return tokens


rows = []
for code, name in LANG_MAP.items():
    sub = df[df["language_code"] == code]
    n_messages = len(sub)
    
    # Script analysis pooled across all text in language
    all_text = " ".join(sub["text"].astype(str))
    script_shares = analyze_script(all_text)
    
    # Tokenization & English share
    all_tokens = []
    for t in sub["text"]:
        all_tokens.extend(tokenize(str(t)))
        
    n_tokens = len(all_tokens)
    vocab = set(all_tokens)
    v_size = len(vocab)
    
    # English token share
    eng_tokens = [tok for tok in all_tokens if tok in COMMON_ENGLISH_WORDS]
    eng_token_share = len(eng_tokens) / n_tokens if n_tokens > 0 else 0.0
    
    # Lexical Diversity
    ttr = v_size / n_tokens if n_tokens > 0 else 0.0
    root_ttr = v_size / np.sqrt(n_tokens) if n_tokens > 0 else 0.0
    
    # Hapax Legomena
    token_series = pd.Series(all_tokens)
    val_counts = token_series.value_counts()
    hapax_count = (val_counts == 1).sum()
    hapax_ratio = hapax_count / v_size if v_size > 0 else 0.0
    
    # Duplicate rates
    exact_dups = n_messages - sub["text"].nunique()
    exact_dup_rate = exact_dups / n_messages
    
    norm_dups = n_messages - sub["text_normalized"].nunique()
    norm_dup_rate = norm_dups / n_messages
    
    rows.append({
        "language_code": code,
        "language_name": name,
        "total_messages": n_messages,
        "total_tokens": n_tokens,
        "vocab_size": v_size,
        "latin_script_pct": round(script_shares["latin"] * 100, 1),
        "devanagari_script_pct": round(script_shares["devanagari"] * 100, 1),
        "digit_share_pct": round(script_shares["digits"] * 100, 1),
        "punct_share_pct": round(script_shares["punct"] * 100, 1),
        "english_token_pct": round(eng_token_share * 100, 1),
        "ttr": round(ttr, 4),
        "root_ttr": round(root_ttr, 2),
        "hapax_vocab_pct": round(hapax_ratio * 100, 1),
        "exact_dup_pct": round(exact_dup_rate * 100, 2),
        "norm_template_dup_pct": round(norm_dup_rate * 100, 2),
        "validation_disclaimer": "Descriptive surface statistic only; does not substitute for native review.",
    })

diag_df = pd.DataFrame(rows)
out_csv = os.path.join(TABLES_DIR, "descriptive_diagnostics_per_language.csv")
diag_df.to_csv(out_csv, index=False)
print(f"Saved {out_csv}")

# LaTeX table formatting
cols_for_tex = [
    "language_name", "latin_script_pct", "devanagari_script_pct",
    "english_token_pct", "vocab_size", "ttr", "root_ttr", "exact_dup_pct", "norm_template_dup_pct"
]
tex_df = diag_df[cols_for_tex].rename(columns={
    "language_name": "Language",
    "latin_script_pct": "Latin (\\%)",
    "devanagari_script_pct": "Devanagari (\\%)",
    "english_token_pct": "English Tokens (\\%)",
    "vocab_size": "Vocab Size",
    "ttr": "TTR",
    "root_ttr": "Root TTR",
    "exact_dup_pct": "Exact Dup (\\%)",
    "norm_template_dup_pct": "Norm Dup (\\%)",
})

caption = (
    "Automated descriptive surface diagnostics across the five target languages (Reviewer Point 2, Part F). "
    "\\textbf{IMPORTANT DISCLAIMER: These automated surface statistics are purely descriptive and do NOT substitute for native-speaker linguistic validation.} "
    "English Token share estimates loanword frequency against a bilingual domain lexicon. "
    "TTR = Type-Token Ratio; Root TTR = $V / \\sqrt{N}$."
)

tex_str = tex_df.to_latex(
    index=False,
    caption=caption,
    label="tab:descriptive_diagnostics",
    escape=False,
)
out_tex = os.path.join(TABLES_DIR, "descriptive_diagnostics_per_language.tex")
with open(out_tex, "w", encoding="utf-8") as f:
    f.write(tex_str)
print(f"Saved {out_tex}")

print("\n" + "=" * 70)
print("AUTOMATED DESCRIPTIVE DIAGNOSTICS (NOT LINGUISTIC VALIDATION):")
print(diag_df[["language_code", "latin_script_pct", "devanagari_script_pct", "english_token_pct", "ttr", "root_ttr", "exact_dup_pct", "norm_template_dup_pct"]].to_string(index=False))
print("=" * 70)

