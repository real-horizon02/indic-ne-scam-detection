"""
src/data.py — Data loading, canonicalisation and format-feature extraction.
"""
import os, re, unicodedata, hashlib
import pandas as pd
import numpy as np
from src.config import (
    DATA_RAW, TEXT_COL, TEXT_RAW_COL, LABEL_COL, PLACEHOLDERS, LANGUAGES
)


def load_raw() -> pd.DataFrame:
    """Load the raw CSV."""
    df = pd.read_csv(DATA_RAW)
    assert df.shape == (23138, 19), f"Unexpected shape {df.shape}"
    return df


# ── Normalization regexes matching project standard ────────────────────────
RE_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9-]+\.(?:com|in|ly|co|net|org|info|xyz|me|io|gl)(?:/\S*)?")
RE_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?(?:0\d{2,4}[\s-]?)?\d[\d\s-]{8,12}\d(?!\d)")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_UPI   = re.compile(r"\b[\w.-]{2,}@[a-zA-Z]{2,}\b")
RE_AMOUNT = re.compile(r"(?i)(?:rs\.?|inr|₹)\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:rupees?|inr|rs\.?|lakh|crore)")
RE_OTP = re.compile(r"(?i)\b\d{4,6}\b(?=.*(?:otp|pin|code|verification))")

def project_normalize(text: str) -> str:
    """Normalize text and insert placeholders according to project standard."""
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFC", text)
    t = RE_EMAIL.sub("<EMAIL>", t)
    t = RE_UPI.sub("<UPI_ID>", t)
    t = RE_URL.sub("<URL>", t)
    t = RE_PHONE.sub(lambda m: "<PHONE>" if len(re.sub(r"\D", "", m.group())) >= 10 else m.group(), t)
    t = RE_AMOUNT.sub("<AMOUNT>", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def canonical(text: str) -> str:
    """NFC, lowercase, whitespace-collapsed."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def add_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Add `canon` column (canonical text_normalized)."""
    df = df.copy()
    df["canon"] = df[TEXT_COL].apply(canonical)
    return df


def text_hash(text: str) -> str:
    """SHA-256 of a canonical string (never Python hash())."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def add_row_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["row_id"] = range(len(df))
    return df


# ─── Format features ───────────────────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "[\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251]+",
    flags=re.UNICODE,
)


def format_features(texts: pd.Series) -> pd.DataFrame:
    """
    Extract format-only features (no lexical content).
    Used by format-only XGBoost and for Phase-0 diagnostics.
    """
    records = []
    for t in texts:
        t = str(t)
        row = {
            "length": len(t),
            "n_tokens": len(t.split()),
            "n_newlines": t.count("\n"),
            "n_exclaim": t.count("!"),
            "n_question": t.count("?"),
            "n_digits": sum(c.isdigit() for c in t),
            "n_upper": sum(c.isupper() for c in t),
            "n_emoji": len(_EMOJI_RE.findall(t)),
            "frac_upper": sum(c.isupper() for c in t) / max(len(t), 1),
            "frac_digits": sum(c.isdigit() for c in t) / max(len(t), 1),
        }
        for ph in PLACEHOLDERS:
            row[f"cnt_{ph.strip('<>')}"] = t.count(ph)
        row["n_placeholders"] = sum(t.count(ph) for ph in PLACEHOLDERS)
        records.append(row)
    idx = texts.index if isinstance(texts, (pd.Series, pd.DataFrame)) else None
    return pd.DataFrame(records, index=idx)


def load_processed(dedup: bool = True) -> pd.DataFrame:
    """Load the deduplicated (or full) processed frame."""
    path = os.path.join(
        os.path.dirname(DATA_RAW), "processed",
        "dedup.parquet" if dedup else "full.parquet"
    )
    return pd.read_parquet(path)

