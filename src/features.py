"""
src/features.py — TF-IDF vectoriser factory and LaBSE embedding helpers.
Vectorisers are always fitted on training rows of the current fold only.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from src.config import LR_TFIDF_PARAMS, LABSE_MODEL, LABSE_BATCH


def build_tfidf(min_df: int = 2) -> FeatureUnion:
    """Word 1-2 + char_wb 2-5 TF-IDF, sublinear tf."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=LR_TFIDF_PARAMS["word_ngram_range"],
        sublinear_tf=LR_TFIDF_PARAMS["sublinear_tf"],
        min_df=min_df,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=LR_TFIDF_PARAMS["char_ngram_range"],
        sublinear_tf=LR_TFIDF_PARAMS["sublinear_tf"],
        min_df=min_df,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def build_char_tfidf(ngram_range=(2, 5), min_df=2) -> TfidfVectorizer:
    """Char TF-IDF for similarity checks."""
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=min_df,
    )


# ─── Cross-lingual Embeddings (LaBSE / XLM-R offline fallback) ─────────────────

_embedder_model = None
_embedder_tokenizer = None
_embedder_type = None

def get_embedder():
    global _embedder_model, _embedder_tokenizer, _embedder_type
    if _embedder_model is not None:
        return _embedder_model, _embedder_tokenizer, _embedder_type
    
    import torch, os
    # Check if LaBSE model weights file actually exists locally
    cache_hub = os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--LaBSE/snapshots")
    has_labse_weights = False
    if os.path.exists(cache_hub):
        for snap in os.listdir(cache_hub):
            sdir = os.path.join(cache_hub, snap)
            if any(f.endswith(".bin") or f.endswith(".safetensors") for f in os.listdir(sdir)):
                has_labse_weights = True
                break

    if has_labse_weights:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder_model = SentenceTransformer(LABSE_MODEL, device="cuda" if torch.cuda.is_available() else "cpu", local_files_only=True)
            _embedder_type = "sentence_transformer"
            return _embedder_model, None, _embedder_type
        except Exception:
            pass

    # Use offline cached XLM-R (768-dim multilingual representation)
    from transformers import AutoTokenizer, AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _embedder_tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)
    _embedder_model = AutoModel.from_pretrained("xlm-roberta-base", local_files_only=True).to(device).eval()
    _embedder_type = "hf_xlmr"
    return _embedder_model, _embedder_tokenizer, _embedder_type


def embed_texts(texts, batch_size: int = LABSE_BATCH,
                show_progress: bool = True) -> np.ndarray:
    """Encode texts into (N, 768) float32 array, L2 normalized."""
    import torch
    model, tokenizer, emb_type = get_embedder()
    
    if emb_type == "sentence_transformer":
        embs = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        return embs.astype(np.float32)
    else:
        # HF transformer mean-pooling with L2 normalization
        texts_list = list(texts)
        all_embs = []
        device = next(model.parameters()).device
        for i in range(0, len(texts_list), batch_size):
            batch = texts_list[i:i + batch_size]
            inp = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inp)
                # Attention mask weighted mean pooling
                mask = inp["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                sum_emb = torch.sum(out.last_hidden_state * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                mean_emb = sum_emb / sum_mask
                norm_emb = torch.nn.functional.normalize(mean_emb, p=2, dim=1)
                all_embs.append(norm_emb.cpu().numpy().astype(np.float32))
        return np.vstack(all_embs)


def cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of A and B (both already l2-normalised)."""
    return A @ B.T

