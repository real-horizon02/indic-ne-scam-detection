"""
src/models_classical.py — Majority-baseline, Format-XGBoost, LR, XGBoost.
Each model class exposes .fit(X_train, y_train, X_val, y_val)
and .predict(X), .predict_proba(X) with standard sklearn signatures.
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from xgboost import XGBClassifier
from src.config import LR_C_GRID, XGB_PARAMS
from src.features import build_tfidf, build_char_tfidf
from src.data import format_features


# ─── Majority baseline ─────────────────────────────────────────────────────────

class MajorityBaseline:
    def __init__(self, seed: int = 42):
        self.clf = DummyClassifier(strategy="most_frequent")

    def fit(self, texts_train, y_train, texts_val=None, y_val=None):
        self.clf.fit(np.zeros((len(texts_train), 1)), y_train)

    def predict(self, texts):
        return self.clf.predict(np.zeros((len(texts), 1)))

    def predict_proba(self, texts):
        p = self.clf.predict_proba(np.zeros((len(texts), 1)))
        return p[:, 1] if p.ndim == 2 else p


def make_majority_baseline():
    return MajorityBaseline()


# ─── LR ────────────────────────────────────────────────────────────────────────

class LRModel:
    """TF-IDF (word 1-2 + char_wb 2-5) + Logistic Regression with C grid-search on val."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.best_C = None
        self.pipeline = None

    def fit(self, texts_train, y_train, texts_val, y_val):
        from sklearn.metrics import f1_score
        best_f1, best_C, best_pipe = -1, None, None
        tfidf = build_tfidf()
        for C in LR_C_GRID:
            pipe = Pipeline([
                ("tfidf", build_tfidf()),
                ("scaler", MaxAbsScaler()),
                ("clf", LogisticRegression(C=C, max_iter=2000, solver="lbfgs",
                                           random_state=self.seed, n_jobs=-1)),
            ])
            pipe.fit(texts_train, y_train)
            val_pred = pipe.predict(texts_val)
            score = f1_score(y_val, val_pred, average="macro", zero_division=0)
            if score > best_f1:
                best_f1, best_C, best_pipe = score, C, pipe
        self.best_C = best_C
        self.pipeline = best_pipe

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(texts)[:, 1]

    def top_features(self, n=20):
        """Return top-n positive and negative feature names × coefficient."""
        tfidf_step = self.pipeline.named_steps["tfidf"]
        clf_step   = self.pipeline.named_steps["clf"]
        feature_names = tfidf_step.get_feature_names_out()
        coefs = clf_step.coef_[0]
        top_pos = np.argsort(coefs)[-n:][::-1]
        top_neg = np.argsort(coefs)[:n]
        pos = [(feature_names[i], coefs[i]) for i in top_pos]
        neg = [(feature_names[i], coefs[i]) for i in top_neg]
        return pos, neg


# ─── Format-only XGBoost ───────────────────────────────────────────────────────

class FormatXGB:
    """XGBoost on format-only features (no text content)."""

    def __init__(self, seed: int = 42):
        params = dict(XGB_PARAMS)
        params["random_state"] = seed
        params["seed"] = seed
        self.clf = XGBClassifier(**params)

    def fit(self, texts_train, y_train, texts_val=None, y_val=None):
        Xtr = format_features(texts_train)
        eval_set = [(format_features(texts_val), y_val)] if texts_val is not None else None
        self.clf.fit(Xtr, y_train,
                     eval_set=eval_set,
                     verbose=False)
    def predict(self, texts):
        return self.clf.predict(format_features(texts))

    def predict_proba(self, texts):
        return self.clf.predict_proba(format_features(texts))[:, 1]


# ─── TF-IDF XGBoost ────────────────────────────────────────────────────────────

class TfidfXGB:
    """TF-IDF (word 1-2 + char_wb 2-5) + XGBoost."""

    def __init__(self, seed: int = 42):
        params = dict(XGB_PARAMS)
        params["random_state"] = seed
        params["seed"] = seed
        self.tfidf = build_tfidf()
        self.clf = XGBClassifier(**params)

    def fit(self, texts_train, y_train, texts_val=None, y_val=None):
        from scipy.sparse import issparse
        Xtr = self.tfidf.fit_transform(texts_train)
        eval_set = None
        if texts_val is not None:
            Xv = self.tfidf.transform(texts_val)
            eval_set = [(Xv, y_val)]
        self.clf.fit(Xtr, y_train, eval_set=eval_set, verbose=False)

    def predict(self, texts):
        X = self.tfidf.transform(texts)
        return self.clf.predict(X)

    def predict_proba(self, texts):
        X = self.tfidf.transform(texts)
        return self.clf.predict_proba(X)[:, 1]

