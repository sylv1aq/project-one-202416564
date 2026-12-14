from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

_URL = re.compile(r"(https?://|www\.)", re.I)
_REPEAT = re.compile(r"(.)\1{2,}")
_SENT = re.compile(r"[.!?]+")
_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")

HAND_NAMES = [
    "log_chars", "log_words", "avg_word_len", "upper_ratio", "digit_ratio",
    "punct_ratio", "n_exclaim", "n_question", "has_url", "unique_word_ratio",
    "longest_repeat", "n_sentences", "non_ascii_ratio", "n_emoji_like",
]


def _hand_one(t: str) -> list[float]:
    n = max(len(t), 1)
    words = t.split()
    nw = max(len(words), 1)
    letters = [c for c in t if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(len(letters), 1)
    digit = sum(c.isdigit() for c in t) / n
    punct = sum(c in _PUNCT for c in t) / n
    reps = [len(m.group(0)) for m in _REPEAT.finditer(t)]
    non_ascii = sum(ord(c) > 127 for c in t) / n
    emoji_like = sum(ord(c) > 0xFFFF for c in t)
    return [
        np.log1p(len(t)),
        np.log1p(len(words)),
        sum(len(w) for w in words) / nw,
        upper,
        digit,
        punct,
        t.count("!"),
        t.count("?"),
        float(bool(_URL.search(t))),
        len({w.lower() for w in words}) / nw,
        max(reps) if reps else 1,
        len([s for s in _SENT.split(t) if s.strip()]),
        non_ascii,
        emoji_like,
    ]


def hand_features(texts) -> np.ndarray:
    return np.asarray([_hand_one(str(t)) for t in texts], dtype=np.float32)


class MetaEncoder:

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, df: pd.DataFrame):
        self.numeric_, self.categories_, self.median_ = [], {}, {}
        for c in self.cols:
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().mean() > 0.95:
                self.numeric_.append(c)
                self.median_[c] = float(s.median())
            else:
                self.categories_[c] = sorted(df[c].dropna().astype(str).unique())
        self.names_ = list(self.numeric_) + [f"{c}={v}" for c, vs in self.categories_.items() for v in vs]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for c in self.numeric_:
            parts.append(pd.to_numeric(df[c], errors="coerce").fillna(self.median_[c]).to_numpy(np.float32)[:, None])
        for c, vs in self.categories_.items():
            s = df[c].astype(str)
            parts.append(np.stack([(s == v).to_numpy(np.float32) for v in vs], axis=1))
        if not parts:
            return np.zeros((len(df), 0), np.float32)
        return np.concatenate(parts, axis=1)


class DenseFeatures:

    def __init__(self, svd_dim=256, max_features=50000, seed=42, meta_cols=None, use_hand=True):
        self.svd_dim = svd_dim
        self.max_features = max_features
        self.seed = seed
        self.meta_cols = meta_cols or []
        self.use_hand = use_hand

    def fit(self, df: pd.DataFrame):
        self.vec_ = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2,
            max_features=self.max_features, sublinear_tf=True,
        )
        X = self.vec_.fit_transform(df["text"])
        k = min(self.svd_dim, X.shape[1] - 1)
        self.svd_ = TruncatedSVD(n_components=k, random_state=self.seed).fit(X)
        self.meta_ = MetaEncoder([f"meta_{c}" for c in self.meta_cols]).fit(df) if self.meta_cols else None
        self.explained_ = float(self.svd_.explained_variance_ratio_.sum())
        self.Wt_ = np.ascontiguousarray(self.svd_.components_.T.astype(np.float32))
        self.svd_ = None
        return self

    def _wt(self):
        if getattr(self, "Wt_", None) is None:
            self.Wt_ = np.ascontiguousarray(self.svd_.components_.T.astype(np.float32))
        return self.Wt_

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Xs = self.vec_.transform(df["text"]).astype(np.float32)
        parts = [np.asarray(Xs @ self._wt(), dtype=np.float32)]
        if self.use_hand:
            parts.append(hand_features(df["text"]))
        if self.meta_ is not None:
            parts.append(self.meta_.transform(df))
        return np.concatenate(parts, axis=1)

    @property
    def feature_names(self) -> list[str]:
        names = [f"svd_{i}" for i in range(self._wt().shape[1])]
        if self.use_hand:
            names += HAND_NAMES
        if self.meta_ is not None:
            names += [f"meta:{n}" for n in self.meta_.names_]
        return names


class TfidfFeat:

    def __init__(self, max_features=20000, ngram_max=2):
        self.max_features = max_features
        self.ngram_max = ngram_max

    def fit(self, df: pd.DataFrame):
        self.vec_ = TfidfVectorizer(
            lowercase=True, ngram_range=(1, self.ngram_max), min_df=2,
            max_features=self.max_features, sublinear_tf=True,
        )
        self.vec_.fit(df["text"])
        return self

    def transform(self, df: pd.DataFrame):
        return self.vec_.transform(df["text"])


class TextFrameFeat:

    def __init__(self, meta_cols=None):
        self.meta_cols = meta_cols or []

    def fit(self, df: pd.DataFrame):
        self.meta_ = MetaEncoder([f"meta_{c}" for c in self.meta_cols]).fit(df) if self.meta_cols else None
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = list(HAND_NAMES)
        arr = hand_features(df["text"])
        if self.meta_ is not None:
            arr = np.concatenate([arr, self.meta_.transform(df)], axis=1)
            cols += [f"meta:{n}" for n in self.meta_.names_]
        out = pd.DataFrame(arr, columns=cols, index=df.index)
        out["review_text"] = df["text"].astype("string")
        return out
