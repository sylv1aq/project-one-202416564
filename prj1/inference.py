from __future__ import annotations

import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
OUT_DIR = HERE / "outputs"

_CACHE: dict[str, dict] = {}


def load_bundle(path) -> dict:
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = joblib.load(key)
    return _CACHE[key]


def discover_models(models_dir: Path = MODELS_DIR) -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {}
    if models_dir.exists():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            files = sorted(d.glob("*.joblib"))
            if files:
                found[d.name] = {f.stem.removeprefix("tab_"): f for f in files}
    return found


def _sigmoid(d: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(d, 30.0), -30.0)))


def _blank_frame(text: str, featurizer) -> pd.DataFrame:
    df = pd.DataFrame({"text": [text]})
    meta = getattr(featurizer, "meta_", None)
    if meta is not None:
        for c in meta.cols:
            df[c] = np.nan
    return df


def is_probability(bundle: dict) -> bool:
    model = bundle["model"]
    if "featurizer" in bundle:
        return not getattr(model, "name", "").startswith("LinearSVM")
    return hasattr(model, "predict_proba")


def predict_one(bundle: dict, text: str):
    model = bundle["model"]
    t0 = time.perf_counter()
    if "featurizer" in bundle:
        feat = bundle["featurizer"]
        X = feat.transform(_blank_frame(text, feat))
        s = float(model.scores(X)[0])
        p = s if is_probability(bundle) else _sigmoid(s)
    else:
        X = bundle["vectorizer"].transform([text])
        if hasattr(model, "predict_proba"):
            p = float(model.predict_proba(X)[0, 1])
        else:
            p = _sigmoid(float(model.decision_function(X)[0]))
    latency_ms = (time.perf_counter() - t0) * 1000
    return int(p >= 0.5), p, latency_ms, X


def explain(bundle: dict, X, k: int = 8):
    if "vectorizer" not in bundle:
        return None, None
    model, vec = bundle["model"], bundle["vectorizer"]
    if hasattr(model, "coef_"):
        w = model.coef_[0]
    elif hasattr(model, "feature_log_prob_"):
        w = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        return None, None
    x = X.tocsr()
    if x.nnz == 0:
        return None, None
    names = vec.get_feature_names_out()[x.indices]
    df = pd.DataFrame({"từ / cụm từ": names, "đóng góp": x.data * w[x.indices]})
    df = df.sort_values("đóng góp", ascending=False)
    toward_fake = df[df["đóng góp"] > 0].head(k)
    toward_real = df[df["đóng góp"] < 0].tail(k).iloc[::-1]
    return toward_fake, toward_real
