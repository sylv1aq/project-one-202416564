from __future__ import annotations

import io

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import LinearSVC


def _pos_weight(y, balanced: bool) -> float:
    if not balanced:
        return 1.0
    n_pos = max(int(np.sum(y == 1)), 1)
    return float(np.sum(y == 0)) / n_pos


class _Base:
    name = "base"

    def predict(self, X):
        return (self.scores(X) >= 0.5).astype(int)

    def size_mb(self) -> float:
        buf = io.BytesIO()
        joblib.dump(self, buf)
        return buf.tell() / 1e6


class LinearSVMRef(_Base):

    name = "LinearSVM (TF-IDF)"

    def __init__(self, seed=42, balanced=True, **_):
        self.m = LinearSVC(class_weight="balanced" if balanced else None, dual="auto")

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        self.m.fit(Xtr, ytr)
        return self

    def scores(self, X):
        return self.m.decision_function(X)

    def predict(self, X):
        return self.m.predict(X)


class LogRegDense(_Base):

    name = "LogReg (dense)"

    def __init__(self, seed=42, balanced=True, **_):
        self.m = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced" if balanced else None),
        )

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        self.m.fit(Xtr, ytr)
        return self

    def scores(self, X):
        return self.m.predict_proba(X)[:, 1]


class XGB(_Base):

    name = "XGBoost"

    def __init__(self, seed=42, balanced=True, device="cpu", n_estimators=1000, **_):
        import xgboost as xgb

        self.balanced = balanced
        self.m = xgb.XGBClassifier(
            n_estimators=n_estimators, learning_rate=0.1, max_depth=6,
            subsample=0.8, colsample_bytree=0.5, tree_method="hist", device=device,
            eval_metric="logloss", early_stopping_rounds=30, n_jobs=-1, random_state=seed,
        )

    def fit(self, Xtr, ytr, Xva, yva):
        self.m.set_params(scale_pos_weight=_pos_weight(ytr, self.balanced))
        self.m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        self.best_iteration_ = int(getattr(self.m, "best_iteration", self.m.n_estimators))
        return self

    def scores(self, X):
        return self.m.predict_proba(X)[:, 1]


_QT_BOUND = 1e-7


def _qt_normal_fast(qt, X):
    from scipy.special import ndtri

    X = np.asarray(X)
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float64)
    q, ref = qt.quantiles_, qt.references_
    out = np.empty(X.shape, dtype=X.dtype)
    lo, hi = ndtri(_QT_BOUND - np.spacing(1)), ndtri(1 - (_QT_BOUND - np.spacing(1)))
    for j in range(X.shape[1]):
        c, qj = X[:, j].copy(), q[:, j]
        upper, lower = c + _QT_BOUND > qj[-1], c - _QT_BOUND < qj[0]
        c[:] = 0.5 * (np.interp(c, qj, ref) - np.interp(-c, -qj[::-1], -ref[::-1]))
        c[upper] = 1
        c[lower] = 0
        out[:, j] = np.clip(ndtri(c.astype(np.float64)), lo, hi)
    return out


class TabMClf(_Base):

    name = "TabM"

    def __init__(self, seed=42, balanced=True, device="cpu", epochs=100, patience=10,
                 batch_size=256, lr=2e-3, weight_decay=3e-4, **_):
        self.seed, self.balanced, self.device = seed, balanced, device
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay

    def _prob(self, model, X_t):
        import torch

        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X_t), 4096):
                logits = model(X_t[i:i + 4096].to(self.device))
                out.append(torch.sigmoid(logits).mean(dim=1).squeeze(-1).cpu())
        return torch.cat(out).numpy()

    def fit(self, Xtr, ytr, Xva, yva):
        import tabm
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.qt_ = QuantileTransformer(
            n_quantiles=min(1000, len(Xtr)), output_distribution="normal",
            subsample=10**9, random_state=self.seed,
        )
        Xtr_t = torch.tensor(self.qt_.fit_transform(Xtr), dtype=torch.float32)
        Xva_t = torch.tensor(self.qt_.transform(Xva), dtype=torch.float32)
        ytr_t = torch.tensor(ytr, dtype=torch.float32)
        try:
            Xchk = np.asarray(Xva)[:200]
            self._fast_ok = bool(np.allclose(_qt_normal_fast(self.qt_, Xchk), self.qt_.transform(Xchk),
                                             rtol=0, atol=1e-6))
        except Exception:
            self._fast_ok = False

        model = tabm.TabM.make(n_num_features=Xtr_t.shape[1], d_out=1).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(_pos_weight(ytr, self.balanced), device=self.device)
        )

        best_auc, best_state, bad, n = -1.0, None, 0, len(Xtr_t)
        self.history_ = []
        for epoch in range(self.epochs):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb, yb = Xtr_t[idx].to(self.device), ytr_t[idx].to(self.device)
                logits = model(xb).squeeze(-1)
                loss = loss_fn(logits, yb[:, None].expand_as(logits))
                opt.zero_grad()
                loss.backward()
                opt.step()
            auc = roc_auc_score(yva, self._prob(model, Xva_t))
            self.history_.append(auc)
            if auc > best_auc + 1e-5:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        model.load_state_dict(best_state)
        self.model_ = model.cpu()
        self.device = "cpu"
        self.best_val_auc_ = best_auc
        self.n_epochs_run_ = len(self.history_)
        return self

    def to(self, device):
        self.model_ = self.model_.to(device)
        self.device = device
        return self

    def scores(self, X):
        import torch

        if getattr(self, "_fast_ok", False) and len(X) <= 64:
            Z = _qt_normal_fast(self.qt_, X)
        else:
            Z = self.qt_.transform(X)
        X_t = torch.tensor(Z, dtype=torch.float32)
        return self._prob(self.model_, X_t)


class TabPFNClf(_Base):

    def __init__(self, version="v3.5", seed=42, balanced=True, device="auto",
                 max_train=10000, native_text=False, **_):
        self.version, self.seed, self.balanced, self.device = version, seed, balanced, device
        self.max_train, self.native_text = max_train, native_text
        self.name = f"TabPFN-{version}" + ("-text" if native_text else "")

    def fit(self, Xtr, ytr, Xva=None, yva=None):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        versions = {v.value: v for v in ModelVersion}
        if self.version not in versions:
            raise ValueError(f"Phiên bản '{self.version}' không có. Các phiên bản cài được: {sorted(versions)}")
        kw = dict(device=self.device, random_state=self.seed, balance_probabilities=self.balanced)
        if self.native_text:
            kw["inference_config"] = {"TRANSFORM_TEXT": True}
        self.clf_ = TabPFNClassifier.create_default_for_version(versions[self.version], **kw)

        n = len(ytr)
        self.n_train_used_ = n
        if n > self.max_train:
            rng = np.random.default_rng(self.seed)
            idx = np.concatenate([
                rng.choice(np.where(ytr == c)[0], size=int(round(self.max_train * np.mean(ytr == c))), replace=False)
                for c in (0, 1)
            ])
            Xtr = Xtr.iloc[idx] if hasattr(Xtr, "iloc") else Xtr[idx]
            ytr = ytr[idx]
            self.n_train_used_ = len(idx)
        self.clf_.fit(Xtr, ytr)
        return self

    def scores(self, X):
        out = []
        n = X.shape[0]
        for i in range(0, n, 1000):
            chunk = X.iloc[i:i + 1000] if hasattr(X, "iloc") else X[i:i + 1000]
            out.append(self.clf_.predict_proba(chunk)[:, 1])
        return np.concatenate(out)

    def size_mb(self) -> float:
        return float("nan")
