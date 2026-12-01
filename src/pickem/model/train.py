"""Map-level match model (Step 4).

Primary: regularised logistic regression on the rating-component features, no
intercept (features are A - B differences, so P(A beats B) = 1 - P(B beats A)).
Challenger: LightGBM on the same features, symmetrised by averaging both orientations.

An ensemble of models trained on event-level bootstrap samples carries model
uncertainty into the simulation. A temperature (one scalar) is fitted on the most
recent slice of training data for calibration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from pickem.features.state import FEATURES


@dataclass(frozen=True)
class ModelParams:
    kind: str = "logreg"  # logreg | lgbm
    C: float = 1.0
    train_half_life_days: float = 365.0  # sample weight decay by match age
    n_ensemble: int = 10
    calib_frac: float = 0.15
    lgbm_leaves: int = 8
    lgbm_trees: int = 300
    lgbm_lr: float = 0.03

    def key(self) -> tuple:
        return tuple(asdict(self).values())


def _sym(X: np.ndarray, y: np.ndarray, w: np.ndarray):
    return np.vstack([X, -X]), np.concatenate([y, 1 - y]), np.concatenate([w, w])


class _Member:
    def __init__(self, mp: ModelParams, seed: int):
        self.mp = mp
        self.seed = seed
        self.scale = None
        self.model = None

    def fit(self, X, y, w):
        self.scale = X.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.0
        Xs, ys, ws = _sym(X / self.scale, y, w)
        if self.mp.kind == "logreg":
            self.model = LogisticRegression(C=self.mp.C, fit_intercept=False, max_iter=2000)
        else:
            from lightgbm import LGBMClassifier

            self.model = LGBMClassifier(
                n_estimators=self.mp.lgbm_trees, num_leaves=self.mp.lgbm_leaves,
                learning_rate=self.mp.lgbm_lr, min_child_samples=40, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=self.seed, verbose=-1)
        self.model.fit(Xs, ys, sample_weight=ws)
        return self

    def logit(self, X) -> np.ndarray:
        Xs = X / self.scale
        if self.mp.kind == "logreg":
            return Xs @ self.model.coef_.ravel()
        # symmetrise: average logit of (A,B) and minus logit of (B,A)
        pa = np.clip(self.model.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
        pb = np.clip(self.model.predict_proba(-Xs)[:, 1], 1e-6, 1 - 1e-6)
        return 0.5 * (np.log(pa / (1 - pa)) - np.log(pb / (1 - pb)))


@dataclass
class Ensemble:
    members: list[_Member]
    temperature: float
    params: ModelParams

    def logits(self, X: np.ndarray) -> np.ndarray:
        """(n_members, n_rows) calibrated logits of P(A wins the map)."""
        return np.stack([m.logit(X) for m in self.members]) / self.temperature

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Mean probability over members."""
        return (1 / (1 + np.exp(-self.logits(X)))).mean(axis=0)

    def coefficients(self) -> pd.Series | None:
        if self.params.kind != "logreg":
            return None
        c = np.mean([m.model.coef_.ravel() / m.scale for m in self.members], axis=0)
        return pd.Series(c, index=FEATURES)


def _weights(day: np.ndarray, hl: float) -> np.ndarray:
    return 0.5 ** ((day.max() - day) / hl)


def fit_ensemble(rows: pd.DataFrame, mp: ModelParams = ModelParams(), seed: int = 0
                 ) -> Ensemble:
    rows = rows.sort_values("day")
    X = rows[FEATURES].values.astype(float)
    y = rows["win_a"].values.astype(float)
    day = rows["day"].values
    w = _weights(day, mp.train_half_life_days)
    # temperature on the most recent slice, model fitted on the rest
    cut = int(len(rows) * (1 - mp.calib_frac))
    T = 1.0
    if 200 < cut < len(rows) - 50:
        m = _Member(mp, seed).fit(X[:cut], y[:cut], w[:cut])
        z = m.logit(X[cut:])
        yt = y[cut:]

        def nll(t):
            p = 1 / (1 + np.exp(-z / t))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return -np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))

        T = float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)
    rng = np.random.default_rng(seed)
    events = rows["event_key"].values
    uniq = np.unique(events)
    members = []
    for k in range(mp.n_ensemble):
        if k == 0 or len(uniq) < 5:
            idx = np.arange(len(rows))
        else:  # event-block bootstrap
            pick = rng.choice(uniq, len(uniq), replace=True)
            counts = pd.Series(pick).value_counts()
            rep = pd.Series(events).map(counts).fillna(0).astype(int).values
            idx = np.repeat(np.arange(len(rows)), rep)
        members.append(_Member(mp, seed + k).fit(X[idx], y[idx], w[idx]))
    return Ensemble(members, T, mp)


def log_loss(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.average(ll, weights=w))


def brier(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(np.average((p - y) ** 2, weights=w))
