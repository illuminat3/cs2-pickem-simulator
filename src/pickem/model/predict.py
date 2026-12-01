"""Build the simulator's probability tensor P[member, i, j, format] for a stage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pickem.data import db
from pickem.features.state import FEATURES, State, Store, matchup_features, team_profile
from pickem.model.series import preferences, sample_vetoes
from pickem.model.train import Ensemble

FORMATS = (1, 3, 5)


def _bo_prob_vec(pm: np.ndarray) -> np.ndarray:
    """pm: (..., S, bo) map win probs -> (..., S) P(win majority)."""
    bo = pm.shape[-1]
    dist = np.zeros(pm.shape[:-1] + (bo + 1,))
    dist[..., 0] = 1.0
    for k in range(bo):
        p = pm[..., k][..., None]
        new = dist * (1 - p)
        new[..., 1:] += dist[..., :-1] * p
        dist = new
    return dist[..., bo // 2 + 1:].sum(axis=-1)


@dataclass
class StageMatrix:
    teams: list[str]  # team keys, seed order
    pool: list[str]
    P: np.ndarray  # (members, n, n, 3)
    p_map: np.ndarray  # (n, n, len(pool)) mean P(i beats j on map)
    features: np.ndarray  # (n, n, len(pool), F) for explanation

    def mean(self) -> np.ndarray:
        return self.P.mean(axis=0)


def stage_matrix(
    store: Store, state: State, ens: Ensemble, teams: list[str], lineups: dict[str, list[str]],
    pool: list[str], big_event: bool, nudges: dict[str, float] | None = None,
    n_veto: int = 64, seed: int = 0,
) -> StageMatrix:
    n = len(teams)
    pool = [db.norm(m) for m in pool]
    K = len(pool)
    nudges = nudges or {}
    profiles = {}
    for a in teams:
        for b in teams:
            if a != b:
                profiles[(a, b)] = team_profile(state, a, lineups.get(a, []), b)
    feats = np.zeros((n, n, K, len(FEATURES)))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    X = []
    for i, j in pairs:
        for k, m in enumerate(pool):
            x = matchup_features(state, teams[i], teams[j], m, [], [], big_event, profiles)
            feats[i, j, k] = x
            feats[j, i, k] = -x
            X.append(x)
    X = np.array(X)
    z = ens.logits(X)  # (M, pairs*K)
    nud = np.array([nudges.get(teams[i], 0.0) - nudges.get(teams[j], 0.0)
                    for i, j in pairs for _ in pool])
    pm = 1 / (1 + np.exp(-(z + nud[None, :])))
    M = pm.shape[0]
    pm = pm.reshape(M, len(pairs), K)
    rng = np.random.default_rng(seed)
    prefs = {t: preferences(state, store, t, pool, state.as_of) for t in teams}
    P = np.zeros((M, n, n, 3))
    p_map = np.zeros((n, n, K))
    for pi_, (i, j) in enumerate(pairs):
        p_map[i, j] = pm[:, pi_].mean(axis=0)
        p_map[j, i] = 1 - p_map[i, j]
        for f, bo in enumerate(FORMATS):
            v = sample_vetoes(pool, prefs[teams[i]], prefs[teams[j]], bo, n_veto, rng)
            maps_p = pm[:, pi_][:, v]  # (M, S, bo)
            sp = _bo_prob_vec(maps_p).mean(axis=1)  # (M,)
            P[:, i, j, f] = sp
            P[:, j, i, f] = 1 - sp
    return StageMatrix(teams, pool, P, p_map, feats)
