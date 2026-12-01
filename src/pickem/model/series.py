"""From map probabilities to series probabilities via simulated vetoes (Step 4).

Veto order (team A = higher seed):
- Bo1: A ban, B ban, A ban, B ban, A ban, B ban -> remaining map
- Bo3: A ban, B ban, A pick, B pick, A ban, B ban -> decider
- Bo5: A ban, B ban, A pick, B pick, A pick, B pick -> decider

Each team's pick/ban preference comes from its 90-day ``team_map_stats`` (HLTV AI)
when available, otherwise from its map strengths (pick strong maps, ban weak ones).
"""

from __future__ import annotations

import numpy as np

from pickem.data import db

VETO = {
    1: ["ban_a", "ban_b", "ban_a", "ban_b", "ban_a", "ban_b"],
    3: ["ban_a", "ban_b", "pick_a", "pick_b", "ban_a", "ban_b"],
    5: ["ban_a", "ban_b", "pick_a", "pick_b", "pick_a", "pick_b"],
}


def best_of_prob(p_maps: np.ndarray) -> float:
    """P(win a majority) given per-map win probabilities, in play order (any length)."""
    n = len(p_maps)
    dist = np.zeros(n + 1)
    dist[0] = 1.0
    for p in p_maps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
    return float(dist[n // 2 + 1:].sum())


def preferences(state, store, team: str, pool: list[str], day: int, beta: float = 2.0):
    """(pick_weights, ban_weights) over ``pool`` for one team."""
    tms = store.tms
    if tms is not None and not tms.empty:
        rows = tms[(tms["team"] == team)
                   & (store._day(tms["window_end"]) <= day)]
        if not rows.empty:
            last = rows[rows["window_end"] == rows["window_end"].max()].set_index("map")
            mt = float(last["matches"].max() or 0)
            pick = np.array([(last["picked"].get(db.norm(m), 0) + 0.5) / (mt + 3.5)
                             for m in pool])
            ban = np.array([(last["banned"].get(db.norm(m), 0) + 0.5) / (mt + 3.5)
                            for m in pool])
            return pick, ban
    dev = np.array([state.d.get((team, m), 0.0) for m in pool])
    dev = dev - dev.mean()
    return np.exp(beta * dev), np.exp(-beta * dev)


def sample_vetoes(pool: list[str], pref_a, pref_b, bo: int, n: int, rng) -> np.ndarray:
    """(n, bo) array of indices into ``pool`` giving the maps played in order."""
    k = len(pool)
    out = np.empty((n, bo), np.int64)
    for s in range(n):
        left = list(range(k))
        picks = []
        for step in VETO[bo]:
            kind, side = step.split("_")
            pk, bn = pref_a if side == "a" else pref_b
            w = np.array([pk[i] if kind == "pick" else bn[i] for i in left], dtype=float)
            w = w / w.sum()
            j = left[int(rng.choice(len(left), p=w))]
            left.remove(j)
            if kind == "pick":
                picks.append(j)
        picks.append(left[int(rng.integers(len(left)))] if len(left) > 1 else left[0])
        out[s] = picks[:bo]
    return out


def series_probs(p_map: np.ndarray, vetoes: dict[int, np.ndarray]) -> dict[int, float]:
    """p_map: P(A wins) per pool map. Returns {best_of: P(A wins series)} averaged over
    sampled vetoes."""
    out = {}
    for bo, v in vetoes.items():
        out[bo] = float(np.mean([best_of_prob(p_map[row]) for row in v]))
    return out
