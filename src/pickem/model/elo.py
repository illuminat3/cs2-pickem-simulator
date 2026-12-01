"""Plain team-level Elo, updated map by map. Only a yardstick for the backtest."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Elo:
    r: dict[str, float]

    def p(self, a: str, b: str) -> float:
        d = self.r.get(a, 1500.0) - self.r.get(b, 1500.0)
        return float(1 / (1 + 10 ** (-d / 400)))


def elo_ratings(store, before_day: int, k: float = 24.0) -> Elo:
    m = store.maps[store.maps["day"] < before_day].sort_values("day")
    r: dict[str, float] = {}
    for a, b, w in zip(m["team_a"].values, m["team_b"].values, m["win_a"].values):
        ra, rb = r.get(a, 1500.0), r.get(b, 1500.0)
        e = 1 / (1 + 10 ** ((rb - ra) / 400))
        delta = k * (float(w) - e)
        r[a] = ra + delta
        r[b] = rb - delta
    return Elo(r)

