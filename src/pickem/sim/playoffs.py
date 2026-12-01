"""8-team single-elimination playoffs (QF -> SF -> grand final)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from pickem.config import PlayoffRules
from pickem.sim.swiss import FMT_INDEX


@njit(cache=True)
def simulate_bracket_kernel(P, n_sims, bracket, fmts, seed):
    """bracket: team ids in bracket order (QF1 = [0,1], QF2 = [2,3], ...).

    Returns (matches_won[n_sims, n], slot_winner[n_sims, n-1]); slots are ordered
    QF1..QF4, SF1, SF2, Final.
    """
    np.random.seed(seed)
    n_models = P.shape[0]
    n = bracket.shape[0]
    won = np.zeros((n_sims, n), np.int8)
    slots = np.zeros((n_sims, n - 1), np.int8)
    alive = np.empty(n, np.int64)
    for s in range(n_sims):
        m = np.random.randint(n_models)
        k = n
        for i in range(n):
            alive[i] = bracket[i]
        slot = 0
        rnd = 0
        while k > 1:
            f = fmts[rnd]
            for i in range(k // 2):
                a = alive[2 * i]
                b = alive[2 * i + 1]
                w = a if np.random.random() < P[m, a, b, f] else b
                won[s, w] += 1
                slots[s, slot] = w
                slot += 1
                alive[i] = w
            k //= 2
            rnd += 1
    return won, slots


@dataclass
class PlayoffResult:
    matches_won: np.ndarray  # int8 (n_sims, n): 0 = QF exit ... 3 = champion
    slot_winner: np.ndarray  # int8 (n_sims, 7): QF1..QF4, SF1, SF2, Final

    def p_semi(self) -> np.ndarray:
        return (self.matches_won >= 1).mean(axis=0)

    def p_final(self) -> np.ndarray:
        return (self.matches_won >= 2).mean(axis=0)

    def p_win(self) -> np.ndarray:
        return (self.matches_won >= 3).mean(axis=0)


def simulate_playoffs(
    P: np.ndarray, rules: PlayoffRules, bracket_seeds: list[int], n_sims: int, seed: int = 0
) -> PlayoffResult:
    """``bracket_seeds`` is 1-based seeds in bracket order; P is indexed by seed - 1."""
    P = np.ascontiguousarray(P, dtype=np.float64)
    if P.ndim == 3:
        P = P[None]
    n = P.shape[1]
    if n != rules.n_teams or len(rules.best_of) != int(np.log2(n)):
        raise ValueError("bracket size and best_of list do not match")
    bracket = np.array([s - 1 for s in bracket_seeds], dtype=np.int64)
    fmts = np.array([FMT_INDEX[b] for b in rules.best_of], dtype=np.int64)
    won, slots = simulate_bracket_kernel(P, n_sims, bracket, fmts, seed)
    return PlayoffResult(won, slots)
