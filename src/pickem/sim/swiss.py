"""Major Swiss stage simulator (swiss_early = Stage 1/2, swiss_final = Stage 3).

Teams are indexed 0..n-1 in seed order (index 0 = seed 1). The probability tensor
``P[m, i, j, f]`` is the probability that team i beats team j in format f
(0 = Bo1, 1 = Bo3, 2 = Bo5) under ensemble member m.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from pickem.config import SwissRules

FMT_INDEX = {1: 0, 3: 1, 5: 2}


@njit(cache=True)
def _backtrack_pairs(members, k, played, out):
    """Highest-ranked unpaired team vs the lowest-ranked team it hasn't played.

    Backtracks if a later team is left with only rematches. Returns False when no
    rematch-free pairing exists.
    """
    half = k // 2
    used = np.zeros(k, np.bool_)
    tops = np.empty(half, np.int64)
    cand = np.empty(half, np.int64)
    level = 0
    tops[0] = 0
    used[0] = True
    cand[0] = k
    while True:
        t = tops[level]
        c = cand[level] - 1
        while c > t and (used[c] or played[members[t], members[c]]):
            c -= 1
        if c > t:
            cand[level] = c
            used[c] = True
            if level == half - 1:
                for i in range(half):
                    out[i, 0] = members[tops[i]]
                    out[i, 1] = members[cand[i]]
                return True
            level += 1
            nt = 0
            while used[nt]:
                nt += 1
            tops[level] = nt
            used[nt] = True
            cand[level] = k
        else:
            used[t] = False
            level -= 1
            if level < 0:
                return False
            used[cand[level]] = False


@njit(cache=True)
def pair_group(members, played, table6):
    """Pair one record group. ``members`` are team ids sorted best-first."""
    k = members.shape[0]
    out = np.empty((k // 2, 2), np.int64)
    if k == 6 and table6.shape[0] > 0:
        for r in range(table6.shape[0]):
            ok = True
            for p in range(3):
                a = members[table6[r, p, 0]]
                b = members[table6[r, p, 1]]
                if played[a, b]:
                    ok = False
                    break
            if ok:
                for p in range(3):
                    out[p, 0] = members[table6[r, p, 0]]
                    out[p, 1] = members[table6[r, p, 1]]
                return out
    if not _backtrack_pairs(members, k, played, out):
        # No rematch-free pairing: fall back to highest vs lowest.
        for i in range(k // 2):
            out[i, 0] = members[i]
            out[i, 1] = members[k - 1 - i]
    return out


@njit(cache=True)
def round_pairings(wins, losses, played, buchholz, n_adv, n_elim, table6):
    """All pairings for the next round, as an (m, 2) array of team ids."""
    n = wins.shape[0]
    pairs = np.empty((n // 2, 2), np.int64)
    np_ = 0
    for w in range(n_adv - 1, -1, -1):
        for l in range(n_elim):
            cnt = 0
            for t in range(n):
                if wins[t] == w and losses[t] == l:
                    cnt += 1
            if cnt == 0:
                continue
            members = np.empty(cnt, np.int64)
            keys = np.empty(cnt, np.float64)
            j = 0
            for t in range(n):
                if wins[t] == w and losses[t] == l:
                    members[j] = t
                    # Sort by Buchholz (desc), then seed (asc).
                    keys[j] = -buchholz[t] * 1000.0 + t
                    j += 1
            members = members[np.argsort(keys)]
            if cnt % 2 == 1:
                # Cannot happen with 16 teams; guard anyway by dropping the lowest.
                members = members[: cnt - 1]
            gp = pair_group(members, played, table6)
            for i in range(gp.shape[0]):
                pairs[np_, 0] = gp[i, 0]
                pairs[np_, 1] = gp[i, 1]
                np_ += 1
    return pairs[:np_]


@njit(cache=True)
def _buchholz(wins, losses, opps, nopp):
    n = wins.shape[0]
    b = np.zeros(n, np.float64)
    for t in range(n):
        for k in range(nopp[t]):
            o = opps[t, k]
            b[t] += wins[o] - losses[o]
    return b


@njit(cache=True)
def _fmt(w, l, n_adv, n_elim, all_bo3, bo3_deciding):
    if all_bo3:
        return 1
    if bo3_deciding and (w == n_adv - 1 or l == n_elim - 1):
        return 1
    return 0


@njit(cache=True)
def simulate_swiss_kernel(P, n_sims, round1, table6, n_adv, n_elim, all_bo3, bo3_deciding, seed):
    np.random.seed(seed)
    n_models = P.shape[0]
    n = P.shape[1]
    max_rounds = n_adv + n_elim - 1
    out_w = np.zeros((n_sims, n), np.int8)
    out_l = np.zeros((n_sims, n), np.int8)
    wins = np.zeros(n, np.int64)
    losses = np.zeros(n, np.int64)
    played = np.zeros((n, n), np.bool_)
    opps = np.zeros((n, max_rounds), np.int64)
    nopp = np.zeros(n, np.int64)
    for s in range(n_sims):
        m = np.random.randint(n_models)
        wins[:] = 0
        losses[:] = 0
        played[:, :] = False
        nopp[:] = 0
        for r in range(max_rounds):
            if r == 0:
                pairs = round1
            else:
                b = _buchholz(wins, losses, opps, nopp)
                pairs = round_pairings(wins, losses, played, b, n_adv, n_elim, table6)
            if pairs.shape[0] == 0:
                break
            for i in range(pairs.shape[0]):
                a = pairs[i, 0]
                c = pairs[i, 1]
                f = _fmt(wins[a], losses[a], n_adv, n_elim, all_bo3, bo3_deciding)
                if np.random.random() < P[m, a, c, f]:
                    wins[a] += 1
                    losses[c] += 1
                else:
                    wins[c] += 1
                    losses[a] += 1
                played[a, c] = True
                played[c, a] = True
                opps[a, nopp[a]] = c
                nopp[a] += 1
                opps[c, nopp[c]] = a
                nopp[c] += 1
        for t in range(n):
            out_w[s, t] = wins[t]
            out_l[s, t] = losses[t]
    return out_w, out_l


def round1_pairs(n: int, mode: str) -> np.ndarray:
    if mode == "half":
        return np.array([[i, i + n // 2] for i in range(n // 2)], dtype=np.int64)
    if mode == "fold":
        return np.array([[i, n - 1 - i] for i in range(n // 2)], dtype=np.int64)
    raise ValueError(f"unknown round1_pairing {mode!r}")


def table6_array(rules: SwissRules) -> np.ndarray:
    if not rules.priority_table_6:
        return np.zeros((0, 3, 2), dtype=np.int64)
    return np.array(rules.priority_table_6, dtype=np.int64) - 1


@dataclass
class SwissResult:
    wins: np.ndarray  # int8 (n_sims, n)
    losses: np.ndarray  # int8 (n_sims, n)

    @property
    def n_sims(self) -> int:
        return self.wins.shape[0]

    def p_three_zero(self) -> np.ndarray:
        return ((self.wins == 3) & (self.losses == 0)).mean(axis=0)

    def p_advance(self) -> np.ndarray:
        """3-1 or 3-2: what an 'advance' Pick'em pick scores on."""
        return ((self.wins == 3) & (self.losses > 0)).mean(axis=0)

    def p_qualify(self) -> np.ndarray:
        return (self.wins == 3).mean(axis=0)

    def p_zero_three(self) -> np.ndarray:
        return ((self.wins == 0) & (self.losses == 3)).mean(axis=0)


def simulate_swiss(P: np.ndarray, rules: SwissRules, n_sims: int, seed: int = 0) -> SwissResult:
    P = np.ascontiguousarray(P, dtype=np.float64)
    if P.ndim == 3:
        P = P[None]
    n = P.shape[1]
    if n != rules.n_teams:
        raise ValueError(f"P has {n} teams, rules expect {rules.n_teams}")
    w, l = simulate_swiss_kernel(
        P,
        n_sims,
        round1_pairs(n, rules.round1_pairing),
        table6_array(rules),
        rules.wins_to_advance,
        rules.losses_to_eliminate,
        rules.all_bo3,
        rules.bo3_deciding,
        seed,
    )
    return SwissResult(w, l)
