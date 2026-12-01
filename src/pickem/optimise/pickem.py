"""Pick'em optimiser: maximise P(correct >= threshold) over simulated outcomes.

Expected number correct is only used as a tiebreak.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from pickem.config import PlayoffPickemRules, SwissPickemRules
from pickem.sim.playoffs import PlayoffResult
from pickem.sim.swiss import SwissResult


@dataclass
class SwissPicks:
    three_zero: list[int]
    advance: list[int]
    zero_three: list[int]
    p_threshold: float = 0.0
    expected_correct: float = 0.0
    score_dist: list[float] = field(default_factory=list)  # P(exactly k correct)

    def key(self) -> tuple:
        return (tuple(sorted(self.three_zero)), tuple(sorted(self.advance)),
                tuple(sorted(self.zero_three)))


class _SwissScorer:
    def __init__(self, res: SwissResult, threshold: int):
        w, l = res.wins, res.losses
        # outcome matrices: slot 0 = 3-0, 1 = advance (3-1/3-2), 2 = 0-3
        # layout (slot, team, sim) so each team's column is contiguous
        self.X = np.ascontiguousarray(np.stack([
            (w == 3) & (l == 0),
            (w == 3) & (l > 0),
            (w == 0) & (l == 3),
        ]).astype(np.int16).transpose(0, 2, 1))
        self.threshold = threshold
        self.n_sims = w.shape[0]

    def scores(self, slots: list[list[int]]) -> np.ndarray:
        s = np.zeros(self.n_sims, np.int16)
        for k, teams in enumerate(slots):
            for t in teams:
                s += self.X[k, t]
        return s

    def objective(self, s: np.ndarray) -> tuple[float, float]:
        return float((s >= self.threshold).mean()), float(s.mean())


def optimise_swiss(
    res: SwissResult,
    rules: SwissPickemRules,
    restarts: int = 12,
    seed: int = 0,
    top_n: int = 5,
) -> list[SwissPicks]:
    """Local search (move / swap moves) from a greedy start plus random restarts.

    Returns the best ``top_n`` distinct pick sets, best first.
    """
    sc = _SwissScorer(res, rules.threshold)
    n = res.wins.shape[1]
    sizes = [rules.three_zero, rules.advance, rules.zero_three]
    marg = sc.X.mean(axis=2)  # (3, n)
    rng = np.random.default_rng(seed)
    seen: dict[tuple, SwissPicks] = {}

    def record(slots, s):
        p, e = sc.objective(s)
        picks = SwissPicks(list(slots[0]), list(slots[1]), list(slots[2]), p, e)
        seen.setdefault(picks.key(), picks)
        return (p, e)

    def greedy():
        slots, used = [[], [], []], set()
        # fill the scarcest slots first: 3-0 and 0-3, then advance
        for k in (0, 2, 1):
            for t in np.argsort(-marg[k]):
                if len(slots[k]) == sizes[k]:
                    break
                if int(t) not in used:
                    slots[k].append(int(t))
                    used.add(int(t))
        return slots

    def random_start():
        perm = [int(x) for x in rng.permutation(n)]
        out, i = [], 0
        for size in sizes:
            out.append(perm[i:i + size])
            i += size
        return out

    def climb(slots):
        s = sc.scores(slots)
        best = record(slots, s)
        improved = True
        while improved:
            improved = False
            used = {t for sl in slots for t in sl}
            free = [t for t in range(n) if t not in used]
            moves = []
            for k in range(3):
                for i, t in enumerate(slots[k]):
                    for u in free:  # replace with an unpicked team
                        moves.append((k, i, u, None, None))
                    for k2 in range(k + 1, 3):  # swap between slots
                        for j, _ in enumerate(slots[k2]):
                            moves.append((k, i, None, k2, j))
            for k, i, u, k2, j in moves:
                t = slots[k][i]
                if u is not None:
                    s2 = s - sc.X[k, t] + sc.X[k, u]
                else:
                    t2 = slots[k2][j]
                    s2 = (s - sc.X[k, t] + sc.X[k, t2]
                          - sc.X[k2, t2] + sc.X[k2, t])
                cand = sc.objective(s2)
                if cand > best:
                    if u is not None:
                        slots[k][i] = u
                    else:
                        slots[k][i], slots[k2][j] = slots[k2][j], slots[k][i]
                    s, best = s2, cand
                    record(slots, s)
                    improved = True
                    break
        return slots

    climb(greedy())
    for _ in range(restarts):
        climb(random_start())

    ranked = sorted(seen.values(), key=lambda p: (p.p_threshold, p.expected_correct),
                    reverse=True)[:top_n]
    for p in ranked:
        s = sc.scores([p.three_zero, p.advance, p.zero_three])
        p.score_dist = np.bincount(s, minlength=11).astype(float).tolist()
        p.score_dist = [c / sc.n_sims for c in p.score_dist]
    return ranked


def naive_swiss(res: SwissResult, rules: SwissPickemRules) -> SwissPicks:
    """Most-likely-per-slot picks (the baseline the optimiser must match or beat)."""
    sc = _SwissScorer(res, rules.threshold)
    marg = sc.X.mean(axis=2)
    used: set[int] = set()
    slots = [[], [], []]
    sizes = [rules.three_zero, rules.advance, rules.zero_three]
    for k in (0, 2, 1):
        for t in np.argsort(-marg[k]):
            if len(slots[k]) < sizes[k] and int(t) not in used:
                slots[k].append(int(t))
                used.add(int(t))
    p, e = sc.objective(sc.scores(slots))
    return SwissPicks(*slots, p_threshold=p, expected_correct=e)


@dataclass
class BracketPicks:
    slot_picks: list[int]  # team index per slot: QF1..QF4, SF1, SF2, Final
    p_threshold: float
    expected_points: float


def _consistent_brackets(bracket: list[int]):
    """Yield every consistent set of slot picks for a bracket of team indices."""
    n = len(bracket)
    rounds = int(np.log2(n))

    def rec(alive, depth):
        if depth == rounds:
            yield []
            return
        pairs = [(alive[2 * i], alive[2 * i + 1]) for i in range(len(alive) // 2)]
        for choice in itertools.product(*pairs):
            for rest in rec(list(choice), depth + 1):
                yield list(choice) + rest

    yield from rec(list(bracket), 0)


def optimise_bracket(
    res: PlayoffResult, rules: PlayoffPickemRules, bracket: list[int], top_n: int = 5
) -> list[BracketPicks]:
    """Exhaustive search over all consistent brackets (128 for 8 teams).

    ``bracket`` holds team indices (seed - 1) in bracket order.
    """
    n = len(bracket)
    slot_round = []
    k, r = n // 2, 0
    while k >= 1:
        slot_round += [r] * k
        k //= 2
        r += 1
    pts = np.array([rules.points[r] for r in slot_round], dtype=np.int16)
    out = []
    for picks in _consistent_brackets(bracket):
        hit = res.slot_winner == np.array(picks, dtype=np.int8)[None, :]
        score = (hit * pts[None, :]).sum(axis=1)
        out.append(BracketPicks(picks, float((score >= rules.threshold).mean()),
                                float(score.mean())))
    out.sort(key=lambda b: (b.p_threshold, b.expected_points), reverse=True)
    return out[:top_n]
