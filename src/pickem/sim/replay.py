"""Step-by-step (non-vectorised) Swiss and playoff runner.

Uses the same pairing functions as the Numba simulator, but takes a callback for
each match result. Used for:
- replaying past stages with actual results to check pairings (replay tests)
- generating synthetic Majors
- computing final stage seeds (W-L, Difficulty, initial seed)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from pickem.config import PlayoffRules, SwissRules
from pickem.sim.swiss import round1_pairs, round_pairings, table6_array


@dataclass
class Match:
    round: int
    a: int  # team index (seed - 1)
    b: int
    best_of: int
    winner: int


@dataclass
class SwissRun:
    matches: list[Match] = field(default_factory=list)
    wins: np.ndarray | None = None
    losses: np.ndarray | None = None
    buchholz: np.ndarray | None = None

    def standings(self) -> list[int]:
        """Final seed order: W-L record, then Difficulty (Buchholz), then initial seed."""
        n = len(self.wins)
        return sorted(range(n), key=lambda t: (-self.wins[t], self.losses[t],
                                               -self.buchholz[t], t))


Decide = Callable[[int, int, int, int], int]  # (a, b, best_of, round) -> winner


def run_swiss(n: int, rules: SwissRules, decide: Decide) -> SwissRun:
    wins = np.zeros(n, np.int64)
    losses = np.zeros(n, np.int64)
    played = np.zeros((n, n), np.bool_)
    opps: list[list[int]] = [[] for _ in range(n)]
    t6 = table6_array(rules)
    run = SwissRun()
    max_rounds = rules.wins_to_advance + rules.losses_to_eliminate - 1

    def buch():
        return np.array([sum(wins[o] - losses[o] for o in opps[t]) for t in range(n)],
                        dtype=np.float64)

    for r in range(1, max_rounds + 1):
        if r == 1:
            pairs = round1_pairs(n, rules.round1_pairing)
        else:
            pairs = round_pairings(wins, losses, played, buch(), rules.wins_to_advance,
                                   rules.losses_to_eliminate, t6)
        if len(pairs) == 0:
            break
        results = []
        for a, b in pairs.tolist():
            bo = rules.best_of(int(wins[a]), int(losses[a]))
            w = decide(a, b, bo, r)
            if w not in (a, b):
                raise ValueError(f"round {r}: winner {w} not in match {a}-{b}")
            results.append(Match(r, a, b, bo, w))
        for m in results:  # apply after the whole round is paired
            loser = m.b if m.winner == m.a else m.a
            wins[m.winner] += 1
            losses[loser] += 1
            played[m.a, m.b] = played[m.b, m.a] = True
            opps[m.a].append(m.b)
            opps[m.b].append(m.a)
        run.matches += results
    run.wins, run.losses, run.buchholz = wins, losses, buch()
    return run


def run_playoffs(bracket: list[int], rules: PlayoffRules, decide: Decide) -> list[Match]:
    """``bracket``: team indices in bracket order."""
    alive = list(bracket)
    out = []
    rnd = 0
    while len(alive) > 1:
        bo = rules.best_of[rnd]
        nxt = []
        for i in range(0, len(alive), 2):
            a, b = alive[i], alive[i + 1]
            w = decide(a, b, bo, rnd + 1)
            out.append(Match(rnd + 1, a, b, bo, w))
            nxt.append(w)
        alive = nxt
        rnd += 1
    return out


@dataclass
class ReplayCheck:
    ok: bool
    problems: list[str]


def replay_check(seeded_teams: list[str], results: list[list[str]], rules: SwissRules
                 ) -> ReplayCheck:
    """Replay a recorded Swiss stage with its actual winners forced.

    Every pairing the engine produces must exist in the record. Returns the list of
    mismatches (e.g. a wrong pairing table or wrong tiebreak).
    """
    idx = {t: i for i, t in enumerate(seeded_teams)}
    winners = {}
    for a, b, w in results:
        winners[frozenset((idx[a], idx[b]))] = idx[w]
    problems: list[str] = []

    def decide(a, b, bo, r):
        key = frozenset((a, b))
        if key not in winners:
            problems.append(f"round {r}: engine paired {seeded_teams[a]} vs {seeded_teams[b]}, "
                            "which did not happen")
            return a
        return winners[key]

    run = run_swiss(len(seeded_teams), rules, decide)
    if len(run.matches) != len(results):
        problems.append(f"engine produced {len(run.matches)} matches, record has {len(results)}")
    return ReplayCheck(not problems, problems)
