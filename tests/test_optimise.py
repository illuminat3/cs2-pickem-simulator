import numpy as np

from pickem.config import Scenario, load_rules
from pickem.optimise.pickem import (
    _consistent_brackets,
    naive_swiss,
    optimise_bracket,
    optimise_swiss,
)
from pickem.sim.playoffs import simulate_playoffs
from pickem.sim.swiss import simulate_swiss


def logistic_p(strength: np.ndarray) -> np.ndarray:
    d = strength[:, None] - strength[None, :]
    p_map = 1 / (1 + np.exp(-d))
    p3 = p_map**2 * (3 - 2 * p_map)
    p5 = p_map**3 * (10 - 15 * p_map + 6 * p_map**2)
    return np.stack([p_map, p3, p5], axis=-1)


def test_swiss_optimiser_valid_and_beats_naive():
    rules = load_rules(Scenario.SWISS_EARLY).swiss
    strength = np.linspace(1.5, -1.5, 16)
    res = simulate_swiss(logistic_p(strength), rules, n_sims=100_000, seed=7)
    best = optimise_swiss(res, rules.pickem, restarts=4)
    top = best[0]
    picked = top.three_zero + top.advance + top.zero_three
    assert len(picked) == 10 and len(set(picked)) == 10
    assert len(top.three_zero) == 2 and len(top.advance) == 6 and len(top.zero_three) == 2
    naive = naive_swiss(res, rules.pickem)
    assert top.p_threshold >= naive.p_threshold - 1e-12
    assert abs(sum(top.score_dist) - 1) < 1e-9
    # favourites should not be picked to go 0-3
    assert not set(top.zero_three) & {0, 1, 2, 3}


def test_bracket_enumeration_and_optimiser():
    bracket = list(range(8))
    brackets = list(_consistent_brackets(bracket))
    assert len(brackets) == 128
    rules = load_rules(Scenario.PLAYOFFS).playoffs
    strength = np.linspace(1.0, -1.0, 8)
    res = simulate_playoffs(logistic_p(strength), rules, list(range(1, 9)), 50_000)
    best = optimise_bracket(res, rules.pickem, bracket)[0]
    assert best.slot_picks[-1] == 0  # strongest team picked as champion
