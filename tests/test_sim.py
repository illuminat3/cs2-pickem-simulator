import numpy as np
import pytest

from pickem.config import Scenario, load_rules
from pickem.sim.playoffs import simulate_playoffs
from pickem.sim.swiss import pair_group, round1_pairs, simulate_swiss, table6_array


def flat_p(n: int, p: float = 0.5) -> np.ndarray:
    P = np.full((n, n, 3), p)
    return P


@pytest.fixture(scope="module")
def early():
    return load_rules(Scenario.SWISS_EARLY)


@pytest.fixture(scope="module")
def final():
    return load_rules(Scenario.SWISS_FINAL)


def test_match_format_per_scenario(early, final):
    # Stage 1/2: Bo1 normally, Bo3 when advancement or elimination is on the line.
    assert early.swiss.best_of(0, 0) == 1
    assert early.swiss.best_of(1, 1) == 1
    assert early.swiss.best_of(2, 0) == 3
    assert early.swiss.best_of(0, 2) == 3
    assert early.swiss.best_of(2, 2) == 3
    # Stage 3: everything Bo3.
    for w in range(3):
        for l in range(3):
            assert final.swiss.best_of(w, l) == 3


def test_record_counts_are_structurally_correct(early):
    res = simulate_swiss(flat_p(16), early.swiss, n_sims=20_000, seed=1)
    w, l = res.wins, res.losses
    assert ((w == 3) | (l == 3)).all()
    assert ((w == 3).sum(axis=1) == 8).all()
    assert (((w == 3) & (l == 0)).sum(axis=1) == 2).all()
    assert (((w == 0) & (l == 3)).sum(axis=1) == 2).all()
    assert (((w == 3) & (l == 1)).sum(axis=1) == 3).all()
    assert (((w == 3) & (l == 2)).sum(axis=1) == 3).all()


def test_coin_flip_probabilities(early):
    res = simulate_swiss(flat_p(16), early.swiss, n_sims=200_000, seed=2)
    np.testing.assert_allclose(res.p_three_zero(), 1 / 8, atol=0.006)
    np.testing.assert_allclose(res.p_zero_three(), 1 / 8, atol=0.006)
    np.testing.assert_allclose(res.p_advance(), 3 / 8, atol=0.008)


def test_dominant_team_goes_three_zero(final):
    P = flat_p(16)
    P[5, :, :] = 1.0
    P[:, 5, :] = 0.0
    res = simulate_swiss(P, final.swiss, n_sims=2_000, seed=3)
    assert (res.p_three_zero()[5]) == 1.0


def test_ensemble_dimension(early):
    P = np.stack([flat_p(16, 0.5), flat_p(16, 0.5)])
    res = simulate_swiss(P, early.swiss, n_sims=1_000)
    assert res.wins.shape == (1_000, 16)


def test_round1_pairing_modes():
    assert round1_pairs(16, "half")[0].tolist() == [0, 8]
    assert round1_pairs(16, "fold")[0].tolist() == [0, 15]


def test_pair_group_avoids_rematches(early):
    t6 = table6_array(early.swiss)
    members = np.arange(6, dtype=np.int64)
    played = np.zeros((16, 16), dtype=np.bool_)
    assert pair_group(members, played, t6).tolist() == [[0, 5], [1, 4], [2, 3]]
    played[0, 5] = played[5, 0] = True
    out = pair_group(members, played, t6)
    assert out.tolist() == [[0, 4], [1, 5], [2, 3]]
    # Group of 8 via backtracking: 0 already played 7 and 6.
    members8 = np.arange(8, dtype=np.int64)
    played8 = np.zeros((16, 16), dtype=np.bool_)
    for a, b in [(0, 7), (0, 6)]:
        played8[a, b] = played8[b, a] = True
    out8 = pair_group(members8, played8, t6)
    pairs = {tuple(p) for p in out8.tolist()}
    assert (0, 5) in pairs
    assert all(not played8[a, b] for a, b in pairs)
    assert sorted(x for p in pairs for x in p) == list(range(8))


def test_playoffs_coin_flip_and_bo5_final():
    rules = load_rules(Scenario.PLAYOFFS).playoffs
    assert rules.best_of == [3, 3, 5]
    res = simulate_playoffs(flat_p(8), rules, list(range(1, 9)), n_sims=200_000, seed=4)
    np.testing.assert_allclose(res.p_win(), 1 / 8, atol=0.005)
    np.testing.assert_allclose(res.p_final(), 1 / 4, atol=0.006)
    # Every sim has exactly one champion and the final slot holds them.
    assert ((res.matches_won == 3).sum(axis=1) == 1).all()
    champ = res.matches_won.argmax(axis=1)
    assert (res.slot_winner[:, 6] == champ).all()


def test_playoffs_uses_final_format():
    rules = load_rules(Scenario.PLAYOFFS).playoffs
    P = flat_p(8)
    # Team 0 wins every Bo3 but loses every Bo5 -> reaches the final, never wins it.
    P[0, :, 1] = 1.0
    P[:, 0, 1] = 0.0
    P[0, :, 2] = 0.0
    P[:, 0, 2] = 1.0
    res = simulate_playoffs(P, rules, list(range(1, 9)), n_sims=2_000)
    assert res.p_final()[0] == 1.0
    assert res.p_win()[0] == 0.0


def test_replay_runner_matches_structure_and_check(early):
    from pickem.sim.replay import replay_check, run_swiss

    rng = np.random.default_rng(5)
    run = run_swiss(16, early.swiss, lambda a, b, bo, r: a if rng.random() < 0.5 else b)
    assert (run.wins == 3).sum() == 8
    # Replaying its own record must reproduce every pairing.
    names = [f"T{i}" for i in range(16)]
    results = [[names[m.a], names[m.b], names[m.winner]] for m in run.matches]
    assert replay_check(names, results, early.swiss).ok
    # A record from a different pairing rule must be flagged.
    from pickem.config import SwissRules
    fold = SwissRules(**{**early.swiss.model_dump(), "round1_pairing": "fold"})
    assert not replay_check(names, results, fold).ok
    # Deciding matches are Bo3 in Stage 1/2.
    for m in run.matches:
        assert m.best_of == early.swiss.best_of(0, 0) or m.round >= 3
