"""Integration tests on a small synthetic world."""

from datetime import date

import numpy as np
import pytest

from pickem.backtest.runner import Backtester, objective
from pickem.data import db
from pickem.data.synthetic import generate
from pickem.features.state import FEATURES, Params, Store, build_state, to_day, training_rows
from pickem.model.predict import stage_matrix
from pickem.model.series import best_of_prob
from pickem.model.train import ModelParams, fit_ensemble


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("synth")
    generate(base / "w.duckdb", base / "stages", seed=3, end=date(2025, 1, 15))
    con = db.connect(base / "w.duckdb")
    return con, base


def test_no_leakage_from_future_maps(world):
    con, _ = world
    store = Store(con)
    cut = "2024-08-01"
    full = build_state(store, cut, Params())
    # Remove everything on/after the cut-off and rebuild: the state must not change.
    d = to_day(cut)
    store.maps = store.maps[store.maps["day"] < d].reset_index(drop=True)
    store.long = store.long[store.long["day"] < d]
    store.pms = store.pms[store.pms["day"] < d]
    past = build_state(store, cut, Params())
    assert full.g.keys() == past.g.keys()
    for t in full.g:
        assert full.g[t] == pytest.approx(past.g[t], abs=1e-9)
    assert full.player_level == pytest.approx(past.player_level)


def test_training_rows_and_symmetry(world):
    con, _ = world
    store = Store(con)
    rows = training_rows(store, "2024-11-01", Params())
    assert len(rows) > 500
    assert (rows["day"] < to_day("2024-11-01")).all()
    ens = fit_ensemble(rows, ModelParams(n_ensemble=3))
    X = rows[FEATURES].values[:50]
    np.testing.assert_allclose(ens.predict(X) + ens.predict(-X), 1.0, atol=1e-9)
    # map strength must carry signal
    assert ens.coefficients()["map_str"] > 0


def test_series_probability():
    assert best_of_prob(np.array([0.5])) == pytest.approx(0.5)
    assert best_of_prob(np.array([0.6, 0.6, 0.6])) == pytest.approx(0.648)
    p5 = best_of_prob(np.full(5, 0.6))
    assert p5 > 0.648  # longer series favour the stronger team


def test_backtest_and_stage_matrix(world):
    con, base = world
    bt = Backtester(con, base / "stages")
    assert bt.stages, "synthetic history should contain Major stages"
    last = bt.stages[-1]
    scores = bt.evaluate(Params(), ModelParams(n_ensemble=2), stages=[last], n_sims=5_000)
    s = scores[0]
    assert s.n_matches == len(last.matches)
    assert 0 < objective(scores) < 0.7
    ens = bt.train(last.start, Params(), ModelParams(n_ensemble=2))
    st = build_state(bt.store, last.start, Params(), bt.big_rows(Params()))
    pool = ["Ancient", "Anubis", "Cache", "Dust2", "Inferno", "Mirage", "Nuke"]
    smx = stage_matrix(bt.store, st, ens, last.keys, {}, pool, True, n_veto=8)
    n = len(last.keys)
    assert smx.P.shape == (2, n, n, 3)
    off = ~np.eye(n, dtype=bool)
    tot = smx.P + smx.P.transpose(0, 2, 1, 3)
    np.testing.assert_allclose(tot[:, off], 1.0, atol=1e-9)
