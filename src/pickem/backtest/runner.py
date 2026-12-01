"""Backtesting on past Major stages (Step 7).

For each historical stage S (a stage file with ``results``):
- build features as of S's start date, train on everything before it
- score map-level predictions on S's maps and series predictions on S's matches
- simulate S and optimise picks; score the picks against what actually happened

Stage scores are weighted by recency: weight = 0.5 ** (age / 9 months), measured
from the most recent stage. The tuning objective is the weighted map-level log loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pickem.config import CONFIG_DIR, RESULTS_DIR, Scenario, StageConfig, load_stage, stage_rules
from pickem.data import db
from pickem.features.state import (
    FEATURES,
    Params,
    Store,
    big_event_rows,
    build_state,
    matchup_features,
    to_day,
    training_rows,
)
from pickem.model.elo import elo_ratings
from pickem.model.predict import stage_matrix
from pickem.model.series import best_of_prob
from pickem.model.train import Ensemble, ModelParams, brier, fit_ensemble, log_loss
from pickem.optimise.pickem import optimise_bracket, optimise_swiss
from pickem.sim.playoffs import simulate_playoffs
from pickem.sim.replay import run_playoffs, run_swiss
from pickem.sim.swiss import simulate_swiss

HISTORY_DIR = CONFIG_DIR / "stages" / "history"
RECENCY_HALF_LIFE_DAYS = 274  # ~9 months


@dataclass
class HistStage:
    path: Path
    cfg: StageConfig
    keys: list[str]  # team keys in seed order
    start: int
    end: int
    matches: list[tuple[int, int, int, int]]  # (a, b, winner, best_of) as seed indices
    weight: float = 1.0

    @property
    def label(self) -> str:
        return self.cfg.name


def load_history(con, stages_dir: Path = HISTORY_DIR) -> list[HistStage]:
    cfgs = [(p, load_stage(p)) for p in sorted(Path(stages_dir).glob("*.yaml"))]
    cfgs = [(p, c) for p, c in cfgs if c.results]
    cfgs.sort(key=lambda x: x[1].start_date)
    out = []
    for i, (p, c) in enumerate(cfgs):
        keys = [db.team_key(con, t.name) for t in c.teams_by_seed()]
        names = [t.name for t in c.teams_by_seed()]
        nxt = next((c2.start_date for _, c2 in cfgs[i + 1:]
                    if c2.major == c.major and c2.start_date > c.start_date), None)
        start = to_day(c.start_date)
        end = to_day(nxt) - 1 if nxt else start + 6
        out.append(HistStage(p, c, keys, start, end, _matches_with_format(c, names)))
    if out:
        last = max(s.start for s in out)
        for s in out:
            s.weight = 0.5 ** ((last - s.start) / RECENCY_HALF_LIFE_DAYS)
    return out


def _matches_with_format(c: StageConfig, names: list[str]):
    """Replay the record to recover each match's best-of (and validate the record)."""
    idx = {n: i for i, n in enumerate(names)}
    winners = {frozenset((idx[a], idx[b])): idx[w] for a, b, w in c.results}
    rules = stage_rules(c)
    played = []

    def decide(a, b, bo, r):
        w = winners.get(frozenset((a, b)))
        if w is None:
            raise ValueError(f"{c.name}: replay paired {names[a]} vs {names[b]} (round {r}), "
                             "not in the record. Check seeds/rules for this stage.")
        played.append((a, b, w, bo))
        return w

    if c.scenario == Scenario.PLAYOFFS:
        run_playoffs([s - 1 for s in c.bracket], rules.playoffs, decide)
    else:
        run_swiss(len(names), rules.swiss, decide)
    return played


def stage_map_rows(store: Store, hs: HistStage, p: Params, big_rows) -> pd.DataFrame:
    """Feature rows for the maps actually played in stage ``hs``, as of its start."""
    m = store.maps
    teams = set(hs.keys)
    sm = m[(m["day"] >= hs.start) & (m["day"] <= hs.end) & m["team_a"].isin(teams)
           & m["team_b"].isin(teams)]
    if sm.empty:
        return pd.DataFrame()
    st = build_state(store, hs.start, p, big_rows)
    pms = store.pms
    lineup = {}
    if not pms.empty:
        for (mk, t), g in pms[pms["map_key"].isin(sm["map_key"])].groupby(["map_key", "team"]):
            lineup[(mk, t)] = g["player"].tolist()
    fallback = {t: store.lineup_at(t, hs.start) for t in teams}
    rows = []
    for r in sm.itertuples():
        x = matchup_features(st, r.team_a, r.team_b, r.map,
                             lineup.get((r.map_key, r.team_a), fallback[r.team_a]),
                             lineup.get((r.map_key, r.team_b), fallback[r.team_b]),
                             hs.cfg.big_event)
        rows.append((r.map_key, r.team_a, r.team_b, r.map, int(r.win_a), *x))
    return pd.DataFrame(rows, columns=["map_key", "team_a", "team_b", "map", "win_a", *FEATURES])


@dataclass
class StageScore:
    stage: str
    weight: float
    n_maps: int = 0
    map_logloss: float = float("nan")
    map_brier: float = float("nan")
    elo_map_logloss: float = float("nan")
    n_matches: int = 0
    series_logloss: float = float("nan")
    series_acc: float = float("nan")
    elo_series_logloss: float = float("nan")
    pickem_correct: float = float("nan")
    pickem_hit: float = float("nan")
    pickem_p_hit: float = float("nan")
    naive_correct: float = float("nan")
    picks: dict = field(default_factory=dict)


class Backtester:
    def __init__(self, con, stages_dir: Path = HISTORY_DIR):
        self.con = con
        self.store = Store(con)
        self.stages = load_history(con, stages_dir)
        self._big: dict = {}
        self._rows: dict = {}

    def big_rows(self, p: Params) -> pd.DataFrame:
        k = (p.window_events, p.half_life_days, p.lambda_g, p.lambda_d, p.big_min_tier)
        if k not in self._big:
            self._big[k] = big_event_rows(self.store, p)
        return self._big[k]

    def train(self, before: int, p: Params, mp: ModelParams, seed: int = 0) -> Ensemble | None:
        rows = training_rows(self.store, before, p, self.big_rows(p), self._rows)
        if len(rows) < 300:
            return None
        return fit_ensemble(rows, mp, seed)

    def evaluate(self, p: Params, mp: ModelParams, stages: list[HistStage] | None = None,
                 n_sims: int = 0, seed: int = 0) -> list[StageScore]:
        out = []
        for hs in stages or self.stages:
            sc = StageScore(hs.label, hs.weight)
            ens = self.train(hs.start, p, mp, seed)
            if ens is None:
                continue
            rows = stage_map_rows(self.store, hs, p, self.big_rows(p))
            elo = elo_ratings(self.store, hs.start)
            if not rows.empty:
                pm = ens.predict(rows[FEATURES].values)
                y = rows["win_a"].values
                sc.n_maps = len(rows)
                sc.map_logloss = log_loss(pm, y)
                sc.map_brier = brier(pm, y)
                pe = np.array([elo.p(a, b) for a, b in zip(rows["team_a"], rows["team_b"])])
                sc.elo_map_logloss = log_loss(pe, y)
            if n_sims:
                self._stage_sims(hs, sc, ens, p, elo, n_sims, seed)
            out.append(sc)
        return out

    def _stage_sims(self, hs, sc, ens, p, elo, n_sims, seed):
        st = build_state(self.store, hs.start, p, self.big_rows(p))
        lineups = {}
        for k, t in zip(hs.keys, hs.cfg.teams_by_seed()):
            lineups[k] = ([db.player_key(self.con, x) for x in t.players]
                          or self.store.lineup_at(k, hs.start))
        rules = stage_rules(hs.cfg)
        smx = stage_matrix(self.store, st, ens, hs.keys, lineups, rules.map_pool,
                           hs.cfg.big_event, seed=seed)
        P = smx.P
        fmt = {1: 0, 3: 1, 5: 2}
        y = np.array([1.0 if w == a else 0.0 for a, b, w, bo in hs.matches])
        ps = np.array([P[:, a, b, fmt[bo]].mean() for a, b, w, bo in hs.matches])
        pe = np.array([best_of_prob(np.full(bo, elo.p(hs.keys[a], hs.keys[b])))
                       for a, b, w, bo in hs.matches])
        sc.n_matches = len(y)
        sc.series_logloss = log_loss(ps, y)
        sc.series_acc = float(((ps > 0.5) == (y == 1)).mean())
        sc.elo_series_logloss = log_loss(pe, y)
        if hs.cfg.scenario == Scenario.PLAYOFFS:
            br = [s - 1 for s in hs.cfg.bracket]
            res = simulate_playoffs(P, rules.playoffs, hs.cfg.bracket, n_sims, seed)
            best = optimise_bracket(res, rules.playoffs.pickem, br)[0]
            slot_actual = [w for a, b, w, bo in hs.matches]
            pts = rules.playoffs.pickem.points
            rounds = [0] * 4 + [1] * 2 + [2]
            got = sum(pts[r] for r, pk, w in zip(rounds, best.slot_picks, slot_actual)
                      if pk == w)
            sc.pickem_correct = got
            sc.pickem_hit = float(got >= rules.playoffs.pickem.threshold)
            sc.pickem_p_hit = best.p_threshold
            sc.picks = {"bracket": [hs.keys[i] for i in best.slot_picks]}
        else:
            res = simulate_swiss(P, rules.swiss, n_sims, seed)
            pk = rules.swiss.pickem
            best = optimise_swiss(res, pk, restarts=4, seed=seed)[0]
            wins = np.zeros(len(hs.keys), int)
            losses = np.zeros(len(hs.keys), int)
            for a, b, w, _bo in hs.matches:
                wins[w] += 1
                losses[b if w == a else a] += 1
            ok30 = (wins == 3) & (losses == 0)
            okadv = (wins == 3) & (losses > 0)
            ok03 = (wins == 0) & (losses == 3)
            got = (sum(ok30[t] for t in best.three_zero) + sum(okadv[t] for t in best.advance)
                   + sum(ok03[t] for t in best.zero_three))
            sc.pickem_correct = int(got)
            sc.pickem_hit = float(got >= pk.threshold)
            sc.pickem_p_hit = best.p_threshold
            from pickem.optimise.pickem import naive_swiss

            nv = naive_swiss(res, pk)
            sc.naive_correct = int(sum(ok30[t] for t in nv.three_zero)
                                   + sum(okadv[t] for t in nv.advance)
                                   + sum(ok03[t] for t in nv.zero_three))
            sc.picks = {"3-0": [hs.keys[i] for i in best.three_zero],
                        "advance": [hs.keys[i] for i in best.advance],
                        "0-3": [hs.keys[i] for i in best.zero_three]}


def weighted(scores: list[StageScore], attr: str, by: str | None = None) -> float:
    vals = [(getattr(s, attr), s.weight * (getattr(s, by) if by else 1)) for s in scores]
    vals = [(v, w) for v, w in vals if v == v and w > 0]
    if not vals:
        return float("nan")
    v, w = zip(*vals)
    return float(np.average(v, weights=w))


def objective(scores: list[StageScore]) -> float:
    """Tuning objective: recency-weighted map log loss on Major stage maps
    (falls back to series log loss if no stage maps are in the database)."""
    v = weighted(scores, "map_logloss", "n_maps")
    return v if v == v else weighted(scores, "series_logloss", "n_matches")


def report_markdown(scores: list[StageScore], p: Params, mp: ModelParams,
                    coef: pd.Series | None = None) -> str:
    lines = ["# Backtest report", "", f"Generated {datetime.now():%Y-%m-%d %H:%M}", "",
             "## Summary (recency-weighted, half-life 9 months)", "",
             "| metric | model | plain Elo |", "|---|---|---|",
             f"| map log loss | {weighted(scores, 'map_logloss', 'n_maps'):.4f} | "
             f"{weighted(scores, 'elo_map_logloss', 'n_maps'):.4f} |",
             f"| series log loss | {weighted(scores, 'series_logloss', 'n_matches'):.4f} | "
             f"{weighted(scores, 'elo_series_logloss', 'n_matches'):.4f} |",
             f"| series accuracy | {weighted(scores, 'series_acc', 'n_matches'):.3f} | |",
             f"| Pick'em correct (avg) | {weighted(scores, 'pickem_correct'):.2f} | |",
             f"| Pick'em reward hit rate | {weighted(scores, 'pickem_hit'):.2f} | |",
             f"| predicted hit chance (avg) | {weighted(scores, 'pickem_p_hit'):.2f} | |",
             f"| naive picks correct (avg, Swiss) | {weighted(scores, 'naive_correct'):.2f} | |",
             "", "Log loss: lower is better (0.693 = coin flip).", "",
             "## Per stage", "",
             "| stage | weight | maps | map LL | Elo map LL | matches | series LL | Elo series LL "
             "| acc | picks correct | hit | P(hit) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in scores:
        lines.append(
            f"| {s.stage} | {s.weight:.2f} | {s.n_maps} | {s.map_logloss:.3f} | "
            f"{s.elo_map_logloss:.3f} | {s.n_matches} | {s.series_logloss:.3f} | "
            f"{s.elo_series_logloss:.3f} | {s.series_acc:.2f} | {s.pickem_correct} | "
            f"{'yes' if s.pickem_hit == 1 else 'no' if s.pickem_hit == 0 else ''} | "
            f"{s.pickem_p_hit:.2f} |")
    lines += ["", "## Parameters", "", "```", repr(p), repr(mp), "```"]
    if coef is not None:
        lines += ["", "## Model weights (latest fit, per unit of each feature)", "",
                  "| feature | weight |", "|---|---|"]
        lines += [f"| {k} | {v:+.3f} |" for k, v in coef.items()]
    return "\n".join(lines) + "\n"


def run_backtest_report(n_sims: int = 100_000, db_path=None, stages_dir: Path = HISTORY_DIR,
                        p: Params | None = None, mp: ModelParams | None = None,
                        out_dir: Path | None = None) -> Path:
    from pickem.tune import load_best, state_dir_for

    con = db.connect(db_path)
    bt = Backtester(con, stages_dir)
    if not bt.stages:
        raise SystemExit(f"no historical stages with results in {stages_dir}")
    if p is None or mp is None:
        bp, bmp = load_best(state_dir_for(db_path))
        p, mp = p or bp, mp or bmp
    scores = bt.evaluate(p, mp, n_sims=n_sims)
    ens = bt.train(bt.stages[-1].end + 1, p, mp)
    out_dir = out_dir or RESULTS_DIR / "backtest" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "backtest.md"
    path.write_text(report_markdown(scores, p, mp, ens.coefficients() if ens else None))
    pd.DataFrame([s.__dict__ for s in scores]).to_csv(out_dir / "backtest.csv", index=False)
    return path
