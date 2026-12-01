"""End-to-end run for one stage (Step 9): tune -> train -> simulate -> optimise -> report."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pickem.backtest.runner import HISTORY_DIR, Backtester, report_markdown
from pickem.config import RESULTS_DIR, Scenario, load_stage, stage_rules
from pickem.data import db
from pickem.features.state import Store, big_event_rows, build_state, to_day, training_rows
from pickem.model.predict import stage_matrix
from pickem.model.train import fit_ensemble
from pickem.optimise.pickem import naive_swiss, optimise_bracket, optimise_swiss
from pickem.sim.playoffs import simulate_playoffs
from pickem.sim.swiss import simulate_swiss
from pickem.tune import load_best, state_dir_for, tune


def parse_budget(s: str) -> float:
    m = re.fullmatch(r"\s*(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?\s*", s)
    if not m or not any(m.groups()):
        raise ValueError(f"budget like '3h', '2h30m', '45m'; got {s!r}")
    h, mi, se = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + se


def _log(msg: str, fh=None):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def run_stage(stage_file: Path | str, budget: str = "3h", quick: bool = False,
              n_sims: int | None = None, seed: int = 0, db_path: str | None = None,
              history_dir: Path | str | None = None, out_dir: Path | None = None) -> Path:
    t0 = time.monotonic()
    total = parse_budget(budget)
    st_cfg = load_stage(stage_file)
    rules = stage_rules(st_cfg)
    db_path = db_path or os.environ.get("PICKEM_DB")
    history_dir = Path(history_dir or os.environ.get("PICKEM_HISTORY", HISTORY_DIR))
    out_dir = out_dir or (RESULTS_DIR / db.norm(st_cfg.name)
                          / f"{datetime.now():%Y%m%d-%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = open(out_dir / "run.log", "w")
    log = lambda m: _log(m, fh)  # noqa: E731
    log(f"stage: {st_cfg.name} ({st_cfg.scenario}), start {st_cfg.start_date}, budget {budget}")

    con = db.connect(db_path)
    day = to_day(st_cfg.start_date)
    bt = Backtester(con, history_dir)
    past = [s for s in bt.stages if s.end < day]
    bt.stages = past
    log(f"history: {len(past)} past Major stages for validation")

    # ---- 1. tuning
    sdir = state_dir_for(db_path)
    if quick or not past:
        p, mp = load_best(sdir)
        if not past and not quick:
            log("no past stages with results: skipping tuning, using saved/default params")
        else:
            log("quick mode: using saved best parameters")
    else:
        tune_s = max(60.0, total * 0.6)
        log(f"tuning for {tune_s / 60:.0f} min")
        p, mp, score = tune(bt, tune_s, log=log, state_dir=sdir)
        log(f"best weighted map log loss: {score:.4f}")

    # ---- 2. final training on everything before the stage
    store = Store(con)
    big = big_event_rows(store, p)
    rows = training_rows(store, day, p, big)
    if len(rows) < 300:
        raise SystemExit(f"only {len(rows)} training maps before {st_cfg.start_date}; "
                         "ingest more data first (see `pickem hltv status`)")
    ens = fit_ensemble(rows, mp, seed)
    log(f"trained {mp.kind} ensemble x{mp.n_ensemble} on {len(rows)} maps, "
        f"temperature {ens.temperature:.2f}")

    # ---- 3. probability matrix
    state = build_state(store, day, p, big)
    teams = st_cfg.teams_by_seed()
    keys = [db.team_key(con, t.name) for t in teams]
    lineups, warnings = {}, []
    for k, t in zip(keys, teams):
        lu = [db.player_key(con, x) for x in t.players] or store.lineup_at(k, day)
        lineups[k] = lu
        if k not in state.g:
            warnings.append(f"{t.name}: no maps in the data window; rated as average")
        if len(lu) < 5:
            warnings.append(f"{t.name}: lineup has {len(lu)} known players")
    nudges = {k: t.rating_nudge for k, t in zip(keys, teams) if t.rating_nudge}
    smx = stage_matrix(store, state, ens, keys, lineups, rules.map_pool, st_cfg.big_event,
                       nudges, seed=seed)
    np.savez_compressed(out_dir / "probabilities.npz", P=smx.P, p_map=smx.p_map,
                        teams=np.array(keys), pool=np.array(smx.pool))
    for w in warnings:
        log(f"warning: {w}")

    # ---- 4. simulate + optimise
    remaining = total - (time.monotonic() - t0)
    if n_sims is None:
        n_sims = 1_000_000 if quick else int(np.clip(remaining / 30 * 1_000_000, 1e6, 5e6))
    log(f"simulating {n_sims:,} runs")
    names = [t.name for t in teams]
    if st_cfg.scenario == Scenario.PLAYOFFS:
        res = simulate_playoffs(smx.P, rules.playoffs, st_cfg.bracket, n_sims, seed)
        probs = pd.DataFrame({"team": names, "seed": range(1, len(names) + 1),
                              "p_semi": res.p_semi(), "p_final": res.p_final(),
                              "p_win": res.p_win()})
        best = optimise_bracket(res, rules.playoffs.pickem, [s - 1 for s in st_cfg.bracket])
        picks = {"scenario": "playoffs",
                 "threshold": rules.playoffs.pickem.threshold,
                 "options": [{"quarter_finals": [names[i] for i in b.slot_picks[:4]],
                              "semi_finals": [names[i] for i in b.slot_picks[4:6]],
                              "champion": names[b.slot_picks[6]],
                              "p_reach_threshold": b.p_threshold,
                              "expected_points": b.expected_points} for b in best]}
    else:
        res = simulate_swiss(smx.P, rules.swiss, n_sims, seed)
        probs = pd.DataFrame({"team": names, "seed": range(1, len(names) + 1),
                              "p_3_0": res.p_three_zero(), "p_advance_3_1_or_3_2":
                              res.p_advance(), "p_qualify": res.p_qualify(),
                              "p_0_3": res.p_zero_three()})
        log("optimising picks")
        best = optimise_swiss(res, rules.swiss.pickem, restarts=16, seed=seed)
        nv = naive_swiss(res, rules.swiss.pickem)
        picks = {"scenario": st_cfg.scenario.value,
                 "threshold": rules.swiss.pickem.threshold,
                 "naive_most_likely_per_slot": {
                     "3-0": [names[i] for i in nv.three_zero],
                     "advance": [names[i] for i in nv.advance],
                     "0-3": [names[i] for i in nv.zero_three],
                     "p_reach_threshold": nv.p_threshold},
                 "options": [{"3-0": [names[i] for i in b.three_zero],
                              "advance": [names[i] for i in b.advance],
                              "0-3": [names[i] for i in b.zero_three],
                              "p_reach_threshold": b.p_threshold,
                              "expected_correct": b.expected_correct,
                              "p_exactly_k_correct": b.score_dist} for b in best]}
    probs.to_csv(out_dir / "team_probabilities.csv", index=False)
    (out_dir / "picks.json").write_text(json.dumps(picks, indent=2))

    # ---- 5. report (+ backtest of the params used)
    bt_md = None
    if past:
        log("backtesting the final parameters on past stages")
        scores = bt.evaluate(p, mp, n_sims=50_000, seed=seed)
        bt_md = report_markdown(scores, p, mp, ens.coefficients())
        (out_dir / "backtest.md").write_text(bt_md)
    (out_dir / "report.md").write_text(
        _report(st_cfg, rules, probs, picks, state, keys, names, lineups, smx, warnings, n_sims,
                ens))
    log(f"done in {(time.monotonic() - t0) / 60:.1f} min -> {out_dir}")
    fh.close()
    return out_dir


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _report(cfg, rules, probs, picks, state, keys, names, lineups, smx, warnings, n_sims,
            ens) -> str:
    L = [f"# {cfg.name}: Pick'em recommendation", "",
         f"Scenario `{cfg.scenario.value}`, stage start {cfg.start_date}, "
         f"{n_sims:,} simulations, map pool: {', '.join(rules.map_pool)}.", ""]
    best = picks["options"][0]
    if cfg.scenario == Scenario.PLAYOFFS:
        L += ["## Recommended bracket", "",
              f"- **Quarter-final winners:** {', '.join(best['quarter_finals'])}",
              f"- **Semi-final winners:** {', '.join(best['semi_finals'])}",
              f"- **Champion:** {best['champion']}", "",
              f"Chance of reaching the threshold ({picks['threshold']} points): "
              f"**{_pct(best['p_reach_threshold'])}**, expected points "
              f"{best['expected_points']:.2f}.", ""]
        cols = ["p_semi", "p_final", "p_win"]
    else:
        L += ["## Recommended picks", "",
              f"- **3-0:** {', '.join(best['3-0'])}",
              f"- **Advance (3-1 / 3-2):** {', '.join(best['advance'])}",
              f"- **0-3:** {', '.join(best['0-3'])}", "",
              f"Chance of **{picks['threshold']}+ correct: {_pct(best['p_reach_threshold'])}** "
              f"(expected {best['expected_correct']:.2f} correct).",
              f"Naive most-likely-per-slot picks: "
              f"{_pct(picks['naive_most_likely_per_slot']['p_reach_threshold'])}.", "",
              "Distribution of correct picks for the recommended set:", "",
              "| correct | " + " | ".join(str(k) for k in range(11)) + " |",
              "|---" * 12 + "|",
              "| P | " + " | ".join(_pct(x) for x in best["p_exactly_k_correct"]) + " |", ""]
        if len(picks["options"]) > 1:
            L += ["### Alternatives", ""]
            for o in picks["options"][1:]:
                L.append(f"- {_pct(o['p_reach_threshold'])}: 3-0 {', '.join(o['3-0'])}; "
                         f"advance {', '.join(o['advance'])}; 0-3 {', '.join(o['0-3'])}")
            L.append("")
        cols = ["p_3_0", "p_advance_3_1_or_3_2", "p_qualify", "p_0_3"]
    L += ["## Team probabilities", "", "| seed | team | " + " | ".join(cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for r in probs.itertuples():
        L.append(f"| {r.seed} | {r.team} | " + " | ".join(_pct(getattr(r, c)) for c in cols)
                 + " |")
    L += ["", "## Team profiles (as of stage start)", "",
          "Level/recent/trend are in round-share logit units; big = big-stage factor of the "
          "current five; best/worst map from component 1.", "",
          "| team | level | recent | trend | big | stability | best map | worst map |",
          "|---|---|---|---|---|---|---|---|"]
    for k, n in zip(keys, names):
        ms = {m: state.map_strength(k, m) for m in smx.pool}
        bm, wm = max(ms, key=ms.get), min(ms, key=ms.get)
        lu = lineups.get(k, [])
        big = sum(state.big_beta.get(pl, 0.0) for pl in lu)
        share = state.team_share.get(k, {})
        stab = np.mean([share.get(pl, 0.0) for pl in lu]) if lu and share else float("nan")
        L.append(f"| {n} | {state.g.get(k, 0):+.2f} | {state.recent.get(k, 0):+.2f} | "
                 f"{state.trend.get(k, 0):+.2f} | {big:+.2f} | {stab:.2f} | {bm} | {wm} |")
    coef = ens.coefficients()
    if coef is not None:
        L += ["", "## What the model weighs", "", "| feature | weight |", "|---|---|"]
        L += [f"| {k} | {v:+.3f} |" for k, v in coef.items()]
    if warnings:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    return "\n".join(L) + "\n"
