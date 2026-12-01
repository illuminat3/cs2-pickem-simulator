"""Hyperparameter tuning (Step 8): Optuna search scored by the Majors backtest.

The study is stored in SQLite (data/optuna.db) so runs resume and later runs
warm-start from earlier trials. Best parameters are saved to data/best_params.json
and reused by ``--quick`` runs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import optuna

from pickem.backtest.runner import Backtester, objective
from pickem.config import DATA_DIR
from pickem.features.state import Params
from pickem.model.train import ModelParams

BEST_FILE = "best_params.json"


def state_dir_for(db_path) -> Path:
    """Tuning state lives next to the database it was tuned on."""
    return Path(db_path).resolve().parent if db_path else DATA_DIR


def load_best(state_dir=DATA_DIR) -> tuple[Params, ModelParams]:
    path = Path(state_dir) / BEST_FILE
    if path.exists():
        d = json.loads(path.read_text())
        return Params(**d["params"]), ModelParams(**d["model"])
    return Params(), ModelParams()


def save_best(p: Params, mp: ModelParams, score: float, state_dir=DATA_DIR) -> None:
    path = Path(state_dir) / BEST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"params": asdict(p), "model": asdict(mp), "score": score},
                               indent=2))


def suggest(trial: optuna.Trial) -> tuple[Params, ModelParams]:
    p = Params(
        half_life_days=trial.suggest_float("half_life_days", 20, 240, log=True),
        lambda_g=trial.suggest_float("lambda_g", 0.2, 30, log=True),
        lambda_d=trial.suggest_float("lambda_d", 1, 80, log=True),
        trend_shrink=trial.suggest_float("trend_shrink", 1, 200, log=True),
        conceded_shrink=trial.suggest_float("conceded_shrink", 2, 80, log=True),
        style_bandwidth=trial.suggest_float("style_bandwidth", 0.3, 4, log=True),
        matchup_shrink=trial.suggest_float("matchup_shrink", 0.5, 30, log=True),
        big_ridge=trial.suggest_float("big_ridge", 1, 60, log=True),
    )
    mp = ModelParams(
        C=trial.suggest_float("C", 0.005, 10, log=True),
        train_half_life_days=trial.suggest_float("train_half_life_days", 60, 1500, log=True),
        n_ensemble=1,
    )
    return p, mp


def tune(bt: Backtester, seconds: float, study_name: str = "pickem", log=print,
         final_ensemble: int = 10, state_dir=DATA_DIR) -> tuple[Params, ModelParams, float]:
    """Run trials until ``seconds`` elapse; then compare the LightGBM challenger."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{state_dir / 'optuna.db'}"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=study_name, storage=storage, direction="minimize",
                                load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=0, multivariate=True))
    if len(study.trials) == 0:  # seed with the defaults / previous best
        bp, bmp = load_best(state_dir)
        study.enqueue_trial({**{k: getattr(bp, k) for k in (
            "half_life_days", "lambda_g", "lambda_d", "trend_shrink", "conceded_shrink",
            "style_bandwidth", "matchup_shrink", "big_ridge")},
            "C": bmp.C, "train_half_life_days": bmp.train_half_life_days})
    t0 = time.monotonic()
    # keep ~15% of the time for the LightGBM comparison
    tune_until = t0 + seconds * 0.85

    def obj(trial):
        p, mp = suggest(trial)
        bt._rows.clear()
        bt._big.clear()
        return objective(bt.evaluate(p, mp))

    n = 0
    while time.monotonic() < tune_until:
        study.optimize(obj, n_trials=1)
        n += 1
        best = study.best_value
        log(f"  trial {n:3d}: {study.trials[-1].value:.4f}  (best {best:.4f}, "
            f"{(time.monotonic() - t0) / 60:.1f} min)")
    bt._rows.clear()
    bt._big.clear()
    p, mp = suggest(optuna.trial.FixedTrial(study.best_params))
    best_score = study.best_value
    # LightGBM challenger on the same features; only replaces logreg if it wins.
    if time.monotonic() - t0 < seconds:
        lg = replace(mp, kind="lgbm")
        lg_score = objective(bt.evaluate(p, lg))
        log(f"  LightGBM challenger: {lg_score:.4f} vs logreg {best_score:.4f}")
        if lg_score < best_score:
            mp, best_score = lg, lg_score
    mp = replace(mp, n_ensemble=final_ensemble)
    save_best(p, mp, best_score, state_dir)
    return p, mp, best_score
