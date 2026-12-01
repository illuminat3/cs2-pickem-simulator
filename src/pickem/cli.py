"""Command line interface: ``uv run pickem --help``."""

from __future__ import annotations

from pathlib import Path

import typer

from pickem.config import load_stage, stage_rules

app = typer.Typer(no_args_is_help=True, help="CS2 Major Pick'em simulator")
data_app = typer.Typer(no_args_is_help=True, help="Local database and Liquipedia data")
hltv_app = typer.Typer(no_args_is_help=True, help="HLTV AI request/response workflow")
app.add_typer(data_app, name="data")
app.add_typer(hltv_app, name="hltv")


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


# ------------------------------------------------------------------ data


@data_app.command("update")
def data_update(since: str = typer.Option("2023-09-27", help="CS2 start date")):
    """Fetch match results and event tiers from Liquipedia (needs LIQUIPEDIA_API_KEY)."""
    from pickem.data import db
    from pickem.data.sources import liquipedia

    con = db.connect()
    typer.echo(liquipedia.update(con, since))


@data_app.command("alias")
def data_alias(kind: str, alias: str, canonical: str):
    """Map a name to another, e.g. `pickem data alias team "NaVi" "Natus Vincere"`."""
    from pickem.data import db

    con = db.connect()
    f = db.norm_team if kind == "team" else db.norm
    con.execute("INSERT OR REPLACE INTO aliases VALUES (?, ?, ?)", [kind, f(alias), f(canonical)])
    typer.echo(f"{kind}: {f(alias)} -> {f(canonical)}")


@data_app.command("summary")
def data_summary():
    """Row counts and date ranges in the local database."""
    from pickem.data import db

    con = db.connect()
    for t in ("events", "maps", "player_map_stats", "player_window_stats", "player_roles",
              "lineups", "team_map_stats", "stages", "stage_matches"):
        n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        typer.echo(f"{t:22s} {n:>8d}")
    rng = con.execute("SELECT min(date), max(date) FROM maps").fetchone()
    typer.echo(f"maps from {rng[0]} to {rng[1]}")


# ------------------------------------------------------------------ hltv


@hltv_app.command("request")
def hltv_request(
    kind: str = typer.Argument(..., help="match_player_stats | player_stats | roles | lineups "
                                         "| team_maps | stage_results | events"),
    team: str = typer.Option(None, help="match_player_stats: the team"),
    teams: str = typer.Option(None, help="comma-separated teams"),
    before: str = typer.Option(None, help="cut-off date YYYY-MM-DD (stage start)"),
    days: int = typer.Option(90, help="window length for player_stats / team_maps"),
    event: str = typer.Option(None, help="match_player_stats: a single event instead of last 5"),
    major: str = typer.Option(None, help="stage_results: Major name"),
    stage: str = typer.Option(None, help="stage_results: Stage 1 | Stage 2 | Stage 3 | Playoffs"),
    scenario: str = typer.Option(None, help="stage_results: swiss_early | swiss_final | playoffs"),
    start_date: str = typer.Option(None, help="stage_results: stage start date"),
    rules: str = typer.Option(None, help="stage_results: rules file for older formats"),
    map_pool: str = typer.Option(None, help="team_maps / stage_results: comma-separated maps"),
):
    """Write one numbered prompt file to data/hltv_ai/requests/."""
    from pickem.config import load_rules
    from pickem.data.sources.hltv_ai.requests import create_request

    p: dict = {}
    if kind == "match_player_stats":
        p = {"team": team, "before": before, "tournaments": 5}
        if event:
            p["event"] = event
    elif kind in ("player_stats", "team_maps"):
        p = {"teams": _split(teams), "before": before, "days": days}
        if kind == "team_maps":
            p["map_pool"] = _split(map_pool) or load_rules("swiss_early").map_pool
    elif kind in ("roles", "lineups"):
        p = {"teams": _split(teams)}
    elif kind == "stage_results":
        p = {"major": major, "stage": stage, "scenario": scenario, "start_date": start_date}
        if rules:
            p["rules"] = rules
        if map_pool:
            p["map_pool"] = _split(map_pool)
    elif kind == "events":
        return hltv_events()
    missing = [k for k, v in p.items() if v in (None, [], "")]
    if missing:
        raise typer.BadParameter(f"missing options for {kind}: {missing}")
    typer.echo(create_request(kind, p))


@hltv_app.command("stage-requests")
def hltv_stage_requests(
    stage_file: Path,
    batch: int = typer.Option(4, help="teams per batched request"),
    skip_existing: bool = typer.Option(True, help="skip match_player_stats already requested"),
):
    """Write every request a stage needs: per-team match stats + batched 90-day stats."""
    from pickem.data.sources.hltv_ai.requests import create_request, list_requests, read_request

    st = load_stage(stage_file)
    rules = stage_rules(st)
    before = str(st.start_date)
    names = [t.name for t in st.teams_by_seed()]
    existing = set()
    for req, _ in list_requests():
        meta, _ = read_request(req)
        if meta["kind"] == "match_player_stats":
            existing.add((meta["params"].get("team"), meta["params"].get("before")))
    made = []
    for n in names:
        if skip_existing and (n, before) in existing:
            continue
        made.append(create_request("match_player_stats",
                                   {"team": n, "before": before, "tournaments": 5}))
    for i in range(0, len(names), batch):
        group = names[i:i + batch]
        made.append(create_request("player_stats", {"teams": group, "before": before,
                                                    "days": 90}))
        made.append(create_request("team_maps", {"teams": group, "before": before, "days": 90,
                                                 "map_pool": rules.map_pool}))
        made.append(create_request("roles", {"teams": group}))
        made.append(create_request("lineups", {"teams": group}))
    for p in made:
        typer.echo(p)
    typer.echo(f"{len(made)} requests written. Paste each into HLTV AI and save the reply to "
               "data/hltv_ai/responses/<same name>.md, then run `pickem hltv ingest`.")


@hltv_app.command("events")
def hltv_events():
    """Request details for every event in the database without tier/LAN info."""
    from pickem.data import db
    from pickem.data.sources.hltv_ai.requests import create_request

    con = db.connect()
    names = [r[0] for r in con.execute(
        "SELECT name FROM events WHERE lan IS NULL OR is_major IS NULL ORDER BY start_date"
    ).fetchall()]
    if not names:
        typer.echo("all events have details")
        return
    for i in range(0, len(names), 40):
        typer.echo(create_request("events", {"events": names[i:i + 40]}))


@hltv_app.command("status")
def hltv_status():
    """List requests and whether a response exists / was ingested."""
    from pickem.data import db
    from pickem.data.sources.hltv_ai.ingest import INGESTED_DDL
    from pickem.data.sources.hltv_ai.requests import list_requests, read_request

    con = db.connect()
    con.execute(INGESTED_DDL)
    done = {r[0] for r in con.execute("SELECT request_id FROM hltv_ingested").fetchall()}
    pending = 0
    for req, resp in list_requests():
        rid = read_request(req)[0]["request_id"]
        state = "ingested" if rid in done else ("response saved" if resp else "PENDING")
        pending += state == "PENDING"
        typer.echo(f"{state:15s} {req.name}")
    typer.echo(f"{pending} pending")


@hltv_app.command("ingest")
def hltv_ingest(force: bool = typer.Option(False, help="re-ingest unchanged responses")):
    """Validate and load every saved response."""
    from pickem.data import db
    from pickem.data.sources.hltv_ai.ingest import ingest_all

    con = db.connect()
    bad = 0
    for rep in ingest_all(con, force=force):
        if rep.skipped:
            continue
        mark = "OK " if rep.ok else "REJECTED"
        typer.echo(f"{mark} {rep.file}  rows={rep.rows}")
        for e in rep.errors[:15]:
            typer.echo(f"    error: {e}")
        if len(rep.errors) > 15:
            typer.echo(f"    ... {len(rep.errors) - 15} more errors")
        for w in rep.warnings[:10]:
            typer.echo(f"    warning: {w}")
        bad += not rep.ok
    if bad:
        raise typer.Exit(1)


# ------------------------------------------------------------------ model


@app.command("run")
def run(
    stage_file: Path,
    budget: str = typer.Option("3h", help="total time budget, e.g. 2h30m"),
    quick: bool = typer.Option(False, help="skip tuning; use saved best params"),
    sims: int = typer.Option(None, help="override number of simulations"),
    seed: int = typer.Option(0),
    db_path: str = typer.Option(None, "--db", help="database file (default data/pickem.duckdb)"),
    history: Path = typer.Option(None, help="past stage files (default configs/stages/history)"),
):
    """Tune, train, simulate and optimise picks for a stage."""
    from pickem.pipeline import run_stage

    out = run_stage(stage_file, budget=budget, quick=quick, n_sims=sims, seed=seed,
                    db_path=db_path, history_dir=history)
    typer.echo(f"results written to {out}")


@app.command("backtest")
def backtest(
    sims: int = typer.Option(100_000, help="simulations per historical stage"),
    db_path: str = typer.Option(None, "--db"),
    history: Path = typer.Option(None, help="past stage files (default configs/stages/history)"),
):
    """Replay every past Major stage as if it were upcoming, using saved best params."""
    from pickem.backtest.runner import HISTORY_DIR, run_backtest_report

    path = run_backtest_report(n_sims=sims, db_path=db_path, stages_dir=history or HISTORY_DIR)
    typer.echo(f"report written to {path}")


@app.command("demo")
def demo(
    budget: str = typer.Option("5m", help="time budget for the demo run"),
    seed: int = typer.Option(0),
):
    """Generate a synthetic CS2 world (data/synthetic/) and run the full pipeline on it."""
    from pickem.config import DATA_DIR
    from pickem.data.synthetic import generate
    from pickem.pipeline import run_stage

    base = DATA_DIR / "synthetic"
    typer.echo(generate(base / "pickem.duckdb", base / "stages", seed=seed))
    out = run_stage(base / "upcoming.yaml", budget=budget, db_path=str(base / "pickem.duckdb"),
                    history_dir=base / "stages", seed=seed)
    typer.echo(f"demo results in {out}")


if __name__ == "__main__":
    app()
