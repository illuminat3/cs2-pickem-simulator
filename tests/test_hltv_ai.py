from pathlib import Path

import pytest

from pickem.data import db
from pickem.data.sources.hltv_ai import ingest
from pickem.data.sources.hltv_ai.requests import create_request, read_request
from pickem.data.sources.hltv_ai.schemas import MATCH_PLAYER_STATS


def _map_rows(date, event, a, b, ra, rb, mapname="Mirage", n=1):
    rows = []
    for team, opp, tr, orr in ((a, b, ra, rb), (b, a, rb, ra)):
        for i in range(5):
            rows.append(
                f"{date},{event},123,3,{n},{mapname},{team},{opp},{tr},{orr},NA,NA,"
                f"{team[:3]}{i},1.05,80.1,72,18,16,4,2,3,NA,1"
            )
    return rows


def _response(rows):
    return "Here you go:\n```csv\n" + ",".join(MATCH_PLAYER_STATS.header) + "\n" + \
        "\n".join(rows) + "\n```\n"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "CONFIG_DIR", tmp_path / "configs")
    con = db.connect(":memory:")
    return tmp_path, con


def test_request_file_has_front_matter_and_header(env):
    base, _ = env
    p = create_request("match_player_stats", {"team": "Team Spirit", "before": "2026-12-10"},
                       base)
    meta, prompt = read_request(p)
    assert meta["kind"] == "match_player_stats" and meta["request_id"] == "0001"
    assert ",".join(MATCH_PLAYER_STATS.header) in prompt
    p2 = create_request("roles", {"teams": ["Spirit"]}, base)
    assert p2.name.startswith("0002_")


def test_ingest_valid_response(env):
    base, con = env
    req = create_request("match_player_stats", {"team": "Team Spirit", "before": "2026-12-10"},
                         base)
    rows = _map_rows("2026-11-01", "IEM Test", "Team Spirit", "Natus Vincere", 13, 9)
    rows += _map_rows("2026-11-01", "IEM Test", "Team Spirit", "Natus Vincere", 10, 13,
                      "Nuke", 2)
    resp = base / "responses" / req.name
    resp.write_text(_response(rows))
    rep = ingest.ingest_file(con, req, resp)
    assert rep.ok, rep.errors
    assert con.execute("SELECT count(*) FROM maps").fetchone()[0] == 2
    assert con.execute("SELECT count(*) FROM player_map_stats").fetchone()[0] == 20
    a, b, ra, rb = con.execute(
        "SELECT team_a, team_b, rounds_a, rounds_b FROM maps WHERE map = 'mirage'").fetchone()
    assert (a, b) == ("natusvincere", "spirit") and (ra, rb) == (9, 13)
    # Re-ingesting the same file is a no-op.
    assert ingest.ingest_file(con, req, resp).skipped


@pytest.mark.parametrize("mutate,needle", [
    (lambda rows: rows[:-1], "expected 5 players per team"),
    (lambda rows: [rows[0].replace("1.05", "7.5")] + rows[1:], "above plausible maximum"),
    (lambda rows: [rows[0].replace(",80.1,", ",NA,")] + rows[1:], "is NA but required"),
    (lambda rows: [r.replace("2026-11-01", "2026-12-11") for r in rows], "cut-off"),
    (lambda rows: rows + ["TRUNCATED"], "TRUNCATED"),
])
def test_ingest_rejects_bad_responses(env, mutate, needle):
    base, con = env
    req = create_request("match_player_stats", {"team": "Team Spirit", "before": "2026-12-10"},
                         base)
    rows = mutate(_map_rows("2026-11-01", "IEM Test", "Team Spirit", "Natus Vincere", 13, 9))
    resp = base / "responses" / req.name
    resp.write_text(_response(rows))
    rep = ingest.ingest_file(con, req, resp)
    assert not rep.ok
    assert any(needle in e for e in rep.errors), rep.errors
    assert con.execute("SELECT count(*) FROM player_map_stats").fetchone()[0] == 0


def test_duplicate_response_detected(env):
    base, con = env
    rows = _map_rows("2026-11-01", "IEM Test", "Team Spirit", "Natus Vincere", 13, 9)
    reqs = [create_request("match_player_stats", {"team": t, "before": "2026-12-10"}, base)
            for t in ("Team Spirit", "Natus Vincere")]
    for r in reqs:
        (base / "responses" / r.name).write_text(_response(rows))
    assert ingest.ingest_file(con, reqs[0], base / "responses" / reqs[0].name).ok
    rep = ingest.ingest_file(con, reqs[1], base / "responses" / reqs[1].name)
    assert not rep.ok and "identical" in rep.errors[0]


def test_stage_results_writes_history_stage(env):
    base, con = env
    params = {"major": "Test Major", "stage": "Stage 3", "scenario": "swiss_final",
              "start_date": "2026-06-01"}
    req = create_request("stage_results", params, base)
    hdr = "round,team_a,seed_a,team_b,seed_b,best_of,maps_a,maps_b,winner"
    lines = [hdr] + [f"1,T{i},{i},T{i + 8},{i + 8},3,2,1,T{i}" for i in range(1, 9)]
    resp = base / "responses" / req.name
    resp.write_text("```csv\n" + "\n".join(lines) + "\n```")
    rep = ingest.ingest_file(con, req, resp)
    assert rep.ok, rep.errors
    out = Path(base / "configs" / "stages" / "history" / "testmajor-stage3.yaml")
    assert out.exists()
    from pickem.config import load_stage
    st = load_stage(out)
    assert len(st.teams) == 16 and st.results[0] == ["T1", "T9", "T1"]


def test_name_normalisation():
    assert db.norm_team("Team Spirit") == "spirit"
    assert db.norm_team("Natus Vincere") == "natusvincere"
    assert db.norm_team("Team") == "team"
    assert db.norm("ZywOo") == "zywoo"
