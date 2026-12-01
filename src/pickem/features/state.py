"""Point-in-time rating state and matchup features (Steps 2 and 3).

``build_state(store, as_of, params)`` uses only data strictly before ``as_of`` and
computes the three rating components:

1. Map performance: per-team, per-map strength from a ridge Bradley-Terry model on
   round share, where opponent difficulty is the opponent's strength *on that map*.
2. Player matchup vs playstyle: each player's opponent-adjusted (and role-adjusted)
   performance, weighted by how similar past opponents' playstyle is to the
   upcoming opponent (sliding similarity kernel).
3. Team form: overall level, recent over-performance, trend, roster stability, and
   the big-stage factor (ridge plus/minus of player impact at Majors + S-Tier events).

``matchup_features(state, a, b, map, ...)`` turns a state into the feature vector
for "team a vs team b on map m". Every feature is an A - B difference, so swapping
teams flips the sign (the model has no intercept, so P(A) = 1 - P(B)).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr

from pickem.data import db

FEATURES = [
    "map_str", "level", "recent", "trend", "pl_level", "pl_match_mean", "pl_match_max",
    "pl_match_min", "pl_open", "awp", "form90", "big", "stability",
]


@dataclass(frozen=True)
class Params:
    window_events: int = 5  # each team's last N tournaments
    half_life_days: float = 60.0  # recency weighting inside the window
    lambda_g: float = 2.0  # ridge on overall team strength
    lambda_d: float = 8.0  # ridge on per-map deviation (shrinks map strength to overall)
    recent_days: int = 30
    trend_shrink: float = 30.0
    conceded_shrink: float = 15.0  # shrink opponent "conceded" levels
    style_bandwidth: float = 1.0  # similarity kernel width (in z-score units)
    matchup_shrink: float = 4.0  # shrink matchup scores toward 0 (weighted maps)
    form_days: int = 90
    big_ridge: float = 8.0  # ridge penalty for big-stage player impacts
    big_min_tier: int = 1  # events with tier <= this (or Majors) count as big

    def key(self) -> tuple:
        return tuple(asdict(self).values())


# ---------------------------------------------------------------- data store


class Store:
    """All tables loaded once into pandas, with integer day numbers."""

    def __init__(self, con):
        self.con = con
        self.maps = con.execute("""
            SELECT m.*, e.tier, e.is_major, coalesce(m.lan, e.lan) AS lan_any
            FROM maps m LEFT JOIN events e USING (event_key)
            WHERE m.rounds_a IS NOT NULL AND m.rounds_b IS NOT NULL
        """).df()
        self.pms = con.execute("SELECT * FROM player_map_stats").df()
        self.roles = con.execute("SELECT * FROM player_roles").df()
        self.lineups = con.execute("SELECT * FROM lineups").df()
        self.events = con.execute("SELECT * FROM events").df()
        self.pws = con.execute("SELECT * FROM player_window_stats").df()
        self.tms = con.execute("SELECT * FROM team_map_stats").df()
        self._prep()

    @staticmethod
    def _day(s) -> np.ndarray:
        return (pd.to_datetime(s).values.astype("datetime64[D]").astype(np.int64))

    def _prep(self):
        m = self.maps
        m["day"] = self._day(m["date"])
        ra, rb = m["rounds_a"].astype(float), m["rounds_b"].astype(float)
        m["y"] = np.log((ra + 1) / (rb + 1))  # logit of smoothed round share
        m["win_a"] = (ra > rb).astype(np.int8)
        m["is_big"] = (m["is_major"].fillna(False).astype(bool)) | (m["tier"].fillna(9) <= 1)
        self.maps = m.reset_index(drop=True)
        # long format: one row per (map, team side)
        a = m[["map_key", "event_key", "day", "map", "team_a", "team_b", "y"]].rename(
            columns={"team_a": "team", "team_b": "opp"})
        b = m[["map_key", "event_key", "day", "map", "team_b", "team_a", "y"]].rename(
            columns={"team_b": "team", "team_a": "opp"})
        b["y"] = -b["y"]
        self.long = pd.concat([a, b], ignore_index=True)
        p = self.pms
        if not p.empty:
            p["day"] = self._day(p["date"])
            p["rounds"] = p["rounds"].clip(lower=1)
            p["open_diff"] = (p["opening_kills"] - p["opening_deaths"]) / p["rounds"]
        self.pms = p
        self.maps_list = sorted(self.maps["map"].dropna().unique().tolist())

    def lineup_at(self, team: str, day: int) -> list[str]:
        """Latest five players for a team before ``day`` (from match data, else lineups)."""
        p = self.pms
        if not p.empty:
            rows = p[(p["team"] == team) & (p["day"] < day)]
            if not rows.empty:
                last = rows[rows["day"] == rows["day"].max()]
                # the last map's five; if a stand-in, it still reflects reality
                players = last.groupby("player")["map_key"].count().sort_values(
                    ascending=False).index.tolist()
                return players[:5]
        lu = self.lineups
        if not lu.empty:
            d = pd.Timestamp(np.datetime64(day, "D"))
            cur = lu[(lu["team"] == team) & (pd.to_datetime(lu["joined"]) <= d)
                     & (lu["left_date"].isna() | (pd.to_datetime(lu["left_date"]) > d))
                     & (~lu["is_standin"].fillna(False).astype(bool))]
            return cur["player"].tolist()[:5]
        return []

    def roles_at(self, day: int) -> dict[str, str]:
        r = self.roles
        if r.empty:
            return {}
        d = pd.Timestamp(np.datetime64(day, "D"))
        cur = r[(pd.to_datetime(r["from_date"]) <= d)
                & (r["to_date"].isna() | (pd.to_datetime(r["to_date"]) > d))]
        return dict(zip(cur["player"], cur["primary_role"]))


def to_day(d: date | str) -> int:
    return int(np.datetime64(str(d), "D").astype(np.int64))


# ---------------------------------------------------------------- state


@dataclass
class State:
    as_of: int
    params: Params
    teams: list[str]
    maps: list[str]
    g: dict[str, float]
    d: dict[tuple[str, str], float]
    recent: dict[str, float]
    trend: dict[str, float]
    style: dict[str, np.ndarray]
    player_level: dict[str, float]
    player_rows: dict[str, tuple]  # player -> (opp_style[k, s], adj[k], open_adj[k], w[k])
    form90: dict[str, float]
    roles: dict[str, str]
    big_beta: dict[str, float]
    team_share: dict[str, dict[str, float]]  # team -> player -> share of window maps
    window_maps: pd.DataFrame = field(repr=False, default=None)

    def map_strength(self, team: str, m: str) -> float:
        return self.g.get(team, 0.0) + self.d.get((team, m), 0.0)

    @cached_property
    def _style_dim(self) -> int:
        return next(iter(self.style.values())).shape[0] if self.style else 3

    def matchup(self, player: str, opp: str) -> tuple[float, float]:
        """Style-weighted opponent-adjusted rating and opening-duel scores of ``player``
        against teams that play like ``opp``."""
        rows = self.player_rows.get(player)
        if rows is None:
            return 0.0, 0.0
        z_opp, adj, oadj, w = rows
        zb = self.style.get(opp)
        if zb is None:
            k = w
        else:
            dist2 = ((z_opp - zb[None, :]) ** 2).sum(axis=1)
            k = w * np.exp(-dist2 / (2 * self.params.style_bandwidth ** 2))
        den = k.sum() + self.params.matchup_shrink
        return float((k * adj).sum() / den), float((k * oadj).sum() / den)


def _window_mask(store: Store, day: int, n_events: int) -> pd.Series:
    """Maps in the last ``n_events`` tournaments of either team, before ``day``."""
    lg = store.long[store.long["day"] < day]
    if lg.empty:
        return pd.Series(False, index=store.maps.index)
    last = lg.groupby(["team", "event_key"])["day"].max().reset_index()
    last["rk"] = last.groupby("team")["day"].rank(method="first", ascending=False)
    keep = last[last["rk"] <= n_events][["team", "event_key"]]
    kept = lg.merge(keep, on=["team", "event_key"])["map_key"].unique()
    return store.maps["map_key"].isin(kept) & (store.maps["day"] < day)


def _solve_bt(wm: pd.DataFrame, maps: list[str], p: Params, day: int):
    teams = sorted(set(wm["team_a"]) | set(wm["team_b"]))
    ti = {t: i for i, t in enumerate(teams)}
    mi = {m: i for i, m in enumerate(maps)}
    nT, nM = len(teams), len(maps)
    n = len(wm)
    if n == 0:
        return teams, {}, {}, np.array([])
    w = 0.5 ** ((day - wm["day"].values) / p.half_life_days)
    sw = np.sqrt(w)
    a = wm["team_a"].map(ti).values
    b = wm["team_b"].map(ti).values
    m = wm["map"].map(mi).values
    rows = np.repeat(np.arange(n), 4)
    cols = np.stack([a, b, nT + a * nM + m, nT + b * nM + m], axis=1).ravel()
    vals = np.stack([sw, -sw, sw, -sw], axis=1).ravel()
    X = coo_matrix((vals, (rows, cols)), shape=(n, nT + nT * nM))
    R = coo_matrix(
        (np.concatenate([np.full(nT, np.sqrt(p.lambda_g)), np.full(nT * nM, np.sqrt(p.lambda_d))]),
         (np.arange(nT + nT * nM), np.arange(nT + nT * nM))),
        shape=(nT + nT * nM, nT + nT * nM))
    A = vstack([X, R]).tocsr()
    yv = np.concatenate([wm["y"].values * sw, np.zeros(nT + nT * nM)])
    sol = lsqr(A, yv, atol=1e-8, btol=1e-8, iter_lim=5000)[0]
    gv = sol[:nT]
    dv = sol[nT:].reshape(nT, nM)
    g = {t: float(gv[ti[t]]) for t in teams}
    d = {(t, mm): float(dv[ti[t], mi[mm]]) for t in teams for mm in maps}
    pred = (gv[a] + dv[a, m]) - (gv[b] + dv[b, m])
    return teams, g, d, wm["y"].values - pred


def build_state(store: Store, as_of: date | str | int, p: Params = Params(),
                big_rows: pd.DataFrame | None = None) -> State:
    day = as_of if isinstance(as_of, (int, np.integer)) else to_day(as_of)
    mask = _window_mask(store, day, p.window_events)
    wm = store.maps[mask].copy()
    maps = store.maps_list
    teams, g, d, resid = _solve_bt(wm, maps, p, day)
    wm["resid"] = resid if len(wm) else []
    wm["w"] = 0.5 ** ((day - wm["day"]) / p.half_life_days) if len(wm) else []

    # ---- component 3a: recent form and trend from residuals (team perspective)
    recent, trend = {}, {}
    if len(wm):
        la = wm[["team_a", "day", "resid", "w"]].rename(columns={"team_a": "team"})
        lb = wm[["team_b", "day", "resid", "w"]].rename(columns={"team_b": "team"})
        lb = lb.assign(resid=-lb["resid"])
        lr = pd.concat([la, lb], ignore_index=True)
        lr["x"] = (lr["day"] - day) / 30.0  # months before as_of (negative)
        for t, grp in lr.groupby("team"):
            x, r, w = grp["x"].values, grp["resid"].values, grp["w"].values
            rec = grp["day"].values >= day - p.recent_days
            recent[t] = float(r[rec].sum() / (rec.sum() + 3.0))
            xc = x - np.average(x, weights=w)
            trend[t] = float((w * xc * r).sum() / ((w * xc * xc).sum() + p.trend_shrink * 0.01))

    # ---- component 2: player matchup vs playstyle
    roles = store.roles_at(day)
    style, player_level, player_rows, form90, team_share = {}, {}, {}, {}, {}
    pms = store.pms
    if not pms.empty and len(wm):
        pr = pms[pms["map_key"].isin(wm["map_key"]) & (pms["day"] < day)].copy()
    else:
        pr = pd.DataFrame()
    if not pr.empty:
        pr["w"] = 0.5 ** ((day - pr["day"]) / p.half_life_days)
        pr["role"] = pr["player"].map(roles).fillna("unknown")
        # team playstyle: aggression, opening success, AWP reliance
        agg = pr.groupby("team").agg(
            od=("opening_kills", "sum"), odd=("opening_deaths", "sum"),
            rounds=("rounds", "sum"), kills=("kills", "sum"),
            awp=("awp_kills", lambda s: s.fillna(0).sum()), n=("map_key", "nunique"))
        sv = pd.DataFrame({
            "aggr": (agg["od"] + agg["odd"]) / agg["rounds"],
            "osucc": agg["od"] / (agg["od"] + agg["odd"]).clip(lower=1),
            "awp": agg["awp"] / agg["kills"].clip(lower=1),
        })
        z = (sv - sv.mean()) / sv.std(ddof=0).replace(0, 1)
        z = z.mul(agg["n"] / (agg["n"] + 5.0), axis=0).fillna(0.0)
        style = {t: z.loc[t].values.astype(float) for t in z.index}
        # opponent "conceded" levels (overall and per role), shrunk
        mu_r = np.average(pr["rating"], weights=pr["w"])
        mu_o = np.average(pr["open_diff"], weights=pr["w"])
        pr["dr"] = pr["rating"] - mu_r
        pr["do"] = pr["open_diff"] - mu_o
        k = p.conceded_shrink

        def shrunk(df, cols, col):
            gsum = (df[col] * df["w"]).groupby([df[c] for c in cols]).sum()
            wsum = df["w"].groupby([df[c] for c in cols]).sum()
            return gsum / (wsum + k)

        c_r = shrunk(pr, ["opponent"], "dr")
        c_o = shrunk(pr, ["opponent"], "do")
        pr["c_r"] = pr["opponent"].map(c_r).fillna(0.0)
        pr["c_o"] = pr["opponent"].map(c_o).fillna(0.0)
        pr["dr2"] = pr["dr"] - pr["c_r"]
        pr["do2"] = pr["do"] - pr["c_o"]
        cr_role = shrunk(pr, ["opponent", "role"], "dr2")
        co_role = shrunk(pr, ["opponent", "role"], "do2")
        idx = pd.MultiIndex.from_arrays([pr["opponent"], pr["role"]])
        pr["adj"] = pr["dr2"] - cr_role.reindex(idx).fillna(0.0).values
        pr["oadj"] = pr["do2"] - co_role.reindex(idx).fillna(0.0).values
        for pl, grp in pr.groupby("player"):
            zo = np.stack([style.get(o, np.zeros(3)) for o in grp["opponent"]])
            player_rows[pl] = (zo, grp["adj"].values, grp["oadj"].values, grp["w"].values)
            player_level[pl] = float((grp["w"] * grp["adj"]).sum()
                                     / (grp["w"].sum() + p.matchup_shrink))
        recent90 = pr[pr["day"] >= day - p.form_days]
        form90 = recent90.groupby("player")["rating"].mean().to_dict()
        tm = pr.groupby("team")["map_key"].nunique()
        pm = pr.groupby(["team", "player"])["map_key"].nunique()
        for (t, pl), n in pm.items():
            team_share.setdefault(t, {})[pl] = float(n / tm[t])
    if not store.pws.empty:  # 90-day HLTV aggregates fill gaps
        pws = store.pws[Store._day(store.pws["window_end"]) <= day]
        for pl, r in pws.sort_values("window_end").groupby("player")["rating"].last().items():
            form90.setdefault(pl, float(r))

    # ---- component 3b: big-stage factor (ridge plus/minus over player lineups)
    big_beta = {}
    if big_rows is not None and not big_rows.empty:
        br = big_rows[big_rows["end_day"] < day]
        if not br.empty:
            big_beta = _rapm(br, p.big_ridge)

    return State(day, p, teams, maps, g, d, recent, trend, style, player_level, player_rows,
                 form90, roles, big_beta, team_share, wm)


def _rapm(rows: pd.DataFrame, ridge: float) -> dict[str, float]:
    players = sorted({pl for lu in rows["lineup"] for pl in lu})
    pi = {pl: i for i, pl in enumerate(players)}
    n, k = len(rows), len(players)
    X = np.zeros((n, k))
    for i, lu in enumerate(rows["lineup"]):
        for pl in lu:
            X[i, pi[pl]] = 1.0
    w = rows["n"].values.astype(float)
    y = rows["overperf"].values
    A = X.T @ (X * w[:, None]) + ridge * np.eye(k)
    beta = np.linalg.solve(A, X.T @ (w * y))
    return {pl: float(beta[pi[pl]]) for pl in players}


def big_event_rows(store: Store, p: Params) -> pd.DataFrame:
    """One row per (team, big event): over-performance vs ratings at event start, and the
    lineup that played. Input to the big-stage plus/minus."""
    m = store.maps
    big = m[m["is_major"].fillna(False).astype(bool) | (m["tier"].fillna(9) <= p.big_min_tier)]
    out = []
    for ek, ev in big.groupby("event_key"):
        start = int(ev["day"].min())
        st = build_state(store, start, p)
        if not st.g:
            continue
        pred = np.array([st.map_strength(a, mm) - st.map_strength(b, mm)
                         for a, b, mm in zip(ev["team_a"], ev["team_b"], ev["map"])])
        res = ev["y"].values - pred
        per = pd.concat([
            pd.DataFrame({"team": ev["team_a"].values, "r": res}),
            pd.DataFrame({"team": ev["team_b"].values, "r": -res}),
        ]).groupby("team")["r"].agg(["mean", "count"])
        pms = store.pms
        evp = pms[pms["map_key"].isin(ev["map_key"])] if not pms.empty else pms
        for t, row in per.iterrows():
            if evp.empty:
                continue
            lu = (evp[evp["team"] == t].groupby("player")["map_key"].count()
                  .sort_values(ascending=False).index.tolist()[:5])
            if len(lu) < 5:
                continue
            out.append(dict(team=t, event_key=ek, end_day=int(ev["day"].max()),
                            overperf=float(row["mean"]), n=int(row["count"]), lineup=lu))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- features


def team_profile(state: State, team: str, lineup: list[str], opp: str) -> dict[str, float]:
    lu = [pl for pl in lineup if pl]
    match = [state.matchup(pl, opp) for pl in lu] or [(0.0, 0.0)]
    mr = np.array([m[0] for m in match])
    mo = np.array([m[1] for m in match])
    awp = 0.0
    for pl, m in zip(lu, match):
        if state.roles.get(pl) == "awper":
            awp = m[0]
            break
    share = state.team_share.get(team, {})
    f90 = [state.form90[pl] for pl in lu if pl in state.form90]
    return dict(
        level=state.g.get(team, 0.0),
        recent=state.recent.get(team, 0.0),
        trend=state.trend.get(team, 0.0),
        pl_level=float(np.mean([state.player_level.get(pl, 0.0) for pl in lu])) if lu else 0.0,
        pl_match_mean=float(mr.mean()), pl_match_max=float(mr.max()),
        pl_match_min=float(mr.min()), pl_open=float(mo.mean()), awp=awp,
        form90=float(np.mean(f90) - 1.0) if f90 else 0.0,
        big=float(sum(state.big_beta.get(pl, 0.0) for pl in lu)),
        stability=float(np.mean([share.get(pl, 0.0) for pl in lu])) if (lu and share) else 0.0,
    )


def matchup_features(state: State, a: str, b: str, m: str, lineup_a: list[str],
                     lineup_b: list[str], big_event: bool,
                     profiles: dict | None = None) -> np.ndarray:
    pa = profiles[(a, b)] if profiles else team_profile(state, a, lineup_a, b)
    pb = profiles[(b, a)] if profiles else team_profile(state, b, lineup_b, a)
    f = {"map_str": state.map_strength(a, m) - state.map_strength(b, m)}
    for k in FEATURES[1:]:
        f[k] = pa[k] - pb[k]
    if not big_event:
        f["big"] = 0.0
    return np.array([f[k] for k in FEATURES])


# ---------------------------------------------------------------- training rows


def checkpoint_events(store: Store, before_day: int, min_history_days: int = 90) -> pd.DataFrame:
    m = store.maps
    first = m["day"].min() if len(m) else 0
    ev = m.groupby("event_key").agg(start=("day", "min"), end=("day", "max")).reset_index()
    return ev[(ev["start"] >= first + min_history_days) & (ev["end"] < before_day)].sort_values(
        "start")


def training_rows(store: Store, before: date | str | int, p: Params,
                  big_rows: pd.DataFrame | None = None, cache: dict | None = None
                  ) -> pd.DataFrame:
    """Feature rows for every map of every event that ended before ``before``.

    Each event's features are computed as of that event's start date.
    ``cache`` (event_key -> DataFrame) avoids recomputing across backtest folds.
    """
    day = before if isinstance(before, (int, np.integer)) else to_day(before)
    out = []
    for _, ev in checkpoint_events(store, day).iterrows():
        ck = (ev["event_key"], p.key())
        if cache is not None and ck in cache:
            out.append(cache[ck])
            continue
        df = _event_rows(store, ev, p, big_rows)
        if cache is not None:
            cache[ck] = df
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _event_rows(store: Store, ev, p: Params, big_rows) -> pd.DataFrame:
    st = build_state(store, int(ev["start"]), p, big_rows)
    em = store.maps[store.maps["event_key"] == ev["event_key"]]
    pms = store.pms
    lineup_by_map = {}
    if not pms.empty:
        sub = pms[pms["map_key"].isin(em["map_key"])]
        for (mk, t), grp in sub.groupby(["map_key", "team"]):
            lineup_by_map[(mk, t)] = grp["player"].tolist()
    lu_cache: dict[str, list[str]] = {}

    def lineup(mk, t):
        if (mk, t) in lineup_by_map:
            return lineup_by_map[(mk, t)]
        if t not in lu_cache:
            lu_cache[t] = store.lineup_at(t, int(ev["start"]))
        return lu_cache[t]

    rows = []
    for r in em.itertuples():
        x = matchup_features(st, r.team_a, r.team_b, r.map, lineup(r.map_key, r.team_a),
                             lineup(r.map_key, r.team_b), bool(r.is_big))
        rows.append((r.map_key, r.event_key, r.day, bool(r.is_major) if r.is_major == r.is_major
                     else False, r.team_a, r.team_b, r.map, int(r.win_a), *x))
    return pd.DataFrame(rows, columns=["map_key", "event_key", "day", "is_major", "team_a",
                                       "team_b", "map", "win_a", *FEATURES])


def days_ago(d: int, n: int) -> int:
    return d - n


def date_of(day: int) -> date:
    return date(1970, 1, 1) + timedelta(days=int(day))


def team_key_list(con, names: list[str]) -> list[str]:
    return [db.team_key(con, n) for n in names]
