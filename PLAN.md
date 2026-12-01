# Implementation Plan

Build in order. Each step ends with something runnable and testable. Every step has
**Decisions** to settle before implementing it. As decisions are made, record them under
that step as `Decided: ...`.

## Status (2026-12-01)

All steps are implemented and tested on a synthetic world (`uv run pickem demo`). What
remains is **collecting the real data** through HLTV AI (Step 1 workflow) for the past
CS2 Majors and the upcoming stage, then a full run.

| Step | Status |
|---|---|
| 0 Scaffold | done |
| 1 Data collection | done: HLTV AI request/ingest/validation, DuckDB, optional Liquipedia adapter (untested against the live API, needs a key) |
| 2 Rating system | done: all three components |
| 3 Features | done, with a no-leakage test |
| 4 Match model | done: logistic ensemble + LightGBM challenger, temperature calibration, veto → Bo1/Bo3/Bo5 |
| 5 Simulators | done: `swiss_early`, `swiss_final`, `playoffs`; pairing logic checked against the Valve rulebook |
| 6 Optimiser | done |
| 7 Backtest | done (vs plain Elo) |
| 8 Tuning | done (Optuna, resumable, state stored next to the database) |
| 9 End-to-end run | done (`pickem run`, `pickem demo`) |

### Changes from the original plan, made during implementation
- **No `team_style` request.** Playstyle vectors are derived from `match_player_stats`
  (aggression = opening duels per round, opening success, AWP kill share). This saves
  requests and gives style vectors for *every* opponent, not just stage participants.
  Pace and CT/T bias can be added if HLTV AI provides them reliably.
- **New request kinds:** `stage_results` (past stage seeds and results; writes a history
  stage file) and `events` (dates, LAN, Major, tier for every event seen).
- **Liquipedia is optional.** HLTV AI data alone drives the pipeline; vetoes are modelled
  from `team_map_stats` pick/ban rates (or map strengths when those are missing), so
  no veto table is needed.
- **pandas** instead of polars (simpler with DuckDB/scikit-learn).
- **Recency inside the window** uses a half-life in days (tuned), not in tournaments,
  because the map-strength fit is joint across all teams.
- **Rulebook check:** Valve's Major Supplemental Rulebook confirms round 1 pairing
  (1v9 …), highest-vs-lowest-available pairing for rounds 2–3, the 15-row priority
  table for groups of 6, Difficulty = sum of opponents' (wins − losses), and the
  playoff bracket 1v8, 4v5 | 2v7, 3v6. The rulebook text still describes Stage 3 as
  Bo1 except deciding matches and an all-Bo3 playoff. The current format (all-Bo3
  Stage 3, Bo5 final) is the default; `swiss_final_legacy` / `playoffs_legacy` cover
  older Majors. The pairing-replay check runs automatically whenever a past stage is
  loaded for the backtest.

## Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Best ML ecosystem; one language end to end |
| Env / packaging | uv | Fast, reproducible lockfile |
| Data frames | pandas | Works directly with DuckDB and scikit-learn |
| Storage | DuckDB file + raw HTML/JSON cache | Single-file analytical DB, SQL for features |
| Match model | LightGBM (+ logistic baseline) | Strong on tabular data, fast, handles missing values |
| Calibration | scikit-learn isotonic / Platt | Probabilities must be honest for simulation |
| Tuning | Optuna | Time-budgeted search, pruning, resumable |
| Simulation | NumPy + Numba | Millions of Swiss runs in minutes |
| CLI | Typer | Simple subcommands |
| Config | YAML + pydantic | Validated stage/rule definitions |
| Tests | pytest | Mainly for the Swiss engine and leakage checks |

## Layout

```
src/pickem/
  cli.py                 # pickem data | hltv | run | backtest | demo
  config.py              # pydantic: scenario rules + stage files
  pipeline.py            # end-to-end run and report (Step 9)
  tune.py                # Optuna tuning (Step 8)
  data/
    db.py                # DuckDB schema, name normalisation, aliases
    synthetic.py         # synthetic world for tests/demo
    sources/
      liquipedia.py      # optional LPDB adapter
      hltv_ai/           # schemas, prompt generator, ingest + validation
  features/state.py      # rating components + matchup features (Steps 2-3)
  model/
    train.py             # logistic ensemble / LightGBM, calibration (Step 4)
    series.py            # veto sampling, Bo-N series probability
    predict.py           # P[member, i, j, format] for a stage
    elo.py               # yardstick baseline
  sim/
    swiss.py             # Numba Swiss engine (swiss_early, swiss_final)
    playoffs.py          # Numba 8-team bracket
    replay.py            # step-by-step runner: replay checks, standings
  optimise/pickem.py     # Swiss + bracket pick optimisers (Step 6)
  backtest/runner.py     # Majors backtest + report (Step 7)
configs/
  rules/                 # swiss_early, swiss_final, playoffs (+ *_legacy)
  stages/                # example.yaml, history/ (past stages with results)
data/                    # gitignored: duckdb, hltv_ai requests/responses, tuning state
results/                 # gitignored: run outputs
tests/
```

---

## Step 0 — Project scaffold

**Goal:** an empty but runnable project.

- `uv init`, `pyproject.toml`, `src/pickem` package, Typer CLI with stub subcommands
  (`data update`, `run`, `backtest`).
- ruff + pytest configured; `.gitignore` for `data/`, `results/`.
- `configs/stages/example.yaml` showing the stage schema.

**Done when:** `uv run pickem --help` works and `pytest` passes (zero tests).

**Decisions:** none of substance.

---

## Step 1 — Data collection

**Goal:** a local DuckDB holding, for each Major stage, every participant's recent CS2 history.

Tables (minimum):
- `teams(team_id, name, region)`
- `players(player_id, nickname, country)`
- `matches(match_id, date, event_id, team1_id, team2_id, best_of, lan, winner_id)`
- `maps(match_id, map_number, map_name, picked_by, team1_rounds, team2_rounds, winner_id)`
- `vetoes(match_id, step, team_id, action, map_name)`
- `player_map_stats(match_id, map_number, player_id, team_id, kills, deaths, adr, kast, rating, opening_kills, opening_deaths, awp_kills, clutches_won, ...)`
- `rosters(team_id, player_id, from_date, to_date)` (derived from lineups seen in matches)
- `events(event_id, name, tier, start_date, end_date, lan, is_major)`
- `player_roles(player_id, team_id, role, from_date, to_date)`

**Decided: data sources (hybrid).**
- **HLTV AI (via a person relaying prompts by hand)** for data that needs few requests and
  is rich in stats: aggregated player stats per time window, player roles, team
  lineups/roster changes, and per-team map stats.
- **Liquipedia API (automated)** for bulk structured data: match results, map scores,
  vetoes, events, and Major Swiss ground truth. It is also used to cross-check what the
  HLTV AI returns.

### HLTV AI request/response workflow

```
data/hltv_ai/
  requests/   0001_player_stats_2026Q3.md   <- generated by `pickem hltv request ...`
  responses/  0001_player_stats_2026Q3.md   <- you paste the AI's answer here
```

1. `pickem hltv request <kind> [--period ...] [--teams ...]` writes a numbered prompt
   file. Every prompt:
   - asks for the answer **only** as a fenced ```csv block with a fixed header
     (one schema per request kind, defined in code)
   - states the exact time window, event filter and what to do with missing values (`NA`)
   - asks for the HLTV match/player IDs where possible, so rows can be joined reliably
   - is small enough that the AI is unlikely to truncate it (e.g. one team or ~20 players
     per request)
2. You paste the prompt into HLTV AI and save the reply to `responses/` with the same filename.
3. `pickem hltv ingest` parses every new response, validates it, and loads it into DuckDB.
   Requests with no response yet are listed as pending.
4. Validation (rejects the file with a clear message, never loads partial data):
   - header matches the schema; types parse; values are in plausible ranges (rating
     0.3–2.0, KAST 0–100%, ADR 30–150)
   - row count matches what was asked for (e.g. 5 players per team)
   - cross-check against Liquipedia: lineups and maps played match known results
   - flags if a response repeats an earlier response word for word (copy/paste mistake)
5. Responses are kept forever. Re-ingesting is idempotent. Each row records the request
   it came from.

Request kinds (first pass):
- `player_stats`: per player, **90 days before the stage start**: maps, rating, ADR,
  KAST, impact, opening kill/death rate, clutch %, AWP kills/round
- `match_player_stats`: per team, every map in its **last 5 tournaments**: opponent,
  map, score, and per-player rating / ADR / KAST / opening kills & deaths / AWP kills.
  Needed to score each match against the opponent faced (see Step 3). This is the
  biggest request kind: one request per team, split per tournament if the reply gets cut off.
- `roles`: per player: primary/secondary role, IGL flag, date range
- `lineups`: per team: roster history with join/leave dates and stand-ins
- `team_maps`: per team, 90 days before the stage: per-map played / win % / pick % / ban %
- `team_style`: per team, 90 days before the stage: playstyle stats (opening duel
  attempt rate, trade-kill %, AWP kill share, CT/T round win %, pistol win %, pace, utility
  damage). Batched several teams per request. See Step 2, component 2.

Rough request volume (**accepted**): per Major stage ~16 teams × (`match_player_stats` + `lineups`)
plus a few batched `player_stats` / `roles` / `team_maps` requests, so **~35–50 per
stage**. Teams that appear in several stages of one Major can reuse their data. The
backtest needs this for every past CS2 Major stage, done once.

Tasks:
1. Liquipedia adapter: `fetch_results(since)`, `fetch_match(match_id)`, raw-response
   cache, rate limiting within their API terms, then load into DuckDB idempotently.
2. HLTV AI prompt generator + schemas + ingester + validator (above).
3. Entity resolution: map team/player names and IDs between Liquipedia and HLTV
   (alias table, with manual overrides).
4. Incremental `pickem data update` (Liquipedia) and `pickem hltv status` (pending requests).
5. Ground truth for past Major stages: teams, seeds, every Swiss result, final records.

**Done when:** for every past CS2 Major stage, and for the upcoming one, the DB holds
each participant's last 5 tournaments (match + per-player map stats), 90-day player and
map stats, roles and lineups, and every past Major Swiss stage is fully reconstructed.

Note: `player_map_stats` is filled from `match_player_stats`. 90-day aggregates go in
`player_window_stats(player_id, window_start, window_end, ...)`.

**Decided:**
- **History: CS2 only** (September 2023 onwards). No CS:GO data.
- **Validation ground truth: Majors only.** Only Major stages are used to backtest and
  score the model (Step 7).
- **Team/player data scope: each team's last 5 tournaments** before the stage, of any
  tier. Each match in them is scored against the strength of the opponent (Step 3), so
  beating a tier-2 team counts for less than beating a top team.
- **Player form window: 90 days** before the stage start.
- **Roles: trust HLTV.** Roles from the `roles` request are used as given, with no
  stats-based override and no hand-edited file.

---

## Step 2 — Team rating system (custom)

**Goal:** our own rating system that scores a *specific matchup on a specific map*
(team A vs team B on map M), instead of a single number per team. It has three
components, each computed point-in-time from data before `as_of_date`.

### Component 1 — Map performance

How strong a team is **on each map**, judged against how hard each opponent is **on
that same map**, not against the opponent's overall rank.

- For each map M, solve a paired-comparison model (Bradley-Terry style) over all maps
  of M played in the data window. Each result is the round share, not just win/loss.
  This gives `map_strength[team, M]`.
- Opponent difficulty is the opponent's `map_strength` on M. Beating a top-5 team on
  its worst map earns little; beating a weaker team on its best map earns a lot.
- Teams with few maps on M are shrunk toward their overall strength across all maps.
- Recency-weighted within the last-5-tournaments window. Map pick/ban rates from
  `team_maps` show which maps a team actually avoids.

Output: `map_score(A, B, M) = map_strength[A, M] − map_strength[B, M]`

### Component 2 — Player matchup vs playstyle

How well each player has done recently **against teams that play like the upcoming
opponent**.

1. **Team playstyle vector** (90-day, from the new `team_style` request): e.g. opening
   duel attempt rate (aggression), trade-kill %, AWP kill share, CT vs T round win %,
   pistol win %, average round time/pace if available, utility damage per round.
   Normalised across teams.
2. **Style similarity:** for the upcoming opponent B, weight each of player p's past
   maps by how similar that map's opponent was to B in playstyle (kernel weighting on
   the style vectors). Past opponents that play like B count most.
3. **Player matchup score:** p's opponent-adjusted stats (Step 3 scoring: rating, ADR,
   KAST, opening duels, AWP impact), weighted by style similarity and shrunk toward
   p's overall adjusted level when there are few similar matches.
4. **Role-aware:** compare each role with the same role on the other side, e.g. A's AWPer
   against how AWPers have done vs teams like B, and B's AWPer the same way.
5. Combined into a team total over the current five (mean, plus max for star power and
   min for the weakest player).

Output: `player_score(A, B) = team_matchup(A vs style of B) − team_matchup(B vs style of A)`

### Component 3 — Team form & big-stage factor

- **General form:** opponent-adjusted round share over the last 5 tournaments.
- **Trend:** slope of adjusted performance across those tournaments, recency-weighted
  (rising vs fading).
- **Big-stage factor:** how much each player lifts or drags their team's performance at
  **big tournaments** (Majors + Liquipedia S-Tier events), across all of CS2
  history. This ignores the last-5-tournaments limit, because it is a career trait.
  - For each team at each big event: over-performance = actual opponent-adjusted
    result minus what its pre-event rating predicted.
  - That over-performance is shared out across the players on the roster with a
    ridge-regularised plus/minus regression (RAPM-style), so each player's factor is
    their **impact on team performance** at big events. Players who move between teams
    give the data needed to separate one player's effect from their teammates'.
  - **No special IGL weighting.** If an IGL like karrigan really lifts teams at Majors,
    it shows up in their own impact factor.
  - The team's factor is the sum over its current five. The ridge penalty keeps
    players with few big events near 0. Only applied when the upcoming event is a big
    tournament (always true for Majors).
  - Sources: event results and tiers from Liquipedia, rosters from HLTV `lineups`.
    No extra HLTV requests.
- **Roster stability:** a penalty when a team has new players or a stand-in.

Output: `form_score(A, B)` = differences in form, trend, big-stage factor, and stability.

### Combining

`P(A wins map M) = σ(w₁·map_score + w₂·player_score + w₃·form_score + bias terms)`

- Weights are **learned** (regularised logistic regression on historical maps). They
  are then tuned in Step 8 against the Majors-only backtest.
- Each component's sub-parameters (shrinkage strengths, recency decay, style kernel
  width, big-stage ridge penalty) are hyperparameters for Step 8.
- This is the **primary model**. Step 4 adds calibration, the veto/series logic,
  and LightGBM as a competing model trained on the same component features. LightGBM
  only replaces the primary model if it wins the backtest.

### Baseline

A plain Elo (team-level, map by map) is kept **only as a yardstick**. The custom
system has to beat it on the Majors backtest or we know something is wrong.

**Done when:** all three components compute point-in-time for any (A, B, M, date); the
combined rating beats plain Elo on held-out Major matches.

**Decided:**
- **Style matching: continuous similarity weighting** (kernel on normalised style
  vectors), not named archetypes.
- **Large tournament = Majors + top-tier events** (Liquipedia S-Tier).
- **No IGL weighting.** The big-stage factor measures each player's impact on team
  performance at big events (ridge plus/minus), and every role is treated the same.

**Decisions (left for implementation):** which style dimensions HLTV AI can
reliably provide. Confirm this after the first `team_style` responses come back.

---

## Step 3 — Feature engineering (point-in-time)

**Goal:** `build_features(team_a, team_b, map, as_of_date)` returns a single vector,
using only data strictly before `as_of_date`.

### Opponent-adjusted match scoring (core idea)

Raw stats are misleading: a 1.30 rating against a weak team is worth less than a 1.05
against a top team. Every map in a team's last 5 tournaments is scored relative to what
was **expected against that opponent**:

- **Team result:** actual round share minus the round share expected from the two
  teams' map strengths (Step 2, component 1). Positive means they outperformed the expectation for that opponent.
- **Player stats:** each stat compared to what that opponent normally *concedes*. For
  example, player rating minus the average rating opponents usually post against that
  team, and opening-duel win % minus the opponent's usual opening-duel loss rate.
- **Role vs role:** a player's stats compared to what the opponent's *same-role* player
  normally allows. For example, AWPer A's AWP kills compared with what AWPer B's team
  usually gives up. This shows each team's strengths and weaknesses by role.
- **Map:** the same adjustment per map, so a win on a map that the opponent is strong
  on counts for more.

Opponent strength and the adjusted scores depend on each other, so they are solved
together by iterating until the numbers stop changing (like KenPom-style adjusted
efficiency). Each match is then weighted by recency within the 5-tournament window.

Feature groups (all computed as A − B differences, plus selected raw values):
- **Team form:** rating, opponent-adjusted round share over the last 5 tournaments,
  adjusted per-tournament trend (improving/declining), LAN results, days since last
  match, roster stability (days the current five have played together).
- **Players:** opponent-adjusted rating / ADR / KAST / opening duel / AWP impact from
  the last 5 tournaments, plus 90-day raw form, for each player in the *current*
  lineup. Aggregated as team mean, max (star power), and min (weak link).
- **Strength vs weakness matchups:** for each role and each map, how A's adjusted
  strength compares with B's adjusted weakness, and the other way round.
- **Roles:** per-role strength (e.g. AWPer rating, entry opening success) and role-vs-role
  matchups (AWPer A vs AWPer B), plus flags for missing roles and stand-ins.
- **Maps:** per-map win rate (shrunk toward the team's overall rate), map pick/ban
  frequency, and the map's CT/T bias.
- **Context:** Bo1 vs Bo3, LAN, event tier, Major stage.

**Leakage guard:** a test asserts no feature row uses a match dated ≥ `as_of_date`.

**Done when:** a full training matrix (one row per historical map) builds in < 5 min.

**Decided:** recency weighting within the 5-tournament window, shrinkage strength for
teams with little data, and which player stats to keep are all **tuned in Step 8**, not
fixed by hand. Defaults to start: half-life of 2 tournaments, all stats on.

---

## Step 4 — Match model

**Goal:** calibrated `P(A wins map M vs B)`, and from that, series probabilities.

1. Train LightGBM on map-level rows with time-ordered CV (no shuffling across time).
   Sample weights decay with match age. Training rows are all collected matches
   (Majors alone give only a few hundred). Each row's features are built as of that
   match's date. Validation and tuning score **Major matches only**.
2. Symmetry: train on both orientations (A,B) and (B,A) and average the predictions, so
   P(A beats B) = 1 − P(B beats A).
3. Calibrate on a held-out time slice (isotonic/Platt).
4. **Veto model**: predict each team's likely bans and picks from their history, then
   sample vetoes in simulation.
5. **Series:** Bo1 = the decider map from the veto. Bo3 = A pick, B pick, decider, with
   map probabilities combined.
6. **Uncertainty:** an ensemble of models (bagging or several seeds) so the simulation
   reflects how confident the model actually is.

**Done when:** final model beats plain Elo on time-split held-out log loss, and the
calibration plot is reasonable.

**Decided:**
- **Map-level target.** Series probabilities are built from map probabilities.
- **Frequency-based veto model** from `team_maps` pick/ban rates. A learned veto model is
  deferred to *Later*.
- **Ensemble of ~10 bootstrap models.**

---

## Step 5 — Simulation scenarios

**Goal:** three exact replicas of the Major formats, each run millions of times.

Every stage config names its scenario (`scenario: swiss_early | swiss_final | playoffs`).
The format settings live in `configs/rules/<scenario>.yaml`, so a future rule change is a
config edit, not a code change.

| Scenario | Used for | Teams | Format | Match types | Pick'em |
|---|---|---|---|---|---|
| `swiss_early` | Stage 1, Stage 2 | 16 | Swiss, 3 wins advance / 3 losses out | Bo1, but **Bo3** for advancement/elimination matches (team on 2 wins or 2 losses) | 2 × 3-0, 6 × advance, 2 × 0-3 |
| `swiss_final` | Stage 3 | 16 | Swiss, 3 wins advance / 3 losses out | **All Bo3** | 2 × 3-0, 6 × advance, 2 × 0-3 |
| `playoffs` | Champions stage | 8 | Single elimination: QF → SF → Final | QF/SF **Bo3**, grand final **Bo5** | Bracket picks (see Step 6) |

### Shared engine
- Takes a precomputed **probability matrix** `P[i, j, best_of]` for every team pair
  (with vetoes sampled when the matrix is built). The model is never called inside the hot loop.
- Each simulation run draws a model from the ensemble so that model uncertainty carries
  through to the results.
- Numba-compiled. Target: 1M runs in < 1 min per scenario.

### Swiss (`swiss_early`, `swiss_final`)
- One Swiss engine, configured per scenario: round 1 pairings by seed, later rounds paired
  within each record group by Buchholz (difficulty) then seed, avoiding rematches, using
  the official pairing priority table. The match type for each pairing depends on the
  teams' current record.
- Output per run: final W-L record of every team (int8 `n_sims × 16`).

### Playoffs (`playoffs`)
- 8-team single-elimination bracket. The bracket and seeding come from the stage config
  (filled from the real Stage 3 standings once they're known).
- Output per run: furthest round reached by each team (int8 `n_sims × 8`) plus the
  winner of every bracket slot (so the optimiser can score bracket picks).

**Tests:**
- Swiss: replay every past CS2 Major Swiss stage with the *actual* results forced, and
  assert the engine produces the real pairings round by round.
- Playoffs: replay past brackets and assert matchups and progression match.
- Format: assert Bo1/Bo3 is chosen correctly per scenario and per record.

**Done when:** replay tests pass for all three scenarios on every past CS2 Major, and each
scenario runs 1M sims in < 1 min.

**Decided:**
- **Three scenarios: `swiss_early` (Stage 1/2), `swiss_final` (Stage 3), `playoffs`.**
- Current CS2 Major rules first. Older Majors with different rules get their own rules
  file only if the replay tests need it.

---

## Step 6 — Pick'em optimiser

**Goal:** for any scenario, choose the pick set with the best chance of reaching the
reward threshold over the simulated outcomes.

### Swiss scenarios (`swiss_early`, `swiss_final`)
- Pick'em set: 2 × 3-0, 6 × advance (3-1/3-2), 2 × 0-3, with no team used twice.
- Score each candidate set against every simulation and count correct picks.
- Search: start greedily from marginal probabilities, then local search / simulated
  annealing swapping teams between slots.

### Playoffs (`playoffs`)
- Bracket picks: QF winners → SF winners → champion. Picks must be consistent (a team
  can only be picked to win a semi if it was picked to win its quarter).
- The search space is small (8 teams), so search every consistent bracket.

### Objective (all scenarios)
- **Maximise P(correct ≥ threshold).** Swiss threshold = **5**. Playoff threshold and
  scoring are set in `configs/rules/playoffs.yaml`. Expected correct is only a tiebreak.
- Report: best set, its P(≥ threshold), expected correct, and the top N alternatives.

**Done when:** for each scenario the optimiser reproducibly finds a set at least as good
as the naive "most likely per slot" picks on historical stages.

**Decided:** objective is **P(correct ≥ 5)** for Swiss stages. We are *not* aiming for
10/10 or for the highest expected score. A set with a high floor beats a riskier set with
a higher ceiling. This usually favours safe advancement picks and steers away from
long-shot 3-0 / 0-3 calls unless they also make reaching 5 more likely.

**Open:** playoff Pick'em scoring and reward threshold (grand final is confirmed Bo5). Confirm the current Major
playoff Pick'em rules and put them in `configs/rules/playoffs.yaml`.

---

## Step 7 — Backtesting & validation

**Goal:** a single, trustworthy score for the whole pipeline.

- For each historical Major stage S: rebuild features as of S's start date, train on
  data before S, simulate, optimise, and compare to what actually happened.
- Metrics:
  - match-level: log loss, Brier, accuracy, calibration error (every Major match)
  - stage-level: Brier on P(3-0)/P(advance)/P(0-3) per team, and the Pick'em score and
    whether ≥5 was hit
- **Recency weighting:** each stage's score is weighted by `exp(-age / half_life)`,
  so recent Majors count most.
- Output `backtest.md` with per-stage breakdown and comparison to the baseline.

**Done when:** `pickem backtest` produces the report for all CS2 Majors.

**Decided:**
- **Recency half-life ≈ 9 months** per Major stage (tunable later if needed).
- **Primary tuning objective: recency-weighted log loss on Major matches.** Pick'em
  hit rate (≥5 correct) is reported but not optimised, because with ~15 past stages it is
  too noisy.

---

## Step 8 — Hyperparameter tuning & time budget

**Goal:** use the 2–3 hour window productively.

- Optuna study over: LightGBM params, recency half-lives, rating-system params, shrinkage
  strengths, feature-group toggles.
- Objective: recency-weighted backtest metric from Step 7 (match-level, with features
  cached per stage so each trial is fast).
- Time-budgeted (`--budget 3h`); budget split across phases as in README; persistent
  study in SQLite so runs resume and later runs warm-start.
- Final: retrain best config on all data, then simulate with a large N, then optimise.

**Done when:** a `--budget` run completes end-to-end and beats default params on backtest.

**Decided:** the default budget split follows the README table (~60% tuning, ~20%
simulation, ~10% optimisation, the rest data/training). It can be configured per run.
The search space covers every Step 2/3 hyperparameter plus the combine/LightGBM
parameters. Narrow it if trials turn out too slow.

---

## Step 9 — End-to-end run & reporting

**Goal:** a single command that produces the final answer.

- `pickem run <stage.yaml> --budget 3h` runs: data update → tune → train → simulate → optimise → report.
- `report.md`: probability table, recommended picks with P(≥5), key matchups, notable
  features driving each team (e.g. via SHAP).
- Stage config supports **manual overrides** (stand-in, injured player, rating nudge).
- Checkpointing so a crash in hour 2 doesn't lose the work.

**Done when:** a full run on a past Major stage (pretending it's upcoming) produces a
sensible report.

---

## Later / optional

- Chained stage simulation (Stage 1 → 2 → 3), for picking before earlier stages finish.
- Live update between Swiss rounds (condition on results so far).
- Betting-odds feature or benchmark (market odds are a very strong baseline to compare against).
