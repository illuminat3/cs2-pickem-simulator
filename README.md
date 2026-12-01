# CS2 Pick'em Simulator

Predicts Counter-Strike 2 Major stages and tells you which Pick'em picks give you
the best chance of earning the coin/trophy.

You point it at an upcoming Major stage, leave it running for 2–3 hours, and it gives you:

- each team's chance of going **3-0**, **advancing**, and going **0-3**
- the **recommended Pick'em set**, chosen to maximise the chance of reaching the reward
  threshold, not just the "most likely" pick in each slot:
  - **Stage 1, 2, 3:** two 3-0 picks, six advancing picks and two 0-3 picks, aiming for
    **at least 5 correct**
  - **Playoffs:** a consistent bracket (quarter-final winners → semi-final winners → champion)
- for playoffs, each team's chance of reaching the semi-final, the final, and winning
- a backtest report showing how the model would have done on previous Majors

> Status: planning. See [PLAN.md](PLAN.md) for the implementation roadmap.

---

## How it works

```
 ┌────────────┐   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌────────────┐
 │ 1. Collect │──▶│ 2. Features │──▶│ 3. Match     │──▶│ 4. Simulate  │──▶│ 5. Optimise│
 │   data     │   │ team+player │   │   model (ML) │   │ Swiss stage  │   │   picks    │
 └────────────┘   └─────────────┘   └──────────────┘   └──────────────┘   └────────────┘
                                           ▲                                     │
                                           └──── 6. Backtest on past Majors ◀────┘
                                                 (recency-weighted)
```

1. **Data collection**: match results, map scores and vetoes come from the Liquipedia API
   (automated, cached). Player stats, roles and lineups come from HLTV's AI chat. The tool
   writes the prompt files, you paste each one into HLTV AI and save the reply as a `.md`
   file, and the tool checks the reply and loads it.
2. **Team rating (our own system)**: instead of one number per team, we rate a
   *specific matchup on a specific map*, using only data from before the match. There
   are three parts:
   - **Map performance**: how good each team is on each map, judged against how good
     its opponents were *on that map*. Beating a top team on its worst map counts for
     little.
   - **Player matchups vs playstyle**: how each player has done recently against teams
     that *play like* the upcoming opponent (aggressive, AWP-heavy, trade-based, ...),
     including role against role (AWPer vs AWPer, entry vs entry).
   - **Team form**: how well the team has been playing over its last 5 tournaments
     after accounting for opponent strength, whether that is trending up or down, and a
     **big-stage factor**: each player's measured impact on how their team does at
     Majors and top events compared with expectations. It stays with the player when
     they change team, so a roster gets the big-stage record of the players on it.
3. **Match model**: the three parts are combined with weights learned from past
   matches to give *P(team A wins map X vs team B)*. Map probabilities and a veto
   simulation combine into Bo1 and Bo3 series probabilities. Probabilities are
   calibrated so that "70%" really does mean 70%. A plain Elo rating is kept as a
   yardstick the model must beat.
4. **Simulation**: a Monte Carlo engine plays the stage millions of times. There are
   three scenarios, one for each Major format:

   | Scenario | Stage | Format |
   |---|---|---|
   | `swiss_early` | Stage 1 & 2 | 16-team Swiss; Bo1, with Bo3 for advancement/elimination games |
   | `swiss_final` | Stage 3 | 16-team Swiss; every game Bo3 |
   | `playoffs` | Playoffs | 8-team single-elimination bracket; Bo3, grand final Bo5 |

   Swiss stages use the real seeding, Buchholz-based pairings and no rematches. Each team's fate gets counted.
5. **Pick optimisation**: Pick'em is scored as one combined set of picks, so the best set
   is not just the top teams in each slot. The optimiser searches pick combinations
   against the simulated tournaments and keeps the set with the highest chance of
   reaching 5+ correct.
6. **Backtesting**: the whole pipeline is replayed on past Major stages as if each were
   upcoming. Results are scored by match-level log loss / Brier score and by Pick'em
   success. Recent Majors count for more because the game and meta change. This score is
   what model tuning optimises.

### What the 2–3 hours are spent on

| Phase | Approx. time | What happens |
|---|---|---|
| Data refresh | 5–20 min | Fetch any matches since the last run (cached) |
| Hyperparameter tuning | 60–90 min | Optuna search scored by recency-weighted backtest |
| Final training | ~5 min | Train on all data up to the stage start |
| Simulation | 15–30 min | Millions of Swiss-stage simulations, with model uncertainty |
| Pick optimisation | 10–20 min | Search over valid Pick'em sets |

The time budget is configurable. A `--quick` mode skips tuning and finishes in minutes.

---

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo>
cd cs2-pickem-simulator
uv sync
```

## Usage

```bash
# 1. Pull / update historical data into the local cache
uv run pickem data update            # Liquipedia: results, maps, vetoes

# 1b. Player stats/roles/lineups come from HLTV AI, relayed by hand:
uv run pickem hltv request player_stats --period 2026Q4   # writes data/hltv_ai/requests/NNNN_*.md
#     paste the prompt into HLTV AI, save its reply to data/hltv_ai/responses/<same name>.md
uv run pickem hltv status                                 # shows pending requests
uv run pickem hltv ingest                                 # validates + loads responses

# 2. Describe the upcoming stage (teams + seeds) in a YAML file
#    see configs/stages/example.yaml

# 3. Full run (2–3 hours): tune, train, simulate, optimise
#    The stage file's `scenario:` (swiss_early / swiss_final / playoffs) picks the format.
uv run pickem run configs/stages/<major>-stage1.yaml --budget 3h
uv run pickem run configs/stages/<major>-stage3.yaml --budget 3h
uv run pickem run configs/stages/<major>-playoffs.yaml --budget 3h

# Quick run without tuning (uses last saved best params)
uv run pickem run configs/stages/<major>-stage1.yaml --quick

# Backtest only: how would the model have done on past Majors?
uv run pickem backtest
```

After a run, results are written to `results/<stage>/<timestamp>/`:

- `report.md`: probability table and recommended picks
- `team_probabilities.csv`: P(3-0), P(advance), P(0-3) per team (Swiss) or
  P(semi), P(final), P(win) per team (playoffs)
- `picks.json`: the recommended pick set and its chance of reaching the threshold
- `backtest.md`: validation metrics for the model that was used

Between stages, add the newly qualified teams to a new stage file and run again.

## Limitations

- The model only knows the stats. It doesn't know about illness, visa problems, last-minute
  stand-ins, or a team "peaking" unless those show up in the data or you put them in the
  stage config as overrides.
- There are only a handful of Majors per year, so the Pick'em-level backtest is noisy.
  Match-level metrics (thousands of matches) are the more reliable signal.
- Data sources can change or block scraping. The data layer is built so a source can be
  swapped out.

## Project layout

See [PLAN.md](PLAN.md) for the planned structure and implementation steps.
