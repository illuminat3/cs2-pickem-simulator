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

> Status: implemented and tested on synthetic data; needs real data collected via HLTV AI.
> See [PLAN.md](PLAN.md) for the design and the status of each step.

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

1. **Data collection**: player scoreboards for every map, roles, lineups and map
   stats come from HLTV's AI chat. The tool writes the prompt files, you paste each one
   into HLTV AI and save the reply as a `.md` file, and the tool checks the reply and
   loads it. Liquipedia's API can optionally add more match results.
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

| Phase | Share of budget | What happens |
|---|---|---|
| Hyperparameter tuning | ~60% | Optuna search scored by the recency-weighted Majors backtest (resumable) |
| Final training | ~1 min | Ensemble of 10 models on all data up to the stage start |
| Simulation | rest | 1–5 million simulations, with model uncertainty |
| Pick optimisation | ~1 min | Local search over valid pick sets for P(5+ correct) |
| Backtest report | ~1 min | The final parameters replayed on every past Major stage |

`--budget` sets the total; `--quick` skips tuning (uses the last saved best parameters)
and finishes in a few minutes.

---

## Installation

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
git clone <this repo>
cd cs2-pickem-simulator
uv sync
uv run pytest          # optional: run the test suite
uv run pickem demo     # optional: full run on a synthetic world (~5 min)
```

## Usage

### 1. Collect data with HLTV AI

Player and match data come from HLTV's AI chat, relayed by hand. The tool writes the
prompts, checks the answers and loads them.

```bash
# Every request one stage needs (per-team match stats for the last 5 tournaments,
# plus batched 90-day player stats, map stats, roles and lineups):
uv run pickem hltv stage-requests configs/stages/<major>-stage1.yaml

# For each file in data/hltv_ai/requests/:
#   paste it into HLTV AI, save the reply as data/hltv_ai/responses/<same name>.md
uv run pickem hltv status     # what is still pending
uv run pickem hltv ingest     # validate + load; rejected files say exactly what's wrong

# After ingesting match stats: dates / LAN / tier for every event seen
uv run pickem hltv events     # writes the request(s); paste, save, ingest as above
```

If a reply is rejected (e.g. truncated, missing players, impossible numbers), fix or
regenerate it and run `ingest` again. If the same team or player shows up under two
names, link them: `uv run pickem data alias team "NaVi" "Natus Vincere"`.

### 2. Past Majors (for validation and tuning)

For each past CS2 Major stage, request its results and the data as of its start date:

```bash
uv run pickem hltv request stage_results --major "<Major name>" --stage "Stage 1" \
    --scenario swiss_early --start-date YYYY-MM-DD
# after ingesting, a stage file appears in configs/stages/history/; then:
uv run pickem hltv stage-requests configs/stages/history/<that file>.yaml
```

Older Majors whose format differed (Stage 3 with Bo1 games, Bo3 grand final) use
`--rules swiss_final_legacy` / `--rules playoffs_legacy`.

### 3. Run

```bash
# Copy configs/stages/example.yaml, fill in teams, seeds and (ideally) current players.
# `scenario:` picks the format: swiss_early (Stage 1/2), swiss_final (Stage 3), playoffs.
uv run pickem run configs/stages/<major>-stage1.yaml --budget 3h
uv run pickem run configs/stages/<major>-stage3.yaml --budget 3h
uv run pickem run configs/stages/<major>-playoffs.yaml --budget 3h

uv run pickem run configs/stages/<major>-stage1.yaml --quick   # no tuning, minutes
uv run pickem backtest                                          # backtest report only
```

After a run, results are written to `results/<stage>/<timestamp>/`:

- `report.md`: the recommended picks, their chance of 5+ correct, alternatives,
  every team's probabilities, team profiles and what the model weighs
- `team_probabilities.csv`: P(3-0), P(advance), P(0-3) per team (Swiss) or
  P(semi), P(final), P(win) per team (playoffs)
- `picks.json`: the top pick sets with their chance of reaching the threshold
- `backtest.md`: how the same model would have done on past Majors, against plain Elo
- `probabilities.npz`, `run.log`

Between stages, put the newly qualified teams in a new stage file and run again.
Manual adjustments (stand-in, illness): `rating_nudge` per team in the stage file.

### Optional: Liquipedia

`uv run pickem data update` adds match results and event tiers from Liquipedia's API.
It needs a key from https://api.liquipedia.net in `LIQUIPEDIA_API_KEY`, and a descriptive
`PICKEM_USER_AGENT`. It's optional: HLTV AI data alone is enough.

## Limitations

- The model only knows the stats. It doesn't know about illness, visa problems, last-minute
  stand-ins, or a team "peaking" unless those show up in the data or you put them in the
  stage config as overrides.
- There are only a handful of Majors per year, so the Pick'em-level backtest is noisy.
  Match-level metrics (thousands of matches) are the more reliable signal.
- Data sources can change or block scraping. The data layer is built so a source can be
  swapped out.

## Project layout

See [PLAN.md](PLAN.md) for the code layout, the design of each step and its status.
