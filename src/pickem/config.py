"""Validated configuration: scenario rules and stage definitions."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RULES_DIR = CONFIG_DIR / "rules"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


DEFAULT_BRACKET = [1, 8, 4, 5, 2, 7, 3, 6]


class Scenario(StrEnum):
    SWISS_EARLY = "swiss_early"  # Stage 1 & 2
    SWISS_FINAL = "swiss_final"  # Stage 3
    PLAYOFFS = "playoffs"


class SwissPickemRules(BaseModel):
    three_zero: int = 2
    advance: int = 6
    zero_three: int = 2
    threshold: int = 5  # reward needs >= this many correct


class SwissRules(BaseModel):
    n_teams: int = 16
    wins_to_advance: int = 3
    losses_to_eliminate: int = 3
    # Round 1 pairing: "half" = 1v9, 2v10 ... ; "fold" = 1v16, 2v15 ...
    round1_pairing: str = "half"
    # Normal matches are Bo1 unless all_bo3; deciding matches (advancement or
    # elimination on the line) are Bo3 when bo3_deciding.
    all_bo3: bool = False
    bo3_deciding: bool = True
    # Pairing priority table for record groups of 6 (1-based positions after sorting
    # by Buchholz then seed). Tried in order; first without a rematch wins.
    # Must be verified against the replay tests.
    priority_table_6: list[list[list[int]]] = Field(default_factory=list)
    pickem: SwissPickemRules = SwissPickemRules()

    def best_of(self, wins: int, losses: int) -> int:
        if self.all_bo3:
            return 3
        deciding = wins == self.wins_to_advance - 1 or losses == self.losses_to_eliminate - 1
        return 3 if (self.bo3_deciding and deciding) else 1


class PlayoffPickemRules(BaseModel):
    # Points for a correct pick per round (QF, SF, Final). Threshold on points.
    points: list[int] = [1, 1, 1]
    threshold: int = 5  # placeholder until playoff Pick'em rules are confirmed


class PlayoffRules(BaseModel):
    n_teams: int = 8
    best_of: list[int] = [3, 3, 5]  # QF, SF, grand final
    pickem: PlayoffPickemRules = PlayoffPickemRules()


class Rules(BaseModel):
    scenario: Scenario
    map_pool: list[str]
    swiss: SwissRules | None = None
    playoffs: PlayoffRules | None = None

    @model_validator(mode="after")
    def _check(self) -> Rules:
        if self.scenario == Scenario.PLAYOFFS and self.playoffs is None:
            raise ValueError("playoffs scenario needs a `playoffs:` section")
        if self.scenario != Scenario.PLAYOFFS and self.swiss is None:
            raise ValueError("swiss scenario needs a `swiss:` section")
        return self


class TeamEntry(BaseModel):
    name: str
    seed: int
    players: list[str] = Field(default_factory=list)  # current five; empty = latest lineup
    rating_nudge: float = 0.0  # manual override, in logit units per map


class StageConfig(BaseModel):
    name: str
    major: str
    scenario: Scenario
    start_date: date
    big_event: bool = True
    lan: bool = True
    teams: list[TeamEntry]
    # Playoffs: bracket order as seeds, QF1 = first two, QF2 = next two, ...
    # Default is the rulebook bracket: A = 1v8, 4v5; B = 2v7, 3v6.
    bracket: list[int] | None = None
    # Use a different rules file (e.g. an older Major's format) instead of the
    # scenario default; a name under configs/rules/ without .yaml.
    rules: str | None = None
    map_pool: list[str] | None = None  # overrides the rules file
    # Past stage only: actual results for backtesting, as [team_a, team_b, winner].
    results: list[list[str]] | None = None

    @model_validator(mode="after")
    def _check(self) -> StageConfig:
        seeds = sorted(t.seed for t in self.teams)
        if seeds != list(range(1, len(self.teams) + 1)):
            raise ValueError(f"seeds must be 1..{len(self.teams)}, got {seeds}")
        if self.scenario == Scenario.PLAYOFFS:
            order = self.bracket or DEFAULT_BRACKET[: len(self.teams)]
            if sorted(order) != seeds:
                raise ValueError("bracket must list every seed once")
            self.bracket = order
        return self

    def teams_by_seed(self) -> list[TeamEntry]:
        return sorted(self.teams, key=lambda t: t.seed)


def load_rules(scenario: Scenario | str, name: str | None = None) -> Rules:
    path = RULES_DIR / f"{name or Scenario(scenario).value}.yaml"
    rules = Rules.model_validate(yaml.safe_load(path.read_text()))
    if rules.scenario != Scenario(scenario):
        raise ValueError(f"{path.name} is for {rules.scenario}, not {scenario}")
    return rules


def stage_rules(stage: StageConfig) -> Rules:
    rules = load_rules(stage.scenario, stage.rules)
    if stage.map_pool:
        rules.map_pool = stage.map_pool
    return rules


def load_stage(path: Path | str) -> StageConfig:
    return StageConfig.model_validate(yaml.safe_load(Path(path).read_text()))
