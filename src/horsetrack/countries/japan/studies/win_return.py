"""The first Win return study: the betting-time decision, flat ¥100 when p x O >= 1, settled at the
real dividend, against the market nulls and the perfect-price ceiling (#1294, epic #1185).

A study frame (one per decision) has one row per card runner at the decision d: race_id, horse_id,
race_date, meeting_id (the venue on the day, D7's cluster), odds_d (the Win odds the board
available at d displayed, on the 0.1 grid; NaN when the runner has no price there), final_odds
(NaN for a runner scratched after d), won (dead heats co-win), win_dividend (per ¥100 on a winner,
NaN on a loser), starter (False: scratched after d, its bet refunded) and the families' feature
columns. q_d is 1/odds_d normalised over the race's priced runners.

- The policy (frozen, no margin grid): `stakes(p, odds)` is STAKE where p x odds >= 1, else 0 (a
  NaN or infinite p or price is no bet); `place_bets(frame, p, price=)` reads the price's column
  (`PRICE_COLUMNS`: BOARD is odds_d, the playable price; CEILING is final_odds, the
  perfect-foresight ceiling, never playable).
- Settlement: `receipts(frame, stake)` pays a non-starter its stake back (a refund), a winner
  stake / 100 x its own dividend (each co-winner of a dead heat at its own), anything else 0; a
  backed winner without a dividend is a ValueError, never settled at 0. `summarise` adds bets,
  races, meetings, refunds, stakes and receipts into return per ¥100 = 100 x received / staked with
  D7's one-sided bounds: the (1 - level) and level quantiles of the ratio over whole meetings
  resampled (`ratio_bootstrap`).
- `winner_log_loss(frame, p)`: per race -(1/k) sum of ln p over its k winners.
- `matched_stakes(frame, stake, price=, edges=, seed=)`: the market-only bettor matched on odds
  band and volume: per quarter x band of the price's odds (band = the first i with odds <=
  edges[i], else len(edges)) as many STAKE bets as `stake` holds there, drawn uniformly without
  replacement among the cell's priced rows; it never reads an outcome.
- The model (`fit_win_model`, `WinModel`): one within-race conditional logit per decision,
  u = a ln q_d + c era ln q_d + sum beta_j z_j, a and c free (unpenalised; era 1 before
  2014-06-07, entered when the training rows span the reform), z the families' columns filled by
  the decision's declared fill (`missing_values.fit_fill`, flags included) and standardised on
  the training rows; ridge on every z, the late tier's columns and flags at their own late ridge;
  (ridge, late ridge) the grid pair with the lowest pooled inner chronological CV winner log loss
  (`training_span.inner_folds`, every transform refitted inside each inner split), then refitted
  on the fold's training rows. `WinModel.predict` gives p, the race-centred margin f, the
  coefficient b on ln q_d (a + c era) and u = b ln q_d + f; `save` / `load` persist the whole
  pipeline (fills, standardisation, coefficients, decision, training cutoff, source versions) as
  JSON so the same artifact scores live. The calibrated market (CALIBRATED) is the same fit with
  no feature: u = a ln q_d (+ c era ln q_d).
- `build_spec`, `variant_keys`: the pre-registered spec (models x decisions x prices x rules
  variants, failures included, and the betting row: MAIN_MODEL at the board at BET).
- `score_study(frames, spec=, registry=, git_sha=)`: refused (`SpecNotFrozen`) unless the
  registry holds exactly `spec` frozen; per decision the owner's eligibility rule of 2026-12-07
  (#1292, `missing_values_run.drop_ineligible` on odds_d), per scored quarter one fold trained on
  the kept rows at least `embargo_days` before its first day (MAIN_MODEL and CALIBRATED from 2003,
  RECENT_MODEL from 2020-09-26), every model's p on the quarter's kept races, the rule at each
  price, settlement, the nulls, the paired log loss, the fold models exported under
  `model_dir(decision)`, and one registry record per variant. A dropped race is never trained on,
  predicted, bet or settled; a (b) race of a scored quarter reports the stake MAIN_MODEL would
  have placed at the board (`would_be_stake`).

The real run on the feature store is `studies.win_return_run`.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.models.condlogit import fit_conditional_logit
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies.missing_values_run import (
    WINNER_UNPRICED,
    drop_ineligible,
)
from horsetrack.countries.japan.studies.training_span import (
    ERA_START,
    _codes,
    _days,
    _softmax_by_race,
    _winner_loss,
    inner_folds,
)

TICKET = 1294
# v1 (spec sha256 d6db15b2..., 16 failed records) priced the board at d as payout_rate / share,
# which overstates the displayed price under breakage; v2 rebuilds the displayed price (#1294).
# v3 (#1328) is v2's protocol on the store rebuilt under #1288's logged-path rule and #1325's
# history rule (Team-Nave first): the data changed, so it is a new family version.
FAMILY_ID = "japan-win-return-v3"
HYPOTHESIS_ID = "E1294"
STAKE = 100.0
WIN_PAYOUT_RATE = 0.80  # config/jra.yaml: Win takeout 0.20 since 2014-06-07 (every scored race)

MAIN_MODEL = "condlogit_from_2003"
RECENT_MODEL = "condlogit_from_2020_09_26"
MARKET = "market"
CALIBRATED = "calibrated_market"
MODELS = (MAIN_MODEL, RECENT_MODEL, MARKET, CALIBRATED)
FITTED = (MAIN_MODEL, RECENT_MODEL)
MODEL_STARTS = {MAIN_MODEL: date(2003, 1, 1), RECENT_MODEL: date(2020, 9, 26)}
BOARD = "board_at_d"
CEILING = "final_odds_ceiling"
PRICES = (BOARD, CEILING)
PRICE_COLUMNS = {BOARD: "odds_d", CEILING: "final_odds"}
RULE = "p_x_odds_ge_1"
MATCHED = "matched_market_bettor"
CASH = "cash"
DECISIONS = ("BET", "T-3", "T-10")
ALL = "all"
LATE_SUFFIX = "late"
FRAME_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "odds_d",
    "final_odds",
    "won",
    "win_dividend",
    "starter",
)

MODEL = (
    "one within-race conditional logit per decision, u = a ln q_d + c era ln q_d + sum_j beta_j "
    "z_j: q_d the board at d (1/O_d normalised over the race's priced runners), a and c free and "
    "unpenalised (era 1 before 2014-06-07, entered when the training rows span the reform); z the "
    "families' columns filled by the decision's declared fill with their missing flags, "
    "standardised on the training rows; ridge on every z, the late tier's columns and flags at "
    "the late ridge; (ridge, late ridge) the grid pair with the lowest pooled inner "
    "chronological CV winner log loss (every fill and standardisation refitted inside each inner "
    "split), then refitted on the fold's training rows; dead heats 1/k"
)
CALIBRATED_MODEL = (
    "the calibrated market: u = a ln q_d (+ c era ln q_d when the training rows span the reform), "
    "unpenalised, on the main model's training rows; every scored race is after 2014-06-07, so "
    "p = softmax(a ln q_d), one a per decision x fold"
)
POLICY = (
    "a flat STAKE on every runner priced at d in a kept race with p x O >= 1 at the variant's "
    "price (board: O_d; ceiling: the actual final odds); no margin grid"
)
SETTLEMENT = (
    "the actual Win dividend per ¥100 on a winner (each co-winner of a dead heat at its own), the "
    "stake back on a runner scratched after d (refund), 0 otherwise; return per ¥100 = 100 x "
    "receipts / stakes; one-sided bounds at the bootstrap level, whole meetings resampled (D7)"
)
NULLS = (
    "under the same rule: the raw market (p = q_d) and the calibrated market are models of the "
    "variant product; per variant the market-only bettor matched on volume per quarter x odds band "
    "of the variant's price (uniform draws without replacement among the priced runners, one per "
    "null seed) and plain cash (no bet: 100 per ¥100) are reported beside it, not registry variants"
)
ELIGIBILITY = (
    "owner 2026-12-07 (#1292): a race is dropped when (a) fewer than two runners are priced at d "
    "(checked first) or (b) no winner is among them; a dropped race is never trained on, "
    "predicted, bet or settled; a (b) race of a scored quarter reports the stake the betting row "
    "(the main model at the board) would have placed"
)


class SpecNotFrozen(RuntimeError):
    """The registry does not hold exactly this spec frozen for the family."""


# ---------------------------------------------------------------------------------------------
# The policy and settlement
# ---------------------------------------------------------------------------------------------


def stakes(p: Any, odds: Any) -> np.ndarray:
    """The frozen rule, one float per row: STAKE where p x odds >= 1, else 0; a NaN or non-finite
    p or odds is no bet."""
    p = np.asarray(p, dtype=float)
    odds = np.asarray(odds, dtype=float)
    ok = np.isfinite(p) & np.isfinite(odds)
    with np.errstate(invalid="ignore"):
        edge = np.where(ok, p * odds, 0.0)
    return np.where(ok & (edge >= 1.0), STAKE, 0.0)


def _price_column(price: str) -> str:
    if price not in PRICE_COLUMNS:
        raise ValueError(f"price must be one of {list(PRICE_COLUMNS)}, got {price!r}")
    return PRICE_COLUMNS[price]


def place_bets(frame: pd.DataFrame, p: Any, *, price: str) -> np.ndarray:
    """The rule at the variant's price: the board reads odds_d, the ceiling final_odds only."""
    return stakes(p, frame[_price_column(price)].to_numpy(dtype=float))


def receipts(frame: pd.DataFrame, stake: Any) -> np.ndarray:
    """Per row, the yen a bet of `stake` returns: its stake on a non-starter (refund), stake / 100
    x win_dividend on a winner, 0 otherwise or without a stake. A backed winner without a dividend
    is a ValueError."""
    stake = np.asarray(stake, dtype=float)
    bet = stake > 0
    starter = frame["starter"].to_numpy(dtype=bool)
    won = frame["won"].to_numpy(dtype=bool)
    dividend = frame["win_dividend"].to_numpy(dtype=float)
    unpaid = bet & starter & won & ~np.isfinite(dividend)
    if unpaid.any():
        races = sorted(set(frame["race_id"].to_numpy()[unpaid]))
        raise ValueError(f"{int(unpaid.sum())} backed winner(s) without a dividend: {races[:5]}")
    paid = np.where(won & starter & bet, stake / 100.0 * np.nan_to_num(dividend), 0.0)
    return np.where(bet, np.where(starter, paid, stake), 0.0)


def ratio_bootstrap(
    received: np.ndarray, staked: np.ndarray, *, n_boot: int, seed: int
) -> np.ndarray:
    """The `n_boot` replicates of 100 x sum(received) / sum(staked) over clusters (one value of
    each per cluster) drawn with replacement, as many as there are (numpy default_rng(seed))."""
    n = len(staked)
    rng = np.random.default_rng(seed)
    chunk = max(1, 2_000_000 // max(n, 1))
    out = np.empty(int(n_boot))
    for start in range(0, int(n_boot), chunk):
        stop = min(start + chunk, int(n_boot))
        drawn = rng.integers(0, n, size=(stop - start, n))
        out[start:stop] = 100.0 * received[drawn].sum(axis=1) / staked[drawn].sum(axis=1)
    return out


def summarise(frame: pd.DataFrame, stake: Any, *, n_boot: int, level: float, seed: int) -> dict:
    """Bets, races holding one, meetings, refunds, staked, received and return per ¥100 with its
    one-sided bounds (whole meetings resampled); without a bet the return and bounds are NaN."""
    stake = np.asarray(stake, dtype=float)
    got = receipts(frame, stake)
    bet = stake > 0
    out = {
        "n_bets": int(bet.sum()),
        "n_races": int(pd.unique(frame["race_id"].to_numpy()[bet]).size),
        "n_meetings": int(pd.unique(frame["meeting_id"].to_numpy()[bet]).size),
        "n_refunds": int((bet & ~frame["starter"].to_numpy(dtype=bool)).sum()),
        "staked": float(stake[bet].sum()),
        "received": float(got[bet].sum()),
        "return_per_100": np.nan,
        "lo": np.nan,
        "hi": np.nan,
    }
    if not bet.any():
        return out
    codes = pd.factorize(frame["meeting_id"].to_numpy()[bet])[0]
    reps = ratio_bootstrap(
        np.bincount(codes, weights=got[bet]),
        np.bincount(codes, weights=stake[bet]),
        n_boot=n_boot,
        seed=seed,
    )
    out["return_per_100"] = 100.0 * out["received"] / out["staked"]
    out["lo"] = float(np.quantile(reps, 1.0 - level))
    out["hi"] = float(np.quantile(reps, level))
    return out


def winner_log_loss(frame: pd.DataFrame, p: Any) -> pd.Series:
    """Per race (indexed by race_id) -(1/k) sum of ln p over its k winners; a race without a
    winner is absent."""
    p = np.asarray(p, dtype=float)
    won = frame["won"].to_numpy(dtype=bool)
    winners = pd.DataFrame({"race_id": frame["race_id"].to_numpy()[won], "loss": -np.log(p[won])})
    return winners.groupby("race_id", sort=False)["loss"].mean()


def _quarters(race_date: Any) -> np.ndarray:
    return ms._quarter_label(_days(race_date))


def matched_stakes(
    frame: pd.DataFrame, stake: Any, *, price: str, edges: Sequence[float], seed: int
) -> np.ndarray:
    """The market-only bettor (module docstring): per quarter x odds band of the price, as many
    STAKE bets as `stake` holds there, drawn without replacement among the cell's priced rows."""
    stake = np.asarray(stake, dtype=float)
    odds = frame[_price_column(price)].to_numpy(dtype=float)
    priced = np.isfinite(odds)
    band = np.searchsorted(np.asarray(edges, dtype=float), np.where(priced, odds, 0.0), "left")
    cell = pd.Series(_quarters(frame["race_date"])).str.cat(band.astype(str), sep="|").to_numpy()
    wanted = pd.Series(cell[(stake > 0) & priced]).value_counts()
    rng = np.random.default_rng(seed)
    out = np.zeros(len(frame))
    for key in sorted(wanted.index):
        candidates = np.flatnonzero(priced & (cell == key))
        out[rng.choice(candidates, size=int(wanted[key]), replace=False)] = STAKE
    return out


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WinPrediction:
    p: np.ndarray
    f: np.ndarray
    u: np.ndarray
    b: np.ndarray


def market_q(frame: pd.DataFrame) -> np.ndarray:
    """q_d: 1/odds_d normalised over the race's priced rows of `frame` (NaN unpriced)."""
    inv = 1.0 / frame["odds_d"].to_numpy(dtype=float)
    codes = _codes(frame["race_id"])
    total = np.bincount(codes, weights=np.where(np.isfinite(inv), inv, 0.0))
    return np.where(np.isfinite(inv), inv / total[codes], np.nan)


def _era(race_date: Any) -> np.ndarray:
    return (_days(race_date) < np.datetime64(ERA_START, "D")).astype(float)


def _fill_state(fitted: ms.FittedFill, family: str) -> dict:
    return {
        "family": family,
        "method": fitted.method.value,
        "columns": list(fitted.columns),
        "values": {c: float(v) for c, v in fitted.values.items()},
    }


def _fills(states: Sequence[Mapping]) -> list[ms.FittedFill]:
    return [
        ms.FittedFill(
            method=Fill(s["method"]),
            columns=tuple(s["columns"]),
            values={c: float(v) for c, v in s["values"].items()},
        )
        for s in states
    ]


def _filled(states: Sequence[Mapping], frame: pd.DataFrame) -> pd.DataFrame:
    parts = [f.transform(frame) for f in _fills(states)]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=frame.index)


@dataclass(frozen=True)
class _Pipeline:
    """The fills and the standardisation fitted on a training set, and the design's names."""

    fills: tuple[dict, ...]
    names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    era: bool

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """The standardised feature columns of `frame` (rows, len(names))."""
        if not self.names:
            return np.zeros((len(frame), 0))
        a = _filled(self.fills, frame)[list(self.names)].to_numpy(dtype=float)
        z = (a - np.asarray(self.center)) / np.asarray(self.scale)
        return np.nan_to_num(z, nan=0.0)


def _pipeline(train: pd.DataFrame, spec: Mapping, decision: str, features: bool) -> _Pipeline:
    days = _days(train["race_date"])
    era = bool((days < np.datetime64(ERA_START, "D")).any()) and bool(
        (days >= np.datetime64(ERA_START, "D")).any()
    )
    if not features:
        return _Pipeline(fills=(), names=(), center=(), scale=(), era=era)
    neutral = spec.get("neutral") or {}
    states = tuple(
        _fill_state(
            ms.fit_fill(
                train, columns, spec["fills"][decision][family], neutral=neutral.get(family)
            ),
            family,
        )
        for family, columns in spec["families"].items()
    )
    a = _filled(states, train)
    names = tuple(a.columns)
    values = a.to_numpy(dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    center = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    dev = np.where(finite, values - center, 0.0)
    scale = np.sqrt((dev * dev).sum(axis=0) / np.maximum(count, 1))
    scale = np.where(scale > 0, scale, 1.0)
    return _Pipeline(
        fills=states,
        names=names,
        center=tuple(float(c) for c in center),
        scale=tuple(float(s) for s in scale),
        era=era,
    )


def _late_names(names: Sequence[str], late: Sequence[str]) -> np.ndarray:
    tier = set(late) | {c + ms.FLAG_SUFFIX for c in late}
    return np.array([n in tier for n in names], dtype=bool)


def _design(pipe: _Pipeline, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ln q_d and the fit's columns: ln q, era x ln q (when the pipeline has it), z."""
    ln_q = np.log(market_q(frame))
    cols = [ln_q[:, None]]
    if pipe.era:
        cols.append((_era(frame["race_date"]) * ln_q)[:, None])
    cols.append(pipe.matrix(frame))
    return ln_q, np.hstack(cols)


def _penalty(pipe: _Pipeline, late: Sequence[str], ridge: float, late_ridge: float) -> np.ndarray:
    free = np.zeros(1 + int(pipe.era))
    tier = _late_names(pipe.names, late)
    return np.concatenate([free, np.where(tier, late_ridge, ridge)])


@dataclass(frozen=True, eq=False)
class _Rows:
    """A set of rows' design (every transform from `pipe`), race codes and winners."""

    X: np.ndarray
    codes: np.ndarray
    won: np.ndarray

    @classmethod
    def of(cls, pipe: _Pipeline, frame: pd.DataFrame) -> _Rows:
        return cls(
            X=_design(pipe, frame)[1],
            codes=_codes(frame["race_id"]),
            won=frame["won"].to_numpy(dtype=bool),
        )


def _fit(
    pipe: _Pipeline, rows: _Rows, late: Sequence[str], ridge: float, late_ridge: float
) -> np.ndarray:
    fit = fit_conditional_logit(
        rows.X, rows.codes, rows.won, ridge=_penalty(pipe, late, ridge, late_ridge)
    )
    return np.asarray(fit.coef, dtype=float)


@dataclass(frozen=True, eq=False)
class WinModel:
    """A fitted fold model: its whole pipeline, enough to score live (module docstring)."""

    name: str
    decision: str
    train_start: date
    train_end: date
    last_train_day: date
    sources: dict[str, str]
    licensed: tuple[str, ...]
    fills: tuple[dict, ...]
    names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    a: float
    era: float | None
    coef: tuple[float, ...]
    ridge: float | None = None
    late_ridge: float | None = None
    cv_loss: dict[str, float] = field(default_factory=dict)
    train_rows: int = 0
    train_races: int = 0

    def _pipe(self) -> _Pipeline:
        return _Pipeline(
            fills=self.fills,
            names=self.names,
            center=self.center,
            scale=self.scale,
            era=self.era is not None,
        )

    def predict(self, frame: pd.DataFrame) -> WinPrediction:
        """p, f (race-centred), b and u = b ln q_d + f on `frame`'s rows (priced at d, whole
        races: q_d is normalised over the rows given)."""
        ln_q = np.log(market_q(frame))
        codes = _codes(frame["race_id"])
        g = self._pipe().matrix(frame) @ np.asarray(self.coef, dtype=float)
        size = np.bincount(codes)
        f = g - (np.bincount(codes, weights=g) / size)[codes]
        b = np.full(len(frame), float(self.a))
        if self.era is not None:
            b = b + float(self.era) * _era(frame["race_date"])
        u = b * ln_q + f
        return WinPrediction(p=_softmax_by_race(u, codes), f=f, u=u, b=b)

    def state(self) -> dict:
        return {
            "name": self.name,
            "decision": self.decision,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "last_train_day": self.last_train_day.isoformat(),
            "sources": dict(self.sources),
            "licensed": list(self.licensed),
            "fills": [dict(s) for s in self.fills],
            "names": list(self.names),
            "center": list(self.center),
            "scale": list(self.scale),
            "a": self.a,
            "era": self.era,
            "coef": list(self.coef),
            "ridge": self.ridge,
            "late_ridge": self.late_ridge,
            "cv_loss": dict(self.cv_loss),
            "train_rows": self.train_rows,
            "train_races": self.train_races,
            "model": MODEL if self.names else CALIBRATED_MODEL,
            "family_id": FAMILY_ID,
        }

    def save(self, path: Path | str) -> Path:
        text = json.dumps(self.state(), indent=1, sort_keys=True, allow_nan=False)
        return write_report(Path(path), text + "\n", sources=tuple(self.licensed))

    @classmethod
    def load(cls, path: Path | str) -> WinModel:
        s = json.loads(Path(path).read_text("utf-8"))
        return cls(
            name=s["name"],
            decision=s["decision"],
            train_start=date.fromisoformat(s["train_start"]),
            train_end=date.fromisoformat(s["train_end"]),
            last_train_day=date.fromisoformat(s["last_train_day"]),
            sources=dict(s["sources"]),
            licensed=tuple(s["licensed"]),
            fills=tuple(dict(x) for x in s["fills"]),
            names=tuple(s["names"]),
            center=tuple(float(x) for x in s["center"]),
            scale=tuple(float(x) for x in s["scale"]),
            a=float(s["a"]),
            era=None if s["era"] is None else float(s["era"]),
            coef=tuple(float(x) for x in s["coef"]),
            ridge=s["ridge"],
            late_ridge=s["late_ridge"],
            cv_loss=dict(s["cv_loss"]),
            train_rows=int(s["train_rows"]),
            train_races=int(s["train_races"]),
        )


def _grid(spec: Mapping, pipe: _Pipeline) -> list[tuple[float, float]]:
    late = (
        spec["late_grid"] if _late_names(pipe.names, spec["late"]).any() else spec["late_grid"][:1]
    )
    return [(float(r), float(lr)) for r in spec["ridge_grid"] for lr in late]


def fit_win_model(
    train: pd.DataFrame,
    *,
    name: str,
    spec: Mapping,
    decision: str,
    train_end: date,
    sources: Mapping[str, str] | None = None,
    licensed: Sequence[str] = (),
) -> WinModel:
    """The fold model `name` on `train` (priced rows of kept races, the fold's training span):
    MAIN_MODEL / RECENT_MODEL with features and the inner-CV pick, CALIBRATED with ln q only."""
    features = name in FITTED
    late = spec["late"]
    cv_loss: dict[str, float] = {}
    ridge = late_ridge = None
    if features:
        splits = inner_folds(
            train["race_date"], n_splits=spec["inner_splits"], embargo_days=spec["embargo_days"]
        )
        prepared = []  # each inner split's pipeline and designs, shared by the grid
        for inner_train, valid in splits:
            a, v = train.iloc[inner_train], train.iloc[valid]
            pipe = _pipeline(a, spec, decision, True)
            prepared.append((pipe, _Rows.of(pipe, a), _Rows.of(pipe, v)))
        grid = _grid(spec, prepared[0][0])
        for r, lr in grid:
            total, races = 0.0, 0
            for pipe, fit_rows, valid_rows in prepared:
                try:
                    coef = _fit(pipe, fit_rows, late, r, lr)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    total, races = np.inf, 1
                    break
                codes = valid_rows.codes
                p = _softmax_by_race(valid_rows.X @ coef, codes)
                loss = _winner_loss(p, valid_rows.won, codes)
                loss = loss[np.isfinite(loss)]
                total += float(loss.sum())
                races += len(loss)
            cv_loss[f"{r!r},{lr!r}"] = total / races if races else np.inf
        best = min(grid, key=lambda g: cv_loss[f"{g[0]!r},{g[1]!r}"])
        if not np.isfinite(cv_loss[f"{best[0]!r},{best[1]!r}"]):
            raise RuntimeError("no (ridge, late ridge) on the grid gave a finite inner-CV loss")
        ridge, late_ridge = best
        del prepared
    pipe = _pipeline(train, spec, decision, features)
    coef = _fit(pipe, _Rows.of(pipe, train), late, ridge or 0.0, late_ridge or 0.0)
    shift = 1 + int(pipe.era)
    days = _days(train["race_date"])
    return WinModel(
        name=name,
        decision=decision,
        train_start=pd.Timestamp(days.min()).date(),
        train_end=train_end,
        last_train_day=pd.Timestamp(days.max()).date(),
        sources=dict(sources or {}),
        licensed=tuple(licensed),
        fills=pipe.fills,
        names=pipe.names,
        center=pipe.center,
        scale=pipe.scale,
        a=float(coef[0]),
        era=float(coef[1]) if pipe.era else None,
        coef=tuple(float(c) for c in coef[shift:]),
        ridge=ridge,
        late_ridge=late_ridge,
        cv_loss={k: (v if np.isfinite(v) else 1e308) for k, v in cv_loss.items()},
        train_rows=len(train),
        train_races=int(train["race_id"].nunique()),
    )


def model_dir(decision: str) -> Path:
    """`<data dir>/features/japan/models/condlogit/<decision>`, out of the tree."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
    return paths.data_dir() / "features" / "japan" / "models" / "condlogit" / decision


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def _floats(values: Sequence[float], name: str) -> list[float]:
    out = [float(v) for v in values]
    if not out or any(not np.isfinite(v) or v <= 0 for v in out):
        raise ValueError(f"{name} must hold positive values, got {values!r}")
    return out


def build_spec(
    *,
    families: Mapping[str, Sequence[str]],
    fills: Mapping[str, Mapping[str, str]],
    late: Sequence[str],
    decisions: Sequence[str],
    quarters: Sequence[str],
    ridge_grid: Sequence[float],
    late_grid: Sequence[float],
    inner_splits: int,
    embargo_days: int,
    bootstrap: Mapping[str, Any],
    odds_edges: Sequence[float],
    null_seeds: Sequence[int],
    neutral: Mapping[str, Mapping[str, float]] | None = None,
    payout_rate: float = WIN_PAYOUT_RATE,
) -> dict:
    """The pre-registered spec, plain JSON (module docstring); a decision outside DECISIONS, a
    fill per decision and family that is not on the menu (a neutral fill without a value per
    column), a column in two families, a late column outside them, an empty grid or unsorted
    odds edges is a ValueError."""
    decisions = list(decisions)
    if not decisions or set(decisions) - set(DECISIONS) or len(set(decisions)) != len(decisions):
        raise ValueError(f"decisions must be distinct values of {DECISIONS}, got {decisions!r}")
    columns = [c for cols in families.values() for c in cols]
    if len(set(columns)) != len(columns):
        raise ValueError("a column is in two families")
    if set(late) - set(columns):
        raise ValueError(f"late columns {sorted(set(late) - set(columns))} are in no family")
    neutral = {k: {c: float(x) for c, x in v.items()} for k, v in (neutral or {}).items()}
    if set(fills) != set(decisions):
        raise ValueError(f"fills name {sorted(fills)}, the decisions are {sorted(decisions)}")
    clean: dict[str, dict[str, str]] = {}
    for decision in decisions:
        if set(fills[decision]) != set(families):
            raise ValueError(f"fills at {decision} must name exactly the families")
        clean[decision] = {}
        for family, method in fills[decision].items():
            fill = ms._fill(method)
            if fill is Fill.NEUTRAL and set(families[family]) - set(neutral.get(family, {})):
                raise ValueError(f"family {family!r}: the neutral fill needs a value per column")
            clean[decision][family] = fill.value
    edges = [float(e) for e in odds_edges]
    if not edges or edges != sorted(edges) or len(set(edges)) != len(edges):
        raise ValueError(f"odds_edges must be strictly increasing, got {odds_edges!r}")
    if not null_seeds:
        raise ValueError("null_seeds must name at least one seed")
    models, prices, rules = list(MODELS), list(PRICES), [RULE]
    spec = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "model": MODEL,
        "calibrated_model": CALIBRATED_MODEL,
        "policy": POLICY,
        "settlement": SETTLEMENT,
        "nulls": NULLS,
        "eligibility": ELIGIBILITY,
        "models": models,
        "model_starts": {m: d.isoformat() for m, d in MODEL_STARTS.items()},
        "era_start": ERA_START.isoformat(),
        "decisions": decisions,
        "prices": prices,
        "price_columns": dict(PRICE_COLUMNS),
        "rules": rules,
        "variants": len(models) * len(decisions) * len(prices) * len(rules),
        "betting_row": {
            "model": MAIN_MODEL,
            "decision": "BET" if "BET" in decisions else decisions[0],
            "price": BOARD,
            "rule": RULE,
        },
        "stake": STAKE,
        "payout_rate": float(payout_rate),
        "families": {k: list(v) for k, v in families.items()},
        "fills": clean,
        "neutral": neutral,
        "late": list(late),
        "quarters": list(quarters),
        "ridge_grid": _floats(ridge_grid, "ridge_grid"),
        "late_grid": _floats(late_grid, "late_grid"),
        "inner_splits": int(inner_splits),
        "embargo_days": int(embargo_days),
        "bootstrap": dict(bootstrap),
        "odds_edges": edges,
        "null_seeds": [int(s) for s in null_seeds],
    }
    return json.loads(json.dumps(spec))


def variant_keys(spec: Mapping) -> list[tuple[str, str, str, str]]:
    """Every variant's (model, decision, price, rule): the spec's product, in its order."""
    return list(itertools.product(spec["models"], spec["decisions"], spec["prices"], spec["rules"]))


def require_frozen(registry: Registry, spec: Mapping) -> None:
    if registry.frozen_spec(FAMILY_ID) != spec or spec.get("family_id") != FAMILY_ID:
        raise SpecNotFrozen(f"freeze {FAMILY_ID} with this spec before scoring")


def fold_scheme(spec: Mapping) -> str:
    folds = {"quarters": spec["quarters"], "embargo_days": spec["embargo_days"]}
    return "quarters:" + json.dumps(folds, sort_keys=True)


def variant_label(model: str, decision: str, price: str, rule: str) -> str:
    return f"{model}:{decision}:{price}:{rule}"


def leaderboard_block(spec: Mapping, model: str, price: str) -> dict:
    """The record's `params['leaderboard']` (docs/specs/leaderboard.md)."""
    return {
        "kind": "model" if model in FITTED else "comparator",
        "pool": "WIN",
        "rule": f"flat ¥{spec['stake']:.0f} Win when p x O >= 1 at {price}, p from {model}",
        "selection": "look_ahead" if price == CEILING else "decision_time",
        "payout_rate": float(spec["payout_rate"]),
        "ci_level": float(spec["bootstrap"]["level"]),
        "n_unit": "bets",
    }


def variant_record(
    spec: Mapping,
    key: Sequence[str],
    *,
    git_sha: str,
    sources: Sequence[str],
    data_builds: Mapping[str, str] | None,
    metrics: tuple = (),
    status: str = "scored",
    notes: dict[str, str] | None = None,
) -> RunRecord:
    """One variant's record: the same identity (params, components, fold scheme, sources) whether
    scored or failed."""
    model, decision, price, rule = key
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant=variant_label(model, decision, price, rule),
        ticket=int(spec["ticket"]),
        git_sha=git_sha,
        data_builds=dict(data_builds or {}),
        sources=tuple(sources),
        fold_scheme=fold_scheme(spec),
        components={"model": "condlogit" if model != MARKET else "market"},
        params={
            "model": model,
            "decision": decision,
            "price": price,
            "rule": rule,
            "leaderboard": leaderboard_block(spec, model, price),
        },
        metrics=metrics,
        status=status,
        notes=notes,
    )


# ---------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StudyResult:
    predictions: pd.DataFrame
    bets: pd.DataFrame
    returns: pd.DataFrame
    log_loss: pd.DataFrame
    nulls: pd.DataFrame
    dropped: pd.DataFrame
    artifacts: pd.DataFrame
    fits: pd.DataFrame = field(default_factory=pd.DataFrame)
    failures: dict[str, str] = field(default_factory=dict)


def _boot(spec: Mapping) -> dict:
    b = spec["bootstrap"]
    return {"n_boot": int(b["n_boot"]), "level": float(b["level"]), "seed": int(b["seed"])}


def _checked(frame: pd.DataFrame, spec: Mapping, decision: str) -> pd.DataFrame:
    columns = [c for cols in spec["families"].values() for c in cols]
    absent = [c for c in (*FRAME_COLUMNS, *columns) if c not in frame.columns]
    if absent:
        raise ValueError(f"the {decision} frame lacks {absent}")
    out = frame.reset_index(drop=True)
    out["race_date"] = pd.to_datetime(out["race_date"])
    out["won"] = out["won"].fillna(False).astype(bool)
    out["starter"] = out["starter"].fillna(True).astype(bool)
    return out


def _quarter_bounds(quarter: str, embargo_days: int) -> tuple[np.datetime64, date]:
    start = ms._quarter_start(quarter)
    cutoff = pd.Timestamp(start - np.timedelta64(int(embargo_days), "D")).date()
    return start, cutoff


@dataclass
class _Decision:
    """One decision's scored rows (the kept races of the scored quarters, priced at d) and each
    model's predictions over them, aligned row for row."""

    rows: pd.DataFrame
    pred: dict[str, dict[str, np.ndarray]]


def _predict_market(test: pd.DataFrame) -> dict[str, np.ndarray]:
    q = market_q(test)
    return {"p": q, "f": np.zeros(len(test)), "b": np.ones(len(test)), "u": np.log(q)}


def _export(
    model: WinModel, test: pd.DataFrame, pred: WinPrediction, root: Path, quarter: str
) -> tuple[Path, Path]:
    folder = root / quarter
    path = model.save(folder / f"{model.name}.json")
    table = pd.DataFrame(
        {
            "race_id": test["race_id"].to_numpy(),
            "horse_id": test["horse_id"].to_numpy(),
            "p": pred.p,
            "f": pred.f,
            "b": pred.b,
            "u": pred.u,
        }
    )
    out = folder / f"{model.name}-predictions.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return path, out


def _score_decision(
    frame: pd.DataFrame,
    decision: str,
    *,
    spec: Mapping,
    root: Path,
    builds: Mapping[str, str],
    sources: Sequence[str],
    failures: dict[str, str],
    say: Callable[[str], None],
) -> tuple[_Decision, pd.DataFrame, list[dict], list[dict]]:
    kept, dropped = drop_ineligible(frame, "odds_d")
    kept = kept.reset_index(drop=True)
    day = _days(kept["race_date"])
    label = _quarters(kept["race_date"])
    dropped = dropped.assign(decision=decision, would_be_stake=np.nan)
    tests, preds, artifacts, fits = [], {m: [] for m in MODELS}, [], []
    for quarter in spec["quarters"]:
        start, cutoff = _quarter_bounds(quarter, spec["embargo_days"])
        test = kept[label == quarter]
        train = kept[day <= np.datetime64(cutoff, "D")]
        if test.empty:
            failures[f"*:{decision}:{quarter}"] = "no kept race in the quarter"
            say(f"{decision} {quarter}: no kept race")
            continue
        fold: dict[str, WinModel] = {}
        errors = {}
        for name in (*FITTED, CALIBRATED):
            first = np.datetime64(
                MODEL_STARTS[RECENT_MODEL if name == RECENT_MODEL else MAIN_MODEL]
            )
            rows = train[_days(train["race_date"]) >= first]
            try:
                if rows.empty:
                    raise ValueError(f"no training row from {first} to {cutoff}")
                fold[name] = fit_win_model(
                    rows,
                    name=name,
                    spec=spec,
                    decision=decision,
                    train_end=cutoff,
                    sources=builds,
                    licensed=sources,
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
        if errors:
            for name, error in errors.items():
                failures[f"{name}:{decision}:{quarter}"] = error
            say(f"{decision} {quarter}: failed {errors}")
            continue
        tests.append(test.assign(quarter=quarter))
        preds[MARKET].append(_predict_market(test))
        for name, model in fold.items():
            got = model.predict(test)
            preds[name].append({"p": got.p, "f": got.f, "b": got.b, "u": got.u})
            fits.append(
                {
                    "model": name,
                    "decision": decision,
                    "quarter": quarter,
                    "train_rows": model.train_rows,
                    "train_races": model.train_races,
                    "train_start": model.train_start.isoformat(),
                    "last_train_day": model.last_train_day.isoformat(),
                    "ridge": model.ridge,
                    "late_ridge": model.late_ridge,
                    "a": model.a,
                    "era": model.era,
                    "cv_loss": json.dumps(model.cv_loss, sort_keys=True),
                    "coef": json.dumps(dict(zip(model.names, model.coef, strict=True))),
                }
            )
            if name in FITTED:
                path, exported = _export(model, test, got, root, quarter)
                artifacts.append(
                    {
                        "model": name,
                        "decision": decision,
                        "quarter": quarter,
                        "path": str(path),
                        "predictions_path": str(exported),
                        "train_end": model.train_end.isoformat(),
                    }
                )
        in_q = (dropped["quarter"] == quarter) & (dropped["reason"] == WINNER_UNPRICED)
        for race in dropped.loc[in_q, "race_id"]:
            rows = frame[(frame["race_id"] == race).to_numpy()]
            rows = rows[np.isfinite(rows["odds_d"].to_numpy(dtype=float))]
            p = fold[MAIN_MODEL].predict(rows).p
            dropped.loc[dropped["race_id"] == race, "would_be_stake"] = float(
                place_bets(rows, p, price=BOARD).sum()
            )
        say(f"{decision} {quarter}: scored {test['race_id'].nunique()} races")
    if tests:
        rows = pd.concat(tests, ignore_index=True)
        pred = {
            m: {k: np.concatenate([part[k] for part in preds[m]]) for k in ("p", "f", "b", "u")}
            for m in MODELS
        }
    else:
        rows = kept.iloc[:0].assign(quarter=pd.Series(dtype=str))
        pred = {m: {k: np.zeros(0) for k in ("p", "f", "b", "u")} for m in MODELS}
    return _Decision(rows=rows, pred=pred), dropped, artifacts, fits


def _period_masks(rows: pd.DataFrame, quarters: Sequence[str]) -> dict[str, np.ndarray]:
    label = rows["quarter"].to_numpy()
    return {ALL: np.ones(len(rows), dtype=bool), **{q: label == q for q in quarters}}


def _log_loss_rows(scored: _Decision, decision: str, spec: Mapping, boot: dict) -> list[dict]:
    rows = scored.rows
    first = ~rows["race_id"].duplicated().to_numpy()
    meeting = pd.Series(
        rows["meeting_id"].to_numpy()[first], index=rows["race_id"].to_numpy()[first]
    )
    quarter = pd.Series(rows["quarter"].to_numpy()[first], index=meeting.index)
    loss = {m: winner_log_loss(rows, scored.pred[m]["p"]) for m in MODELS}
    out = []
    for model, baseline in [(m, b) for m in (*FITTED, CALIBRATED) for b in (MARKET, CALIBRATED)]:
        if model == baseline:
            continue
        gain = (loss[baseline] - loss[model]).dropna()
        for period in (ALL, *spec["quarters"]):
            sub = (
                gain if period == ALL else gain[(quarter.reindex(gain.index) == period).to_numpy()]
            )
            row = {"model": model, "decision": decision, "baseline": baseline, "period": period}
            row["races"] = len(sub)
            row["meetings"] = int(meeting.reindex(sub.index).nunique())
            if len(sub):
                iv = paired_bootstrap(sub, meeting, **boot)
                row |= {"gain": float(sub.mean()), "lo": iv.lo, "hi": iv.hi}
            else:
                row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
            out.append(row)
    return out


def _summary_rows(
    rows: pd.DataFrame, stake: np.ndarray, masks: Mapping[str, np.ndarray], boot: dict, base: dict
) -> list[dict]:
    return [
        base | {"period": period} | summarise(rows[mask], stake[mask], **boot)
        for period, mask in masks.items()
    ]


def _metric(fold: str, name: str, value: float, lo: float, hi: float, n: int) -> FoldMetric | None:
    if not np.isfinite(value):
        return None
    bound = [None if not np.isfinite(x) else float(x) for x in (lo, hi)]
    return FoldMetric(fold=fold, metric=name, value=float(value), lo=bound[0], hi=bound[1], n=n)


def _records(
    spec: Mapping,
    returns: pd.DataFrame,
    log_loss: pd.DataFrame,
    failures: Mapping[str, str],
    keep: dict,
) -> list[RunRecord]:
    out = []
    for key in variant_keys(spec):
        model, decision, price, _ = key
        mine = returns[
            (returns["model"] == model)
            & (returns["decision"] == decision)
            & (returns["price"] == price)
        ].set_index("period")
        # a failure key is "<model or *>:<decision>:<quarter>"; a failed fold leaves its quarter
        # out at that decision for every model, and fails the variants of the model that failed
        errors = {k: v for k, v in failures.items() if k.split(":")[1] == decision}
        failed = any(k.split(":")[0] == model for k in errors)
        metrics = []
        for period, row in mine.iterrows():
            if row["n_bets"] == 0 or (failed and period == ALL):
                continue
            fold = "development" if period == ALL else str(period)
            metrics.append(
                _metric(
                    fold,
                    "return_per_100",
                    row["return_per_100"],
                    row["lo"],
                    row["hi"],
                    int(row["n_bets"]),
                )
            )
            if period == ALL:
                n = int(row["n_meetings"])
                metrics.append(FoldMetric("development", "n_meetings", float(n), None, None, n))
        ll = log_loss[
            (log_loss["model"] == model)
            & (log_loss["decision"] == decision)
            & (log_loss["period"] == ALL)
        ]
        for row in ll.itertuples():
            metrics.append(
                _metric(
                    "development", f"ll_gain_vs_{row.baseline}", row.gain, row.lo, row.hi, row.races
                )
            )
        overall = mine.loc[ALL] if ALL in mine.index else None
        notes = {"quarters": json.dumps(spec["quarters"])}
        if overall is not None:
            notes |= {
                "n_bets": str(int(overall["n_bets"])),
                "staked": repr(float(overall["staked"])),
                "received": repr(float(overall["received"])),
            }
        if errors:
            notes["error"] = json.dumps(errors, sort_keys=True)
        out.append(
            variant_record(
                spec,
                key,
                metrics=tuple(m for m in metrics if m is not None),
                status="failed" if failed else "scored",
                notes=notes,
                **keep,
            )
        )
    return out


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> StudyResult:
    """Score every variant of the frozen `spec` on `frames` (one study frame per decision) and
    append one registry record per variant (module docstring). Refused before anything is fitted,
    recorded or written unless `spec` is frozen under FAMILY_ID."""
    require_frozen(registry, spec)
    absent = [d for d in spec["decisions"] if d not in frames]
    if absent:
        raise ValueError(f"no study frame for the decisions {absent}")
    say = log or (lambda message: None)
    boot = _boot(spec)
    builds = dict(data_builds or {})
    sources = tuple(sources)
    spec_hash = registry.frozen_spec_hash(FAMILY_ID) or ""
    failures: dict[str, str] = {}
    pred_parts, bet_parts, returns, log_loss, nulls = [], [], [], [], []
    dropped_parts, artifacts, fits = [], [], []
    for decision in spec["decisions"]:
        frame = _checked(frames[decision], spec, decision)
        root = model_dir(decision) / f"{FAMILY_ID}-{spec_hash[:16]}"
        scored, dropped, arts, fit_rows = _score_decision(
            frame,
            decision,
            spec=spec,
            root=root,
            builds=builds,
            sources=sources,
            failures=failures,
            say=say,
        )
        dropped_parts.append(dropped)
        artifacts += arts
        fits += fit_rows
        rows = scored.rows
        masks = _period_masks(rows, spec["quarters"])
        for model in MODELS:
            got = scored.pred[model]
            pred_parts.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "decision": decision,
                        "quarter": rows["quarter"].to_numpy(),
                        "race_id": rows["race_id"].to_numpy(),
                        "horse_id": rows["horse_id"].to_numpy(),
                        **{k: got[k] for k in ("p", "f", "b", "u")},
                    }
                )
            )
            for price in spec["prices"]:
                stake = place_bets(rows, got["p"], price=price)
                received = receipts(rows, stake)
                bet = stake > 0
                bet_parts.append(
                    pd.DataFrame(
                        {
                            "model": model,
                            "decision": decision,
                            "price": price,
                            "quarter": rows["quarter"].to_numpy()[bet],
                            "race_id": rows["race_id"].to_numpy()[bet],
                            "horse_id": rows["horse_id"].to_numpy()[bet],
                            "meeting_id": rows["meeting_id"].to_numpy()[bet],
                            "p": got["p"][bet],
                            "odds": rows[PRICE_COLUMNS[price]].to_numpy(dtype=float)[bet],
                            "stake": stake[bet],
                            "received": received[bet],
                        }
                    )
                )
                base = {"model": model, "decision": decision, "price": price}
                returns += _summary_rows(rows, stake, masks, boot, base)
                for seed in spec["null_seeds"]:
                    matched = matched_stakes(
                        rows, stake, price=price, edges=spec["odds_edges"], seed=int(seed)
                    )
                    nulls += _summary_rows(
                        rows, matched, masks, boot, base | {"null": MATCHED, "seed": int(seed)}
                    )
                for period in masks:
                    nulls.append(
                        base
                        | {"null": CASH, "seed": None, "period": period, "n_bets": 0}
                        | {"staked": 0.0, "received": 0.0, "return_per_100": 100.0}
                        | {"lo": 100.0, "hi": 100.0}
                    )
        if len(rows):
            log_loss += _log_loss_rows(scored, decision, spec, boot)
        say(f"{decision}: {len(rows)} scored rows")
    returns_table = pd.DataFrame(returns)
    log_loss_table = pd.DataFrame(
        log_loss,
        columns=[
            "model",
            "decision",
            "baseline",
            "period",
            "races",
            "meetings",
            "gain",
            "lo",
            "hi",
        ],
    )
    keep = {"git_sha": git_sha, "sources": sources, "data_builds": builds}
    registry.append_many(_records(spec, returns_table, log_loss_table, failures, keep))
    nulls_table = pd.DataFrame(nulls)
    nulls_table = nulls_table[["null", *[c for c in nulls_table.columns if c != "null"]]]
    return StudyResult(
        predictions=pd.concat(pred_parts, ignore_index=True),
        bets=pd.concat(bet_parts, ignore_index=True),
        returns=returns_table,
        log_loss=log_loss_table,
        nulls=nulls_table,
        dropped=pd.concat(dropped_parts, ignore_index=True)[
            ["decision", "race_id", "quarter", "reason", "would_be_stake"]
        ],
        artifacts=pd.DataFrame(
            artifacts,
            columns=["model", "decision", "quarter", "path", "predictions_path", "train_end"],
        ),
        fits=pd.DataFrame(fits),
        failures=failures,
    )
