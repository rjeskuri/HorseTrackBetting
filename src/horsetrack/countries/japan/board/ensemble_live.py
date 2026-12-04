"""The ensemble's member inputs on race day and its P(win) (ticket #814; epic #790).

docs/specs/board-feed.md, "The ensemble". Display only: nothing here feeds a value, a flag or the
shadow log, and nothing places or sizes a bet.

- `member_inputs_live(race_date, venue, race_no, *, now, checkpoint)`: one row per runner not
  scratched on the race's board at T-`checkpoint` (11 or 6), with race_id, horse_no (int),
  horse_id, checkpoint and every column of `money_flow.FEATURE_COLUMNS` (the board member
  `board_flow_v1`) and `market_form.FEATURES` (the form member `form_ae_v1`), from what was
  fetched by `now` only. The history's code path, not a copy of it:
  - board: the day's odds log (`<VENUE>.jsonl.gz`, rows fetched by `now`, the post from
    `post_times_for`) through the frame's capture panel (`frame.blocks.captures.panel_values`: the
    kept-capture rule of `frame.checkpoints.kept_captures` on each capture's snapshot_utc, the
    `__pool__` totals, the lag file's post_close_min; the prices kept in float64 as logged, where
    the frame block stores float32) and `money_flow.flow_features`;
  - form: the day's card log (`<VENUE>.cards.jsonl.gz`, the latest `racecard_runners` row per
    horse fetched by `now`) of the runners on that board, through `market_form.features_at` over
    the jravan runs from `market_form_run.RUNS_START` to the day before (`market_form.load_runs`,
    holdout days dropped), prior `market_form_run.PRIOR`. Without a card row for a runner its form
    columns are NaN. The prepared runs are kept for one (data dir, race day, store files) at a
    time, so a day's later calls do not read the store again.
  A logged row's stamp is its page clock floored to the minute (`snapshot.page_stamp`, #1103),
  never its fetch time: the panel's captures are those stamps, so the T-k board is the board
  stamped at or before floor(post - k), the history checkpoint's, among the pages fetched by
  `now` (#1141, one availability rule: until the page stamped floor(post - k) is fetched, or when
  it never is, the inputs read the older pages fetched, as the history reads a missing capture).
  Before the wall clock post - k, while no WIN row of the race stamped at or before floor(post -
  k) has been fetched by `now` (`snapshot.live_checkpoint_by_stamp`'s rule), or without a post
  time, it raises ValueError.
  From the final checkpoint (post - decision.yaml's primary_min) on, the error says "board not
  available" and the skipped decision is logged.
- `ensemble_p(inputs, fit, *, q_proj)`: the stack's P(win) over the horses of `q_proj` (horse ->
  projected Win chance, normalised here), `fit` the live fit's JSON (`EnsembleEntry.fit`), the
  checkpoint the inputs' own. Each member m reads its live fit `fit["member_fits"][m][str(k)]`,
  {"features", "mean", "std", "beta", "era"} as `research.mining._fit_fold` fits it, and predicts
  as `mining._member` does: logp_m = log softmax of ln q (1 + era x era_pre_reform) +
  sum beta (x - mean) / std. The stack is `models.meta`'s MetaFit of `fit["checkpoints"][str(k)]`
  at q over those logp, every `era_pre_reform` segment 0 (live days are post-reform, D10).
  `MissingInput` (a ValueError, its text the status the feed shows) when the stack or a member
  has no live fit at k, or a horse of q_proj lacks a finite input a member reads. A fit made with
  absent "zero" (#1026, the fit JSON's top-level "absent") reads a member with a live fit but no
  input for any runner (every feature NaN or not in the inputs) as logp 0.0 on each, as the
  history's `stacking.join_members(..., absent="zero")` does; input for part of the race raises.
- `entry_for(models, labels)` (#1033): the live entry whose fit `ensemble_p` reads for one race,
  `labels` its `research.race_types.segment_labels` at the checkpoint (or None): the first entry
  of `models.ensemble_segments` whose every (column, value) pair the labels match (the debut and
  maiden stack for a race labelled debut_maiden "yes"), else the all-race `models.ensemble`
  (None without one, and for `models` None).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.availability import board_available
from horsetrack.countries.japan.board.snapshot import (
    HISTORY_CHECKPOINTS,
    WIN,
    jra_day_dir,
    load_board_lag,
    load_decision_grid,
    minute_of,
    page_stamp,
    post_times_for,
)
from horsetrack.countries.japan.frame.blocks.captures import panel_values
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import market_form, mining
from horsetrack.countries.japan.research.money_flow import (
    FEATURE_COLUMNS as BOARD_COLUMNS,
)
from horsetrack.countries.japan.research.money_flow import (
    PANEL_COLUMNS,
    flow_features,
)

CHECKPOINTS = HISTORY_CHECKPOINTS  # 11, 6: the members' and the stack's checkpoints
FORM_COLUMNS = market_form.FEATURES
COLUMNS = ("race_id", "horse_no", "horse_id", "checkpoint", *BOARD_COLUMNS, *FORM_COLUMNS)
CARD_TABLE = "racecard_runners"
CARD_COLUMNS = ("horse_id", "jockey_code", "trainer_code", "actual_wt_kg")
LIVE_SEGMENTS = {mining.ERA: 0.0}  # every live race day is post-reform (D10 as amended)
# the panel's number types as logged: the prices in float64, not the frame block's float32
_PANEL_TYPES = {
    "horse_no": "int64",
    "min_to_post": "float64",
    "win_odds": "float64",
    "place_lo": "float64",
    "scratched": "bool",
    "win_pool_yen": "float64",
    "place_pool_yen": "float64",
}
_LOG_SUFFIX = ".jsonl.gz"
_CARD_SUFFIX = ".cards.jsonl.gz"
_JST = timezone(timedelta(hours=9))  # Japan keeps no daylight saving time

log = logging.getLogger(__name__)


class MissingInput(ValueError):
    """The ensemble cannot be formed from what is there; the text is the status shown."""


# ---------------------------------------------------------------- the logs


def _fetched_by(rows: list[dict[str, Any]], race_id: str, now: datetime) -> list[dict[str, Any]]:
    """The race's rows fetched at or before `now`, in log order."""
    out = []
    for row in rows:
        if row.get("race_id") != race_id:
            continue
        fetched = odds_log._instant(row.get("fetched_utc"))
        if fetched is not None and fetched <= now:
            out.append(row)
    return out


def _card(path: Path, race_id: str, now: datetime) -> pd.DataFrame:
    """The race's card as fetched by `now`: per horse_no its latest `racecard_runners` row (by
    fetch time, then log order), race_id, horse_no (int64) and CARD_COLUMNS."""
    latest: dict[int, tuple[datetime, int, dict]] = {}
    for seq, row in enumerate(_fetched_by(odds_log.read_rows(path), race_id, now)):
        if row.get("table") != CARD_TABLE:
            continue
        try:
            horse = int(row.get("horse_no"))
        except (TypeError, ValueError):
            continue
        at = odds_log._instant(row.get("fetched_utc"))
        if horse not in latest or (at, seq) >= latest[horse][:2]:
            latest[horse] = (at, seq, row)
    rows = [latest[h][2] for h in sorted(latest)]
    card = pd.DataFrame(
        {
            "race_id": pd.Series([race_id] * len(rows), dtype=object),
            "horse_no": pd.Series(sorted(latest), dtype="int64"),
            **{c: pd.Series([r.get(c) for r in rows], dtype=object) for c in CARD_COLUMNS},
        }
    )
    return card.assign(actual_wt_kg=pd.to_numeric(card["actual_wt_kg"], errors="coerce"))


def _day_rows(rows: list[dict[str, Any]], post: datetime) -> pd.DataFrame:
    """Logged rows in the history day file's columns (`frame.blocks.captures._DAY_COLUMNS`), each
    row's snapshot_utc its stamp (`snapshot.page_stamp`, #1103), as a history row's is."""
    stamps = [page_stamp(r) for r in rows]
    rows = [r for r, s in zip(rows, stamps, strict=True) if s is not None]
    stamps = [s for s in stamps if s is not None]

    def number(name: str) -> pd.Series:
        return pd.to_numeric(pd.Series([r.get(name) for r in rows], dtype=object), errors="coerce")

    return pd.DataFrame(
        {
            "race_id": pd.Series([r.get("race_id") for r in rows], dtype=object),
            "pool": pd.Series([r.get("pool") for r in rows], dtype=object),
            "combination": pd.Series([str(r.get("combination")) for r in rows], dtype=object),
            "snapshot_utc": pd.to_datetime(pd.Series(stamps, dtype=object), utc=True),
            "post_utc": pd.to_datetime(pd.Series([post] * len(rows), dtype=object), utc=True),
            "odds": number("odds").astype("float64"),
            "odds_hi": number("odds_hi").astype("float64"),
            "investment": number("investment").astype("float64"),
            "status_raw": pd.Series([r.get("status_raw") for r in rows], dtype=object),
        }
    )


# ---------------------------------------------------------------- the form member's runs

_HISTORY: dict[tuple, market_form.History] = {}  # one entry: the latest (data dir, day, files)


def _store_stamp() -> tuple:
    root = paths.processed_dir(market_form.SOURCE)
    out = []
    for name in ("runners", "races"):
        path = root / f"{name}.parquet"
        stat = path.stat() if path.is_file() else None
        out.append(None if stat is None else (stat.st_mtime_ns, stat.st_size))
    return (str(root), *out)


def _history(race_date: date) -> market_form.History:
    """The prepared jravan runs from RUNS_START to the day before `race_date`."""
    # at the call: market_form_run reaches board.shadow_feed (predicted_final), which imports this
    from horsetrack.countries.japan.research.market_form_run import RUNS_START

    key = (race_date, _store_stamp())
    hit = _HISTORY.get(key)
    if hit is None:
        runs = market_form.load_runs(RUNS_START, race_date - timedelta(days=1))
        hit = market_form.history(runs)
        _HISTORY.clear()
        _HISTORY[key] = hit
    return hit


# ---------------------------------------------------------------- the inputs

BOARD_NOT_AVAILABLE = "board not available"


def _check_stamped(
    rows: list[dict[str, Any]], race_id: str, post: datetime, k: int, now: datetime
) -> None:
    """#1141 (`snapshot.live_checkpoint_by_stamp`'s rule, `availability.board_available` at
    decision now, cutoff floor(post - k)): ValueError before the wall clock post - k (the T-k
    inputs are decided from then on) and unless a WIN page of the race stamped at or before
    floor(post - k) is among `rows` (those fetched by now). From the final checkpoint on its text
    says BOARD_NOT_AVAILABLE and the skipped decision is logged. This exact-stamp checkpoint read
    is display-only: the timed policy (#1153) reads boards only through
    `availability.board_available`, never through this gate."""
    if now < post - timedelta(minutes=k):
        start = (post - timedelta(minutes=k)).astimezone(_JST).strftime("%H:%M:%S")
        raise ValueError(f"{race_id}: no T-{k} inputs before post - {k} ({start} JST)")
    stamp = minute_of(post - timedelta(minutes=k))
    if board_available(rows, race_id, WIN, now, lag_s=0, cutoff_utc=stamp).stamp_utc is not None:
        return
    hhmm = stamp.astimezone(_JST).strftime("%H:%M")
    if now >= post - timedelta(minutes=load_decision_grid().primary):
        log.info("%s: T-%d %s (no page stamped by %s JST was fetched): decision skipped", race_id,
                 k, BOARD_NOT_AVAILABLE, hhmm)  # fmt: skip
        raise ValueError(f"{race_id}: T-{k} {BOARD_NOT_AVAILABLE} (no page stamped by {hhmm})")
    raise ValueError(f"{race_id}: no T-{k} board stamped by {hhmm} is fetched yet")


def member_inputs_live(
    race_date: date, venue: str, race_no: int, *, now: datetime, checkpoint: int
) -> pd.DataFrame:
    """The race's member inputs at T-`checkpoint` as known at `now` (module docstring)."""
    k = int(checkpoint)
    if k not in CHECKPOINTS:
        raise ValueError(f"no live checkpoint T-{k} (have {CHECKPOINTS})")
    now = now.astimezone(timezone.utc)
    race_id = f"jra:{race_date.isoformat()}:{venue}:{int(race_no):02d}"
    post = post_times_for(race_date, venue).get(int(race_no))
    if post is None:
        raise ValueError(f"{race_id}: no post time")
    folder = jra_day_dir(race_date)
    rows = _fetched_by(odds_log.read_rows(folder / f"{venue}{_LOG_SUFFIX}"), race_id, now)
    _check_stamped(rows, race_id, post, k, now)
    card = _card(folder / f"{venue}{_CARD_SUFFIX}", race_id, now)
    runners = card.loc[card["horse_id"].notna(), ["race_id", "horse_no", "horse_id"]]
    panel = panel_values(_day_rows(rows, post), load_board_lag(), runners)
    panel = panel.loc[:, list(PANEL_COLUMNS)].astype(_PANEL_TYPES)
    board = flow_features(panel, checkpoint=k)

    from horsetrack.countries.japan.research.market_form_run import PRIOR

    starters = card.loc[card["horse_no"].isin(board["horse_no"]) & card["horse_id"].notna()]
    form = pd.DataFrame({"horse_no": pd.Series(dtype="int64")})
    if len(starters):
        found = market_form.features_at(
            starters.reset_index(drop=True), _history(race_date), race_date, PRIOR
        )
        form = found.loc[:, list(FORM_COLUMNS)].assign(
            horse_no=starters["horse_no"].to_numpy(dtype="int64")
        )
    out = board.merge(form, on="horse_no", how="left", validate="one_to_one")
    for name in FORM_COLUMNS:
        out[name] = out[name].astype("float64") if name in out else np.nan
    out = out.astype({"horse_no": "int64", "checkpoint": "int64"})
    return out.loc[:, list(COLUMNS)].sort_values("horse_no", ignore_index=True)


# ---------------------------------------------------------------- the stack


def entry_for(models: Any, labels: Mapping[str, str] | None) -> Any:
    """The segment entry whose pairs `labels` all match, else the all-race entry (docstring)."""
    if models is None:
        return None
    for entry in (getattr(models, "ensemble_segments", None) or {}).values():
        pairs = getattr(entry, "segment", ())
        if labels and pairs and all(labels.get(column) == value for column, value in pairs):
            return entry
    return models.ensemble


def _checkpoint(inputs: pd.DataFrame) -> int:
    values = pd.unique(pd.to_numeric(inputs["checkpoint"], errors="coerce"))
    if len(values) != 1 or not np.isfinite(values[0]):
        raise ValueError(f"the inputs must hold one checkpoint, got {list(values)}")
    return int(values[0])


def _member_logp(
    name: str, member: Mapping, rows: pd.DataFrame, ln_q: np.ndarray, *, zero: bool = False
) -> np.ndarray:
    """A member's log P(win) over `rows` as `mining._member` predicts, era_pre_reform 0; with
    `zero`, 0.0 on every row when the member has no input for any of them."""
    features = list(member["features"])
    missing = [f for f in features if f not in rows.columns]
    if zero and features:
        have = [f for f in features if f in rows.columns]
        given = rows[have].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if np.isnan(given).all():
            return np.zeros(len(rows), dtype=float)
    if missing:
        raise MissingInput(f"no {name} input {missing[0]}")
    x = rows[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise MissingInput(f"missing {name} inputs")
    mean, std = np.asarray(member["mean"], dtype=float), np.asarray(member["std"], dtype=float)
    beta = np.asarray(member["beta"], dtype=float)
    era = float(member.get("era") or 0.0) * LIVE_SEGMENTS[mining.ERA]
    u = ln_q * (1.0 + era) + ((x - mean) / std) @ beta
    return mining._log_softmax(u, np.zeros(len(u), dtype=np.int64))


def ensemble_p(
    inputs: pd.DataFrame, fit: Mapping, *, q_proj: Mapping[int, float]
) -> dict[int, float]:
    """The stack's P(win) per horse of `q_proj` (module docstring)."""
    k = _checkpoint(inputs)
    stack = (fit.get("checkpoints") or {}).get(str(k))
    if not isinstance(stack, Mapping):
        raise MissingInput(f"no stack fit at T-{k}")
    spec = meta.MetaSpec(**stack["spec"])
    horses = sorted(int(h) for h in q_proj)
    if not horses:
        raise ValueError("q_proj names no horse")
    q = np.array([float(q_proj[h]) for h in horses], dtype=float)
    if not (np.isfinite(q).all() and (q > 0).all()):
        raise ValueError(f"q_proj must be positive and finite, got {q_proj!r}")
    ln_q = np.log(q / q.sum())

    numbers = pd.to_numeric(inputs["horse_no"], errors="coerce")
    if numbers.duplicated().any():
        raise ValueError("the inputs hold a horse twice")
    rows = inputs.assign(horse_no=numbers).set_index("horse_no").reindex(horses)
    member_fits = fit.get("member_fits") or {}
    zero = fit.get("absent", "drop") == "zero"  # #1026: written by research.ensemble.fit_live
    frame = pd.DataFrame({"race_id": ["live"] * len(horses)})
    for name in spec.members:
        member = (member_fits.get(name) or {}).get(str(k))
        if not isinstance(member, Mapping):
            raise MissingInput(f"no live fit for {name} at T-{k}")
        frame[name] = _member_logp(name, member, rows, ln_q, zero=zero)
    for column in spec.segment_cols:
        if column not in LIVE_SEGMENTS:
            raise ValueError(f"no live value for the segment column {column!r}")
        frame[column] = LIVE_SEGMENTS[column]
    stacked = meta.MetaFit(
        spec=spec,
        coef=pd.Series(dict(stack["coef"]), dtype=float),
        se=pd.Series(dict(stack.get("se") or {}), dtype=float),
        loglik=float(stack.get("loglik", math.nan)),
        n_races=int(stack.get("n_races", 0)),
    )
    p = stacked.predict(frame, q)
    return {h: float(v) for h, v in zip(horses, p, strict=True)}
