"""One board-availability rule for history, Team-Nave and live (#1141; docs/specs/board-at-t.md).

Three times: the stamp cutoff (the latest stamp a board may carry, post - k), the decision time
(the instant the decision is made; history post - k + lag, live now) and, behind both, the
pool's close. `board_available(rows, race_id, pool, decision_utc, *, lag_s, cutoff_utc=None,
post_utc=None)`:

- A board is the rows of one stamp of the race's `pool`: a row's page clock
  (`source_update_utc`), else its `snapshot_utc`, floored to the minute (`stamp_of`). Repeated
  polls of one stamp are one board; per combination its latest row out by the decision.
- A row is out at its `fetched_utc` (our own logs), else at its stamp + `lag_s` (JRA-VAN or
  Team-Nave history: the lag is the source's, injected by the caller); a board at its first row's.
  `lag_s` is one number for every row or (#1300) a mapping band -> seconds over `LAG_BANDS`, the
  logger's cadence tiers by the minutes from a row's stamp to `post_utc` (`lag_band`; `post_utc`
  is required with a mapping): a row without a fetch time is then out at its stamp + its stamp's
  band's lag.
- The eligible boards are those stamped at or before `cutoff_utc` (default `decision_utc`) AND out
  by `decision_utc` (inclusive: a board out exactly at the decision counts). Both predicates are
  applied before any choice, so a late response carrying an older stamp never rolls the choice
  back, and a newer board not yet out is never waited for.
- The choice is the latest eligible board with a price; an eligible board without one (a page of
  dashes) is passed over for the latest older priced board, and the runners a passed-over board
  names scratched (status "SCR", 取消 / 除外; a dash is no news) stay scratched (`Board.rows`
  carries their scratch rows).
- Each pool is its own call: Place has its own availability and age and never delays Win.

The answer (`Board`): `odds` (combination -> price, the low figure of a ranged pool, priced rows
only), `stamp_utc`, `avail_utc`, `age_s` (cutoff_utc - stamp_utc, in seconds), `rows` (the
(availability, row) pairs the board is built from: the chosen board's rows, its pool totals and
the newer scratches) and `skip_reason` None; without one, nothing but a `skip_reason`.

`pick_board(available, *, decision_utc, cutoff_utc)` is the choice on a race's boards given as
stamp -> availability (every board priced); the Team-Nave blocks' frozen rule 1
(`frame/blocks/tn_late.py`) apply it to the store's snapshot stamps.

Who reads it: `snapshot.history_checkpoint` (decision post - k + the JRA-VAN lag, cutoff post - k;
`rule=2` its content too, rule 1, the default, keeps the frozen studies' content) and
`snapshot.live_checkpoint_by_stamp` (decision now, cutoff floor(post - k), our logs' fetch times)
and through it the live inputs (`ensemble_live`, `nowcast_t6_v2.nowcast_t6_live` rule 2), the
feed's T-11 and T-6 references and best bets; #1147: the Team-Nave blocks' rule 2 (decision
post - k + Team-Nave's calibrated lag, cutoff post - k) and `teamnave.parity`'s availability
parity. Pure: no I/O.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from horsetrack.countries.japan import odds_log

_instant = odds_log._instant
_TOTAL = odds_log.POOL_TOTAL
_SCRATCH_TEXTS = ("SCR", "****", "----")  # board.snapshot.SCRATCH_TEXTS (that module imports this)


# #1300: the logger's cadence tiers (config/logger.yaml), outermost first: every race at least every
# 5 min before T-20, every hot race every minute from T-20, the final burst for boards stamped at
# post - 2 min or later, and #1257's T-6 between them. A boundary belongs to the inner band.
LAG_BANDS = ("pre_t20", "t20_t6", "t6_t2", "t2_close")
_BAND_EDGES_MIN = (20.0, 6.0, 2.0)  # each band but the last holds minutes to post above its edge


def lag_band(minutes_to_post: float) -> str:
    """The lag band of a board stamped `minutes_to_post` minutes before its post: m > 20
    "pre_t20", 6 < m <= 20 "t20_t6", 2 < m <= 6 "t6_t2", m <= 2 "t2_close" (after the post too)."""
    for edge, band in zip(_BAND_EDGES_MIN, LAG_BANDS, strict=False):
        if minutes_to_post > edge:
            return band
    return LAG_BANDS[-1]


@dataclass(frozen=True)
class Board:
    """The board `board_available` picks, or why there is none (`skip_reason`)."""

    odds: dict[str, float] = field(default_factory=dict)
    stamp_utc: datetime | None = None
    avail_utc: datetime | None = None
    age_s: float | None = None
    skip_reason: str | None = None
    rows: tuple[tuple[datetime, Mapping[str, Any]], ...] = ()


def minute_of(t: datetime) -> datetime:
    """`t` floored to the minute: a page clock's stamp (JRA prints HH時MM分)."""
    return t.replace(second=0, microsecond=0)


def stamp_of(row: Mapping[str, Any]) -> datetime | None:
    """A row's stamp: its page clock (`source_update_utc`), else its `snapshot_utc`, floored to
    the minute; None when neither can be read."""
    clock = _instant(row.get("source_update_utc"))
    if clock is None:
        clock = _instant(row.get("snapshot_utc"))
    return None if clock is None else minute_of(clock)


def row_available(row: Mapping[str, Any], stamp: datetime, lag_s: float) -> datetime:
    """When a row stamped `stamp` is out: its `fetched_utc`, else `stamp` + `lag_s`."""
    fetched = _instant(row.get("fetched_utc"))
    return fetched if fetched is not None else stamp + timedelta(seconds=float(lag_s))


def eligible(
    available: Mapping[datetime, datetime], *, decision_utc: datetime, cutoff_utc: datetime
) -> list[datetime]:
    """The stamps of `available` (stamp -> availability) stamped at or before `cutoff_utc` and out
    by `decision_utc`, newest first."""
    ok = (s for s, a in available.items() if s <= cutoff_utc and a <= decision_utc)
    return sorted(ok, reverse=True)


def pick_board(
    available: Mapping[datetime, datetime], *, decision_utc: datetime, cutoff_utc: datetime
) -> tuple[datetime, datetime] | None:
    """(stamp, availability) of the latest board stamped at or before `cutoff_utc` and available
    by `decision_utc`, among `available` (stamp -> availability); None when there is none."""
    stamps = eligible(available, decision_utc=decision_utc, cutoff_utc=cutoff_utc)
    return (stamps[0], available[stamps[0]]) if stamps else None


def _scratch(row: Mapping[str, Any]) -> bool:
    status = row.get("status_raw")
    return isinstance(status, str) and status.strip() in _SCRATCH_TEXTS


def _priced(row: Mapping[str, Any]) -> bool:
    return row.get("odds") is not None and not _scratch(row)


def _known_scratch(row: Mapping[str, Any]) -> bool:
    """A scratch the page names (取消 / 除外, status "SCR"); a dash on a board without prices is
    no news about the runner."""
    status = row.get("status_raw")
    return isinstance(status, str) and status.strip() == _SCRATCH_TEXTS[0]


def board_available(
    rows: Iterable[Mapping[str, Any]],
    race_id: str,
    pool: str,
    decision_utc: datetime,
    *,
    lag_s: float | Mapping[str, float],
    cutoff_utc: datetime | None = None,
    post_utc: datetime | None = None,
) -> Board:
    """The latest priced board of `race_id`'s `pool` stamped at or before `cutoff_utc` (default
    `decision_utc`) that is out by `decision_utc` (module docstring). With `lag_s` a mapping band
    -> seconds, a row is lagged by its stamp's band against `post_utc` (ValueError without it)."""
    cutoff = decision_utc if cutoff_utc is None else cutoff_utc
    banded = isinstance(lag_s, Mapping)
    if banded and post_utc is None:
        raise ValueError("a lag by band needs the race's post_utc")
    boards: dict[datetime, dict[str, tuple[datetime, Mapping[str, Any]]]] = {}
    totals: dict[datetime, list[tuple[datetime, Mapping[str, Any]]]] = {}
    times: dict[datetime, datetime] = {}  # a board is out at its first row's
    for row in rows:
        if row.get("race_id") != race_id or row.get("pool") != pool:
            continue
        stamp = stamp_of(row)
        if stamp is None:
            continue
        lag = lag_s[lag_band((post_utc - stamp).total_seconds() / 60.0)] if banded else lag_s
        at = row_available(row, stamp, lag)
        if at > decision_utc:  # not out by the decision: never read
            continue
        key = str(row.get("combination"))
        if key == _TOTAL:
            totals.setdefault(stamp, []).append((at, row))
            continue
        board = boards.setdefault(stamp, {})
        if key not in board or at >= board[key][0]:  # repeated polls: the latest out
            board[key] = (at, row)
        times[stamp] = min(times.get(stamp, at), at)
    newer: list[tuple[datetime, Mapping[str, Any]]] = []  # scratches on passed-over boards
    for stamp in eligible(times, decision_utc=decision_utc, cutoff_utc=cutoff):
        board = boards[stamp]
        odds = {key: float(row["odds"]) for key, (_, row) in board.items() if _priced(row)}
        if not odds:
            newer += [(at, row) for at, row in board.values() if _known_scratch(row)]
            continue
        scratched = {str(row.get("combination")) for _, row in newer}
        return Board(
            odds={key: price for key, price in odds.items() if key not in scratched},
            stamp_utc=stamp,
            avail_utc=times[stamp],
            age_s=(cutoff - stamp).total_seconds(),
            rows=(*board.values(), *totals.get(stamp, ()), *newer),
        )
    when = cutoff.isoformat()
    return Board(skip_reason=f"no priced {pool} board of {race_id} stamped by {when} is out yet")
