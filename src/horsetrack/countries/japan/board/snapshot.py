"""The board at a decision time t, the final board, post times and the decision grid.

Rules (docs/specs/board-at-t.md):
- A row is available at its `fetched_utc`, else at its `snapshot_utc` (HKTrack rows have no
  fetched_utc). The board at t takes, per (pool, combination), the latest row available at or
  before t; `capture_utc` is the oldest availability time among the price rows on the board and
  the SCR rows (a stale row dropped for naming a scratched runner does not count).
- Quinella and bracket (#795): `quinella[(a, b)]` from QUINELLA rows, `bracket[(x, y)]` from
  BRACKET_QUINELLA rows, one price each, by the same latest-row rule; a scratched runner drops its
  Quinella pairs, never a bracket pair (bracket numbers). Pair rows neither make a board nor count
  toward `capture_utc`; the final board takes them from the anchor capture.
- A row is final when `source_update_utc` is null and '最終オッズ' is in `page_state` or
  `status_raw`. A capture (rows sharing a snapshot_utc) is final for a pool when it holds a priced
  row of that pool and every one is final. The final board starts from the anchor, the first
  capture final for WIN; PLACE and Wide come from each pool's first final capture at or after the
  anchor, else its latest one before it (HKTrack logs Wide as its own capture ~2 s after WIN+PLACE).
- `bucket_for` maps minutes to post onto the smallest grid horizon at or above it.
- JRA-VAN history (owner decision 3a, 2026-11-29): with a `BoardLag`, a row without a fetch time
  is available at its snapshot_utc + lag_s, and one stamped fewer than post_close_min minutes
  before the post is on no board; logged rows keep their fetch time. `history_checkpoint` names
  the history boards T-11 and T-6 by their stamps, `live_checkpoint` the logged ones by the page's
  clock (kept for the late-window studies).
- Live T-11 and T-6 by their stamp (#1103): `live_checkpoint_by_stamp` reads a logged row's stamp
  as its page clock floored to the minute.
- One availability rule (#1141, `board.availability.board_available`): the history and the live
  T-k boards are named by the latest WIN board stamped at or before post - k (floor(post - k) live)
  that is out by the decision (history: stamp + lag_s, decision post - k + lag_s; live: its first
  fetch, decision now). With the minute post - k missing that is the board of the minute before
  (or older), carrying its `stamp_utc`, `ready_utc` (when it was out) and `age_s` (the cutoff less
  the stamp); live, decided from the wall clock post - k on: None before it and while no WIN page
  stamped by floor(post - k) has been fetched. This replaces #1103's wait for the page stamped
  exactly floor(post - k).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from horsetrack.core import config, paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.availability import (
    LAG_BANDS,
    board_available,
    minute_of,
    stamp_of,
)
from horsetrack.countries.japan.odds_log import POOL_TOTAL

FINAL_TEXT = "最終オッズ"
SCRATCHED = "SCR"
# a WIN or PLACE status_raw (stripped of padding) that scratches the runner: our logger's 'SCR' and
# JRA-VAN history's cancel marks, '****' (after sale) and '----' (before sale); '0000' (no votes) is
# none. Defined here, not in frame.checkpoints, which imports this module.
SCRATCH_TEXTS = (SCRATCHED, "****", "----")
WIN, PLACE, WIDE = "WIN", "PLACE", "QUINELLA_PLACE"
QUINELLA, BRACKET = "QUINELLA", "BRACKET_QUINELLA"
_PRICE_POOLS = (WIN, PLACE, WIDE)
_PAIR_POOLS = (QUINELLA, BRACKET)  # one price per pair, never in capture_utc (#795)
_JST = timezone(timedelta(hours=9))  # Japan keeps no daylight saving time

_instant = odds_log._instant  # one reading of logged timestamps for the log and the board


@dataclass(frozen=True)
class RaceContext:
    race_id: str
    venue: str
    race_no: int
    starters: int


@dataclass(frozen=True)
class RaceBoard:
    race_id: str
    post_utc: datetime | None
    at_utc: datetime
    capture_utc: datetime
    final: bool
    win: dict[int, float]
    place: dict[int, tuple[float, float | None]]
    wide: dict[tuple[int, int], tuple[float, float | None]]
    totals: dict[str, float]
    scratched: frozenset[int]
    quinella: dict[tuple[int, int], float] = field(default_factory=dict)  # (a, b), a < b
    bracket: dict[tuple[int, int], float] = field(default_factory=dict)  # brackets (x, y), x <= y
    stamp_utc: datetime | None = None  # #1103: the stamp a T-k board is named by
    ready_utc: datetime | None = None  # #1103: when the board with that stamp was out
    age_s: float | None = None  # #1141: the cutoff (post - k) less stamp_utc, in seconds

    @property
    def starters(self) -> int:
        """Runners with a WIN price."""
        return len(self.win)

    def context(self) -> RaceContext:
        _, _, venue, race_no = self.race_id.split(":")
        return RaceContext(self.race_id, venue, int(race_no), self.starters)


@dataclass(frozen=True)
class BoardLag:
    """When a JRA-VAN row reaches a board: `lag_s` seconds after its stamp, and never when it is
    stamped fewer than `post_close_min` minutes before the post (owner decision 3a, 2026-11-29).
    `bands` (#1300): the lag by time-to-post band (`availability.LAG_BANDS` -> whole seconds) of a
    versioned logger lag file, None for one lag (`lag_s`) for every board. Equality and hashing
    are the single lag's (`lag_s`, `post_close_min`): the readers of one lag compare those only."""

    lag_s: int
    post_close_min: int
    bands: dict[str, int] | None = field(default=None, compare=False)


class BoardLagUnknown(FileNotFoundError):
    """The private lag file is missing: `horsetrack japan logger-lag run` (#1257) or `horsetrack
    japan board-lag run` (#791) writes it."""


LAG_FILE = "jravan-board-lag.json"
LAG_COMMAND = "horsetrack japan board-lag run"
LOGGER_LAG_FILE = "logger-board-lag.json"  # #1257: the logger's lag by official stamp, preferred
LOGGER_LAG_COMMAND = "horsetrack japan logger-lag run"
HISTORY_CHECKPOINTS = (11, 6)  # minutes before the post: the JRA-VAN history boards T-11, T-6


def board_lag_path() -> Path:
    """The lag file `load_board_lag()` reads, resolved at the call: `$HORSETRACK_DATA_DIR/reports/
    logger-board-lag.json` (#1257) when it exists, else #791's `jravan-board-lag.json`."""
    logger = paths.reports_dir() / LOGGER_LAG_FILE
    return logger if logger.is_file() else paths.reports_dir() / LAG_FILE


def load_board_lag(path: Path | None = None, *, pool: str | None = None) -> BoardLag:
    """The lag from `path`, else `board_lag_path()` (the logger's lag file when it exists, else
    #791's); only its `lag_s` and `post_close_min` are read, with `pool` those of the file's
    `pools[pool]` entry when it has one (#1257), else the top-level ones, and that entry's
    `bands` (#1300: each band's `lag_s`; None when the entry has none). A missing file is
    `BoardLagUnknown`, a value that is not a whole number of at least 0 a ValueError."""
    path = board_lag_path() if path is None else path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BoardLagUnknown(
            f"no board lag at {path}: run `{LOGGER_LAG_COMMAND}` or `{LAG_COMMAND}`"
        ) from exc
    if pool is not None and isinstance(raw, dict):
        pools = raw.get("pools")
        entry = pools.get(pool) if isinstance(pools, dict) else None
        raw = entry if isinstance(entry, dict) else raw

    def whole(value: Any, name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{path}: {name} is not a whole number of at least 0: {value!r}")
        return value

    get = raw.get if isinstance(raw, dict) else (lambda _: None)
    values = {name: whole(get(name), name) for name in ("lag_s", "post_close_min")}
    bands = get("bands")
    if bands is not None:
        if not isinstance(bands, dict):
            raise ValueError(f"{path}: bands is not a mapping: {bands!r}")
        values["bands"] = {
            band: whole((bands.get(band) or {}).get("lag_s"), f"bands.{band}.lag_s")
            for band in LAG_BANDS
        }
    return BoardLag(**values)


# ---------------------------------------------------------------- rows


def _available(row: dict[str, Any]) -> datetime | None:
    """When the row could first be known: its fetch time, else its capture time."""
    fetched = _instant(row.get("fetched_utc"))
    return fetched if fetched is not None else _instant(row.get("snapshot_utc"))


def _key(row: dict[str, Any]) -> tuple[str, Any] | None:
    """(pool, runner) for WIN and PLACE, (pool, (low, high)) for Wide, (pool, POOL_TOTAL) for a
    total; None for a row the board does not read."""
    pool, combination = row.get("pool"), row.get("combination")
    if combination == POOL_TOTAL:
        return (pool, POOL_TOTAL) if row.get("investment") is not None else None
    try:
        if pool in (WIN, PLACE):
            return pool, int(combination)
        if pool == WIDE:
            a, b = sorted(int(part) for part in str(combination).split(","))
            return pool, (a, b)
    except (TypeError, ValueError):
        return None
    return None


def _board_key(row: dict[str, Any]) -> tuple[str, Any] | None:
    """`_key`, and (pool, (low, high)) for a QUINELLA or BRACKET_QUINELLA row (#795). `_key`
    itself is unchanged: the shadow day and feed key the pair pools by their text."""
    key = _key(row)
    if key is not None or row.get("pool") not in _PAIR_POOLS:
        return key
    try:
        a, b = sorted(int(part) for part in str(row.get("combination")).split(","))
    except (TypeError, ValueError):
        return None
    return row["pool"], (a, b)


def _is_final(row: dict[str, Any]) -> bool:
    if row.get("source_update_utc") is not None:
        return False
    return any(FINAL_TEXT in (row.get(field) or "") for field in ("page_state", "status_raw"))


def _is_scratch_row(row: dict[str, Any]) -> bool:
    """True where the row's status_raw, stripped of padding, is one of `SCRATCH_TEXTS`."""
    status = row.get("status_raw")
    return isinstance(status, str) and status.strip() in SCRATCH_TEXTS


def _priced(row: dict[str, Any]) -> bool:
    return row.get("odds") is not None and not _is_scratch_row(row)


def _pool_rows_final(rows: Iterable[dict[str, Any]], pool: str) -> bool:
    """Every priced row of `pool` is final, and there is at least one."""
    priced = [r for r in rows if r.get("pool") == pool and _priced(r)]
    return bool(priced) and all(_is_final(r) for r in priced)


def _win_rows_final(rows: Iterable[dict[str, Any]]) -> bool:
    """Every priced WIN row is final, and there is at least one."""
    return _pool_rows_final(rows, WIN)


def _latest(rows: Iterable[tuple[datetime, dict[str, Any]]]) -> dict[tuple, tuple[datetime, dict]]:
    """Latest row per key by availability; at the same instant the later row given wins."""
    best: dict[tuple, tuple[datetime, dict[str, Any]]] = {}
    for available, row in rows:
        key = _board_key(row)
        if key is None:
            continue
        current = best.get(key)
        if current is None or available >= current[0]:
            best[key] = (available, row)
    return best


def _build(
    race_id: str,
    latest: dict[tuple, tuple[datetime, dict[str, Any]]],
    at_utc: datetime,
    post_utc: datetime | None,
) -> RaceBoard | None:
    pairs = {k: v for k, v in latest.items() if k[0] in _PAIR_POOLS and isinstance(k[1], tuple)}
    prices = {k: v for k, v in latest.items() if k[1] != POOL_TOTAL and k[0] not in _PAIR_POOLS}
    if not prices:
        return None
    scratched = frozenset(
        runner
        for (pool, runner), (_, row) in prices.items()
        if pool in (WIN, PLACE) and _is_scratch_row(row)
    )
    win: dict[int, float] = {}
    place: dict[int, tuple[float, float | None]] = {}
    wide: dict[tuple[int, int], tuple[float, float | None]] = {}
    used: list[datetime] = []  # availability of the rows the board shows, SCR rows included
    for (pool, combination), (available, row) in prices.items():
        if pool in (WIN, PLACE) and _is_scratch_row(row):
            used.append(available)
            continue
        if not _priced(row):
            continue
        runners = combination if pool == WIDE else (combination,)
        if any(runner in scratched for runner in runners):
            continue
        used.append(available)
        odds = float(row["odds"])
        if pool == WIN:
            win[combination] = odds
        else:
            hi = row.get("odds_hi")
            (place if pool == PLACE else wide)[combination] = (
                odds,
                None if hi is None else float(hi),
            )
    quinella: dict[tuple[int, int], float] = {}
    bracket: dict[tuple[int, int], float] = {}
    for (pool, pair), (_, row) in pairs.items():
        if not _priced(row):
            continue
        if pool == BRACKET:  # bracket numbers, not horses: a scratch never removes one
            bracket[pair] = float(row["odds"])
        elif not set(pair) & scratched:
            quinella[pair] = float(row["odds"])
    totals = {
        pool: float(row["investment"])
        for (pool, combination), (_, row) in latest.items()
        if combination == POOL_TOTAL
    }
    win_rows = [row for (pool, _), (_, row) in prices.items() if pool == WIN]
    return RaceBoard(
        race_id=race_id,
        post_utc=post_utc,
        at_utc=at_utc,
        capture_utc=min(used or (available for available, _ in prices.values())),
        final=_win_rows_final(win_rows),
        win=win,
        place=place,
        wide=wide,
        totals=totals,
        scratched=scratched,
        quinella=quinella,
        bracket=bracket,
    )


def _race_rows(rows: Iterable[dict[str, Any]], race_id: str) -> list[tuple[datetime, dict]]:
    out = []
    for row in rows:
        if row.get("race_id") != race_id:
            continue
        available = _available(row)
        if available is not None:
            out.append((available, row))
    return out


# ---------------------------------------------------------------- boards


def _lagged(
    race: list[tuple[datetime, dict]], lag: BoardLag, post_utc: datetime | None
) -> list[tuple[datetime, dict]]:
    """The rows under the JRA-VAN rule: a row without a fetch time at its stamp + lag_s, and none
    stamped fewer than post_close_min minutes before the post; logged rows as they are."""
    if post_utc is None:
        raise ValueError("jravan_lag needs post_utc: the post-close rule is read from the post")
    shift = timedelta(seconds=lag.lag_s)
    closes = post_utc - timedelta(minutes=lag.post_close_min)
    out = []
    for available, row in race:
        if _instant(row.get("fetched_utc")) is not None:
            out.append((available, row))
        elif available <= closes:  # without a fetch time, available is the stamp
            out.append((available + shift, row))
    return out


def board_at(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    at_utc: datetime,
    *,
    post_utc: datetime | None = None,
    jravan_lag: BoardLag | None = None,
) -> RaceBoard | None:
    """The board of `race_id` as it could be known at `at_utc`; None when no price row of the race
    (WIN, PLACE or Wide) is available by then (Quinella and bracket rows alone make none). With
    `jravan_lag` (which needs `post_utc`), a row without a fetch time is available at its
    snapshot_utc + lag_s, and one stamped fewer than post_close_min minutes before `post_utc` is on
    no board at any t; rows with a fetch time keep it. Without it, every row reads as before."""
    race = _race_rows(rows, race_id)
    if jravan_lag is not None:
        race = _lagged(race, jravan_lag, post_utc)
    usable = [(a, r) for a, r in race if a <= at_utc]
    return _build(race_id, _latest(usable), at_utc, post_utc)


BOARD_RULES = (1, 2)  # history_checkpoint's content: 1 as frozen (#792), 2 one board per pool


def history_checkpoint(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime,
    k: int,
    lag: BoardLag,
    rule: int = 1,
) -> RaceBoard | None:
    """The JRA-VAN history board named T-k (k 11 or 6), decided at post - k min + lag_s (its
    `at_utc`), rows stamped within post_close_min of the post on no board. Its `stamp_utc`,
    `ready_utc` and `age_s` are `board_available`'s WIN board's (#1141). The content: `rule` 1
    (the default, as the frozen studies read it), per price the latest row stamped at or before
    post - k min (`board_at` at the decision, so `capture_utc` carries the lag); `rule` 2 (#1141),
    each pool's own `board_available` board, coherent (one stamp a pool) with the newer known
    scratches. None when there is no such row (rule 2: no priced board)."""
    if k not in HISTORY_CHECKPOINTS:
        raise ValueError(f"no history checkpoint T-{k} (have {HISTORY_CHECKPOINTS})")
    if rule not in BOARD_RULES:
        raise ValueError(f"rule must be one of {BOARD_RULES}, got {rule!r}")
    rows = [r for r in rows if r.get("race_id") == race_id]
    cutoff = post_utc - timedelta(minutes=k)
    at_utc = cutoff + timedelta(seconds=lag.lag_s)
    closes = post_utc - timedelta(minutes=lag.post_close_min)
    kept = [r for r in rows if _instant(r.get("fetched_utc")) is not None or _stamped_by(r, closes)]
    if rule == 2:
        board, named = _coherent(kept, race_id, at_utc, lag.lag_s, cutoff, post_utc)
        return None if board is None or named.stamp_utc is None else _named(board, named)
    board = board_at(rows, race_id, at_utc, post_utc=post_utc, jravan_lag=lag)
    if board is None:
        return None
    named = board_available(kept, race_id, WIN, at_utc, lag_s=lag.lag_s, cutoff_utc=cutoff)
    return _named(board, named)


def _coherent(
    rows: list[dict[str, Any]],
    race_id: str,
    decision_utc: datetime,
    lag_s: float,
    cutoff_utc: datetime,
    post_utc: datetime | None,
) -> tuple[RaceBoard | None, Any]:
    """#1141: the board made of each pool's `board_available` board at `decision_utc` (its own
    availability and age: Place never delays Win), and the WIN one that names it."""
    pools = sorted({str(r["pool"]) for r in rows if r.get("pool") is not None})
    named = {
        pool: board_available(rows, race_id, pool, decision_utc, lag_s=lag_s, cutoff_utc=cutoff_utc)
        for pool in pools
    }
    used = [pair for board in named.values() for pair in board.rows]
    win = named.get(WIN) or board_available((), race_id, WIN, decision_utc, lag_s=lag_s)
    return _build(race_id, _latest(used), decision_utc, post_utc), win


def _stamped_by(row: dict[str, Any], closes: datetime) -> bool:
    """A history row (no fetch time) outside the post-close rule: snapshot_utc at or before
    `closes`."""
    snap = _instant(row.get("snapshot_utc"))
    return snap is not None and snap <= closes


def _named(board: RaceBoard, named: Any) -> RaceBoard:
    """`board` carrying the stamp, ready time and age of `board_available`'s WIN board."""
    if named.stamp_utc is None:
        return board
    return replace(board, stamp_utc=named.stamp_utc, ready_utc=named.avail_utc, age_s=named.age_s)


def _page_clock(row: dict[str, Any]) -> datetime | None:
    """The page's own clock (`source_update_utc`), else the row's snapshot_utc."""
    clock = _instant(row.get("source_update_utc"))
    return clock if clock is not None else _instant(row.get("snapshot_utc"))


def live_checkpoint(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime,
    k: int,
    now: datetime,
) -> RaceBoard | None:
    """The logged board named T-k: among the rows fetched at or before `now` whose page clock is at
    or before post - k min, the latest of each price by fetch time (`board_at` at `now` on those
    rows). Rows without a fetch time are left out. None when there is no such row."""
    cutoff = post_utc - timedelta(minutes=k)
    seen = [
        row
        for row in rows
        if row.get("race_id") == race_id
        and _instant(row.get("fetched_utc")) is not None
        and (clock := _page_clock(row)) is not None
        and clock <= cutoff
    ]
    return board_at(seen, race_id, now, post_utc=post_utc)


def page_stamp(row: dict[str, Any]) -> datetime | None:
    """The stamp of a logged row: its page clock (`_page_clock`) floored to the minute
    (`availability.stamp_of`, `minute_of` imported from there)."""
    return stamp_of(row)


def live_checkpoint_by_stamp(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime,
    k: int,
    now: datetime,
) -> RaceBoard | None:
    """The logged board named T-k by its stamp (#1103), as `history_checkpoint` names the history
    boards, under the one availability rule (#1141) at decision `now`, cutoff floor(post - k min),
    on the race's rows with a fetch time (rows without one are left out; a row is out at its first
    fetch): each pool's `board_available` board (`history_checkpoint`'s rule 2), so the page
    stamped floor(post - k) from its first fetch on, before that, or when it never appears, the
    latest older page fetched, with the newer known scratches. `stamp_utc` is the WIN board's
    stamp S, `ready_utc` its first fetch and `age_s` floor(post - k) - S. None before the wall
    clock post - k (the T-k decision is made from then on, as the feed's references; the history
    decides at post - k + lag) and while no priced WIN page stamped by floor(post - k) has been
    fetched."""
    if now < post_utc - timedelta(minutes=k):
        return None
    cutoff = minute_of(post_utc - timedelta(minutes=k))
    race = [
        row
        for row in rows
        if row.get("race_id") == race_id and _instant(row.get("fetched_utc")) is not None
    ]
    board, named = _coherent(race, race_id, now, 0, cutoff, post_utc)
    return None if board is None or named.stamp_utc is None else _named(board, named)


def final_board(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime | None = None,
) -> RaceBoard | None:
    """The final board of `race_id`; None when no capture's priced WIN rows are all final.

    The anchor is the first capture (by snapshot_utc) whose priced WIN rows are all final, and the
    board starts from its rows. PLACE and Wide, each with its SCR rows and pool total, come instead
    from that pool's first final capture at or after the anchor, else its latest final capture
    before it, else are left off. `at_utc` is when the last row taken was available."""
    captures: dict[datetime, list[tuple[datetime, dict[str, Any]]]] = {}
    for available, row in _race_rows(rows, race_id):
        snap = _instant(row.get("snapshot_utc"))
        if snap is not None:
            captures.setdefault(snap, []).append((available, row))
    snaps = sorted(captures)
    anchor = next((s for s in snaps if _win_rows_final(row for _, row in captures[s])), None)
    if anchor is None:
        return None
    taken = [(a, row) for a, row in captures[anchor] if row.get("pool") not in (PLACE, WIDE)]
    for pool in (PLACE, WIDE):
        finals = [s for s in snaps if _pool_rows_final((row for _, row in captures[s]), pool)]
        source = next((s for s in finals if s >= anchor), finals[-1] if finals else None)
        if source is not None:
            taken += [(a, row) for a, row in captures[source] if row.get("pool") == pool]
    at_utc = max(available for available, _ in taken)
    return _build(race_id, _latest(taken), at_utc, post_utc)


# ---------------------------------------------------------------- post times


def _card_path(race_date: date, venue: str) -> Path:
    folder = f"jra_{race_date.isoformat()}_{venue}"
    return paths.processed_dir("jra") / "upcoming" / folder / "races.parquet"


def _card_post_times(path: Path) -> dict[int, datetime]:
    """HKTrack's stored card: race_no -> post_time_local (ISO, +09:00), as aware UTC."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["race_no", "post_time_local"])
    out: dict[int, datetime] = {}
    for no, text in zip(
        table.column("race_no").to_pylist(),
        table.column("post_time_local").to_pylist(),
        strict=True,
    ):
        if no is None or text is None:
            continue
        local = text if isinstance(text, datetime) else datetime.fromisoformat(str(text))
        if local.tzinfo is None:
            local = local.replace(tzinfo=_JST)
        out[int(no)] = local.astimezone(timezone.utc)
    return out


def card_post_times(race_date: date, venue: str) -> dict[int, datetime]:
    """Race number -> post time (aware UTC) from the meeting's stored card alone; empty without
    one. A race the card leaves without a post time is not listed."""
    card = _card_path(race_date, venue)
    return _card_post_times(card) if card.is_file() else {}


def card_race_classes(race_date: date, venue: str) -> dict[int, str | None]:
    """Race number -> `race_class` on the meeting's stored card (None where the card leaves it
    null); empty without a card or without the column."""
    import pyarrow.parquet as pq

    card = _card_path(race_date, venue)
    if not card.is_file():
        return {}
    table = pq.read_table(card)
    if "race_no" not in table.column_names or "race_class" not in table.column_names:
        return {}
    return {
        int(no): None if grade is None else str(grade)
        for no, grade in zip(
            table.column("race_no").to_pylist(), table.column("race_class").to_pylist(), strict=True
        )
        if no is not None
    }


def jra_day_dir(race_date: date, day_dir: Path | None = None) -> Path:
    """The folder of the day's JRA odds logs: `day_dir` when given (a pulled VM folder, ticket
    #236), else the Mac's own `odds_snapshots/jra/<date>/`."""
    if day_dir is not None:
        return day_dir
    return paths.odds_snapshot_path("jra", race_date.isoformat(), "_").parent


def post_times_for(
    race_date: date, venue: str, *, day_dir: Path | None = None
) -> dict[int, datetime]:
    """Race number -> post time (aware UTC) of one meeting: the `<VENUE>.races.json` sidecar beside
    the odds log (in `day_dir` when given), else HKTrack's stored card, else empty."""
    sidecar = odds_log.read_post_times(jra_day_dir(race_date, day_dir) / f"{venue}.races.json")
    if sidecar:
        return sidecar
    return card_post_times(race_date, venue)


# ---------------------------------------------------------------- decision grid


@dataclass(frozen=True)
class DecisionGrid:
    minutes: tuple[int, ...]
    primary: int

    def __post_init__(self) -> None:
        if not self.minutes or any(m <= 0 for m in self.minutes):
            raise ValueError(f"decision grid needs positive minutes, got {self.minutes!r}")
        if self.primary not in self.minutes:
            raise ValueError(f"primary {self.primary} is not on the grid {self.minutes!r}")


def load_decision_grid(path: Path | None = None) -> DecisionGrid:
    """The decision grid from `path`, else the shipped countries/japan/config/decision.yaml."""
    if path is None:
        raw = config.load_country_yaml("japan", "decision")
    else:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    return DecisionGrid(
        minutes=tuple(int(m) for m in raw["grid_min"]), primary=int(raw["primary_min"])
    )


def bucket_for(minutes_to_post: float, grid: DecisionGrid) -> int:
    """The smallest grid horizon at or above `minutes_to_post`, the largest for anything earlier;
    0 at or after the post, when the race no longer takes bets."""
    if minutes_to_post <= 0:
        return 0
    above = [m for m in grid.minutes if m >= minutes_to_post]
    return min(above) if above else max(grid.minutes)
