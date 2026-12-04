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
  as its page clock floored to the minute; the board named T-k is the one stamped floor(post - k),
  the history checkpoint's definition, from the first fetch of a WIN row stamped then
  (`ready_utc`). Before that fetch, and for good when that stamp never appears, there is no board:
  never an older one.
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
    stamp_utc: datetime | None = None  # #1103: the stamp a live T-k board is named by
    ready_utc: datetime | None = None  # #1103: the first fetch of a page with that stamp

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
    stamped fewer than `post_close_min` minutes before the post (owner decision 3a, 2026-11-29)."""

    lag_s: int
    post_close_min: int


class BoardLagUnknown(FileNotFoundError):
    """The private lag file is missing: `horsetrack japan board-lag run` (#791) writes it."""


LAG_FILE = "jravan-board-lag.json"
LAG_COMMAND = "horsetrack japan board-lag run"
HISTORY_CHECKPOINTS = (11, 6)  # minutes before the post: the JRA-VAN history boards T-11, T-6


def load_board_lag(path: Path | None = None) -> BoardLag:
    """The lag from `path`, else `$HORSETRACK_DATA_DIR/reports/jravan-board-lag.json` (resolved at
    the call); only its `lag_s` and `post_close_min` are read. A missing file is `BoardLagUnknown`,
    a value that is not a whole number of at least 0 a ValueError."""
    path = paths.reports_dir() / LAG_FILE if path is None else path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BoardLagUnknown(f"no JRA-VAN board lag at {path}: run `{LAG_COMMAND}`") from exc
    values = {}
    for name in ("lag_s", "post_close_min"):
        value = raw.get(name) if isinstance(raw, dict) else None
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{path}: {name} is not a whole number of at least 0: {value!r}")
        values[name] = value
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


def history_checkpoint(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime,
    k: int,
    lag: BoardLag,
) -> RaceBoard | None:
    """The JRA-VAN history board named T-k (k 11 or 6): the latest rows stamped at or before
    post - k min outside post_close_min, i.e. `board_at` at post - k min + lag_s, so its `at_utc`
    and `capture_utc` carry the lag. None when there is no such row."""
    if k not in HISTORY_CHECKPOINTS:
        raise ValueError(f"no history checkpoint T-{k} (have {HISTORY_CHECKPOINTS})")
    at_utc = post_utc - timedelta(minutes=k) + timedelta(seconds=lag.lag_s)
    return board_at(rows, race_id, at_utc, post_utc=post_utc, jravan_lag=lag)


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


def minute_of(t: datetime) -> datetime:
    """`t` floored to the minute: a page clock's stamp (JRA prints HH時MM分)."""
    return t.replace(second=0, microsecond=0)


def page_stamp(row: dict[str, Any]) -> datetime | None:
    """The stamp of a logged row: its page clock (`_page_clock`) floored to the minute."""
    clock = _page_clock(row)
    return None if clock is None else minute_of(clock)


def live_checkpoint_by_stamp(
    rows: Iterable[dict[str, Any]],
    race_id: str,
    *,
    post_utc: datetime,
    k: int,
    now: datetime,
) -> RaceBoard | None:
    """The logged board named T-k by its stamp (#1103), as `history_checkpoint` names the history
    boards: S = floor(post - k min); among the race's rows fetched at or before `now` and stamped
    (`page_stamp`) at or before S, per price the latest by fetch time (`board_at` at `now`), with
    `stamp_utc` S and `ready_utc` the first fetch of a WIN row stamped S. None until such a row is
    fetched by `now`, whatever older boards were: never a fallback to an older board. Rows without
    a fetch time are left out."""
    stamp = minute_of(post_utc - timedelta(minutes=k))
    seen: list[dict[str, Any]] = []
    ready: datetime | None = None
    for row in rows:
        if row.get("race_id") != race_id:
            continue
        fetched = _instant(row.get("fetched_utc"))
        at = page_stamp(row)
        if fetched is None or fetched > now or at is None or at > stamp:
            continue
        seen.append(row)
        if at == stamp and row.get("pool") == WIN and (ready is None or fetched < ready):
            ready = fetched
    if ready is None:
        return None
    board = board_at(seen, race_id, now, post_utc=post_utc)
    return None if board is None else replace(board, stamp_utc=stamp, ready_utc=ready)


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
