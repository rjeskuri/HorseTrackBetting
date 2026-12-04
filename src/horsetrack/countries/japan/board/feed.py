"""The live-board feed: a race day's odds, morning and T-20 moves, from the snapshot logs.

Rules (docs/specs/board-feed.md):
- Reads `odds_snapshots/jra/<date>/<VENUE>.jsonl.gz` and the post times of `post_times_for`; never
  requests anything. A row's capture time is its `snapshot_utc`; rows captured after `now()` are
  ignored, so the board is the one that could be shown at `now()`.
- Current: the latest row per (race, pool, combination). Morning reference: the earliest priced
  row captured on race day at or after `morning_from` Japan time. References (#819, the owner's
  decision 3a): `t20_odds`, `t11_odds`, `t6_odds` and `tfinal_odds` at post - 20, 11, 6 and
  `final_min` min, `final_min` being decision.yaml's `primary_min` (read on each build, carried
  on each race). Each is the latest row, among those captured by now, whose page clock
  (`source_update_utc`, else `snapshot_utc`) is at or before post - k; null before then or
  without a post time. Moves are on `odds`; the T-20 -> final move is tfinal / t20 - 1.
  #1103: `t11_odds` and `t6_odds` are taken by their stamp instead, as the history checkpoints
  are (`snapshot.live_checkpoint_by_stamp`): a row's stamp is its page clock floored to the
  minute, and the reference is the latest row (capture order) available by now stamped at or
  before S. #1141 (one availability rule, `availability.board_available` at decision now, cutoff
  floor(post - k), a row out at its fetch time, else its capture time): from the wall clock
  post - k, S is the stamp of the latest WIN board stamped by floor(post - k) that is out, the
  board stamped floor(post - k) once captured, an older one meanwhile or when it never appears;
  null before post - k or while none is out.
- A runner whose current WIN or PLACE row is `SCR` is scratched on every combination of its race
  that contains its number, listed or not since.
- The feed is JSON-ready and carries prices only: no probability, value or bet field.
- Tier 1 (BOARD_POOLS) as above. Tier 2 (TIER2_POOLS, ticket #506): each pool of a race on the
  board as its latest capture at or before now, `{investment, capture_utc, rows}`, rows with
  `combination`, `odds`, `odds_hi` and `status` only; a scratch carries onto FORECAST, TRIO and
  TIERCE, never onto BRACKET_QUINELLA (its numbers are brackets). Only the latest capture per
  (race, pool) is kept as the members are read, so a day's trifecta boards are never held in
  memory; tier-2 rows put no race on the board and do not move `last_capture_utc`. WIN5 rows are
  dropped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.availability import board_available
from horsetrack.countries.japan.board.snapshot import (
    SCRATCHED,
    _available,
    _page_clock,
    jra_day_dir,
    load_decision_grid,
    minute_of,
    page_stamp,
    post_times_for,
)
from horsetrack.countries.japan.odds_log import POOL_TOTAL

_JST = timezone(timedelta(hours=9))  # Japan keeps no daylight saving time
_LOG_SUFFIX = ".jsonl.gz"
_RUNNER_POOLS = ("WIN", "PLACE")  # one runner per combination: where a scratch shows
# The board's pools: tier 1 (logger.yaml `pools`), with their histories and references.
BOARD_POOLS = frozenset({"WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE"})
# Tier 2 (#506): the latest capture only. WIN5 rows never reach the feed.
TIER2_POOLS = frozenset({"BRACKET_QUINELLA", "FORECAST", "TRIO", "TIERCE"})
_BRACKET_POOLS = frozenset({"BRACKET_QUINELLA"})  # combinations of brackets: no scratch carry
T20 = timedelta(minutes=20)
T11 = timedelta(minutes=11)
T6 = timedelta(minutes=6)
# the references a line carries before the final one, each filled at its cutoff (#819)
REFERENCES = (("t20_odds", T20), ("t11_odds", T11), ("t6_odds", T6))
STAMPED = frozenset({"t11_odds", "t6_odds"})  # #1103: taken by their stamp, not the page clock
FINAL_REFERENCE = "tfinal_odds"  # at post - final_min

_instant = odds_log._instant


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def final_min() -> int:
    """The final reference's minutes before the post: decision.yaml's `primary_min`, read now."""
    return load_decision_grid().primary


def references(minutes: int | None = None) -> tuple[tuple[str, timedelta], ...]:
    """(field, offset) of each reference a line carries, the final one at `minutes` before the
    post (decision.yaml's `primary_min`, read now, when None)."""
    minutes = final_min() if minutes is None else minutes
    return (*REFERENCES, (FINAL_REFERENCE, timedelta(minutes=minutes)))


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.astimezone(timezone.utc).isoformat()


def _race_no(race_id: Any) -> int | None:
    """NN of `jra:<date>:<VENUE>:<NN>`; None for anything else."""
    parts = str(race_id).split(":")
    if len(parts) != 4:
        return None
    try:
        return int(parts[3])
    except ValueError:
        return None


def _priced(row: dict[str, Any]) -> bool:
    return row.get("odds") is not None and row.get("status_raw") != SCRATCHED


def _move(current: Any, reference: Any) -> float | None:
    """current / reference - 1, in percent with one decimal; None without both figures."""
    if current is None or reference is None or float(reference) == 0:
        return None
    return round((float(current) / float(reference) - 1) * 100, 1) + 0.0  # no -0.0


def _combination_order(combination: Any) -> tuple:
    try:
        return (0, tuple(int(part) for part in str(combination).split(",")), "")
    except ValueError:
        return (1, (), str(combination))


def _runners(combination: Any) -> set[str]:
    """The runner numbers of a combination (`'1'`, `'1,10'`), as whole numbers."""
    parts = (part.strip() for part in str(combination).split(","))
    return {str(int(part)) if part.isdigit() else part for part in parts}


def _venues_logged(race_date: date, day_dir: Path | None = None) -> list[str]:
    folder = jra_day_dir(race_date, day_dir)
    if not folder.is_dir():
        return []
    return sorted(p.name[: -len(_LOG_SUFFIX)] for p in folder.glob(f"*{_LOG_SUFFIX}"))


def _reference(
    history: list[tuple[datetime, dict[str, Any]]], at: datetime | None
) -> dict[str, Any] | None:
    """The latest row (capture order) whose page clock is at or before `at`, when it is priced;
    None without `at`."""
    if at is None:
        return None
    before = [row for _, row in history if (clock := _page_clock(row)) is not None and clock <= at]
    return before[-1] if before and _priced(before[-1]) else None


def _stamped_reference(
    history: list[tuple[datetime, dict[str, Any]]], stamp: datetime | None, now_utc: datetime
) -> dict[str, Any] | None:
    """#1103: the latest row (capture order) available by now and stamped at or before `stamp`,
    when it is priced; None without `stamp` (the race's board stamped then is not in yet)."""
    if stamp is None:
        return None
    before = [
        row
        for _, row in history
        if (at := page_stamp(row)) is not None
        and at <= stamp
        and (available := _available(row)) is not None
        and available <= now_utc
    ]
    return before[-1] if before and _priced(before[-1]) else None


def _stamps(
    rows: list[tuple[datetime, dict[str, Any]]], post_utc: datetime | None, now_utc: datetime
) -> dict[str, datetime | None]:
    """#1141: field -> the stamp of each stamped reference from the wall clock post - k on: the
    stamp of `availability.board_available`'s WIN board at decision now, cutoff floor(post - k),
    a row out at its `_available` time (its fetch time, else its capture time); None before post
    - k and while no WIN row stamped by floor(post - k) is out."""
    out: dict[str, datetime | None] = {field: None for field in STAMPED}
    if post_utc is None:
        return out
    win = [
        {**row, "fetched_utc": available}
        for _, row in rows
        if row.get("pool") == "WIN" and (available := _available(row)) is not None
    ]
    for field, offset in REFERENCES:
        if field not in STAMPED or not win or now_utc < post_utc - offset:
            continue
        cutoff = minute_of(post_utc - offset)
        race_id = win[0].get("race_id")
        board = board_available(win, race_id, "WIN", now_utc, lag_s=0, cutoff_utc=cutoff)
        out[field] = board.stamp_utc
    return out


def checkpoint_at(
    post_utc: datetime | None, now_utc: datetime, offset: timedelta
) -> datetime | None:
    """post - offset once now has reached it; None before then or without a post time."""
    return None if post_utc is None or now_utc < post_utc - offset else post_utc - offset


def _row_feed(
    history: list[tuple[datetime, dict[str, Any]]],
    morning_start: datetime,
    morning_end: datetime,
    cutoffs: dict[str, datetime | None],
    scratched: bool = False,
    stamps: dict[str, datetime | None] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """One combination's line from its rows in capture order (at the same instant, log order),
    with its references at `cutoffs` (field -> post - offset, or None while ahead), those of
    `stamps` (field -> the stamp, or None while not in, #1103) by their stamp; `scratched` when
    one of its runners is out of the race."""
    _, current = history[-1]
    morning = next(
        (row for at, row in history if morning_start <= at < morning_end and _priced(row)), None
    )
    refs = {}
    for field, at in cutoffs.items():
        if stamps is not None and field in stamps and now_utc is not None:
            ref = _stamped_reference(history, stamps[field], now_utc)
        else:
            ref = _reference(history, at)
        refs[field] = None if ref is None else ref.get("odds")
    morning_odds = None if morning is None else morning.get("odds")
    t20_odds, tfinal_odds = refs["t20_odds"], refs[FINAL_REFERENCE]
    priced = _priced(current) and not scratched
    return {
        "combination": current.get("combination"),
        "odds": current.get("odds") if priced else None,
        "odds_hi": current.get("odds_hi") if priced else None,
        "status": SCRATCHED if scratched else current.get("status_raw"),
        "morning_odds": morning_odds,
        "move_morning_pct": _move(current.get("odds"), morning_odds) if priced else None,
        "t20_odds": t20_odds,
        "move_t20_pct": _move(current.get("odds"), t20_odds) if priced else None,
        "t11_odds": refs["t11_odds"],
        "t6_odds": refs["t6_odds"],
        "tfinal_odds": tfinal_odds,
        "move_t20_tfinal_pct": _move(tfinal_odds, t20_odds) if priced else None,
    }


class _Tier2:
    """The tier-2 rows a board as of now shows: per (race, pool) the latest capture at or before
    now (the rows sharing its snapshot_utc; at one instant the later row in the log wins) and the
    latest pool total carrying an investment. An older capture is dropped as a newer one arrives,
    so one capture per pool is held, never a day's history."""

    def __init__(self, now_utc: datetime) -> None:
        self.now_utc = now_utc
        # (race_id, pool) -> (capture time, {combination: the feed's row})
        self.captures: dict[tuple[str, str], tuple[datetime, dict[Any, dict[str, Any]]]] = {}
        self.totals: dict[tuple[str, str], tuple[datetime, Any]] = {}

    def offer(self, row: dict[str, Any]) -> None:
        at = _instant(row.get("snapshot_utc"))
        if at is None or at > self.now_utc:
            return
        key = (str(row.get("race_id")), str(row.get("pool")))
        if row.get("combination") == POOL_TOTAL:
            if row.get("investment") is None:
                return
            total = self.totals.get(key)
            if total is None or at >= total[0]:
                self.totals[key] = (at, row.get("investment"))
            return
        capture = self.captures.get(key)
        if capture is None or at > capture[0]:
            capture = self.captures[key] = (at, {})
        elif at < capture[0]:
            return
        combination = row.get("combination")
        capture[1][combination] = {
            "combination": combination,
            "odds": row.get("odds"),
            "odds_hi": row.get("odds_hi"),
            "status": row.get("status_raw"),
        }

    def pools(self, race_id: str, out_runners: set[str]) -> dict[str, dict[str, Any]]:
        """The race's captured tier-2 pools, `out_runners` scratched on FORECAST, TRIO, TIERCE.
        Each capture is handed over once (the race is built once per board)."""
        out = {}
        for pool in sorted(TIER2_POOLS):
            capture = self.captures.pop((race_id, pool), None)
            if capture is None:
                continue
            at, lines = capture
            total = self.totals.get((race_id, pool))
            carry = pool not in _BRACKET_POOLS
            rows = []
            for combination in sorted(lines, key=_combination_order):
                line = lines[combination]
                if carry and _runners(combination) & out_runners:
                    line = {**line, "odds": None, "odds_hi": None, "status": SCRATCHED}
                rows.append(line)
            out[pool] = {
                "investment": None if total is None else total[1],
                "capture_utc": _iso(at),
                "rows": rows,
            }
        return out


def _race_feed(
    race_id: str,
    race_no: int,
    rows: list[tuple[datetime, dict[str, Any]]],
    post_utc: datetime | None,
    now_utc: datetime,
    morning_start: datetime,
    morning_end: datetime,
    tier2: _Tier2,
    final_minutes: int,
) -> dict[str, Any]:
    cutoffs = {
        field: checkpoint_at(post_utc, now_utc, offset)
        for field, offset in references(final_minutes)
    }
    ordered = sorted(rows, key=lambda pair: pair[0])  # stable: log order within an instant
    stamps = _stamps(ordered, post_utc, now_utc)
    histories: dict[str, dict[Any, list[tuple[datetime, dict[str, Any]]]]] = {}
    for at, row in ordered:
        pool, combination = row.get("pool"), row.get("combination")
        lines = histories.setdefault(pool, {})
        if combination != POOL_TOTAL:
            lines.setdefault(combination, []).append((at, row))
    totals = odds_log.latest_totals(row for _, row in ordered)
    out_runners = {
        runner
        for pool in _RUNNER_POOLS
        for combination, history in histories.get(pool, {}).items()
        if history[-1][1].get("status_raw") == SCRATCHED
        for runner in _runners(combination)
    }
    pools = {}
    for pool in sorted(histories, key=str):
        total = totals.get((race_id, pool))
        pools[pool] = {
            "investment": None if total is None else total.get("investment"),
            "rows": [
                _row_feed(
                    histories[pool][c],
                    morning_start,
                    morning_end,
                    cutoffs,
                    scratched=bool(_runners(c) & out_runners),
                    stamps=stamps,
                    now_utc=now_utc,
                )
                for c in sorted(histories[pool], key=_combination_order)
            ],
        }
    pools.update(tier2.pools(race_id, out_runners))
    return {
        "race_no": race_no,
        "race_id": race_id,
        "post_utc": _iso(post_utc),
        "last_capture_utc": _iso(ordered[-1][0]),
        "final_min": final_minutes,
        "pools": dict(sorted(pools.items())),
    }


def _venue_races(
    rows: Iterable[dict[str, Any]],
    post_times: dict[int, datetime],
    now_utc: datetime,
    morning_start: datetime,
    morning_end: datetime,
    tier2: _Tier2,
    final_minutes: int,
) -> list[dict[str, Any]]:
    by_race: dict[tuple[int, str], list[tuple[datetime, dict[str, Any]]]] = {}
    for row in rows:
        at, no = _instant(row.get("snapshot_utc")), _race_no(row.get("race_id"))
        if at is None or no is None or at > now_utc:
            continue
        by_race.setdefault((no, str(row["race_id"])), []).append((at, row))
    return [
        _race_feed(
            race_id,
            no,
            by_race[(no, race_id)],
            post_times.get(no),
            now_utc,
            morning_start,
            morning_end,
            tier2,
            final_minutes,
        )
        for no, race_id in sorted(by_race)
    ]


def build_board(
    race_date: date,
    *,
    venues: Iterable[str] | None = None,
    now: Callable[[], datetime] = utc_now,
    morning_from: str = "07:00",
    day_dir: Path | None = None,
) -> dict[str, Any]:
    """The board of `race_date` as of `now()`: every venue logged that day (or only `venues`),
    races in number order, each pool's lines with their morning, T-20 and T-20 -> final moves.
    The logs are read from `day_dir` when given (a pulled VM folder), else the Mac's own day
    folder."""
    now_utc = now().astimezone(timezone.utc)
    final_minutes = final_min()
    morning_start = datetime.combine(race_date, time.fromisoformat(morning_from), _JST)
    morning_end = datetime.combine(race_date + timedelta(days=1), time(0, 0), _JST)
    logged = _venues_logged(race_date, day_dir)
    if venues is not None:
        wanted = set(venues)
        logged = [venue for venue in logged if venue in wanted]
    out = []
    for venue in logged:
        log_path = jra_day_dir(race_date, day_dir) / f"{venue}{_LOG_SUFFIX}"
        rows, tier2 = [], _Tier2(now_utc)
        for member in odds_log.iter_members(log_path):
            for row in member:
                pool = row.get("pool")
                if pool in BOARD_POOLS:
                    rows.append(row)
                elif pool in TIER2_POOLS:
                    tier2.offer(row)
        races = _venue_races(
            rows,
            post_times_for(race_date, venue, day_dir=day_dir),
            now_utc,
            morning_start,
            morning_end,
            tier2,
            final_minutes,
        )
        out.append({"venue": venue, "races": races})
    return {"race_date": race_date.isoformat(), "generated_utc": _iso(now_utc), "venues": out}
