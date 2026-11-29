"""How much of the pool and how much the prices move between T-6, T-3, T-2 and the final (#793).

Pre-registered as `japan-late-window-v1` (`family_spec`, frozen with `horsetrack japan
late-window freeze` before any read). On our own logs of public JRA odds pages
(`odds_snapshots/jra/<day>/<VENUE>.jsonl.gz`, read raw: the parquet has no page clock), per race
and pool, at each checkpoint k of `CHECKPOINTS`:

- the board a bettor had at t = post - k (`board_at`): the latest capture of the pool available at
  or before t (a row is available at its `fetched_utc`, else its `snapshot_utc`; a capture at its
  last row's availability), with its page-clock age t - source_update_utc;
- the pool total's share of the final pool (`pool_share`): the latest total available at or before
  t, kept when it is at most `TOTAL_WINDOW_MIN` old, over the final capture's total; a race without
  one is counted, never imputed;
- price moves d = ln O_end - ln O_start (`price_moves`) for `PAIRS`, by the band of the starting
  price, as the median of d and the mean of |d|;
- the share of races whose WIN favourite at k is not the final one (`favourite_changes`).

`run_study` refuses (`FamilyNotFrozen`) before it opens a file unless the family is frozen with
this spec, drops every holdout day by its name before listing it, appends one registry record per
run and writes the public report (no JRA-VAN or JRDB figure, D21). The choice between T-3 and T-2
stays the owner's (D2).
"""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import (
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.snapshot import post_times_for
from horsetrack.countries.japan.odds_log import POOL_TOTAL

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 793, "P793"
FAMILY_ID = "japan-late-window-v1"
SOURCES = ("jra",)  # our own logs of public JRA pages
FOLD = "development"
CHECKPOINTS = (6, 3, 2)
TOTAL_WINDOW_MIN = 1.0
PAIRS = (("T-6", "final"), ("T-3", "final"), ("T-2", "final"), ("T-3", "T-2"))
BANDS = (  # (upper edge, exclusive; label) on the starting price
    (2.0, "1-2"),
    (5.0, "2-5"),
    (10.0, "5-10"),
    (20.0, "10-20"),
    (50.0, "20-50"),
    (100.0, "50-100"),
    (1000.0, "100-1000"),
    (math.inf, "1000+"),
)
POOL_ORDER = ("WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "BRACKET_QUINELLA", "FORECAST", "TRIO",
              "TIERCE")  # fmt: skip
FINAL_TEXT, SCRATCHED = "最終オッズ", "SCR"
DEFAULT_REPORT = Path("docs") / "experiments" / "late-window-japan.md"


class FamilyNotFrozen(RuntimeError):
    """`FAMILY_ID` is not frozen with `family_spec()`: nothing was read or written."""


def family_spec() -> dict:
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": "how much of the pool and how much the prices move between T-6, T-3, T-2 "
        "and the final, so the owner can choose T-3 or T-2 (D2)",
        "data": "odds_snapshots/jra/<day>/<VENUE>.jsonl.gz, read raw; post times from the "
        "<VENUE>.races.json sidecar, else the stored card",
        "days": "every logged development day; holdout days dropped by name before any read",
        "checkpoints_min": list(CHECKPOINTS),
        "availability": "fetched_utc, else snapshot_utc; a capture at its last row's",
        "board_at_k": "latest capture of the pool available at or before post - k",
        "final_board": "first capture whose priced rows of the pool are all final",
        "page_age": "(post - k) - source_update_utc, minutes",
        "total_window_min": TOTAL_WINDOW_MIN,
        "share": "latest total available at or before post - k, at most total_window_min old, "
        "over the final capture's total; none near k is counted, never imputed",
        "moves": {
            "pairs": [list(pair) for pair in PAIRS],
            "d": "ln O_end - ln O_start over combinations priced on both boards (low end of a "
            "ranged price)",
            "band_on": "starting price",
            "bands": [[label, None if math.isinf(edge) else edge] for edge, label in BANDS],
            "statistics": ["median of d", "mean of |d|"],
        },
        "favourite": "the WIN favourite set (lowest price) at k differs from the final one, over "
        "races with a WIN board at k and a final WIN board",
    }


def _check_frozen(registry: Registry) -> None:
    if registry.frozen_spec_hash(FAMILY_ID) != _spec_hash(family_spec()):
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan late-window freeze` "
            "first; nothing was read"
        )


# --------------------------------------------------------------------------- one race's rows


@dataclass(frozen=True)
class Board:
    snapshot_utc: pd.Timestamp
    fetched_utc: pd.Timestamp | None
    source_update_utc: pd.Timestamp | None
    page_age_min: float | None
    odds: dict[str, float]
    final: bool


@dataclass(frozen=True)
class Share:
    total_k: float
    total_final: float
    share: float
    age_min: float


@dataclass(frozen=True)
class RaceLog:
    race_id: str
    race_date: date
    post_utc: datetime
    rows: pd.DataFrame


_PREPARED = ("pool", "combination", "odds", "investment", "snap", "fetched", "clock", "avail",
             "priced", "total", "final")  # fmt: skip


def _column(rows: pd.DataFrame, name: str) -> pd.Series:
    if name in rows.columns:
        return rows[name]
    return pd.Series([None] * len(rows), index=rows.index, dtype=object)


def _utc(values: pd.Series) -> pd.Series:
    stamps = pd.to_datetime(values, utc=True, format="ISO8601", errors="coerce")
    return stamps.astype("datetime64[ns, UTC]")


def _text(values: pd.Series) -> pd.Series:
    return values.astype(object).where(values.notna(), "").astype(str)


def _prepare(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows typed for reading: availability, page clock, priced/total/final flags."""
    if set(_PREPARED) <= set(rows.columns):
        return rows
    snap, fetched = _utc(_column(rows, "snapshot_utc")), _utc(_column(rows, "fetched_utc"))
    clock = _utc(_column(rows, "source_update_utc"))
    combination = _column(rows, "combination").astype(object)
    odds = pd.to_numeric(_column(rows, "odds"), errors="coerce").astype(float)
    investment = pd.to_numeric(_column(rows, "investment"), errors="coerce").astype(float)
    status = _text(_column(rows, "status_raw"))
    state = _text(_column(rows, "page_state"))
    is_total = combination == POOL_TOTAL
    return pd.DataFrame(
        {
            "pool": _column(rows, "pool").astype(object),
            "combination": combination,
            "odds": odds,
            "investment": investment,
            "snap": snap,
            "fetched": fetched,
            "clock": clock,
            "avail": fetched.where(fetched.notna(), snap),
            "priced": ~is_total & (odds > 0) & (status != SCRATCHED),
            "total": is_total & investment.notna(),
            "final": clock.isna()
            & (
                state.str.contains(FINAL_TEXT, regex=False)
                | status.str.contains(FINAL_TEXT, regex=False)
            ),
        },
        index=rows.index,
    )


def _at(post_utc: datetime, k: float) -> pd.Timestamp:
    post = pd.Timestamp(post_utc)
    post = post.tz_localize("UTC") if post.tzinfo is None else post.tz_convert("UTC")
    return post - pd.Timedelta(minutes=k)


def _minutes(delta: pd.Timedelta) -> float:
    return delta.total_seconds() / 60.0


def _optional(value) -> pd.Timestamp | None:
    return None if value is None or pd.isna(value) else value


def _board(rows: pd.DataFrame, at: pd.Timestamp | None) -> Board:
    final = bool(rows["final"].all())
    clock = _optional(rows["clock"].max())
    age = None if final or clock is None or at is None else _minutes(at - clock)
    return Board(
        snapshot_utc=rows["snap"].iloc[0],
        fetched_utc=_optional(rows["fetched"].max()),
        source_update_utc=clock,
        page_age_min=age,
        odds={c: float(o) for c, o in zip(rows["combination"], rows["odds"], strict=True)},
        final=final,
    )


def _priced(p: pd.DataFrame, pool: str) -> pd.DataFrame:
    return p[(p["pool"] == pool) & p["priced"] & p["snap"].notna()]


def _board_at(p: pd.DataFrame, post_utc: datetime, k: float, pool: str) -> Board | None:
    t = _at(post_utc, k)
    priced = _priced(p, pool)
    captures = priced.groupby("snap")["avail"].max().reset_index()
    captures = captures[captures["avail"] <= t]
    if captures.empty:
        return None
    snap = captures.sort_values(["avail", "snap"])["snap"].iloc[-1]
    return _board(priced[priced["snap"] == snap], t)


def _final_snap(p: pd.DataFrame, pool: str) -> pd.Timestamp | None:
    finals = _priced(p, pool).groupby("snap")["final"].all()
    finals = finals[finals]
    return None if finals.empty else finals.index.min()


def _final_board(p: pd.DataFrame, pool: str) -> Board | None:
    snap = _final_snap(p, pool)
    if snap is None:
        return None
    priced = _priced(p, pool)
    return _board(priced[priced["snap"] == snap], None)


def _pool_share(p: pd.DataFrame, post_utc: datetime, k: float, pool: str) -> Share | None:
    t = _at(post_utc, k)
    totals = p[(p["pool"] == pool) & p["total"]]
    known = totals[totals["avail"] <= t]
    if known.empty:
        return None
    latest = known.sort_values(["avail", "snap"]).iloc[-1]
    age = _minutes(t - latest["avail"])
    snap = _final_snap(p, pool)
    final_totals = totals[totals["snap"] == snap] if snap is not None else totals.iloc[0:0]
    if age > TOTAL_WINDOW_MIN or final_totals.empty:
        return None
    total_final = float(final_totals["investment"].iloc[-1])
    if total_final <= 0:
        return None
    total_k = float(latest["investment"])
    return Share(total_k=total_k, total_final=total_final, share=total_k / total_final, age_min=age)


def board_at(rows: pd.DataFrame, *, post_utc: datetime, k: float, pool: str) -> Board | None:
    """The latest capture of `pool` available at or before post - k; None without one."""
    return _board_at(_prepare(rows), post_utc, k, pool)


def final_board(rows: pd.DataFrame, *, pool: str) -> Board | None:
    """The pool's first capture whose priced rows are all final; None without one."""
    return _final_board(_prepare(rows), pool)


def pool_share(rows: pd.DataFrame, *, post_utc: datetime, k: float, pool: str) -> Share | None:
    """The total near k over the final total; None when either is missing (never imputed)."""
    return _pool_share(_prepare(rows), post_utc, k, pool)


def band_of(odds: float) -> str:
    return next(label for edge, label in BANDS if odds < edge)


# --------------------------------------------------------------------------- per race records


def _pool_key(pool: str) -> tuple[int, str]:
    return (POOL_ORDER.index(pool) if pool in POOL_ORDER else len(POOL_ORDER), pool)


def _pools(p: pd.DataFrame) -> list[str]:
    return sorted({pool for pool in p["pool"].dropna().unique()}, key=_pool_key)


def _favourites(board: Board | None) -> frozenset[str] | None:
    if board is None or not board.odds:
        return None
    low = min(board.odds.values())
    return frozenset(c for c, o in board.odds.items() if o == low)


@dataclass
class _Records:
    """Per-race readings, gathered race by race so a day's rows need not stay in memory."""

    shares: list[tuple] = field(default_factory=list)  # (pool, k, race_date, share | None)
    moves: list[tuple] = field(default_factory=list)  # (pool, start, end, band, d)
    boards: list[tuple] = field(default_factory=list)  # (pool, k, page_age | None)
    favourites: list[tuple] = field(default_factory=list)  # (k, changed)
    captures: list[tuple] = field(default_factory=list)  # (pool, start, end, same capture)

    def add(self, race: RaceLog) -> None:
        p = _prepare(race.rows)
        for pool in _pools(p):
            boards = {f"T-{k}": _board_at(p, race.post_utc, k, pool) for k in CHECKPOINTS}
            boards["final"] = _final_board(p, pool)
            for k in CHECKPOINTS:
                share = _pool_share(p, race.post_utc, k, pool)
                self.shares.append(
                    (pool, k, race.race_date, None if share is None else share.share)
                )
                if (board := boards[f"T-{k}"]) is not None:
                    self.boards.append((pool, k, board.page_age_min))
            for start, end in PAIRS:
                first, last = boards[start], boards[end]
                if first is None or last is None:
                    continue
                self.captures.append((pool, start, end, first.snapshot_utc == last.snapshot_utc))
                for combination, o_start in first.odds.items():
                    o_end = last.odds.get(combination)
                    if o_end is not None and o_end > 0:
                        d = math.log(o_end) - math.log(o_start)
                        self.moves.append((pool, start, end, band_of(o_start), d))
            if pool == "WIN":
                final = _favourites(boards["final"])
                for k in CHECKPOINTS:
                    at_k = _favourites(boards[f"T-{k}"])
                    if final is not None and at_k is not None:
                        self.favourites.append((k, at_k != final))


def _records(races: Iterable[RaceLog]) -> _Records:
    records = _Records()
    for race in races:
        records.add(race)
    return records


def _share_frame(shares: list[tuple]) -> pd.DataFrame:
    columns = ["pool", "k", "n_days", "n_races", "n_without_total", "share_mean", "share_median"]
    out = []
    for pool in sorted({s[0] for s in shares}, key=_pool_key):
        for k in CHECKPOINTS:
            mine = [s for s in shares if s[0] == pool and s[1] == k]
            values = [s[3] for s in mine if s[3] is not None]
            out.append({
                "pool": pool,
                "k": k,
                "n_days": len({s[2] for s in mine}),
                "n_races": len(mine),
                "n_without_total": len(mine) - len(values),
                "share_mean": statistics.fmean(values) if values else math.nan,
                "share_median": statistics.median(values) if values else math.nan,
            })  # fmt: skip
    return pd.DataFrame(out, columns=columns)


def _move_frame(moves: list[tuple], *, by_band: bool = True) -> pd.DataFrame:
    columns = ["pool", "start", "end", "band", "n", "median", "mean_abs"]
    groups: dict[tuple, list[float]] = {}
    for pool, start, end, band, d in moves:
        groups.setdefault((pool, start, end, band if by_band else "all"), []).append(d)
    bands = [label for _, label in BANDS]

    def order(key: tuple) -> tuple:
        pool, start, end, band = key
        return (_pool_key(pool), PAIRS.index((start, end)), bands.index(band) if by_band else 0)

    out = [
        (*key, len(ds), statistics.median(ds), statistics.fmean(abs(d) for d in ds))
        for key, ds in sorted(groups.items(), key=lambda item: order(item[0]))
    ]
    return pd.DataFrame(out, columns=columns)


def _capture_frame(captures: list[tuple]) -> pd.DataFrame:
    """Per (pool, start, end): races with both boards, and those whose two boards are one capture
    (their moves are zero by construction: the logger's cadence, not a stable price)."""
    groups: dict[tuple, list[bool]] = {}
    for pool, start, end, same in captures:
        groups.setdefault((pool, start, end), []).append(same)
    out = [
        (*key, len(same), sum(same))
        for key, same in sorted(
            groups.items(), key=lambda i: (_pool_key(i[0][0]), PAIRS.index(i[0][1:]))
        )
    ]
    return pd.DataFrame(out, columns=["pool", "start", "end", "n_races", "n_same_capture"])


def _same_capture(captures: pd.DataFrame, pool: str, start: str, end: str) -> tuple[int, int]:
    mine = captures[
        (captures["pool"] == pool) & (captures["start"] == start) & (captures["end"] == end)
    ]
    if mine.empty:
        return 0, 0
    return int(mine["n_same_capture"].iloc[0]), int(mine["n_races"].iloc[0])


def _favourite_frame(favourites: list[tuple]) -> pd.DataFrame:
    out = []
    for k in CHECKPOINTS:
        changed = [c for kk, c in favourites if kk == k]
        n, n_changed = len(changed), sum(changed)
        out.append((k, n, n_changed, n_changed / n if n else math.nan))
    return pd.DataFrame(out, columns=["k", "n_races", "n_changed", "share"])


def share_table(races: Iterable[RaceLog]) -> pd.DataFrame:
    """One row per (pool, k) of every pool logged: days, races, races without a share, and the
    share's mean and median over the races with one."""
    return _share_frame(_records(races).shares)


def price_moves(races: Iterable[RaceLog]) -> pd.DataFrame:
    """One row per (pool, start, end, band of the starting price): n, median d, mean |d|."""
    return _move_frame(_records(races).moves)


def favourite_changes(races: Iterable[RaceLog]) -> pd.DataFrame:
    """One row per k: races with a WIN board at k and a final one, those whose favourite moved."""
    return _favourite_frame(_records(races).favourites)


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class StudyResult:
    days: tuple[date, ...]
    shares: pd.DataFrame
    moves: pd.DataFrame
    favourites: pd.DataFrame
    report_path: Path
    run_id: str


def _day_names(root: Path, days: Iterable[date] | None) -> list[date]:
    """Development days to read, holdout days dropped by name before any of them is listed."""
    if days is None:
        named = []
        for child in root.iterdir() if root.is_dir() else ():
            try:
                named.append(date.fromisoformat(child.name))
            except ValueError:
                continue
    else:
        named = list(days)
    return sorted({d for d in named if not is_holdout_day(COUNTRY, d)})


def _race_no(race_id: str) -> int | None:
    try:
        return int(str(race_id).rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return None  # WIN5 rows and anything not a race


def _read_venue(path: Path, day: date, venue: str) -> tuple[list[RaceLog], int]:
    """The venue's races with a post time, and the number of logged races without one."""
    posts = post_times_for(day, venue)
    chunks: dict[str, list[pd.DataFrame]] = {}
    for member in odds_log.iter_members(path):
        by_race: dict[str, list[dict]] = {}
        for row in member:
            by_race.setdefault(row.get("race_id"), []).append(row)
        for race_id, rows in by_race.items():
            if _race_no(race_id) is not None:
                chunks.setdefault(race_id, []).append(_prepare(pd.DataFrame(rows)))
    races, missing = [], 0
    for race_id in sorted(chunks):
        post = posts.get(_race_no(race_id))
        if post is None:
            missing += 1
            continue
        rows = pd.concat(chunks[race_id], ignore_index=True)
        races.append(RaceLog(race_id=race_id, race_date=day, post_utc=post, rows=rows))
    return races, missing


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def run_study(
    *, registry: Registry, report_path: Path | str, days: Iterable[date] | None = None
) -> StudyResult:
    """Read the logged development days, measure, append one registry record, write the report."""
    _check_frozen(registry)
    root = paths.data_dir() / "odds_snapshots" / "jra"
    records, read, builds, n_races, no_post = _Records(), [], {}, 0, 0
    for day in _day_names(root, days):
        logs = sorted((root / day.isoformat()).glob("*.jsonl.gz"))
        for log in logs:
            venue = log.name.removesuffix(".jsonl.gz")
            races, missing = _read_venue(log, day, venue)
            for race in races:
                records.add(race)
            n_races, no_post = n_races + len(races), no_post + missing
            builds[f"odds_log:{day.isoformat()}:{venue}"] = _digest(log)
        if logs:
            read.append(day)
    shares, moves = _share_frame(records.shares), _move_frame(records.moves)
    pooled = _move_frame(records.moves, by_band=False)
    favourites = _favourite_frame(records.favourites)
    record = _record(read, shares, pooled, favourites, builds, n_races, no_post)
    run_id = registry.append(record)
    text = _report(read, n_races, no_post, shares, moves, pooled, favourites, records, run_id)
    path = write_report(Path(report_path), text, sources=SOURCES)
    return StudyResult(tuple(read), shares, moves, favourites, path, run_id)


def _record(days, shares, pooled, favourites, builds, n_races, no_post) -> RunRecord:
    metrics = []
    for r in shares.itertuples():
        if math.isfinite(r.share_median):
            n = int(r.n_races - r.n_without_total)
            name = f"share_median[{r.pool}@T-{r.k}]"
            metrics.append(FoldMetric(FOLD, name, float(r.share_median), None, None, n))
    for r in pooled.itertuples():
        name = f"mean_abs_move[{r.pool}:{r.start}->{r.end}]"
        metrics.append(FoldMetric(FOLD, name, float(r.mean_abs), None, None, int(r.n)))
    for r in favourites.itertuples():
        if r.n_races:
            name = f"favourite_change_share@T-{r.k}"
            metrics.append(FoldMetric(FOLD, name, float(r.share), None, None, int(r.n_races)))
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant="v1",
        ticket=TICKET,
        git_sha=_git_sha(),
        data_builds=builds,
        sources=SOURCES,
        fold_scheme="descriptive:logged-development-days",
        components={"study": "research/late_window.py"},
        params={
            "spec_hash": _spec_hash(family_spec()),
            "days": [d.isoformat() for d in days],
            "n_races": n_races,
            "n_races_without_post_time": no_post,
            "checkpoints_min": list(CHECKPOINTS),
            "total_window_min": TOTAL_WINDOW_MIN,
        },
        metrics=tuple(metrics),
        status="scored" if metrics else "failed",
        notes={"run_utc": datetime.now(timezone.utc).isoformat()},  # a rerun is a new record
    )


# --------------------------------------------------------------------------- the report


def _num(value, digits: int = 3) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _pooled(pooled: pd.DataFrame, pool: str, start: str, end: str):
    row = pooled[(pooled["pool"] == pool) & (pooled["start"] == start) & (pooled["end"] == end)]
    return (None, 0) if row.empty else (float(row["mean_abs"].iloc[0]), int(row["n"].iloc[0]))


def _report(days, n_races, no_post, shares, moves, pooled, favourites, records, run_id) -> str:
    day_list = ", ".join(d.isoformat() for d in days) or "none"
    ages: dict[tuple, list[float]] = {}
    for pool, k, age in records.boards:
        ages.setdefault((pool, k), []).append(age)
    lines = [
        "# Late window: pool and price moves between T-6, T-3, T-2 and the final (Japan, #793)",
        "",
        f"Family `{FAMILY_ID}` (spec hash `{_spec_hash(family_spec())}`), registry run "
        f"`{run_id}`, written by `horsetrack japan late-window run`. Figures come from our own "
        "logs of public JRA odds pages; no JRA-VAN or JRDB figure is used (D21).",
        "",
        f"**This rests on a few logged days only: {len(days)} development days ({day_list}), "
        f"{n_races} races.** Every figure describes those days; none is a stable estimate. "
        f"Races logged without a post time, left out: {no_post}. Holdout days are dropped by "
        "name before any file is read.",
        "",
        "## Hypothesis",
        "",
        "Descriptive, no betting rule: the later checkpoint sees more of the final pool and a "
        "price closer to the final one. It would be shown wrong if the moves to the final were "
        "no smaller from T-2 than from T-3, or the T-2 board were as stale as the T-3 one.",
        "",
        "## Variants tried",
        "",
        f"One frozen variant (checkpoints {', '.join(f'T-{k}' for k in CHECKPOINTS)} and the "
        f"final; a total counts near k when at most {TOTAL_WINDOW_MIN:g} min old). No interval: "
        "a description of the logged days, not an estimate.",
        "",
        "Pool totals, per pool and checkpoint (share of the final pool over the races with a "
        "total near k):",
        "",
    ]
    for r in shares.itertuples():
        lines.append(
            f"- {r.pool} T-{r.k}: {r.n_days} days, {r.n_races} races, {r.n_without_total} races "
            f"without a pool total; share mean {_num(r.share_mean)}, median "
            f"{_num(r.share_median)}."
        )
    if len(shares) and (shares["n_without_total"] == shares["n_races"]).all():
        lines += [
            "",
            "No race has a pool total near any checkpoint on these days: no logged total was "
            "available within the window before t, so no share of the final pool is measured.",
        ]
    lines += ["", "Boards at k (races with a board, median page-clock age in minutes):", ""]
    lines += ["| pool | k | races with a board | median page age |", "| --- | --- | --- | --- |"]
    for (pool, k), values in sorted(ages.items(), key=lambda i: (_pool_key(i[0][0]), -i[0][1])):
        known = [a for a in values if a is not None]
        median = statistics.median(known) if known else None
        lines.append(f"| {pool} | T-{k} | {len(values)} | {_num(median, 2)} |")
    captures = _capture_frame(records.captures)
    lines += [
        "",
        "Pairs of boards (races with both boards, and those whose start and end board are one "
        "and the same capture: every move between them is zero by construction, a measure of "
        "how often the logger captured the pool, not of a stable price):",
        "",
    ]
    lines += ["| pool | move | races with both boards | same capture |", "| --- " * 4 + "|"]
    for r in captures.itertuples():
        lines.append(f"| {r.pool} | {r.start} -> {r.end} | {r.n_races} | {r.n_same_capture} |")
    lines += ["", "Price moves d = ln O_end - ln O_start by the band of the starting price:", ""]
    lines += ["| pool | move | band | n | median d | mean abs d |", "| --- " * 6 + "|"]
    for r in moves.itertuples():
        lines.append(
            f"| {r.pool} | {r.start} -> {r.end} | {r.band} | {r.n} | {_num(r.median)} | "
            f"{_num(r.mean_abs)} |"
        )
    lines += [
        "",
        "Favourite changes (WIN: the set of lowest-priced runners at k is not the final set, so a "
        "tie that forms or breaks counts as a change):",
        "",
    ]
    lines += ["| k | races | changed | share |", "| --- | --- | --- | --- |"]
    for r in favourites.itertuples():
        lines.append(f"| T-{r.k} | {r.n_races} | {r.n_changed} | {_num(r.share)} |")
    lines += [
        "",
        "## Alternatives rejected and why",
        "",
        "- The compacted parquet: it has no page clock (source_update_utc), so no page age.",
        "- Imputing a missing pool total: a race without a total near k is counted instead.",
        "- Banding by the final price: the bettor sees the starting price, so the band is its.",
        "",
        "## What this rules out",
        "",
        "Nothing is adopted or rejected (D19): no return per ¥100 is measured, this is the size "
        "of the late moves on the logged days. With so few days no value is excluded with any "
        "confidence.",
        "",
        "## Leaderboard rows",
        "",
        "None: a descriptive measurement, not an option.",
        "",
        "## Follow-ups filed",
        "",
        "None by this run.",
        "",
        "## T-3 or T-2: the measured differences",
        "",
        "The choice stays the owner's (D2). Per pool, the mean |d| to the final from T-3 and from "
        "T-2, and the mean |d| between them, with the races whose T-3 and T-2 boards are the "
        "same capture (n 0 to the final: the logs hold no final capture of that pool):",
        "",
    ]
    cadence = []
    for pool in sorted({r[0] for r in records.moves}, key=_pool_key):
        (m3, n3), (m2, n2), (m32, n32) = (
            _pooled(pooled, pool, *pair) for pair in (PAIRS[1], PAIRS[2], PAIRS[3])
        )
        same, both = _same_capture(captures, pool, *PAIRS[3])
        line = (
            f"- {pool}: T-3 -> final {_num(m3)} (n {n3}), T-2 -> final {_num(m2)} (n {n2}), "
            f"T-3 -> T-2 {_num(m32)} (n {n32}; same capture in {same} of {both} races)"
        )
        if both and 2 * same > both:
            cadence.append(pool)
            line += (
                ": left out of the T-3 / T-2 comparison, its T-3 -> T-2 figure reflects how "
                "often the logger captured the pool, not price stability"
            )
        lines.append(line + ".")
    if cadence:
        lines.append(
            f"- No T-3 / T-2 conclusion is drawn for {', '.join(cadence)}: in most races the "
            "logger made no capture of the pool between T-3 and T-2, so these logs cannot say "
            "how its prices move in that minute."
        )
    fav = {int(r.k): r for r in favourites.itertuples()}
    for k in (3, 2):
        if k in fav:
            r = fav[k]
            lines.append(f"- WIN favourite changes after T-{k}: {r.n_changed} of {r.n_races}.")
    for r in shares[shares["k"].isin([3, 2])].itertuples():
        lines.append(
            f"- {r.pool} pool at T-{r.k}: median share {_num(r.share_median)} over "
            f"{r.n_races - r.n_without_total} of {r.n_races} races."
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the command

late_window_app = typer.Typer(
    no_args_is_help=True, help="#793: pool and price moves between T-6, T-3, T-2 and the final."
)


@late_window_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    registry = default_registry(COUNTRY)
    typer.echo(f"frozen {FAMILY_ID} {registry.freeze_family(FAMILY_ID, family_spec())}")


@late_window_app.command("run")
def run_command(
    report: str = typer.Option("", help=f"Report path (default {DEFAULT_REPORT})."),
    days: str = typer.Option("", help="Comma-separated days (YYYY-MM-DD); default every day."),
) -> None:
    """Measure the logged development days, record the run and write the public report."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    registry = default_registry(COUNTRY)
    chosen = [date.fromisoformat(d.strip()) for d in days.split(",") if d.strip()] or None
    try:
        result = run_study(
            registry=registry,
            report_path=Path(report) if report else env.repo_root() / DEFAULT_REPORT,
            days=chosen,
        )
    except FamilyNotFrozen as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"days={','.join(d.isoformat() for d in result.days)}")
    typer.echo(f"report={result.report_path}\nrun {result.run_id}")
    write_committed_summary(registry, families=(FAMILY_ID,))
