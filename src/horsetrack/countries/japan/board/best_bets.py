"""The best bets of a venue's next race, read on the nowcast's predicted final board (tickets #714,
#818).

Rules (docs/specs/board-feed.md, "Best bets"; the owner's selection rule, D19):
- The checkpoint (`checkpoint_for`, #818, owner decision 3a): T-11 while more than 6 min to the
  post, T-6 while more than `final_min`, T-`final_min` from then on; `final_min` is decision.yaml's
  `primary_min` (2 today), read at every build, so another final checkpoint is a config change.
- Eligible rows (`eligible`): the private leaderboard's rows of selection `predicted_final@T-k` at
  the history checkpoint k (11 or 6; the final checkpoint reads T-6's), or `decision_time`, with a
  shrunk return, n >= 100 (whatever its n_unit) and n_meetings >= 20. Licensed rows count: the
  page is token-gated and not in the repository. look_ahead, card_only and unknown rows never, nor
  #713's v1 rows at T-10, T-5 and T-2 (in-sample; they stay on the leaderboard).
- Matching (`match`): a row whose rule is a `predicted_final.RULES` rule of its family, or of
  #798's re-run of that family (`japan-713-predicted-final-v2-<x>`, the rows at T-11 and T-6), is
  read with that rule's own picker on the projected board; any other row (no matcher for its
  family, an unknown or an unmeasured rule) is listed as unmatched, never dropped. A matched rule
  that buys nothing on the board is neither. Each ticket (pool, combination) appears once, under
  its row of the highest shrunk return per 100 yen, the other rows buying it as its duplicates;
  tickets are ranked by that shrunk return. The highlight is "strong" at 100 or more, "muted"
  below. The page's Model % plays no part.
- By pool (`_by_pool`, #817): the payload's `by_pool` is [{pool, entries}], an entry one rule (row)
  with every ticket it buys, in its row's pool (a row without one: "Other", last), the pools in
  the shadow page's order, a pool with no entry absent. Rows buying the same tickets are one
  entry under the best, naming the others as `also`; entries are ranked by shrunk return and cut
  at 15 within their pool.
- The board (`build_best_bets`): the venue's first race whose post time (the post-time sidecar, so
  a delayed post counts) is after now. At T-11 and T-6 the board is
  `snapshot.live_checkpoint_by_stamp` (#1103; #1141, one availability rule): from the wall clock
  post - k on, the latest page stamped at or before floor(post - k) fetched by now (the whole
  page in every pool: a late response with an older stamp never rolls it back), the history
  boards' definition, the page stamped floor(post - k) from its first fetch on, an older page
  before it or when it never appears, provisional; no board and no bet before post - k (the
  moment awaited) or while no such page is fetched. At the final checkpoint
  it is `snapshot.live_checkpoint`: the latest of each price whose page clock is at or before
  post - k among the rows fetched by now, frozen. The payload and each plan carry the decision
  moment (#1103): `board_stamp_utc` (the stamp of the page used), `board_ready_utc` (its first
  fetch) and `decision_moment` ("T-6 board (stamped 10:54) ready at 10:55:45", Japan time; "...
  awaited" with both instants null while no page is fetched; all null at the final
  checkpoint). It is projected to the final with `models.nowcast` by
  `predicted_final.project_board`, tau the minutes from the board's page clock (its oldest row's)
  to the post.
- What was read (#818): `measured_at` names the rows' checkpoint ("T-11", "T-6", and "T-6" at the
  final checkpoint, where the T-6 rows' rules are read on the board projected with the live fit's
  logged cells); `cells` is then "logged: <n> days", n the distinct days of the live fit's
  `logged_meetings` in its manifest (`manifest-nowcast-live-<fit_id>.json` beside current.json,
  `nowcast_folds.fit_live`); null without one, and at T-11 and T-6.
- Horse numbers carry their names from the day's card log (`<VENUE>.cards.jsonl.gz`, the logger's
  card captures) when it has them; the card's class and surface feed the rules' race cells.
- Plans (#820, `_plans`; docs/specs/board-feed.md, "Plans"): `plans` holds one entry per race of
  the venue whose post is after now, each race's board at its own checkpoint projected as above
  and read by `plans_live.race_plan` with `ensemble_inputs(race_id, k)` (k the rows' checkpoint);
  the races with a plan ranked by its row's shrunk return, then the others by race number.

Information only: nothing here places or sizes a bet.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Iterable, MutableMapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from horsetrack.core.eval.leaderboard import LeaderboardRow, from_json
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.feed import utc_now
from horsetrack.countries.japan.board.shadow_feed import _brackets, _DayRows, _iso
from horsetrack.countries.japan.board.snapshot import (
    HISTORY_CHECKPOINTS,
    RaceBoard,
    card_race_classes,
    jra_day_dir,
    live_checkpoint,
    live_checkpoint_by_stamp,
    post_times_for,
)
from horsetrack.countries.japan.models.v0.loader import current_pointer
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf

log = logging.getLogger(__name__)

DECISION_TIME = "decision_time"
MIN_N, MIN_MEETINGS = 100, 20
STRONG_AT = 100.0  # shrunk return per 100 yen from which the highlight is strong
T11, T6 = HISTORY_CHECKPOINTS  # the checkpoints whose leaderboard rows are read (#818)
LOGGED = "logged"  # nowcast_folds.LOGGED_SOURCE: the live fit's cells from our own logs
CARD_SUFFIX = ".cards.jsonl.gz"
BRACKET_POOLS = frozenset({"BRACKET_QUINELLA"})  # combinations of brackets, not horses
POOL_ORDER = (  # the shadow page's section order (shadow.js SECTIONS)
    "WIN",
    "PLACE",
    "QUINELLA",
    "QUINELLA_PLACE",
    "FORECAST",
    "TRIO",
    "TIERCE",
    "BRACKET_QUINELLA",
)
OTHER_POOL = "Other"  # the group of a row without a pool, always last
POOL_SHOWN = 15  # entries listed per pool


def checkpoint_for(minutes_to_post: float, *, final_min: int) -> int:
    """11 while more than 6 min to the post, 6 while more than `final_min`, `final_min` from then
    on (decision.yaml's primary_min)."""
    if minutes_to_post > T6:
        return T11
    if minutes_to_post > final_min:
        return T6
    return final_min


def _number(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def eligible(rows: Iterable[LeaderboardRow], checkpoint_min: int) -> list[LeaderboardRow]:
    """The rows that may be best bets at T-k, k 11 or 6 (module docstring), each option once."""
    if checkpoint_min not in HISTORY_CHECKPOINTS:
        raise ValueError(f"best bets read T-11 or T-6 rows, not T-{checkpoint_min}")
    wanted = {pf.selection_label(checkpoint_min), DECISION_TIME}
    out, seen = [], set()
    for row in rows:
        if row.option_id in seen or row.selection not in wanted:
            continue
        if not _number(row.shrunk_per_100):
            continue
        if (
            row.n is None
            or row.n < MIN_N
            or row.n_meetings is None
            or row.n_meetings < MIN_MEETINGS
        ):
            continue
        seen.add(row.option_id)
        out.append(row)
    return out


def _matcher(row: LeaderboardRow) -> pf.Rule | None:
    """The #713 rule that reads `row` on a projected board, or None (no matcher): the rule of the
    row's family or, for #798's re-run family `japan-713-predicted-final-v2-<x>`, of
    `japan-713-predicted-final-<x>`."""
    rule = pf.RULES.get(row.rule)
    if rule is None or rule.pick is None:
        return None
    families = (rule.family_id, pf._version_family(rule.family_id, pf.V2_FAMILY_PREFIX))
    return rule if row.family_id in families else None


def _figures(row: LeaderboardRow) -> dict[str, Any]:
    return {
        "option_id": row.option_id,
        "family_id": row.family_id,
        "rule": row.rule,
        "selection": row.selection,
        "shrunk_per_100": row.shrunk_per_100,
        "return_per_100": row.return_per_100,
        "ci_lo": row.ci_lo,
        "ci_hi": row.ci_hi,
        "ci_level": row.ci_level,
        "n": row.n,
        "n_unit": row.n_unit,
        "n_meetings": row.n_meetings,
        "variants_searched": row.variants_searched,
        "licensed": row.licensed,
    }


def _by_shrunk(row: LeaderboardRow) -> tuple[float, str]:
    return (-float(row.shrunk_per_100 or 0.0), row.option_id)


def _unmatched(rows: Iterable[LeaderboardRow]) -> list[dict[str, Any]]:
    return [
        {**_figures(r), "reason": "no matcher for this family or rule"}
        for r in sorted(rows, key=_by_shrunk)
        if _matcher(r) is None
    ]


def _combination_order(key: tuple[str, str]) -> tuple:
    return (key[0], tuple(int(h) for h in key[1].split(",")))


def _horses(pool: str, combination: str, names: dict[int, str] | None) -> list | None:
    if pool in BRACKET_POOLS:
        return None
    return [{"no": int(h), "name": (names or {}).get(int(h))} for h in combination.split(",")]


def _by_pool(
    bought: list[tuple[LeaderboardRow, list[tuple[str, str]]]], names: dict[int, str] | None
) -> list[dict[str, Any]]:
    """[{"pool", "entries"}] (module docstring): one entry per rule with every ticket it buys, in
    its row's pool, the pools in the shadow page's order and "Other" last. Rows buying the same
    tickets are one entry under the highest shrunk return, naming the others as `also`; each
    pool's entries are ranked by shrunk return and cut at POOL_SHOWN."""
    groups: dict[str, dict[frozenset, list[tuple[LeaderboardRow, list[tuple[str, str]]]]]] = {}
    for row, keys in bought:
        pool = row.pool if row.pool in POOL_ORDER else OTHER_POOL
        groups.setdefault(pool, {}).setdefault(frozenset(keys), []).append((row, keys))
    out = []
    for pool in (*POOL_ORDER, OTHER_POOL):
        if pool not in groups:
            continue
        entries = []
        for same in groups[pool].values():
            same.sort(key=lambda e: _by_shrunk(e[0]))
            top, keys = same[0]
            entries.append(
                {
                    **_figures(top),
                    "description": pf.RULES[top.rule].description,
                    "highlight": "strong" if float(top.shrunk_per_100) >= STRONG_AT else "muted",
                    "tickets": [
                        {"pool": p, "combination": c, "horses": _horses(p, c, names)}
                        for p, c in sorted(keys, key=_combination_order)
                    ],
                    "also": [
                        {"option_id": r.option_id, "shrunk_per_100": r.shrunk_per_100}
                        for r, _ in same[1:]
                    ],
                }
            )
        entries.sort(key=lambda e: (-float(e["shrunk_per_100"]), e["option_id"]))
        out.append({"pool": pool, "entries": entries[:POOL_SHOWN]})
    return out


def match(
    rows: Iterable[LeaderboardRow],
    board: RaceBoard,
    *,
    race: pf.RaceInput,
    names: dict[int, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """{"best_bets": [...], "unmatched": [...]} of the eligible `rows` read on the projected
    `board` (module docstring). `names`: horse number -> name, shown beside each ticket."""
    rows = list(rows)
    buyers: dict[tuple[str, str], list[LeaderboardRow]] = {}
    bought: list[tuple[LeaderboardRow, list[tuple[str, str]]]] = []
    for row in rows:
        rule = _matcher(row)
        if rule is None:
            continue
        tickets = pf.select(rule.rule_id, board, race=race)
        if tickets is None:
            continue
        keys = [(tickets.pool, ",".join(str(h) for h in combo)) for combo in tickets.combinations]
        for key in keys:
            buyers.setdefault(key, []).append(row)
        if keys:
            bought.append((row, keys))
    entries = []
    for key, found in buyers.items():
        found.sort(key=_by_shrunk)
        entries.append((key, found))
    entries.sort(key=lambda e: (_by_shrunk(e[1][0])[0], _combination_order(e[0])))
    best = []
    for rank, ((pool, combination), found) in enumerate(entries, 1):
        top = found[0]
        horses = _horses(pool, combination, names)
        best.append(
            {
                "rank": rank,
                "pool": pool,
                "combination": combination,
                "horses": horses,
                **_figures(top),
                "description": pf.RULES[top.rule].description,
                "highlight": "strong" if float(top.shrunk_per_100) >= STRONG_AT else "muted",
                "duplicates": [
                    {**_figures(r), "description": pf.RULES[r.rule].description} for r in found[1:]
                ],
            }
        )
    return {
        "best_bets": best,
        "unmatched": _unmatched(rows),
        "by_pool": _by_pool(bought, names),
    }


# ---------------------------------------------------------------- the day's card


class _Card:
    """The latest card capture of each race in the venue's card log: its class, surface and the
    horse names by number. Read on with a `LogTail`, so a rebuild parses only new members."""

    def __init__(self, path: Path) -> None:
        self.tail = odds_log.LogTail(path)
        self.races: dict[str, tuple[str, dict[str, Any]]] = {}
        self.runners: dict[str, dict[int, tuple[str, str]]] = {}

    def update(self) -> None:
        for row in self.tail.poll():
            race_id, at = row.get("race_id"), str(row.get("snapshot_utc") or "")
            if not isinstance(race_id, str):
                continue
            if row.get("table") == "races":
                if race_id not in self.races or at >= self.races[race_id][0]:
                    self.races[race_id] = (at, row)
            elif row.get("table") == "racecard_runners":
                no, name = row.get("horse_no"), row.get("horse_name")
                if isinstance(no, int) and isinstance(name, str) and name:
                    slot = self.runners.setdefault(race_id, {})
                    if no not in slot or at >= slot[no][0]:
                        slot[no] = (at, name)

    def race(self, race_id: str) -> dict[str, Any]:
        return self.races.get(race_id, ("", {}))[1]

    def names(self, race_id: str) -> dict[int, str]:
        return {no: name for no, (_, name) in self.runners.get(race_id, {}).items()}


# ---------------------------------------------------------------- the venue's next race


def _next_race(posts: dict[int, datetime], now_utc: datetime) -> tuple[int, datetime] | None:
    ahead = [(post, no) for no, post in posts.items() if post > now_utc]
    if not ahead:
        return None
    post, no = min(ahead)
    return no, post


def _checkpoint_board(
    day_rows: _DayRows, race_id: str, post: datetime, k: int, now_utc: datetime
) -> tuple[RaceBoard, datetime] | None:
    """At T-11 and T-6 `snapshot.live_checkpoint_by_stamp` (#1103) on the rows `day_rows` keeps for
    it (`stamp_rows`: each pool's stamped boards, whole), at the final checkpoint
    `snapshot.live_checkpoint` on `clock_refs` (of the rows fetched by now, per price the latest
    whose page clock is at or before post - k); and the board's page clock, its oldest row's.
    None without a board: at T-11 and T-6 before the wall clock post - k and while no page
    stamped by floor(post - k) is fetched (#1141: before the page stamped floor(post - k) is
    fetched, or when it never is, the latest older page fetched)."""
    if k in HISTORY_CHECKPOINTS:
        rows = day_rows.stamp_rows(race_id, k)
        board = live_checkpoint_by_stamp(rows, race_id, post_utc=post, k=k, now=now_utc)
    else:
        refs = day_rows.clock_refs.get(race_id, {}).get(k, {})
        rows = [row for _, _, row in sorted(refs.values(), key=lambda e: e[1])]
        board = live_checkpoint(rows, race_id, post_utc=post, k=k, now=now_utc)
    clocks = [c for row in rows if (c := snapshot._page_clock(row)) is not None]
    if board is None or not clocks:
        return None
    return board, min(clocks)


_JST = timezone(timedelta(hours=9))  # Japan keeps no daylight saving time
NO_MOMENT = {"board_stamp_utc": None, "board_ready_utc": None, "decision_moment": None}


def _moment(k: int, post: datetime, board: RaceBoard | None) -> dict[str, Any]:
    """#1103: the decision moment of a race at T-k: `board_stamp_utc`, `board_ready_utc` and
    "T-<k> board (stamped HH:MM) ready at HH:MM:SS" (Japan time) once its stamped board is in;
    until then both instants null and the text says the board is awaited. Null at the final
    checkpoint, whose board is not named by a stamp."""
    if k not in HISTORY_CHECKPOINTS:
        return dict(NO_MOMENT)
    if board is None or board.stamp_utc is None or board.ready_utc is None:
        stamp = snapshot.minute_of(post - timedelta(minutes=k)).astimezone(_JST)
        return {**NO_MOMENT, "decision_moment": f"T-{k} board (stamped {stamp:%H:%M}) awaited"}
    stamp, ready = board.stamp_utc.astimezone(_JST), board.ready_utc.astimezone(_JST)
    return {
        "board_stamp_utc": _iso(board.stamp_utc),
        "board_ready_utc": _iso(board.ready_utc),
        "decision_moment": f"T-{k} board (stamped {stamp:%H:%M}) ready at {ready:%H:%M:%S}",
    }


def _no_board(k: int, post: datetime, now_utc: datetime) -> str:
    """Why there is no board at T-k (#1141: it is decided from the wall clock post - k on; #1103:
    the stamped page is not fetched yet)."""
    if k not in HISTORY_CHECKPOINTS:
        return "no board captured yet"
    start = post - timedelta(minutes=k)
    if now_utc < start:
        return f"no board yet: T-{k} is decided from {start.astimezone(_JST):%H:%M:%S}"
    stamp = snapshot.minute_of(start).astimezone(_JST)
    return f"no board yet: the T-{k} page stamped {stamp:%H:%M} is not fetched"


def _logged_cells(models: ShadowModels | None, cache: MutableMapping) -> str | None:
    """The cells note, "logged: <n> days": n the distinct days of the live nowcast fit's
    `logged_meetings` in its manifest beside current.json; None without a nowcast id or a
    readable manifest. Read again when the file changes."""
    fit_id = None if models is None else models.ids.get("nowcast")
    if not fit_id:
        return None
    path = current_pointer().parent / f"manifest-nowcast-live-{fit_id}.json"
    try:
        st = path.stat()
    except OSError:
        return None
    stamp = (st.st_size, st.st_mtime_ns)
    key = ("best-bets-manifest", path)
    hit = cache.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        meetings = json.loads(path.read_text(encoding="utf-8"))["logged_meetings"]
        n = len({str(m).rsplit(":", 1)[0] for m in meetings})
    except (OSError, ValueError, KeyError, TypeError):
        log.exception("live nowcast manifest %s unreadable; no logged-cells note", path)
        return None
    cells = f"{LOGGED}: {n} day{'' if n == 1 else 's'}"
    cache[key] = (stamp, cells)
    return cells


def _empty(race_date: date, venue: str, now_utc: datetime) -> dict[str, Any]:
    return {
        "race_date": race_date.isoformat(),
        "venue": venue,
        "generated_utc": _iso(now_utc),
        "race": None,
        "checkpoint_min": None,
        "frozen": False,
        "measured_at": None,
        "cells": None,
        "board_capture_utc": None,
        **NO_MOMENT,
        "note": None,
        "best_bets": [],
        "unmatched": [],
        "by_pool": [],
        "plans": [],
    }


def _attach_playbook_tickets(
    out: dict[str, Any],
    race_date: date,
    *,
    venue: str,
    posts: dict[int, datetime],
    now_utc: datetime,
    day_dir: Path | None,
    playbook_bundle: Any,
    playbook_kappa_lcb: float | None = None,
    models: ShadowModels | None = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
) -> None:
    """Attach read-only `playbook_tickets` when a frozen live playbook bundle is configured or
    present under `$HORSETRACK_DATA_DIR`, leaving `out` unchanged when absent."""
    from horsetrack.core import paths
    from horsetrack.countries.japan.bets import playbook_live as pl

    if playbook_bundle is None:
        try:
            bundle = pl.load_playbook_bundle()
        except (FileNotFoundError, paths.DataDirNotSet, paths.DataDirInsideRepo):
            return
    elif isinstance(playbook_bundle, (str, Path)):
        bundle = pl.load_playbook_bundle(Path(playbook_bundle))
    else:
        bundle = playbook_bundle

    try:
        out["playbook_tickets"] = pl.score_venue_upcoming_playbook(
            race_date,
            venue=venue,
            posts=posts,
            now_utc=now_utc,
            bundle=bundle,
            day_dir=day_dir,
            kappa_lcb=playbook_kappa_lcb,
            models=models,
            ensemble_inputs=ensemble_inputs,
        )
    except Exception:
        log.exception("%s: live playbook scoring failed; returning empty playbook_tickets", venue)
        out["playbook_tickets"] = []


def build_best_bets(
    race_date: date,
    *,
    venue: str,
    leaderboard: Iterable[LeaderboardRow],
    models: ShadowModels | None,
    now: Callable[[], datetime] = utc_now,
    day_dir: Path | None = None,
    cache: MutableMapping | None = None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None = None,
    playbook_bundle: Any = None,
    playbook_kappa_lcb: float | None = None,
) -> dict[str, Any]:
    """The best bets of `venue`'s next race as of now() (module docstring), and one plan per
    upcoming race (`plans`, #820): `ensemble_inputs(race_id, k)` gives a race's ensemble member
    inputs at T-k (k 11 or 6) or None; without it no race has a plan. When a frozen live playbook
    bundle is passed via `playbook_bundle` or present under `$HORSETRACK_DATA_DIR`, upcoming
    `T-3`/`BET` slips are attached as `playbook_tickets` (#1372)."""
    leaderboard = list(leaderboard)
    now_utc = now().astimezone(timezone.utc)
    out = _empty(race_date, venue, now_utc)
    posts = post_times_for(race_date, venue, day_dir=day_dir)
    _attach_playbook_tickets(
        out,
        race_date,
        venue=venue,
        posts=posts,
        now_utc=now_utc,
        day_dir=day_dir,
        playbook_bundle=playbook_bundle,
        playbook_kappa_lcb=playbook_kappa_lcb,
        models=models,
        ensemble_inputs=ensemble_inputs,
    )
    found = _next_race(posts, now_utc)
    if found is None:
        return out
    race_no, post = found
    race_id = f"jra:{race_date.isoformat()}:{venue}:{race_no:02d}"
    minutes = (post - now_utc) / timedelta(minutes=1)
    final_min = snapshot.load_decision_grid().primary
    k = checkpoint_for(minutes, final_min=final_min)
    frozen = minutes <= final_min
    measured = T6 if frozen else k  # the final checkpoint reads the T-6 rows (#818)
    rows = eligible(leaderboard, measured)
    cache = {} if cache is None else cache
    out.update(
        race={"race_id": race_id, "race_no": race_no, "post_utc": _iso(post)},
        checkpoint_min=k,
        frozen=frozen,
        measured_at=f"T-{measured}",
        cells=_logged_cells(models, cache) if frozen else None,
        unmatched=_unmatched(rows),
    )

    key = ("best-bets-logs", race_date, day_dir, venue)
    day_rows = cache.get(key)
    if day_rows is None:
        day_rows = cache[key] = _DayRows(race_date, day_dir)
    rungs = tuple(dict.fromkeys((*HISTORY_CHECKPOINTS, final_min)))
    day_rows.update([venue], now_utc, {venue: posts}, rungs=rungs)
    card_key = ("best-bets-card", race_date, day_dir, venue)
    card = cache.get(card_key)
    if card is None:
        card = cache[card_key] = _Card(jra_day_dir(race_date, day_dir) / f"{venue}{CARD_SUFFIX}")
    try:
        card.update()
    except Exception:  # the card adds names and cells only: go on without the new members
        log.exception("%s: card log unreadable; best bets without it", venue)
    nowcast = None if models is None else models.nowcast
    out["plans"] = _plans(
        leaderboard,
        race_date=race_date,
        venue=venue,
        posts=posts,
        now_utc=now_utc,
        final_min=final_min,
        day_rows=day_rows,
        card=card,
        models=models,
        ensemble_inputs=ensemble_inputs,
    )

    found = _checkpoint_board(day_rows, race_id, post, k, now_utc)
    out.update(_moment(k, post, None if found is None else found[0]))
    if found is None:
        out["note"] = _no_board(k, post, now_utc)
        return out
    board, page_clock = found
    out["board_capture_utc"] = _iso(board.capture_utc)
    if nowcast is None:
        out["note"] = "no nowcast: no predicted final board"
        return out
    projected, race = _projected(
        board, page_clock, race_date=race_date, venue=venue, race_no=race_no, post=post,
        card=card, nowcast=nowcast,
    )  # fmt: skip
    out.update(match(rows, projected, race=race, names=card.names(race_id)))
    return out


def _race_id(race_date: date, venue: str, race_no: int) -> str:
    return f"jra:{race_date.isoformat()}:{venue}:{race_no:02d}"


def _projected(
    board: RaceBoard,
    page_clock: datetime,
    *,
    race_date: date,
    venue: str,
    race_no: int,
    post: datetime,
    card: _Card,
    nowcast,
) -> tuple[RaceBoard, pf.RaceInput]:
    """The board projected to the final with `nowcast` (tau the minutes from its page clock to the
    post) and the race's card as a `RaceInput` (class, surface, JRA's brackets for the field)."""
    race_id = _race_id(race_date, venue, race_no)
    on_card = card.race(race_id)
    race_class = on_card.get("race_class") or card_race_classes(race_date, venue).get(race_no)
    tau = max(0.0, (post - page_clock) / timedelta(minutes=1))
    projected = pf.project_board(board, nowcast=nowcast, checkpoint_min=tau)
    fielded = set(board.win) | set(board.place) | set(board.scratched)
    drawn = max(fielded | {h for pair in board.wide for h in pair}, default=0)
    race = pf.RaceInput(
        race_id=race_id,
        race_date=race_date,
        meeting_id=race_id.rsplit(":", 1)[0],
        race_class=str(race_class or ""),
        surface=str(on_card.get("surface") or ""),
        boards={},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
        brackets=_brackets(drawn) or {},
    )
    return projected, race


# ---------------------------------------------------------------- one plan per race (#820)


def _plans(
    leaderboard: list[LeaderboardRow],
    *,
    race_date: date,
    venue: str,
    posts: dict[int, datetime],
    now_utc: datetime,
    final_min: int,
    day_rows: _DayRows,
    card: _Card,
    models: ShadowModels | None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None,
) -> list[dict[str, Any]]:
    """One entry per race of the venue whose post is after now (docs/specs/board-feed.md,
    "Plans"): the races with a plan by its row's shrunk return descending (race number on a tie),
    then the races without one, each with its reason, by race number."""
    with_plan, without = [], []
    for race_no, post in sorted(posts.items()):
        if post <= now_utc:
            continue
        minutes = (post - now_utc) / timedelta(minutes=1)
        k = checkpoint_for(minutes, final_min=final_min)
        entry = {
            "race_no": race_no,
            "race_id": _race_id(race_date, venue, race_no),
            "post_utc": _iso(post),
            "checkpoint_min": k,
        }
        entry.update(
            _race_plan(
                leaderboard, race_date=race_date, venue=venue, race_no=race_no, post=post, k=k,
                measured=T6 if minutes <= final_min else k, now_utc=now_utc, day_rows=day_rows,
                card=card, models=models, ensemble_inputs=ensemble_inputs,
            )
        )  # fmt: skip
        (with_plan if entry["plan"] is not None else without).append(entry)
    with_plan.sort(key=lambda e: (-float(e["plan"]["shrunk_per_100"]), e["race_no"]))
    return with_plan + without


def _race_plan(
    leaderboard: list[LeaderboardRow],
    *,
    race_date: date,
    venue: str,
    race_no: int,
    post: datetime,
    k: int,
    measured: int,
    now_utc: datetime,
    day_rows: _DayRows,
    card: _Card,
    models: ShadowModels | None,
    ensemble_inputs: Callable[[str, int], pd.DataFrame | None] | None,
) -> dict[str, Any]:
    """{"plan", "reason"} of one upcoming race: its board at T-k projected with the nowcast, its
    member inputs at T-`measured` (the rows' checkpoint), then `plans_live.race_plan`."""
    from horsetrack.countries.japan.board import plans_live  # it imports this module

    race_id = _race_id(race_date, venue, race_no)
    found = _checkpoint_board(day_rows, race_id, post, k, now_utc)
    moment = _moment(k, post, None if found is None else found[0])
    if found is None:
        return {**moment, "plan": None, "reason": _no_board(k, post, now_utc)}
    nowcast = None if models is None else models.nowcast
    if nowcast is None:
        return {**moment, "plan": None, "reason": "no nowcast: no predicted final board"}
    projected, race = _projected(
        found[0], found[1], race_date=race_date, venue=venue, race_no=race_no, post=post,
        card=card, nowcast=nowcast,
    )  # fmt: skip
    inputs = None
    wanted = models is not None and models.ensemble is not None
    if ensemble_inputs is not None and wanted and plans_live.candidates(leaderboard, measured):
        try:
            inputs = ensemble_inputs(race_id, measured)
        except ValueError as exc:  # no stamped board yet (#1103), no post time, no card
            return {**moment, "plan": None, "reason": f"no member inputs: {exc}"}
        except Exception as exc:  # the plan is display only: say so and go on
            log.exception("%s: member inputs failed", race_id)
            reason = f"member inputs failed: {type(exc).__name__}"
            return {**moment, "plan": None, "reason": reason}
    planned = plans_live.race_plan(
        race,
        rows=leaderboard,
        board=projected,
        models=models,
        now=now_utc,
        inputs=inputs,
        names=card.names(race_id),
    )
    return {**moment, **planned}


# ---------------------------------------------------------------- the leaderboard file


class LeaderboardFile:
    """The rows of the private leaderboard JSON (`leaderboard.to_json`'s text) at `path`, read
    again whenever the file's size or mtime changes; [] while there is no file. A file that does
    not parse keeps the last rows read (a write in progress)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._rows: list[LeaderboardRow] = []

    def rows(self) -> list[LeaderboardRow]:
        with self._lock:
            try:
                st = self.path.stat()
            except FileNotFoundError:
                self._stamp, self._rows = None, []
                return []
            stamp = (st.st_size, st.st_mtime_ns)
            if stamp != self._stamp:
                try:
                    self._rows = from_json(self.path.read_text(encoding="utf-8"))
                    self._stamp = stamp
                except (OSError, ValueError):
                    log.exception("leaderboard %s unreadable; keeping the last rows", self.path)
            return list(self._rows)
