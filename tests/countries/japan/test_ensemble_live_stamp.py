"""The ensemble's live member inputs on the boards stamped T-11 and T-6 (ticket #1103; #814's
contract in test_ensemble_live.py otherwise holds).

Contract pinned here (`horsetrack.countries.japan.board.ensemble_live.member_inputs_live`):
- A logged row's stamp is its page clock, `source_update_utc`, floored to the minute, never its
  `snapshot_utc` or `fetched_utc`: the capture panel (`frame.blocks.captures.panel_values` and
  the kept-capture rule) is built on those stamps, so the board features at T-k are the history
  features of the boards stamped at or before post - k (`flow_features` on the same captures at
  their stamps), whatever the page's publication lag.
- #1141 (one availability rule, replacing #1103's wait for the stamped page): the T-k inputs are
  read on the pages fetched by `now`, the latest board stamped at or before floor(post - k) that
  is in (`snapshot.live_checkpoint_by_stamp`'s rule, board/test_feed.py). Until the page stamped
  floor(post - k) is fetched, or when it never is, they are the history features of the boards
  without the pages not fetched by `now` (as the history reads a missing capture): never a page
  stamped after post - k.
- The T-k inputs are decided from the wall clock post - k on: before it a ValueError (no inputs
  yet), whatever older pages are in. From it on a ValueError is raised only while no page of the
  race stamped at or before floor(post - k) has been fetched. When `now` is at or after post - 2
  min, its text holds "board not available" and the decision is logged: a log record (INFO or
  above) whose message holds "board not available" and the race_id.

The day is test_ensemble_live.py's (`setup_day`: captures, card log and jravan store, every
stamp a whole minute), its odds logs written again as our logger writes them: each page fetched
(`snapshot_utc` and `fetched_utc`) LAG_S seconds after its stamp, the page clock
(`source_update_utc`) the stamp. Expected values
come from test_ensemble_live.py's history path (`history_board`, `history_form`), never from the
code under test.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.ensemble_live import member_inputs_live
from horsetrack.countries.japan.research.market_form import FEATURES as FORM_COLUMNS
from horsetrack.countries.japan.research.money_flow import FEATURE_COLUMNS as BOARD_COLUMNS

# isort: split
import test_ensemble_live as el

LAG_S = 79  # the finding's median publication lag: the page stamped m is fetched at m + 79 s
KEYS = (("TOK", 1), ("TOK", 2))  # the races with a card (form columns) and a post time


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    lag = paths.reports_dir() / "jravan-board-lag.json"
    lag.parent.mkdir(parents=True, exist_ok=True)
    lag.write_text(json.dumps({"lag_s": el.LAG.lag_s, "post_close_min": el.LAG.post_close_min}))
    return d


def logged(rid: str, c: el.Capture, fetched) -> list[dict]:
    """test_ensemble_live's rows of one capture as our logger writes them: fetched at `fetched`,
    the page clock the capture's stamp."""
    out = []
    for row in el.log_rows(rid, c):
        row = dict(row, snapshot_utc=fetched.isoformat(), fetched_utc=fetched.isoformat())
        row["source_update_utc"] = c.stamp.isoformat()
        out.append(row)
    return out


def relog(day: el.Day, *, drop: set[tuple[tuple[str, int], float]] = frozenset()) -> None:
    """Each venue's odds log written again, the pages in fetch order, each LAG_S after its stamp;
    `drop` leaves out the pages of (race key, minutes before the post)."""
    for venue in ("TOK", "KYO"):
        path = el.log_path(venue)
        path.unlink()
        pages = []
        for key, caps in day.captures.items():
            if key[0] != venue:
                continue
            for c in caps:
                minutes = (el.POSTS[key] - c.stamp) / timedelta(minutes=1)
                if (key, minutes) in drop:
                    continue
                pages.append((c.stamp + timedelta(seconds=LAG_S), key, c))
        for fetched, key, c in sorted(pages, key=lambda p: (p[0], p[1])):
            odds_log.append_capture(path, logged(el.race_id(*key), c, fetched))


def stamped_day(drop=frozenset()) -> el.Day:
    day = el.setup_day()
    for key in KEYS:
        stamps = [c.stamp for c in day.captures[key]]
        assert all(s.second == 0 and s.microsecond == 0 for s in stamps), key  # premise
    relog(day, drop=drop)
    return day


def shifted(day: el.Day) -> el.Day:
    """The same day with every capture at its fetch time: what a panel stamped by the logger's
    capture time (not the page clock) would read."""
    moved = {
        key: [dataclasses.replace(c, stamp=c.stamp + timedelta(seconds=LAG_S)) for c in caps]
        for key, caps in day.captures.items()
    }
    return dataclasses.replace(day, captures=moved)


def as_fetched(day: el.Day, key, now) -> el.Day:
    """The day with `key`'s captures not fetched by `now` (stamp + LAG_S later) left out: what the
    history reads when those captures are missing."""
    caps = [c for c in day.captures[key] if c.stamp + timedelta(seconds=LAG_S) <= now]
    return dataclasses.replace(day, captures={**day.captures, key: caps})


def without(day: el.Day, key, minutes: set[float]) -> el.Day:
    """The day with `key`'s captures stamped `minutes` before the post left out."""
    post = el.POSTS[key]
    caps = [c for c in day.captures[key] if (post - c.stamp) / timedelta(minutes=1) not in minutes]
    return dataclasses.replace(day, captures={**day.captures, key: caps})


def check_equal(got: pd.DataFrame, key, k: int, day: el.Day, where) -> None:
    assert isinstance(got, pd.DataFrame), where
    assert sorted(got["horse_no"].astype(int)) == el.runners_of(key), where
    assert set(got["checkpoint"].astype(int)) == {k}, where
    got = got.assign(horse_no=got["horse_no"].astype(int)).set_index("horse_no")
    board, form = el.history_board(day, key, k), el.history_form(day, key)
    for h in el.runners_of(key):
        for c in BOARD_COLUMNS:
            assert el.same(got.at[h, c], board.at[h, c]), (
                where,
                h,
                c,
                got.at[h, c],
                board.at[h, c],
            )
        for c in FORM_COLUMNS:
            assert el.same(got.at[h, c], form.at[h, c]), (where, h, c, got.at[h, c], form.at[h, c])


# ---------------------------------------------------------------- tests


def test_live_inputs_are_read_on_the_boards_stamped_t11_and_t6():
    """The pages are fetched 79 s after their stamp; the live T-11 and T-6 inputs equal the
    history features of the boards stamped post - 11 and post - 6, not those of the captures as
    fetched (premise: the two differ)."""
    day = stamped_day()
    late = shifted(day)
    for key in KEYS:
        for k in (11, 6):
            where = (key, k)
            assert el.frames_differ(
                el.history_board(day, key, k), el.history_board(late, key, k), BOARD_COLUMNS
            ), where  # premise: the fetch-time stamps read another board
            got = member_inputs_live(
                el.DAY, key[0], key[1], now=el.POSTS[key] - timedelta(minutes=3), checkpoint=k
            )
            check_equal(got, key, k, day, where)


def test_until_the_stamped_board_is_fetched_the_inputs_are_read_on_the_boards_fetched():
    """#1141: from the wall clock post - k until the page stamped post - k is fetched (post - k +
    79 s) the T-k inputs are the history features of the boards fetched by then (the pages stamped
    post - k and the minute before are still out), not the stamped board's; from its fetch on
    they are the stamped board's."""
    day = stamped_day()
    for key in KEYS:
        post = el.POSTS[key]
        for k in (11, 6):
            ready = post - timedelta(minutes=k) + timedelta(seconds=LAG_S)
            for now in (post - timedelta(minutes=k), post - timedelta(minutes=k, seconds=-40),
                        ready - timedelta(seconds=1)):  # fmt: skip
                where = (key, k, now)
                seen = as_fetched(day, key, now)
                assert el.frames_differ(
                    el.history_board(seen, key, k), el.history_board(day, key, k), BOARD_COLUMNS
                ), where  # premise: the boards fetched by now are not the stamped board
                got = member_inputs_live(el.DAY, key[0], key[1], now=now, checkpoint=k)
                check_equal(got, key, k, seen, where)
            got = member_inputs_live(el.DAY, key[0], key[1], now=ready, checkpoint=k)
            check_equal(got, key, k, day, (key, k, "at its fetch"))


def test_a_stamped_board_never_fetched_reads_the_board_before_it():
    """#1141: TOK 1's page stamped post - 6 never appeared (its post - 7 and post - 4 pages did):
    the T-6 inputs are the history features without that capture (the post - 7 board), from
    post - 3 to the post; T-11 and the other race are unaffected."""
    key = ("TOK", 1)
    day = stamped_day(drop={(key, 6.0)})
    post = el.POSTS[key]
    missing = without(day, key, {6.0})
    assert el.frames_differ(
        el.history_board(missing, key, 6), el.history_board(day, key, 6), BOARD_COLUMNS
    )  # premise: the missing page mattered
    for now in (post - timedelta(minutes=3), post - timedelta(minutes=2),
                post - timedelta(minutes=1)):  # fmt: skip
        got = member_inputs_live(el.DAY, *key, now=now, checkpoint=6)
        check_equal(got, key, 6, missing, (key, 6, now))
    got = member_inputs_live(el.DAY, *key, now=post - timedelta(minutes=2), checkpoint=11)
    check_equal(got, key, 11, day, (key, 11))
    other = ("TOK", 2)
    got = member_inputs_live(
        el.DAY, *other, now=el.POSTS[other] - timedelta(minutes=2), checkpoint=6
    )
    check_equal(got, other, 6, day, (other, 6))


def test_no_page_by_the_cutoff_is_board_not_available(caplog):
    """No page of TOK 1 stamped at or before post - 6 was ever fetched (its post - 4 and later
    pages were): no T-6 inputs at any time; from post - 2 on the error says "board not available"
    and the skipped decision is logged. The other race is unaffected."""
    key = ("TOK", 1)
    post = el.POSTS[key]
    gone = {
        (key, before / timedelta(minutes=1))
        for before, _ in el.OFFSETS
        if before >= timedelta(minutes=6)
    }
    day = stamped_day(drop=gone)
    rid = el.race_id(*key)
    with pytest.raises(ValueError):
        member_inputs_live(el.DAY, *key, now=post - timedelta(minutes=3), checkpoint=6)
    for now in (post - timedelta(minutes=2), post - timedelta(minutes=1)):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            with pytest.raises(ValueError, match="board not available"):
                member_inputs_live(el.DAY, *key, now=now, checkpoint=6)
        said = [
            r for r in caplog.records
            if r.levelno >= logging.INFO and "board not available" in r.getMessage()
            and rid in r.getMessage()
        ]  # fmt: skip
        assert said, [r.getMessage() for r in caplog.records]
    other = ("TOK", 2)
    got = member_inputs_live(
        el.DAY, *other, now=el.POSTS[other] - timedelta(minutes=2), checkpoint=6
    )
    check_equal(got, other, 6, day, (other, 6))


def test_before_post_minus_k_there_are_no_t_k_inputs():
    """#1141 review: the T-k inputs are decided from the wall clock post - k on (the history
    decides at post - k + lag): a second, a minute or twenty minutes before post - k there are
    none (a ValueError), though pages of the race stamped before post - k are in; at post - k they
    are the history features of the boards fetched by then."""
    day = stamped_day()
    for key in KEYS:
        post = el.POSTS[key]
        for k in (11, 6):
            start = post - timedelta(minutes=k)
            for early in (timedelta(seconds=1), timedelta(minutes=1), timedelta(minutes=20)):
                now = start - early
                where = (key, k, now)
                seen = [
                    c.stamp
                    for c in day.captures[key]
                    if c.stamp <= start and c.stamp + timedelta(seconds=LAG_S) <= now
                ]
                assert seen, where  # premise: an older page of the race is in by now
                with pytest.raises(ValueError):
                    got = member_inputs_live(el.DAY, *key, now=now, checkpoint=k)
                    raise AssertionError(f"{where}: T-{k} inputs before post - {k}: {len(got)}")
            got = member_inputs_live(el.DAY, *key, now=start, checkpoint=k)
            check_equal(got, key, k, as_fetched(day, key, start), (key, k, "at post - k"))
