"""Tickets #714 and #818: the best bets of a venue's next race, read on the nowcast's predicted
final board at T-11, T-6 and the final checkpoint.

Contract pinned here for `horsetrack.countries.japan.board.best_bets` (the coder implements what
these tests call; the server route is in test_best_bets_server.py, the page in
test_best_bets_page.py):

- `checkpoint_for(minutes_to_post, *, final_min) -> int` (#818, owner decision 3a): 11 while more
  than 6 min to the post, 6 while more than `final_min`, `final_min` from then on (post - 6
  exactly is T-6, post - final_min exactly the final checkpoint). `final_min` is decision.yaml's
  `primary_min` (2 shipped); `build_best_bets` reads it from the config at each build
  (`snapshot.load_decision_grid().primary`), so the owner's T-3 choice is a config change only.
- `eligible(rows, checkpoint_min) -> list[LeaderboardRow]`, checkpoint_min 11 or 6: the rows that
  may be best bets at T-k: selection `predicted_final@T-k` (that checkpoint only) or
  `decision_time`, a shrunk value, n >= 100 (whatever its n_unit; #713's rows count races) and
  n_meetings >= 20. Licensed rows count (the page is token-gated and not in the repository).
  look_ahead, card_only and unknown rows, the other checkpoint's rows and v1's T-10, T-5 and T-2
  rows (#713, in-sample; they stay on the leaderboard), never.
- `match(rows, board, *, race) -> {"best_bets": [...], "unmatched": [...]}`: `rows` eligible,
  `board` the projected (predicted final) `RaceBoard`, `race` the card as a
  `predicted_final.RaceInput`. Each row whose rule is a `predicted_final.RULES` rule of its
  family is read with that rule's matcher (`predicted_final.select`) on `board`; a row of #798's
  re-run family of a v1 family (`japan-713-predicted-final-v2-<x>`, the T-11 and T-6 rows the
  leaderboard carries) is read with the same rule of `japan-713-predicted-final-<x>`; every other
  row (no matcher for its family, an unknown rule, an unmeasured rule) is listed in `unmatched`
  ({"option_id", "family_id", ...}), never dropped; a matched row that buys nothing on the board
  is in neither list. Each ticket (pool, combination: the feed's text, "2" or "2,4", a Trio's
  horses ascending, an Exacta's or Trifecta's in finishing order) appears once, under its row of
  the highest shrunk return; the other rows buying it are its `duplicates` (each {"option_id",
  ...}, shrunk descending). Tickets are ranked by that shrunk return, descending (`rank` 1..n),
  and each carries option_id, family_id, rule, `description` (the rule in plain English,
  `RULES[rule].description`), shrunk_per_100, return_per_100, ci_lo, ci_hi, n, n_meetings,
  variants_searched and `highlight`: "strong" at a shrunk return of ¥100 or more, "muted" below.
  The page's Model % plays no part.
- `build_best_bets(race_date, *, venue, leaderboard, models, now, day_dir=None, cache=None)`: the
  venue's next race (its first race whose post time, read from the post-time sidecar as the feeds
  read it, so a delayed post counts, is after now()) as {"race": {"race_id", "race_no",
  "post_utc"} or None, "checkpoint_min", "frozen", "measured_at", "cells", "best_bets",
  "unmatched", "by_pool"}. The board at T-11 and T-6 is `snapshot.live_checkpoint_by_stamp`'s
  (#1141: none before the wall clock post - k, no bet; from it on the latest page stamped, its
  page clock floored to the minute, at or before post - k that was fetched by now: the page
  stamped post - k from its first fetch on, an older page before it; the decision moment it
  carries is test_best_bets_stamp.py's); at the final
  checkpoint `snapshot.live_checkpoint` (#818): the latest capture whose page clock
  (source_update_utc) is at or before post - k among those fetched by now(). Either is projected
  with `models.nowcast`; `frozen` is false at T-11 and T-6 and true at the final checkpoint.
  `measured_at` names the rows read: "T-11" at T-11, "T-6" at T-6 and at the final checkpoint,
  where the T-6 rows are read on the board projected with the live fit's logged cells and
  `cells` is "logged: <n> days", n the logged days of the fit's manifest
  (`models/japan/v0/manifest-nowcast-live-<models.ids["nowcast"]>.json` under the data dir, as
  `nowcast_folds.fit_live` writes it). A day with no race left at the venue gives race None and no
  best bets.
- `LeaderboardFile(path).rows()`: the rows of the private leaderboard JSON (`to_json`'s text),
  read again when the file changes; [] while there is no file.

The rows, boards and nowcast are synthetic (best_bets_fakes.py); every expected ticket is worked
out by hand there.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from datetime import datetime, timedelta

import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.leaderboard import to_json
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf

# isort: split
import best_bets_fakes as fx
from decision_fakes import shipped_primary_min, use_primary_min
from shadow_fakes import FakeWin, Race, SyntheticDay, capture_rows, log_path

UTC = fx.UTC


class _Module:
    """`best_bets`, imported at first use: until the ticket creates it each test fails on its
    own (ImportError) instead of the whole file failing to collect."""

    def __getattr__(self, name: str):
        import importlib

        return getattr(importlib.import_module("horsetrack.countries.japan.board.best_bets"), name)


bb = _Module()


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


def projected_board(name: str) -> RaceBoard:
    at = fx.jst(10, 0).astimezone(UTC)
    return RaceBoard(
        race_id=fx.rid("TOK", 1),
        post_utc=fx.POSTS[("TOK", 1)].astimezone(UTC),
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(fx.PROJECTED[name]),
        place={},
        wide={},
        totals={},
        scratched=frozenset(),
    )


def card() -> pf.RaceInput:
    return pf.RaceInput(
        race_id=fx.rid("TOK", 1),
        race_date=fx.DAY,
        meeting_id=f"{fx.DAY.isoformat()}:TOK",
        race_class="MAIDEN",
        surface="turf",
        boards={},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
    )


def eligible_by_hand(k: int):
    return fx.scored_rows(k) + fx.unmatched_rows(k) + [fx.DECISION_ROW]


# --------------------------------------------------------------------------- the checkpoint


RELABEL = [  # (minutes to post, checkpoint) with the shipped final minute, 2
    (45.0, 11), (12.0, 11), (11.0, 11), (10.0, 11), (7.25, 11), (6.01, 11),
    (6.0, 6), (5.5, 6), (5.0, 6), (4.0, 6), (3.3, 6), (2.01, 6),
    (2.0, 2), (1.5, 2), (0.2, 2), (0.0, 2),
]  # fmt: skip


def test_checkpoint_is_t11_then_t6_then_the_final_minute():
    """#818 (owner decision 3a): T-11 while more than 6 min to the post, T-6 while more than the
    final minute, the final minute from then on; T-10 and T-5 are gone."""
    assert shipped_primary_min() == fx.FINAL_MIN
    for minutes, checkpoint in RELABEL:
        assert bb.checkpoint_for(minutes, final_min=fx.FINAL_MIN) == checkpoint, minutes
    got = {bb.checkpoint_for(m / 4, final_min=fx.FINAL_MIN) for m in range(0, 241)}
    assert got == {11, 6, 2}
    # the payload carries the same checkpoint, from the shipped decision.yaml
    fx.write_day()
    for at, checkpoint, frozen in (
        (fx.jst(9, 30), 11, False),  # TOK 1: post - 35
        (fx.jst(9, 54), 11, False),  # post - 11 exactly
        (fx.jst(9, 58, 59), 11, False),
        (fx.jst(9, 59), 6, False),  # post - 6 exactly
        (fx.jst(10, 2, 59), 6, False),
        (fx.jst(10, 3), 2, True),  # post - 2 exactly
        (fx.jst(10, 4, 30), 2, True),
    ):
        got = build("TOK", at)
        assert (got["checkpoint_min"], got["frozen"]) == (checkpoint, frozen), at


@pytest.mark.parametrize("final_min", [3, 5, 1])
def test_the_final_minute_follows_decision_yaml(request, tmp_path, final_min):
    """The owner's T-3 choice (or any other) is decision.yaml's primary_min alone: the function
    follows its argument and build_best_bets reads the config, the board freezing at post -
    final_min on the latest capture by page clock at or before it."""
    for m in range(0, 121):
        minutes = m / 4
        want = 11 if minutes > 6 else 6 if minutes > final_min else final_min
        assert bb.checkpoint_for(minutes, final_min=final_min) == want, (final_min, minutes)
    use_primary_min(request, tmp_path, final_min, add_to_grid=True)
    fx.write_day()
    post = fx.POSTS[("TOK", 1)]
    # (seconds before TOK 1's post, checkpoint, frozen, board or None: not checked). Captures: A
    # page clock post - 40:10, B post - 3:40, C post - 1:40.
    cases = {
        3: [(240, 6, False, "A"), (181, 6, False, "A"), (180, 3, True, "B"), (60, 3, True, "B")],
        5: [(301, 6, False, "A"), (300, 5, True, "A"), (120, 5, True, "A"), (30, 5, True, "A")],
        1: [(180, 6, False, "A"), (61, 6, False, "A"), (60, 1, True, None), (5, 1, True, None)],
    }[final_min]
    for seconds, checkpoint, frozen, board in cases:
        at = post - timedelta(seconds=seconds)
        got = build("TOK", at)
        where = f"T-{final_min} config, post - {seconds} s"
        assert got["checkpoint_min"] == checkpoint, where
        assert got["frozen"] is frozen, where
        assert got["measured_at"] == "T-6", where
        if board is not None:
            fx.check_bets(got["best_bets"], board, 6, where)


# --------------------------------------------------------------------------- eligibility


@pytest.mark.parametrize("k", fx.CHECKPOINTS)
def test_only_measured_rows_of_the_checkpoint_over_the_thresholds_are_eligible(k):
    rows = fx.all_rows()
    got = [r.option_id for r in bb.eligible(rows, k)]
    assert len(got) == len(set(got))
    assert set(got) == fx.eligible_ids(k)
    # the licensed row and the row exactly at 100 races and 20 meetings are in
    assert fx.option_id(fx.TOP1, k) in got and fx.option_id(fx.WIDE12, k) in got
    assert not set(got) & fx.v1_ids()


def test_eligibility_moves_with_each_threshold():
    base = fx.row(fx.TOP1, 120.0, k=6)
    assert base.selection == "predicted_final@T-6"
    cases = [
        (base, True),
        (replace(base, n=100), True),
        (replace(base, n=99), False),
        (replace(base, n=None), False),
        (replace(base, n_meetings=20), True),
        (replace(base, n_meetings=19), False),
        (replace(base, n_meetings=None), False),
        (replace(base, n=100, n_meetings=20, n_unit="bets"), True),
        (replace(base, shrunk_per_100=None), False),
        (replace(base, shrunk_per_100=40.0), True),  # a low return is still a row
        (replace(base, licensed=True), True),
        (replace(base, selection="predicted_final@T-11"), False),  # the other checkpoint
        (replace(base, selection="predicted_final@T-10"), False),  # v1
        (replace(base, selection="predicted_final@T-5"), False),  # v1
        (replace(base, selection="predicted_final@T-2"), False),  # v1
        (replace(base, selection="decision_time"), True),
        (replace(base, selection="look_ahead"), False),
        (replace(base, selection="card_only"), False),
        (replace(base, selection="unknown"), False),
    ]
    for candidate, want in cases:
        got = [r.option_id for r in bb.eligible([candidate], 6)]
        assert got == ([candidate.option_id] if want else []), candidate
    at_11 = replace(base, selection="predicted_final@T-11")
    assert [r.option_id for r in bb.eligible([base, at_11], 11)] == [at_11.option_id]


# --------------------------------------------------------------------------- matching


@pytest.mark.parametrize("board", ["A", "B"])
@pytest.mark.parametrize("k", fx.CHECKPOINTS)
def test_rows_are_matched_on_the_projected_board_one_ticket_once(board, k):
    found = bb.match(eligible_by_hand(k), projected_board(board), race=card())
    fx.check_bets(found["best_bets"], board, k, f"{board} T-{k}")
    assert {u["option_id"] for u in found["unmatched"]} == fx.unmatched_ids(k)
    unmatched = {u["option_id"]: u for u in found["unmatched"]}
    assert unmatched[fx.DECISION_OID]["family_id"] == fx.DECISION_FAMILY


def test_the_top_three_follow_the_hand_computed_matches():
    """Spot checks of the reference itself, so the first three are read off by hand too."""
    w2, w23, w24 = ("WIN", "2"), ("QUINELLA_PLACE", "2,3"), ("QUINELLA_PLACE", "2,4")
    f12, f13 = ("FORECAST", "1,2"), ("FORECAST", "1,3")
    # per rank 1, 2, 3: the tickets allowed there (a tie may come in either order), and colour
    f23, f24 = ("FORECAST", "2,3"), ("FORECAST", "2,4")
    top = {
        ("A", 11): ([{w2}, {w23, w24}, {w23, w24}], ["strong", "strong", "strong"]),
        ("A", 6): ([{("TIERCE", "2,3,4")}, {("TRIO", "2,3,4")}, {f23, f24}],
                   ["strong", "strong", "muted"]),
        ("B", 6): ([{("TIERCE", "1,2,3")}, {("TRIO", "1,2,3")}, {f12, f13}],
                   ["strong", "strong", "muted"]),
    }  # fmt: skip
    for (board, k), (allowed, colours) in top.items():
        found = bb.match(eligible_by_hand(k), projected_board(board), race=card())["best_bets"]
        got = [(e["pool"], e["combination"]) for e in found[:3]]
        assert len(set(got)) == 3, (board, k, got)
        assert all(t in ok for t, ok in zip(got, allowed, strict=True)), (board, k, got)
        assert [e["highlight"] for e in found[:3]] == colours, (board, k)
    # B at T-6: WIN 1 is bought by BAND35 (99.5) and TOP1 (88): listed once, TOP1 under it
    found = bb.match(eligible_by_hand(6), projected_board("B"), race=card())["best_bets"]
    win1 = [e for e in found if (e["pool"], e["combination"]) == ("WIN", "1")]
    assert len(win1) == 1
    assert win1[0]["rule"] == fx.BAND35
    assert [d["option_id"] for d in win1[0]["duplicates"]] == [fx.option_id(fx.TOP1, 6)]
    # the colour moves with the shrunk value: 99.99 is muted, 100.0 strong
    exacta = [e for e in found if e["pool"] == "FORECAST"]
    assert exacta and all(e["highlight"] == "muted" for e in exacta)


def test_a_row_without_a_matcher_is_listed_not_dropped():
    lone = [fx.DECISION_ROW, fx.row(fx.UNKNOWN_RULE, 180.0, k=11)]
    found = bb.match(lone, projected_board("A"), race=card())
    assert found["best_bets"] == []
    assert {u["option_id"] for u in found["unmatched"]} == {r.option_id for r in lone}


def test_a_matched_rule_that_buys_nothing_is_neither_a_bet_nor_unmatched():
    found = bb.match([fx.row(fx.E15, 150.0, k=11)], projected_board("A"), race=card())
    assert found["best_bets"] == [] and found["unmatched"] == []


# --------------------------------------------------------------------------- the venue's next race


def build(venue: str, at: datetime, rows=None) -> dict:
    return bb.build_best_bets(
        fx.DAY,
        venue=venue,
        leaderboard=fx.all_rows() if rows is None else rows,
        models=fx.make_models(),
        now=lambda: at.astimezone(UTC),
    )


def check_payload(got: dict, venue, no, checkpoint, frozen, board, post=None) -> None:
    where = f"{venue} {no} T-{checkpoint}"
    assert got["race"]["race_id"] == fx.rid(venue, no), where
    assert got["race"]["race_no"] == no, where
    post = post or fx.POSTS[(venue, no)]
    assert datetime.fromisoformat(got["race"]["post_utc"]) == post, where
    assert got["checkpoint_min"] == checkpoint, where
    assert got["frozen"] is frozen, where
    assert got["measured_at"] == f"T-{fx.measured(checkpoint)}", where
    fx.check_bets(got["best_bets"], board, fx.measured(checkpoint), where)
    fx.check_unmatched(got["unmatched"], checkpoint, where)


@pytest.mark.parametrize(
    ("venue", "now", "no", "checkpoint", "frozen", "board"),
    fx.TIMELINE,
    ids=[f"{v}-{t:%H%M%S}" for v, t, *_ in fx.TIMELINE],
)
def test_each_venue_shows_its_next_race_provisional_then_frozen(
    venue, now, no, checkpoint, frozen, board
):
    fx.write_day()
    check_payload(build(venue, now), venue, no, checkpoint, frozen, board)


def test_a_delayed_post_keeps_the_race_until_the_later_post():
    fx.write_day()
    sidecar = paths.odds_snapshot_path("jra", fx.DAY.isoformat(), "KYO").with_name("KYO.races.json")
    posts = {3: fx.DELAYED_KYO3.astimezone(UTC), 4: fx.POSTS[("KYO", 4)].astimezone(UTC)}
    odds_log.write_post_times(sidecar, posts, fx.jst(10, 10).astimezone(UTC))
    for venue, now, no, checkpoint, frozen, board in fx.DELAYED_TIMELINE:
        post = fx.DELAYED_KYO3 if (venue, no) == ("KYO", 3) else None
        check_payload(build(venue, now), venue, no, checkpoint, frozen, board, post)


def test_after_the_last_race_there_is_no_next_race():
    fx.write_day()
    for venue, at in (("TOK", fx.jst(10, 40)), ("TOK", fx.jst(12, 0)), ("KYO", fx.jst(10, 55))):
        got = build(venue, at)
        assert got["race"] is None, (venue, at)
        assert got["best_bets"] == [], (venue, at)


def test_the_board_is_the_latest_capture_by_page_clock():
    """#818: the board at the final checkpoint is the latest capture whose page clock is at or
    before post - k among those fetched by now (`snapshot.live_checkpoint`): not the latest
    fetched by post - k, not the board as of now. #1141: at T-11 and T-6 it is the latest page
    stamped (its clock floored to the minute) at or before post - k fetched by now, the page
    stamped post - k from its fetch on (fx.PAGE_TIMELINE)."""
    fx.write_page_clock_day()
    post = fx.PAGE_POST.astimezone(UTC)
    for now, checkpoint, frozen, board in fx.PAGE_TIMELINE:
        got = build(fx.PAGE_VENUE, now)
        where = f"HAN 1 at {now:%H:%M:%S} T-{checkpoint}"
        assert got["race"]["race_id"] == fx.rid(fx.PAGE_VENUE, fx.PAGE_RACE), where
        assert datetime.fromisoformat(got["race"]["post_utc"]) == post, where
        assert got["checkpoint_min"] == checkpoint, where
        assert got["frozen"] is frozen, where
        fx.check_bets(got["best_bets"], board, fx.measured(checkpoint), where)


def test_t6_rows_are_read_at_the_final_checkpoint_with_logged_cells_and_say_so():
    """#818: at the final checkpoint the T-6 rows' rules are read on the frozen board projected
    with the live fit's logged cells; the payload says `measured_at` "T-6" and `cells` "logged: n
    days", n from the fit's manifest. T-11's rows are not read there."""
    fx.write_day()
    for logged_days in (9, 4):
        fx.write_live_manifest(logged_days)
        for venue, at, no in (("TOK", fx.jst(10, 3), 1), ("TOK", fx.jst(10, 4, 30), 1),
                              ("KYO", fx.jst(10, 19), 3)):  # fmt: skip
            got = build(venue, at)
            where = f"{venue} {no} at {at:%H:%M:%S}, {logged_days} logged days"
            assert got["race"]["race_no"] == no, where
            assert (got["checkpoint_min"], got["frozen"]) == (fx.FINAL_MIN, True), where
            assert got["measured_at"] == "T-6", where
            assert got["cells"] == f"logged: {logged_days} days", where
            fx.check_bets(got["best_bets"], "B", 6, where)
            assert all(e["selection"] == "predicted_final@T-6" for e in got["best_bets"]), where
            check_by_pool(got, expected_by_pool("B", 6), where)
            fx.check_unmatched(got["unmatched"], fx.FINAL_MIN, where)
    # the label moves with the checkpoint: T-11's rows at T-11, T-6's at T-6
    for at, k in ((fx.jst(9, 58), 11), (fx.jst(10, 0), 6)):
        got = build("TOK", at)
        assert (got["checkpoint_min"], got["measured_at"]) == (k, f"T-{k}"), at
        fx.check_bets(got["best_bets"], "A", k, f"TOK 1 T-{k}")
    # with only T-11 rows on the leaderboard, the final checkpoint has no bet
    only_t11 = fx.scored_rows(11) + fx.unmatched_rows(11)
    got = build("TOK", fx.jst(10, 4), only_t11)
    assert got["checkpoint_min"] == fx.FINAL_MIN and got["measured_at"] == "T-6"
    assert got["best_bets"] == [] and got["by_pool"] == []
    assert got["unmatched"] == []


def test_v1_t10_t5_t2_rows_are_not_matched():
    """#713's in-sample v1 rows (T-10, T-5, T-2) stay on the leaderboard but are never eligible,
    matched or listed, at any checkpoint; fx.v1_rows rank above every v2 row, so matching one
    would put it first."""
    fx.write_day()
    v1 = fx.v1_ids()
    assert len(v1) == 3 * (len(fx.SHRUNK[11]) + 2)
    for k in fx.CHECKPOINTS:
        assert not {r.option_id for r in bb.eligible(fx.all_rows(), k)} & v1, k
    for venue, now, *_ in fx.TIMELINE:
        got = build(venue, now)
        text = json.dumps(got)
        leaked = sorted(o for o in v1 if o in text)
        assert not leaked, (venue, f"{now:%H:%M:%S}", got["checkpoint_min"], leaked[:3])
    # a leaderboard of v1 rows alone (and the decision-time row): no bet at any checkpoint
    alone = fx.v1_rows() + [fx.DECISION_ROW]
    for at, k in ((fx.jst(9, 54), 11), (fx.jst(10, 0), 6), (fx.jst(10, 4), fx.FINAL_MIN)):
        got = build("TOK", at, alone)
        assert got["checkpoint_min"] == k, at
        assert got["best_bets"] == [] and got["by_pool"] == [], (k, got["best_bets"][:1])
        assert not {u["option_id"] for u in got["unmatched"]} & v1, k


def test_the_leaderboard_decides_the_bets_not_the_model():
    """Same day, same moment, other leaderboard values: other bets; the models are unchanged."""
    fx.write_day()
    at = fx.jst(9, 58)  # TOK 1 at T-11 on board A (the page stamped 9:54, fetched 9:54:45)
    flipped = [
        replace(r, shrunk_per_100=200.0) if r.rule == fx.QUIN12 and r.shrunk_per_100 else r
        for r in fx.all_rows()
    ]
    first = build("TOK", at)["best_bets"][0]
    second = build("TOK", at, flipped)["best_bets"]
    assert (first["pool"], first["combination"]) == ("WIN", "2")
    assert {(e["pool"], e["combination"]) for e in second[:2]} == {
        ("QUINELLA", "2,3"),
        ("QUINELLA", "2,4"),
    }


# --------------------------------------------------------------------------- the leaderboard file


def test_the_leaderboard_file_is_read_and_read_again_when_it_changes(tmp_path):
    path = paths.reports_dir() / "leaderboard-japan.json"
    source = bb.LeaderboardFile(path)
    assert source.rows() == []
    first = fx.scored_rows(11)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(first), encoding="utf-8")
    got = source.rows()
    assert [(r.option_id, r.shrunk_per_100) for r in got] == [
        (r.option_id, r.shrunk_per_100) for r in first
    ]
    second = fx.scored_rows(6) + [fx.DECISION_ROW]
    path.write_text(to_json(second), encoding="utf-8")
    stamp = path.stat().st_mtime_ns + 5_000_000_000
    os.utime(path, ns=(stamp, stamp))
    again = source.rows()
    assert [(r.option_id, r.shrunk_per_100) for r in again] == [
        (r.option_id, r.shrunk_per_100) for r in second
    ]


# --------------------------------------------------------------------------- by pool (#817)
#
# Contract pinned for #817 (the coder implements what these call): the payload of
# `build_best_bets` gains `by_pool`: [{"pool": <code>, "entries": [...]}]. Pools come in the shadow
# page's order (WIN, PLACE, QUINELLA, QUINELLA_PLACE, FORECAST, TRIO, TIERCE, BRACKET_QUINELLA),
# then "Other" (a row without a pool); a pool with no entry is absent. An entry is one rule (one
# leaderboard row) with every ticket it buys, one entry per distinct ticket set under its best row,
# by shrunk descending then option_id, the first 15 of each pool. Each entry carries the row's
# figures as `best_bets` entries do (option_id, shrunk_per_100, return_per_100, ci_lo, ci_hi, n,
# n_meetings, variants_searched, description, highlight), `tickets` ([{"pool", "combination",
# "horses"}]) and `also` ([{"option_id", "shrunk_per_100"}]: the rows collapsed under it). The
# flat `best_bets` and `unmatched` stay as they are (the race page badges the first three).

PAGE_ORDER = ["WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "FORECAST", "TRIO", "TIERCE",
              "BRACKET_QUINELLA"]  # fmt: skip
OTHER = "Other"
N8_V2 = fx.v2_family(pf.FAMILY_N8)  # #798's n8 family: the T-11 and T-6 rows' (#818)
X435_V2 = fx.v2_family(pf.FAMILY_X435)


def expected_by_pool(board: str, k: int, *, no_pool=()) -> list[tuple[str, list[tuple]]]:
    """[(pool, [(option_id, shrunk, tickets)])] worked from fx.TICKETS and fx.SHRUNK alone: one
    entry per rule that buys something, in the pool of its own tickets (`no_pool` rules: Other)."""
    groups: dict[str, list[tuple]] = {}
    for rule, tickets in fx.TICKETS[board].items():
        if not tickets:
            continue
        pool = OTHER if rule in no_pool else tickets[0][0]
        groups.setdefault(pool, []).append(
            (fx.option_id(rule, k), fx.SHRUNK[k][rule], frozenset(tickets))
        )
    order = [*PAGE_ORDER, OTHER]
    return [
        (pool, sorted(groups[pool], key=lambda e: (-e[1], e[0])))
        for pool in order
        if pool in groups
    ]


def tickets_of(entry: dict) -> frozenset:
    return frozenset((t["pool"], t["combination"]) for t in entry["tickets"])


def check_by_pool(got: dict, want: list[tuple[str, list[tuple]]], where: str) -> None:
    assert [g["pool"] for g in got["by_pool"]] == [p for p, _ in want], where
    for group, (pool, entries) in zip(got["by_pool"], want, strict=True):
        shown = [(e["option_id"], e["shrunk_per_100"], tickets_of(e)) for e in group["entries"]]
        assert [(o, tk) for o, _, tk in shown] == [(o, tk) for o, _, tk in entries], (where, pool)
        for (_, have, _), (_, shrunk, _) in zip(shown, entries, strict=True):
            assert math.isclose(have, shrunk), (where, pool)


def test_entries_are_grouped_by_their_rows_pool_in_page_order():
    fx.write_day()
    cases = [(venue, now, board, cp) for venue, now, _, cp, _, board in fx.TIMELINE]
    for venue, now, board, cp in cases:
        got = build(venue, now)
        k = fx.measured(cp)  # the rows read: T-6's at the final checkpoint (#818)
        where = f"{venue} {now:%H:%M:%S} {board} T-{cp}"
        if board is None:  # #1103: the stamped board is not fetched yet: no entry at all
            assert got["by_pool"] == [] and got["best_bets"] == [], where
            continue
        check_by_pool(got, expected_by_pool(board, k), where)
        # nothing is dropped: every rule that buys a ticket has an entry, once
        n_entries = sum(len(g["entries"]) for g in got["by_pool"])
        assert n_entries == sum(1 for t in fx.TICKETS[board].values() if t), where
        # the flat list the race page badges from is as before
        fx.check_bets(got["best_bets"], board, k, where)
        fx.check_unmatched(got["unmatched"], cp, where)
        # an entry's figures are its row's own
        rows = {r.option_id: r for r in fx.scored_rows(k)}
        for group in got["by_pool"]:
            for e in group["entries"]:
                r = rows[e["option_id"]]
                assert (e["n"], e["n_meetings"]) == (r.n, r.n_meetings), where
                assert math.isclose(e["return_per_100"], r.return_per_100), where
                assert (e["ci_lo"], e["ci_hi"]) == pytest.approx((r.ci_lo, r.ci_hi)), where
                assert e["variants_searched"] == r.variants_searched, where
                assert e["description"] == pf.RULES[r.rule].description, where
                assert e["highlight"] == ("strong" if e["shrunk_per_100"] >= 100 else "muted")
                assert all(t["pool"] == group["pool"] for t in e["tickets"]), where
    # A at T-11 by hand: by value the pools would run WIN, Wide, Trio, Trifecta, Exacta, Quinella;
    # the page's order is WIN, Quinella, Wide, Exacta, Trio, Trifecta, and PLACE (no ticket) is out
    got = build("TOK", fx.jst(9, 58))
    assert [g["pool"] for g in got["by_pool"]] == [
        "WIN", "QUINELLA", "QUINELLA_PLACE", "FORECAST", "TRIO", "TIERCE",
    ]  # fmt: skip
    trio = next(g for g in got["by_pool"] if g["pool"] == "TRIO")
    assert [e["option_id"] for e in trio["entries"]] == [
        fx.option_id(fx.TRIO_BOX, 11),
        fx.option_id(fx.TRIO_MKT, 11),
    ]
    assert tickets_of(trio["entries"][0]) == {
        ("TRIO", c) for c in ("1,2,3", "1,2,4", "1,3,4", "2,3,4")
    }


def test_rows_buying_the_same_tickets_are_one_entry_naming_the_others():
    fx.write_day()
    clone = fx.row(fx.TOP1, 120.0, k=11, oid=f"{X435_V2}/clone-of-top1@T-11")
    low = fx.row(fx.TOP1, 40.0, k=11, oid=f"{X435_V2}/low-clone@T-11")
    rows = fx.scored_rows(11) + [clone, low]
    got = build("TOK", fx.jst(9, 58), rows)
    win = next(g for g in got["by_pool"] if g["pool"] == "WIN")
    assert [e["option_id"] for e in win["entries"]] == [
        fx.option_id(fx.TOP1, 11),
        fx.option_id(fx.BAND35, 11),
    ]
    assert {a["option_id"] for a in win["entries"][0]["also"]} == {clone.option_id, low.option_id}
    assert win["entries"][1]["also"] == []
    assert sum(len(g["entries"]) for g in got["by_pool"]) == 8


# a pool's top 15 does not depend on the other pools: synthetic rules in the rule table
def _synthetic_rule(monkeypatch, name: str, pool: str, combos: tuple[tuple[int, ...], ...]):
    from horsetrack.countries.japan.betting.formations import TicketSet

    tickets = TicketSet(pool, combos)
    rule = pf.Rule(
        rule_id=name,
        family_id=pf.FAMILY_N8,
        ticket=713,
        pool=pool,
        description=f"synthetic {name}",
        pick=lambda board, race, found=tickets: found,
    )
    monkeypatch.setitem(pf.RULES, name, rule)


def test_each_pool_keeps_its_own_top_15(monkeypatch):
    import itertools
    import random

    rng = random.Random(817)
    fx.write_day()
    horses = range(1, 9)
    subsets = [s for r in range(1, 4) for s in itertools.combinations(horses, r)]
    spec: dict[str, list[tuple[str, float, tuple]]] = {"WIN": [], "FORECAST": [], "TRIO": []}
    win_values = rng.sample(range(4000, 9900), 20)  # WIN 40-99, FORECAST 100-140, Trio 20-22
    for i, s in enumerate(rng.sample(subsets, 20)):
        spec["WIN"].append((f"syn:WIN:{i:02d}", win_values[i] / 100, tuple((h,) for h in s)))
    fc_values = rng.sample(range(10000, 14000), 17)
    fc_values[3] = fc_values[2]  # a tie inside the top 15: option id decides
    pairs = rng.sample(list(itertools.permutations(horses, 2)), 17)
    for i, p in enumerate(pairs):
        spec["FORECAST"].append((f"syn:FORECAST:{i:02d}", fc_values[i] / 100, (p,)))
    for i, t in enumerate(rng.sample(list(itertools.combinations(horses, 3)), 3)):
        spec["TRIO"].append((f"syn:TRIO:{i}", (2000 + 100 * i) / 100, (t,)))  # 20, 21, 22
    rows = []
    for pool, rules in spec.items():
        for name, shrunk, combos in rules:
            _synthetic_rule(monkeypatch, name, pool, combos)
            rows.append(fx.row(name, shrunk, k=11, family=N8_V2, pool=pool))
    got = build("TOK", fx.jst(9, 58), rows)
    assert [g["pool"] for g in got["by_pool"]] == ["WIN", "FORECAST", "TRIO"]
    for group in got["by_pool"]:
        rules = spec[group["pool"]]
        top = sorted(rules, key=lambda r: (-r[1], fx.option_id(r[0], 11, N8_V2)))[:15]
        assert [e["option_id"] for e in group["entries"]] == [
            fx.option_id(n, 11, N8_V2) for n, _, _ in top
        ], group["pool"]
        assert len(group["entries"]) == min(15, len(rules))
        by_name = {fx.option_id(n, 11, N8_V2): c for n, _, c in rules}
        for e in group["entries"]:
            want = {(group["pool"], ",".join(str(h) for h in c)) for c in by_name[e["option_id"]]}
            assert tickets_of(e) == want
    # 20 WIN and 17 FORECAST rules lose five and two entries; the three Trio rules (the lowest
    # returns of all) are not crowded out by the 15 above them
    assert [len(g["entries"]) for g in got["by_pool"]] == [15, 15, 3]
    shown = {e["option_id"] for g in got["by_pool"] for e in g["entries"]}
    assert len(shown) == 33


def test_a_row_without_a_pool_is_listed_under_other():
    fx.write_day()
    no_pool = (fx.TOP1, fx.TRIO_BOX)
    rows = [replace(r, pool=None) if r.rule in no_pool else r for r in fx.scored_rows(11)]
    assert sum(r.pool is None for r in rows) == 2
    got = build("TOK", fx.jst(9, 58), rows)
    want = expected_by_pool("A", 11, no_pool=no_pool)
    check_by_pool(got, want, "A T-11, two rows without a pool")
    assert [g["pool"] for g in got["by_pool"]][-1] == OTHER
    other = got["by_pool"][-1]["entries"]
    assert [e["option_id"] for e in other] == [
        fx.option_id(fx.TOP1, 11),
        fx.option_id(fx.TRIO_BOX, 11),
    ]
    # the rest of their pools stay where they were; nothing is dropped
    assert sum(len(g["entries"]) for g in got["by_pool"]) == 8
    # and with every row in a pool there is no Other group
    plain = build("TOK", fx.jst(9, 58))
    assert OTHER not in [g["pool"] for g in plain["by_pool"]]


def test_a_day_without_a_next_race_has_no_pool_groups():
    fx.write_day()
    assert build("TOK", fx.jst(12, 0))["by_pool"] == []


# --------------------------------------------------------------------------- plans (#820)
#
# `build_best_bets(..., ensemble_inputs=None)` adds `plans`: one entry per race of the venue whose
# post is after now ({"race_no", "race_id", "post_utc", "checkpoint_min", "plan", "reason"}), the
# race's plan from `plans_live.race_plan` on its own checkpoint board (T-11 while more than 6 min
# out, T-6, the final minute; the T-6 rows from T-6 on) projected with `models.nowcast`, p from
# the live ensemble on `ensemble_inputs(race_id, k)` (k the rows' checkpoint, 11 or 6; None: no
# inputs), names from the card log. Entries with a plan run by the plan's shrunk_per_100
# descending, then the entries without one (a reason each), by race number. A race already run is
# not listed; a day with no race left has `plans` [].
#
# NAK on the fakes' day (posts JST): 1 at 9:50 (run by now), then, at 10:07, 2 at 10:10 (T-6),
# 3 at 10:14, 4 at 10:15, 5 at 10:16 (no capture: no board) and 6 at 10:17 (T-11). Each captured
# race is captured at 9:30 on board B (2), A (3, 4) or C (6), and (#1103: a race's T-k board is
# its page stamped post - k) on the same board in its page stamped at its checkpoint minute,
# fetched 45 s after it (PLAN_STAMPS). Each steered ensemble picks one plan: 2 buys WIN 7 at 1.5 x
# (T-6's k1.5 row, 130), 3 WIN 6 above 2 x (T-11's k2, 140), 6 WIN 2 and 5 between 1.1 and 1.5 x
# (T-11's k1.1, 110); 4 has no member inputs. The posts are minutes apart so that one moment has
# every race's stamped board: from #1103 a race far from its post has no board yet.

PLAN_VENUE = "NAK"
PLAN_POSTS = {1: fx.jst(9, 50), 2: fx.jst(10, 10), 3: fx.jst(10, 14), 4: fx.jst(10, 15),
              5: fx.jst(10, 16), 6: fx.jst(10, 17)}  # fmt: skip
PLAN_BOARDS = {1: "A", 2: "B", 3: "A", 4: "A", 6: "C"}
PLAN_BOOSTS = {2: {7: 0.6}, 3: {6: 0.9}, 4: {6: 0.9}, 6: {2: 0.25, 5: 0.3}}
PLAN_NOW = fx.jst(10, 7)
PLAN_LATER = fx.jst(10, 14, 30)  # 2 and 3 have run; 4 and 5 at the final minute, 6 at T-6
# (race, checkpoint) of each page stamped post - k (#1103)
PLAN_STAMPS = [(2, 6), (3, 11), (4, 11), (6, 11), (6, 6)]
PLAN_NAMES = {h: f"Synthetic Nakayama {h}" for h in range(1, 9)}


def plan_rows() -> list:
    rows = []
    for k, values in ((11, (140.0, 125.0, 110.0)), (6, (150.0, 130.0, 90.0))):
        for x, shrunk in zip((2.0, 1.5, 1.1), values, strict=True):
            rows.append(fx.plan_row("WIN", None, x, shrunk, checkpoint=k, n=200 + int(shrunk)))
        rows += fx.plan_distractors(k)[:6]  # placebo, pairing, thresholds, unmeasured, #713
    return rows


def write_plan_day() -> None:
    races = {no: Race(fx.DAY, PLAN_VENUE, no, post.astimezone(UTC), fx.BASES["A"])
             for no, post in PLAN_POSTS.items()}  # fmt: skip
    day = SyntheticDay(fx.DAY, list(races.values()))
    at = fx.jst(9, 30).astimezone(UTC)
    for no, board in PLAN_BOARDS.items():
        r = races[no]
        day.capture(Race(fx.DAY, PLAN_VENUE, no, r.post, fx.BASES[board]), at, 1.0)
    pages = sorted((PLAN_POSTS[no] - timedelta(minutes=k), no) for no, k in PLAN_STAMPS)
    for stamp, no in pages:  # in fetch order: each fetched fx.STAMP_LAG after its stamp
        race = Race(fx.DAY, PLAN_VENUE, no, races[no].post, fx.BASES[PLAN_BOARDS[no]])
        rows = capture_rows(race, (stamp + fx.STAMP_LAG).astimezone(UTC), 1.0)
        for r in rows:
            r["source_update_utc"] = stamp.astimezone(UTC).isoformat()
        odds_log.append_capture(log_path(fx.DAY, PLAN_VENUE), rows)
    cards = paths.odds_snapshot_path("jra", fx.DAY.isoformat(), PLAN_VENUE).with_name(
        f"{PLAN_VENUE}.cards.jsonl.gz"
    )
    stamp = fx.jst(8, 0).astimezone(UTC).isoformat()
    rows = [
        {"table": "racecard_runners", "race_id": fx.rid(PLAN_VENUE, no), "horse_no": h,
         "horse_id": f"NAK{no}-H{h}", "horse_name": PLAN_NAMES[h], "snapshot_utc": stamp,
         "fetched_utc": stamp}
        for no in PLAN_POSTS
        for h in PLAN_NAMES
    ]  # fmt: skip
    odds_log.append_capture(cards, rows)
    fx.write_live_manifest(5)


def plan_models(provisional: bool = True) -> ShadowModels:
    return ShadowModels(
        win=FakeWin(),
        ordering=fx.HARVILLE,
        nowcast=fx.make_nowcast(),
        ids={"win": "win-a1", "ordering": fx.HARVILLE.fit_id, "nowcast": fx.FIT_ID},
        ensemble=fx.ensemble_entry(provisional=provisional),
    )


def plan_inputs(race_id: str, checkpoint: int):
    no = int(race_id.rsplit(":", 1)[1])
    if race_id.split(":")[2] != PLAN_VENUE or no not in PLAN_BOOSTS or no == 4:
        return None
    return fx.steered_inputs(range(1, 9), checkpoint, PLAN_BOOSTS[no])


def projected_odds(no: int) -> dict[int, float]:
    return {h: fx.ref_project(o) for h, o in enumerate(fx.BASES[PLAN_BOARDS[no]], 1)}


def expected_plan(no: int, checkpoint: int, rows) -> tuple:
    """(row, tickets) by hand: the first WIN upside-only row at the checkpoint, by shrunk, whose
    k is met by a runner (p from the steered ensemble on the projected board)."""
    proj = projected_odds(no)
    p = fx.reference_p(plan_inputs(fx.rid(PLAN_VENUE, no), checkpoint), fx.steered_fit(), proj)
    ratios = fx.upside_ratios("WIN", p, win=proj)
    for ratio in ratios.values():  # premise: no ratio on a k
        assert all(abs(ratio - k) > 0.03 for k in (1.1, 1.5, 2.0)), (no, ratio)
    candidates = [r for r in rows if r.option_id in {fx.plan_option("WIN", None, k, checkpoint)
                                                     for k in (1.1, 1.5, 2.0)}]  # fmt: skip
    for row in sorted(candidates, key=lambda r: -r.shrunk_per_100):
        k = float(row.option_id.split("|k")[1].split("@")[0])
        tickets = fx.ref_tickets("WIN", None, k, p, win=proj)
        if tickets:
            return row, tickets
    raise AssertionError(f"premise: NAK {no} buys a plan")


def test_plans_are_one_per_upcoming_race_ranked_by_shrunk_return():
    """Every upcoming race of the venue once, its plan read at its own checkpoint, the races with
    a plan ranked by the plan row's shrunk return per 100 yen (not by race number or post time),
    then the races without one, each with its reason; the run race is not listed."""
    write_plan_day()
    rows = plan_rows() + fx.all_rows()
    got = bb.build_best_bets(
        fx.DAY,
        venue=PLAN_VENUE,
        leaderboard=rows,
        models=plan_models(),
        now=lambda: PLAN_NOW.astimezone(UTC),
        ensemble_inputs=plan_inputs,
    )
    plans = got["plans"]
    assert [e["race_no"] for e in plans] == [3, 2, 6, 4, 5], [e["race_no"] for e in plans]
    stake = fx.flat_stake_shipped()
    checkpoints = {2: 6, 3: 11, 6: 11, 4: 11, 5: 11}
    for entry in plans:
        no = entry["race_no"]
        where = f"NAK {no}"
        assert entry["race_id"] == fx.rid(PLAN_VENUE, no), where
        assert datetime.fromisoformat(entry["post_utc"]) == PLAN_POSTS[no], where
        assert entry["checkpoint_min"] == checkpoints[no], where
        if no in (4, 5):
            assert entry["plan"] is None, (where, entry["plan"])
            assert isinstance(entry["reason"], str) and entry["reason"].strip(), (where, entry)
            continue
        assert entry.get("reason") is None, (where, entry.get("reason"))
        row, tickets = expected_plan(no, 6 if no == 2 else 11, rows)
        plan = entry["plan"]
        assert plan["option_id"] == row.option_id, (where, plan["option_id"], row.option_id)
        assert (plan["pool"], plan["cover_n"]) == ("WIN", None), where
        assert math.isclose(plan["shrunk_per_100"], row.shrunk_per_100), where
        assert math.isclose(plan["return_per_100"], row.return_per_100), where
        assert math.isclose(plan["ci_lo"], row.ci_lo) and math.isclose(plan["ci_hi"], row.ci_hi)
        assert (plan["n"], plan["n_meetings"]) == (row.n, row.n_meetings), where
        assert plan["variants_searched"] == row.variants_searched, where
        assert plan["provisional"] is True, where
        keys = {(t["pool"], t["combination"]) for t in plan["tickets"]}
        assert keys == tickets and len(plan["tickets"]) == len(tickets), (where, keys, tickets)
        for t in plan["tickets"]:
            names = [h["name"] for h in t["horses"]]
            assert names == [PLAN_NAMES[int(h)] for h in t["combination"].split(",")], where
        expected_cost = None if stake is None else len(tickets) * stake
        assert plan["cost_yen"] == expected_cost, (where, plan["cost_yen"])
    shrunk = [e["plan"]["shrunk_per_100"] for e in plans if e["plan"] is not None]
    assert shrunk == sorted(shrunk, reverse=True) == [140.0, 130.0, 110.0], shrunk
    # the next race's best bets are still the payload's own
    assert got["race"]["race_no"] == 2 and "best_bets" in got and "by_pool" in got

    # the provisional flag follows the pointer
    off = bb.build_best_bets(
        fx.DAY,
        venue=PLAN_VENUE,
        leaderboard=rows,
        models=plan_models(provisional=False),
        now=lambda: PLAN_NOW.astimezone(UTC),
        ensemble_inputs=plan_inputs,
    )
    assert [e["plan"]["provisional"] for e in off["plans"] if e["plan"]] == [False] * 3

    # later, races 2 and 3 have run: 6 (at T-6, its page stamped 10:11) is first, 4 and 5 still
    # listed without a plan
    later = bb.build_best_bets(fx.DAY, venue=PLAN_VENUE, leaderboard=rows, models=plan_models(),
                               now=lambda: PLAN_LATER.astimezone(UTC),
                               ensemble_inputs=plan_inputs)  # fmt: skip
    assert [e["race_no"] for e in later["plans"]] == [6, 4, 5]
    # after the last race there is no plan
    done = bb.build_best_bets(fx.DAY, venue=PLAN_VENUE, leaderboard=rows, models=plan_models(),
                              now=lambda: fx.jst(10, 20).astimezone(UTC),
                              ensemble_inputs=plan_inputs)  # fmt: skip
    assert done["race"] is None and done["plans"] == []
