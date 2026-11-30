"""Ticket #893: the availability rules as frame metadata (`countries.japan.frame.rules`).

Contract pinned here (the coder follows it):

- `block_rule(table, *, rules=None)` maps a table's availability rule (`rules`: a mapping of table
  to `core.store.asof.Availability`; None reads `load_availability("japan")`) to a block rule:
  `column` or `offset` gives "avail"; `static`, or `current_value` with `in_view`, gives "static";
  `label_only` gives "label"; a table without an entry gives "pending"; `current_value` without
  `in_view` is a ValueError (never in the frame).
- `avail_utc(table, frame, *, columns=None, rules=None)` is a pandas Series on `frame`'s index,
  tz-aware UTC: when the rows are known, or, with `columns`, when those gated columns are. An
  offset rule on a date anchor: local midnight of the anchor's date in the rule's tz, plus the
  offset as a duration, in UTC (the as-of views' rule, docs/specs/as-of.md). A column rule: the
  column, or its fallback where it is null. A gate anchored on post_utc: `frame["post_utc"]` (the
  spine's) plus the gate's offset, through a `via` too. A null anchor gives a null time.

Expected values come from the shipped availability.yaml, read here with yaml, and from zoneinfo
arithmetic worked out here, never from the code under test.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml

from horsetrack.core import paths
from horsetrack.core.store.asof import Availability, Gate

# isort: split
# (its own block: the package this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.rules import (
    ACCEPTED_LOOK_AHEAD,
    approximations,
    avail_utc,
    block_rule,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SHIPPED = REPO_ROOT / "src" / "horsetrack" / "countries" / "japan" / "config" / "availability.yaml"

# (kind, in_view) -> block rule; ("current_value", False) is refused
BY_KIND = {
    ("column", False): "avail",
    ("offset", False): "avail",
    ("static", False): "static",
    ("current_value", True): "static",
    ("label_only", False): "label",
}
REFUSED = ("current_value", False)


def shipped() -> dict[str, dict]:
    return yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))["tables"]


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def local_midnight(day: date, zone: str) -> datetime:
    """Midnight of `day` on the wall clock of `zone`, as a UTC instant."""
    return datetime.combine(day, time(0), ZoneInfo(zone)).astimezone(timezone.utc)


def assert_utc(result: pd.Series, frame: pd.DataFrame, want: list) -> None:
    """`result` is a tz-aware UTC Series on `frame`'s index holding `want` (UTC instants, ISO
    strings or None for null)."""
    assert isinstance(result, pd.Series), type(result)
    assert list(result.index) == list(frame.index)
    assert isinstance(result.dtype, pd.DatetimeTZDtype), result.dtype
    assert str(result.dtype.tz) == "UTC", result.dtype
    got = [None if pd.isna(v) else pd.Timestamp(v).to_pydatetime() for v in result]
    assert got == [utc(w) if isinstance(w, str) else w for w in want]


# ---------------------------------------------------------------------------------------------
# block_rule
# ---------------------------------------------------------------------------------------------


def test_block_rule_maps_each_availability_kind() -> None:
    # Every shipped rule, by its kind as availability.yaml states it.
    for table, entry in shipped().items():
        kind = (entry["kind"], bool(entry.get("in_view", False)))
        if kind == REFUSED:
            with pytest.raises(ValueError):
                block_rule(table)
        else:
            assert block_rule(table) == BY_KIND[kind], table

    # Named shipped tables, by hand.
    for table in ("races", "runners", "odds_timeseries", "track_condition", "horse_runs"):
        assert block_rule(table) == "avail", table
    for table in ("horse_pedigree", "breeding_horses", "jockeys", "trainers"):
        assert block_rule(table) == "static", table
    for table in ("final_odds", "pool_votes", "jrdb_post_race"):
        assert block_rule(table) == "label", table
    with pytest.raises(ValueError):
        block_rule("horses")
    assert block_rule("no_such_table_in_the_rules") == "pending"

    # Rules passed in: every kind, one replacing a shipped rule, one shipped table absent.
    rules = {
        "t_column": Availability("t_column", "column", column="seen_utc", fallback="backup_utc"),
        "t_offset": Availability(
            "t_offset", "offset", anchor="race_date", offset=timedelta(minutes=5), tz="Asia/Tokyo"
        ),
        "t_static": Availability("t_static", "static"),
        "t_current": Availability("t_current", "current_value"),
        "t_current_in_view": Availability("t_current_in_view", "current_value", in_view=True),
        "t_label": Availability("t_label", "label_only"),
        "races": Availability("races", "label_only"),
    }
    want = {
        "t_column": "avail",
        "t_offset": "avail",
        "t_static": "static",
        "t_current_in_view": "static",
        "t_label": "label",
        "races": "label",
        "runners": "pending",
    }
    for table, rule in want.items():
        assert block_rule(table, rules=rules) == rule, table
    with pytest.raises(ValueError):
        block_rule("t_current", rules=rules)


# ---------------------------------------------------------------------------------------------
# avail_utc
# ---------------------------------------------------------------------------------------------

DAYS = (date(2003, 10, 4), date(2014, 6, 7), date(2026, 1, 1))
POSTS = ("2003-10-04T06:40:00Z", "2014-06-07T01:05:00Z", None)
INDEX = [7, 3, 11]


def with_dates(columns: dict, days, representation: str, index=INDEX) -> pd.DataFrame:
    """A frame of `columns` plus race_date as Python dates (as a date32 column reads) or as
    naive datetime64, on a non-default index."""
    race_date = list(days) if representation == "date-objects" else pd.to_datetime(list(days))
    frame = pd.DataFrame({"race_date": race_date, **columns})
    frame.index = index
    return frame


def utc_column(values) -> pd.Series:
    return pd.Series(pd.to_datetime([None if v is None else utc(v) for v in values], utc=True))


def plus(stamp: str | None, minutes: int) -> datetime | None:
    return None if stamp is None else utc(stamp) + timedelta(minutes=minutes)


@pytest.mark.parametrize("representation", ["date-objects", "datetime64"])
def test_avail_utc_follows_offset_column_and_gate_rules(representation: str) -> None:
    frame = with_dates({"post_utc": utc_column(POSTS).array}, DAYS, representation)

    # The ticket's examples, by hand.
    assert_utc(
        avail_utc("races", frame),
        frame,
        ["2003-10-03T15:00:00Z", "2014-06-06T15:00:00Z", "2025-12-31T15:00:00Z"],
    )
    assert_utc(
        avail_utc("runners", frame, columns=["horse_wt_kg"]),
        frame,
        ["2003-10-04T05:40:00Z", "2014-06-07T00:05:00Z", None],
    )
    assert_utc(
        avail_utc("runners", frame, columns=["finish_pos", "dead_heat"]),
        frame,
        ["2003-10-04T07:10:00Z", "2014-06-07T01:35:00Z", None],
    )
    assert_utc(
        avail_utc("races", frame, columns=["going"]),
        frame,
        ["2003-10-04T05:40:00Z", "2014-06-07T00:05:00Z", None],
    )
    assert_utc(
        avail_utc("horse_runs", frame),
        frame,
        ["2003-10-04T15:00:00Z", "2014-06-07T15:00:00Z", "2026-01-01T15:00:00Z"],
    )
    seen = ("2026-11-28T01:02:03Z", None, None, "2026-11-29T23:59:00Z")
    backup = ("2026-11-28T00:00:00Z", "2026-11-28T05:00:00Z", None, None)
    board = pd.DataFrame(
        {"fetched_utc": utc_column(seen).array, "snapshot_utc": utc_column(backup).array}
    )
    board.index = [4, 0, 9, 2]
    assert_utc(
        avail_utc("odds_timeseries", board),
        board,
        ["2026-11-28T01:02:03Z", "2026-11-28T05:00:00Z", None, "2026-11-29T23:59:00Z"],
    )

    # Every shipped rule of the three shapes, from availability.yaml.
    checked = {"offset": 0, "column": 0, "gate": 0}
    for table, entry in shipped().items():
        if entry["kind"] == "offset" and "via" not in entry:
            anchor = entry["anchor"]
            dated = frame.assign(**{anchor: frame["race_date"]})
            want = [
                local_midnight(day, entry["tz"]) + timedelta(minutes=entry["offset_min"])
                for day in DAYS
            ]
            assert_utc(avail_utc(table, dated), dated, want)
            checked["offset"] += 1
        if entry["kind"] == "column":
            columns = {entry["column"]: utc_column(seen).array}
            fallback = entry.get("fallback")
            if fallback is not None:
                columns[fallback] = utc_column(backup).array
            rows = pd.DataFrame(columns)
            rows.index = [4, 0, 9, 2]
            want = [
                utc(a) if a is not None else (utc(b) if b is not None and fallback else None)
                for a, b in zip(seen, backup, strict=True)
            ]
            assert_utc(avail_utc(table, rows), rows, want)
            checked["column"] += 1
        for gate in entry.get("gated_columns", []):
            assert gate["anchor"] == "post_utc", (table, gate)
            want = [plus(post, gate["offset_min"]) for post in POSTS]
            for columns in (list(gate["columns"]), *([c] for c in gate["columns"])):
                assert_utc(avail_utc(table, frame, columns=columns), frame, want)
            checked["gate"] += 1
    assert all(checked.values()), checked

    # Rules passed in: a zone with summer time, a day-long offset across its change, a column
    # without a fallback, a gate of another offset, and a rule replacing the shipped races rule.
    london = (date(2024, 1, 15), date(2024, 7, 1), date(2024, 3, 31))
    rules = {
        "t_offset": Availability(
            "t_offset",
            "offset",
            anchor="race_date",
            offset=timedelta(minutes=90),
            tz="Europe/London",
        ),
        "t_day": Availability(
            "t_day",
            "offset",
            anchor="race_date",
            offset=timedelta(minutes=1440),
            tz="Europe/London",
        ),
        "t_seen": Availability("t_seen", "column", column="seen_utc"),
        "t_gate": Availability(
            "t_gate",
            "offset",
            anchor="race_date",
            offset=timedelta(0),
            tz="Asia/Tokyo",
            gates=(Gate(("x",), "post_utc", timedelta(minutes=-15)),),
        ),
        "races": Availability(
            "races", "offset", anchor="race_date", offset=timedelta(minutes=120), tz="Asia/Tokyo"
        ),
    }
    uk = with_dates({}, london, representation)
    assert_utc(
        avail_utc("t_offset", uk, rules=rules),
        uk,
        ["2024-01-15T01:30:00Z", "2024-07-01T00:30:00Z", "2024-03-31T01:30:00Z"],
    )
    assert_utc(
        avail_utc("t_day", uk, rules=rules),
        uk,
        ["2024-01-16T00:00:00Z", "2024-07-01T23:00:00Z", "2024-04-01T00:00:00Z"],
    )
    rows = pd.DataFrame({"seen_utc": utc_column(seen).array})
    rows.index = [4, 0, 9, 2]
    assert_utc(
        avail_utc("t_seen", rows, rules=rules),
        rows,
        ["2026-11-28T01:02:03Z", None, None, "2026-11-29T23:59:00Z"],
    )
    assert_utc(
        avail_utc("t_gate", frame, columns=["x"], rules=rules),
        frame,
        ["2003-10-04T06:25:00Z", "2014-06-07T00:50:00Z", None],
    )
    assert_utc(
        avail_utc("races", frame, rules=rules),
        frame,
        ["2003-10-03T17:00:00Z", "2014-06-06T17:00:00Z", "2025-12-31T17:00:00Z"],
    )


# ---------------------------------------------------------------------------------------------
# #916: the owner's rules for the frame's new tables (epic #892, the owner's answers of
# 2026-11-30): the blocks follow them, so none is pending any more
# ---------------------------------------------------------------------------------------------

# table -> (its block rule, the frame blocks that follow it); the y_ blocks stay labels
NEW_RULES = {
    "race_extras": ("avail", ("race_extra", "race_extra_going")),
    "runner_extras": ("avail", ("runner_extra",)),
    "horse_extras": ("static", ("horse_extra",)),
    "owners": ("static", ("owner_master",)),
    "breeders": ("static", ("breeder_master",)),
    "sales": ("avail", ("sale",)),
    "special_registrations": ("avail", ("special_reg",)),
    "schedule": ("avail", ("schedule",)),
    "course_notes": ("avail", ("course_note",)),
    "jrdb_races": ("avail", ("jrdb_bac",)),
    "jrdb_meetings": ("avail", ("jrdb_kab",)),  # KAB at race_date 00:00 JST, not pending
}


def test_a_table_with_a_new_rule_gives_an_avail_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the registry reads the JRDB tables' schemas under the data dir: point it at an empty tmp
    # dir (the process environment wins over the repo's .env), so the test needs no real store
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    entries = shipped()
    registry = frame_blocks.registry()
    for table, (want, names) in NEW_RULES.items():
        assert table in entries, f"availability.yaml has no rule for {table}"
        entry = entries[table]
        # the yaml's own kind, by the table of kinds above, is the block rule worked out here
        assert BY_KIND[(entry["kind"], bool(entry.get("in_view", False)))] == want, table
        assert block_rule(table) == want, table
        for name in names:
            assert name in registry, f"no frame block {name!r}"
            assert registry[name].rule == want, (table, name, registry[name].rule)
    for label in ("y_race_extra", "y_runner_extra"):
        assert registry[label].rule == "label", label
    # the new tables leave no pending block behind
    named = {name for _, names in NEW_RULES.values() for name in names}
    assert sorted(n for n in named if registry[n].rule == "pending") == []


def test_the_new_rules_give_the_blocks_their_times() -> None:
    frame = with_dates({"post_utc": utc_column(POSTS).array}, DAYS, "date-objects")
    midnights = [local_midnight(day, "Asia/Tokyo") for day in DAYS]
    # a card at 00:00 JST of the race date: race_extras and runner_extras (columns of the card),
    # and JRDB's BAC and KAB
    for table in ("race_extras", "runner_extras", "jrdb_races", "jrdb_meetings"):
        assert_utc(avail_utc(table, frame), frame, midnights)
    assert_utc(avail_utc("race_extras", frame, columns=["ra_entries"]), frame, midnights)
    assert_utc(avail_utc("runner_extras", frame, columns=["owner_code"]), frame, midnights)
    # race_extras' weather and going codes: from post_utc - 60 min of their race, null without a
    # post time; the card columns are not held back by it
    gate = ["2003-10-04T05:40:00Z", "2014-06-07T00:05:00Z", None]
    going = ["ra_weather_code", "ra_turf_going_code", "ra_dirt_going_code", "weather"]
    for columns in (going, *([c] for c in going), [*going, "ra_entries"]):
        assert_utc(avail_utc("race_extras", frame, columns=columns), frame, gate)
    # a result item is a label: never known at t, so it has no time
    with pytest.raises(ValueError):
        avail_utc("race_extras", frame, columns=["ra_finishers"])
    with pytest.raises(ValueError):
        avail_utc("runner_extras", frame, columns=["arrival_pos"])

    # a column rule: the stamp itself, no fallback (null stays null)
    stamps = ("2026-11-28T01:02:03Z", None, "2026-11-29T23:59:00Z")
    for table, column in (
        ("sales", "available_utc"),
        ("special_registrations", "created_utc"),
        ("schedule", "created_utc"),
    ):
        rows = pd.DataFrame({column: utc_column(stamps).array}, index=INDEX)
        assert_utc(avail_utc(table, rows), rows, list(stamps))

    # a course note: 00:00 JST of its renovation date, a date not a stamp; no date, no time
    renovated = (date(1999, 7, 17), None, date(2024, 6, 8))
    notes = pd.DataFrame({"renovated_on": list(renovated)}, index=INDEX)
    assert_utc(
        avail_utc("course_notes", notes),
        notes,
        ["1999-07-16T15:00:00Z", None, "2024-06-07T15:00:00Z"],
    )

    # the static tables have no time; owners and breeders carry the accepted look-ahead
    for table in ("horse_extras", "owners", "breeders"):
        with pytest.raises(ValueError):
            avail_utc(table, frame)
    assert approximations("owners") == approximations("breeders") == (ACCEPTED_LOOK_AHEAD,)
    assert approximations("horse_extras") == ()
