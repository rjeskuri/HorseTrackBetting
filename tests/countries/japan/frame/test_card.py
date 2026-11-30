"""Ticket #896: the card and race-result blocks of the master frame.

Contract pinned here (the coder follows it):

- `frame/blocks/card.py` declares `BLOCKS` holding `card`, `card_weights` and `card_going` (panel
  "runners", rule "avail") and `y_result` (panel "runners", rule "label"), every one from the
  jravan `races` and `runners`, read through `spec.read_year(..., full_era=True)`.
- `card`: the keys, the ticket's races columns (races.status as `race_status`) and runners columns
  under their store names, then `card_avail_utc` (timestamp[us, UTC]) and `has_card` (int8).
  `jockey_name` follows `jockey_code`, `trainer_name` follows `trainer_code`.
- `card_weights`: the keys, horse_wt_kg, horse_wt_change_kg, declared_horse_wt_lb,
  `card_weights_avail_utc`, `has_card_weights`. `card_going`: the keys, going, going_raw,
  `card_going_avail_utc`, `has_card_going`. Their times are their gates' (post_utc - 60 min), null
  without a post time; `card`'s is 00:00 JST of race_date.
- `y_result`: the keys, the ticket's 14 `y_` labels (kind "label") and one `y_has_...` flag (kind
  "has"); no availability column.
- A value is its store row's raw value, of the store column's type family (an integer column
  stays an integer column with nulls). Each value column declares the source
  `jravan/<table>.<store column>`, a dtype of its file type's family and its approximations:
  `results-derived` on field_size, race_status and is_scratched, `publication-proxy` on the five
  gated columns, none on any other card column.
- The times come from `frame.rules.avail_utc` at build time: the availability rules as loaded when
  the block is built (or its module imported) move them, with no code change.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there). The 2003 race
days are development days of the real holdout rule; the holdout is never opened.
"""

from __future__ import annotations

import copy
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import horsetrack.core.store.asof as asof_module
from horsetrack.core import paths
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan import feature_boundary
from horsetrack.countries.japan.feature_boundary import PUBLICATION_PROXY, RESULTS_DERIVED

# isort: split
# (its own block: the frame package, and the block module this ticket creates)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame import rules as frame_rules
from horsetrack.countries.japan.frame.blocks import card as card_module
from horsetrack.countries.japan.frame.build import build_year

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
CARD_BLOCKS = ("card", "card_weights", "card_going", "y_result")
YEAR = 2003

# frame column -> store column, per table, as the ticket lists them
CARD_RACES = {
    "race_name": "race_name",
    "race_class": "race_class",
    "race_class_raw": "race_class_raw",
    "weight_type": "weight_type",
    "distance_m": "distance_m",
    "surface": "surface",
    "course_config": "course_config",
    "rail_setting": "rail_setting",
    "prize": "prize",
    "post_time_local": "post_time_local",
    "season": "season",
    "field_size": "field_size",
    "race_status": "status",
}
CARD_RUNNERS = {
    name: name
    for name in (
        "horse_name",
        "brand_raw",
        "bracket",
        "draw",
        "sex",
        "age",
        "jockey_key",
        "jockey_code",
        "jockey_name",
        "trainer_key",
        "trainer_code",
        "trainer_name",
        "actual_wt_kg",
        "actual_wt_lb",
        "rating",
        "gear_raw",
        "is_scratched",
    )
}
WEIGHTS_RUNNERS = {n: n for n in ("horse_wt_kg", "horse_wt_change_kg", "declared_horse_wt_lb")}
GOING_RACES = {"going": "going", "going_raw": "going_raw"}
Y_RUNNERS = {
    "y_finish_pos": "finish_pos",
    "y_placing_raw": "placing_raw",
    "y_placing_code": "placing_code",
    "y_dead_heat": "dead_heat",
    "y_lbw_raw": "lbw_raw",
    "y_lbw_lengths": "lbw_lengths",
    "y_running_positions": "running_positions",
    "y_finish_time_s": "finish_time_s",
    "y_last_3f_s": "last_3f_s",
    "y_win_odds": "win_odds",
    "y_win_fav_rank": "win_fav_rank",
}
Y_RACES = {
    "y_race_finish_time_s": "finish_time_s",
    "y_split_times_s": "split_times_s",
    "y_result_published_utc": "result_published_utc",
}
# block -> {frame column: (store table, store column)}
VALUES = {
    "card": {
        **{c: ("races", s) for c, s in CARD_RACES.items()},
        **{c: ("runners", s) for c, s in CARD_RUNNERS.items()},
    },
    "card_weights": {c: ("runners", s) for c, s in WEIGHTS_RUNNERS.items()},
    "card_going": {c: ("races", s) for c, s in GOING_RACES.items()},
    "y_result": {
        **{c: ("runners", s) for c, s in Y_RUNNERS.items()},
        **{c: ("races", s) for c, s in Y_RACES.items()},
    },
}
AVAIL_BLOCKS = ("card", "card_weights", "card_going")
GATED = {*WEIGHTS_RUNNERS, *GOING_RACES}
LEAKED = {"field_size", "race_status", "is_scratched"}


def utc(text: str | None) -> datetime | None:
    return None if text is None else fs.utc(text)


# ---------------------------------------------------------------------------------------------
# The synthetic store: full race and runner rows, every card and result column set
# ---------------------------------------------------------------------------------------------


def race(race_id: str, post: str | None, **values) -> dict:
    row = fs.race_row(Race(race_id, post))
    row.update(values)
    return row


def runner(race_id: str, horse_id: str, horse_no: int, k: int, **values) -> dict:
    """A runner whose every card and result column is set from `k` (varied per runner), then
    overridden by `values`."""
    row = fs.runner_row(Runner(race_id, horse_id, horse_no))
    row.update(
        horse_name=f"Synthetic Horse {k}",
        brand_raw=f"BR{k:03d}",
        bracket=(horse_no + 1) // 2,
        draw=horse_no,
        sex=("M", "F", "G")[k % 3],
        age=2 + k % 5,
        jockey_key=f"jravan:J{k:03d}",
        jockey_code=f"J{k:03d}",
        jockey_name=f"Jockey {k}",
        trainer_key=f"jravan:T{k:03d}",
        trainer_code=f"T{k:03d}",
        trainer_name=f"Trainer {k}",
        actual_wt_kg=54.0 + 0.5 * (k % 7),
        actual_wt_lb=119 + k,
        rating=None if k % 4 == 0 else 40 + 3 * k,
        gear_raw="B" if k % 2 else None,
        is_scratched=False,
        horse_wt_kg=436 + 6 * k,
        horse_wt_change_kg=(k % 7) - 3,
        declared_horse_wt_lb=960 + 13 * k,
        finish_pos=horse_no,
        placing_raw=str(horse_no),
        placing_code=None,
        dead_heat=False,
        lbw_raw=f"{k % 3 + 1}/2",
        lbw_lengths=0.25 * (k % 9),
        running_positions=[k % 5 + 1, k % 4 + 1, horse_no],
        finish_time_s=70.0 + 0.3 * k,
        last_3f_s=33.5 + 0.2 * k,
        win_odds=1.7 + 1.9 * k,
        win_fav_rank=k % 6 + 1,
    )
    row.update(values)
    return row


SCRATCHED = {
    "is_scratched": True,
    "placing_code": "WX",
    "placing_raw": "取消",
    "horse_wt_kg": None,
    "horse_wt_change_kg": None,
    "declared_horse_wt_lb": None,
    "finish_pos": None,
    "dead_heat": None,
    "lbw_raw": None,
    "lbw_lengths": None,
    "running_positions": None,
    "finish_time_s": None,
    "last_3f_s": None,
    "win_odds": None,
    "win_fav_rank": None,
}
ABANDONED = {k: v for k, v in SCRATCHED.items() if k not in ("is_scratched", "placing_code")}

TOK = "jra:2003-10-04:TOK:11"  # the ticket's example: post 15:40 JST
NAK = "jra:2003-10-04:NAK:02"  # post 8:50 JST, 23:50 UTC the day before
KYO = "jra:2003-10-04:KYO:05"  # no post time; abandoned
DEC = "jra:2003-12-28:NAK:09"  # post 14:25 JST
EVE = "jra:2003-10-03:NAK:01"  # the day before the frame starts

RACES = (
    race(EVE, "10:00", race_name="Before The Frame", field_size=1, status="run"),
    race(
        TOK,
        "15:40",
        race_name="Synthetic Autumn Stakes",
        race_class="G3",
        race_class_raw="23",
        weight_type="handicap",
        distance_m=2000,
        surface="turf",
        course_config="A",
        rail_setting="B",
        prize=43_000_000,
        field_size=2,
        status="run",
        going="good",
        going_raw="1",
        finish_time_s=119.8,
        split_times_s=[12.6, 11.1, 11.9, 12.0, 12.2, 12.4, 11.8, 11.5, 11.7, 12.6],
        result_published_utc=utc("2003-10-04T07:12:00Z"),
    ),
    race(
        NAK,
        "8:50",
        race_name=None,
        race_class="maiden",
        race_class_raw="701",
        weight_type="age",
        distance_m=1200,
        surface="dirt",
        course_config=None,
        rail_setting=None,
        prize=5_100_000,
        field_size=2,
        status="run",
        going="heavy",
        going_raw="4",
        finish_time_s=73.4,
        split_times_s=[12.1, 11.0, 12.3, 12.9, 12.4, 12.7],
        result_published_utc=utc("2003-10-04T00:21:00Z"),
    ),
    race(
        KYO,
        None,
        race_name="Abandoned Synthetic",
        race_class="1win",
        race_class_raw="005",
        weight_type="set",
        distance_m=1800,
        surface="turf",
        course_config="C",
        rail_setting="A",
        prize=7_700_000,
        field_size=0,
        status="abandoned",
        going=None,
        going_raw=None,
        finish_time_s=None,
        split_times_s=None,
        result_published_utc=None,
    ),
    race(
        DEC,
        "14:25",
        race_name="Synthetic Year End",
        race_class="3win",
        race_class_raw="016",
        weight_type="weight-for-age",
        distance_m=2500,
        surface="turf",
        course_config="B",
        rail_setting="C",
        prize=18_200_000,
        field_size=2,
        status="run",
        going="yielding",
        going_raw="2",
        finish_time_s=152.9,
        split_times_s=[6.9, 11.4, 11.6, 12.3, 12.8, 12.5, 12.2, 12.1, 11.9, 11.6, 11.8, 12.0, 12.4],
        result_published_utc=utc("2003-12-28T05:58:00Z"),
    ),
)

# Jockey J001, trainer T010 and horse 2000100101 run twice, published under different names; J001
# rides once with no name published.
RUNNERS = (
    runner(EVE, "2001900001", 1, 1),
    runner(
        TOK,
        "2000100103",
        3,
        2,
        **SCRATCHED,
        jockey_code="J003",
        jockey_name="Jockey Three",
    ),
    runner(
        TOK,
        "2000100101",
        1,
        3,
        horse_name="Alpha Star",
        jockey_key="jravan:J001",
        jockey_code="J001",
        jockey_name="Take Yutaka",
        trainer_key="jravan:T010",
        trainer_code="T010",
        trainer_name="Fujisawa Kazuo",
        dead_heat=True,
        finish_pos=1,
    ),
    runner(TOK, "2000100102", 2, 4, dead_heat=True, finish_pos=1, placing_raw="1"),
    runner(
        NAK,
        "2001200202",
        2,
        5,
        jockey_key="jravan:J001",
        jockey_code="J001",
        jockey_name=None,
    ),
    runner(NAK, "2001200201", 1, 6, horse_name="ベータ"),
    runner(KYO, "2001300502", 2, 7, **ABANDONED),
    runner(KYO, "2001300501", 1, 8, **ABANDONED),
    runner(
        DEC,
        "2000100101",
        4,
        9,
        horse_name="Alpha Star II",
        jockey_key="jravan:J001",
        jockey_code="J001",
        jockey_name="Take Y.",
        trainer_key="jravan:T010",
        trainer_code="T010",
        trainer_name="Fujisawa K.",
    ),
    runner(DEC, "2001400902", 1, 10),
)


def write_card_store(root: Path, races=RACES, runners=RUNNERS) -> None:
    folder = root / "processed" / fs.SOURCE
    fs._write_days(folder / "races.parquet", list(races), arrow_schema("races"))
    fs._write_days(folder / "runners.parquet", list(runners), arrow_schema("runners"))


def expected_keys(races=RACES, runners=RUNNERS) -> list[tuple[str, str]]:
    """The 2003 spine's keys, in its order, worked out by frame_synth from the rows alone."""
    spine = fs.expected_spine(
        [Race(r["race_id"], r["post_time_local"]) for r in races],
        [Runner(r["race_id"], r["horse_id"], r["horse_no"]) for r in runners],
        YEAR,
    )
    return [(r["race_id"], r["horse_id"]) for r in spine]


def store_rows(races=RACES, runners=RUNNERS) -> dict[tuple[str, str], dict[str, dict]]:
    by_race = {r["race_id"]: r for r in races}
    return {
        (r["race_id"], r["horse_id"]): {"runners": r, "races": by_race[r["race_id"]]}
        for r in runners
    }


def midnight_jst_utc(race_id: str) -> datetime:
    day = fs.day_of(race_id)
    return datetime(day.year, day.month, day.day, tzinfo=fs.TOKYO).astimezone(timezone.utc)


def post_of(race_id: str, races=RACES) -> datetime | None:
    post = {r["race_id"]: r["post_time_local"] for r in races}[race_id]
    return fs.post_utc_of(fs.day_of(race_id), post)


def shifted(when: datetime | None, minutes: int) -> datetime | None:
    return None if when is None else when + timedelta(minutes=minutes)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


def block_path(data: Path, block: str, year: int = YEAR) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / block / f"{year}.parquet"


def built(data: Path) -> dict[str, pa.Table]:
    """Write the synthetic store, build 2003's card blocks, and read their files."""
    write_card_store(data)
    report = build_year(YEAR, blocks=list(CARD_BLOCKS))
    tables = {block: pq.read_table(block_path(data, block)) for block in CARD_BLOCKS}
    for block, table in tables.items():
        assert report.rows[block] == table.num_rows == len(expected_keys()), block
    return tables


def rows_of(table: pa.Table) -> list[dict]:
    return fs.plain_rows(table)


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["race_id"], r["horse_id"]): r for r in rows}


def declared(block: str) -> list:
    return frame_blocks.registry()[block].columns()


def family(kind: pa.DataType) -> object:
    """A type's family: the reader-independent part of an arrow type."""
    if pa.types.is_boolean(kind):
        return "bool"
    if pa.types.is_integer(kind):
        return "int"
    if pa.types.is_floating(kind):
        return "float"
    view = getattr(pa.types, "is_string_view", lambda _: False)
    if pa.types.is_string(kind) or pa.types.is_large_string(kind) or view(kind):
        return "string"
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return ("list", family(kind.value_type))
    if pa.types.is_timestamp(kind):
        return ("timestamp", kind.tz)
    if pa.types.is_date(kind):
        return "date"
    return str(kind)


def declared_family_matches(dtype: str, kind: pa.DataType) -> bool:
    """A declared dtype (free text such as 'int64', 'timestamp[us, UTC]', 'list<double>') names
    the family of the file's type."""
    text = dtype.lower().replace(" ", "")
    fam = family(kind)
    if fam == "int":
        return text.startswith(("int", "uint"))
    if fam == "float":
        return text.startswith(("double", "float"))
    if fam == "bool":
        return text.startswith("bool")
    if fam == "string":
        return text.startswith(("string", "str", "large_string", "utf8"))
    if fam == "date":
        return text.startswith("date")
    if isinstance(fam, tuple) and fam[0] == "list":
        return text.startswith(("list", "large_list"))
    if isinstance(fam, tuple) and fam[0] == "timestamp":
        return text.startswith("timestamp") and "utc" in text
    return False


# ---------------------------------------------------------------------------------------------
# DoD: every value equals its store row, and every column is declared
# ---------------------------------------------------------------------------------------------


def test_card_values_match_the_store_rows(data: Path) -> None:
    assert [b.name for b in card_module.BLOCKS] == list(CARD_BLOCKS)
    tables = built(data)
    want_keys = expected_keys()
    assert fs.day_of(EVE) < fs.FRAME_START and all(
        fs.day_of(k[0]) >= fs.FRAME_START for k in want_keys
    )
    stored = store_rows()
    store_schema = {t: arrow_schema(t) for t in ("races", "runners")}

    for block, table in tables.items():
        names = table.schema.names
        assert names[:2] == list(KEYS), (block, names)
        assert names == [c.name for c in declared(block)], f"{block}: undeclared or out of order"
        value_columns = [n for n in names[2:] if not n.endswith("_avail_utc") and "has_" not in n]
        assert set(value_columns) == set(VALUES[block]), (block, sorted(value_columns))
        rows = rows_of(table)
        assert [(r["race_id"], r["horse_id"]) for r in rows] == want_keys, block
        for column, (source_table, store_column) in VALUES[block].items():
            kind = table.schema.field(column).type
            store_kind = store_schema[source_table].field(store_column).type
            assert family(kind) == family(store_kind), (block, column, kind, store_kind)
            for row in rows:
                key = (row["race_id"], row["horse_id"])
                want = stored[key][source_table][store_column]
                assert row[column] == want, (block, column, key, row[column], want)

    # the card is known from 00:00 JST of the race date: TOK:11 (post 15:40) at 2003-10-03T15:00Z
    card = by_key(rows_of(tables["card"]))
    assert card[(TOK, "2000100101")]["card_avail_utc"] == utc("2003-10-03T15:00:00Z")
    assert card[(DEC, "2001400902")]["card_avail_utc"] == utc("2003-12-27T15:00:00Z")
    for key, row in card.items():
        assert row["card_avail_utc"] == midnight_jst_utc(key[0]), key
        assert row["has_card"] == 1, key
    avail = tables["card"].schema.field("card_avail_utc").type
    assert pa.types.is_timestamp(avail) and avail.tz == "UTC", avail
    assert tables["card"].schema.field("has_card").type == pa.int8()

    # a scratched runner keeps its raw card; an abandoned race its raw (null) results
    assert card[(TOK, "2000100103")]["is_scratched"] is True
    assert card[(KYO, "2001300501")]["race_status"] == "abandoned"
    result = by_key(rows_of(tables["y_result"]))
    assert result[(TOK, "2000100101")]["y_dead_heat"] is True
    assert result[(TOK, "2000100101")]["y_split_times_s"] == RACES[1]["split_times_s"]
    assert result[(KYO, "2001300501")]["y_finish_pos"] is None
    assert result[(NAK, "2001200201")]["y_result_published_utc"] == utc("2003-10-04T00:21:00Z")


# ---------------------------------------------------------------------------------------------
# DoD: horse weights and going are blocks of their own, available at post - 60 min
# ---------------------------------------------------------------------------------------------


def test_weights_and_going_open_at_post_minus_60(data: Path) -> None:
    tables = built(data)
    card_names = set(tables["card"].schema.names)
    assert not card_names & GATED, f"the card holds gated columns {sorted(card_names & GATED)}"
    registry = frame_blocks.registry()
    for block in ("card_weights", "card_going"):
        assert registry[block].rule == "avail" and registry[block].panel == "runners", block

    weights = by_key(rows_of(tables["card_weights"]))
    going = by_key(rows_of(tables["card_going"]))
    # the ticket's example: TOK:11 posts at 06:40Z, so its weights open at 05:40Z
    assert weights[(TOK, "2000100101")]["card_weights_avail_utc"] == utc("2003-10-04T05:40:00Z")
    assert going[(TOK, "2000100101")]["card_going_avail_utc"] == utc("2003-10-04T05:40:00Z")
    assert weights[(NAK, "2001200201")]["card_weights_avail_utc"] == utc("2003-10-03T22:50:00Z")
    assert going[(DEC, "2001400902")]["card_going_avail_utc"] == utc("2003-12-28T04:25:00Z")
    for key in expected_keys():
        want = shifted(post_of(key[0]), -60)  # null without a post time (KYO:05)
        assert weights[key]["card_weights_avail_utc"] == want, key
        assert going[key]["card_going_avail_utc"] == want, key
    assert weights[(KYO, "2001300501")]["card_weights_avail_utc"] is None
    assert going[(KYO, "2001300501")]["card_going_avail_utc"] is None

    for block, table in (
        ("card_weights", tables["card_weights"]),
        ("card_going", tables["card_going"]),
    ):
        avail = table.schema.field(f"{block}_avail_utc").type
        assert pa.types.is_timestamp(avail) and avail.tz == "UTC", (block, avail)
        assert table.schema.field(f"has_{block}").type == pa.int8(), block
    # a runner whose weights were published has the flag set; so has a race whose going was
    assert weights[(TOK, "2000100101")]["has_card_weights"] == 1
    assert going[(NAK, "2001200202")]["has_card_going"] == 1
    # the frame keeps the raw weights; masking them before their time is mask_at's job (#894)
    assert weights[(TOK, "2000100102")]["horse_wt_kg"] == RUNNERS[3]["horse_wt_kg"]


# ---------------------------------------------------------------------------------------------
# DoD: every result column is a y_ label
# ---------------------------------------------------------------------------------------------


def result_store_columns() -> set[tuple[str, str]]:
    """The races and runners columns the availability rules hold back from 00:00 JST: their label
    columns and the columns gated after the post (the finish), read from the rules."""
    rules = asof_module.load_availability("japan")
    out = set()
    for table in ("races", "runners"):
        rule = rules[table]
        out |= {(table, c) for c in rule.label_columns}
        for gate in rule.gates:
            if gate.offset > timedelta(0):
                out |= {(table, c) for c in gate.columns}
    return out


def source_parts(column) -> set[str]:
    """Every `<source>/<table>.<column>` a column names: a long block's column may name several
    (`jravan/runners.finish_pos; jravan/form_runners.finish_pos`)."""
    return {part.strip() for part in column.source.split(";")}


# The races a long block's rule is checked against: the card store's races (posts 8:50, 14:25 and
# 15:40 JST, and one without a post) and, on the same day, the earliest and latest JRA posts and a
# NAR night race, so the check holds over the whole racing day the sources carry.
LATE_POSTS = {
    "jra:2003-10-04:HAN:01": "9:50",
    "jra:2003-10-04:HAN:12": "16:45",
    "nar:2003-10-04:44:12": "21:10",
}


def results_probe() -> pd.DataFrame:
    rows = [(r["race_id"], r["race_date"], r["post_time_local"]) for r in RACES]
    rows += [(race_id, fs.day_of(race_id), post) for race_id, post in LATE_POSTS.items()]
    probe = pd.DataFrame(rows, columns=["race_id", "race_date", "post_time_local"])
    probe["post_utc"] = frame_rules.derived_utc("races", probe, "post_utc")
    return probe


def results_published_utc(probe: pd.DataFrame) -> pd.Series:
    """When the rules first release each probe race's results: the later of the races and runners
    gates after the post (the finish, post_utc + 30 min, the same-day dividends rule), evaluated by
    the rules themselves; null for a race without a post (it never shows them)."""
    rules = asof_module.load_availability("japan")
    times = []
    for table in ("races", "runners"):
        gated = {c for g in rules[table].gates if g.offset > timedelta(0) for c in g.columns}
        times.append(frame_rules.avail_utc(table, probe, columns=sorted(gated)))
    return times[0].where(times[0] >= times[1], times[1])


def assert_long_rule_after_results(block, column, probe: pd.DataFrame) -> None:
    """A long block's results-sourced column is no frame column (no y_ label hides it), so the
    table it follows (its declared rule, `<table>: ...`) must open each race's row no earlier
    than the rules release that race's results."""
    rules = asof_module.load_availability("japan")
    table = column.rule.split(":", 1)[0].strip()
    assert table in rules, (block.name, column.name, column.rule)
    assert block.rule == frame_rules.block_rule(table) == "avail", (block.name, table)
    opens = frame_rules.avail_utc(table, probe)
    published = results_published_utc(probe)
    known = published.notna()
    assert int(known.sum()) == len(probe) - 1, published  # all but the race without a post
    early = known & ~(opens >= published)
    assert not early.any(), (block.name, column.name, table, probe.loc[early, "race_id"].tolist())


def test_every_result_column_is_a_y_label(data: Path) -> None:
    tables = built(data)
    registry = frame_blocks.registry()
    y_block = registry["y_result"]
    assert y_block.rule == "label" and y_block.panel == "runners"

    columns = {c.name: c for c in y_block.columns()}
    flags = [c for c in columns.values() if c.kind == "has"]
    assert len(flags) == 1 and flags[0].name.startswith("y_has_"), [c.name for c in flags]
    labels = {n for n, c in columns.items() if c.kind == "label"}
    assert labels == set(Y_RUNNERS) | set(Y_RACES), sorted(labels)
    assert set(columns) == set(KEYS) | labels | {flags[0].name}, sorted(columns)
    assert all(n.startswith("y_") for n in tables["y_result"].schema.names[2:])
    assert not any(n.endswith("_avail_utc") for n in tables["y_result"].schema.names)

    # each result field the ticket names is labelled from its own store column
    for name, (table, store_column) in VALUES["y_result"].items():
        assert columns[name].source == f"jravan/{table}.{store_column}", (name, columns[name])

    # no result field of the races or runners sits unprefixed in any block of the frame (its
    # runners and pairs panels); a long block is its own table, never a frame column (frame.md,
    # "The runs table"), so a result there is guarded by its rule instead: never known before the
    # rules release its race's results
    results = result_store_columns()
    assert ("runners", "finish_pos") in results and ("races", "split_times_s") in results
    result_sources = {f"jravan/{t}.{c}" for t, c in results}
    result_names = {c for _, c in results}
    probe = results_probe()
    for block in registry.values():
        for column in block.columns():
            if column.kind in ("label", "has"):
                continue
            carried = source_parts(column) & result_sources
            if block.panel == "long":
                if carried:
                    assert_long_rule_after_results(block, column, probe)
                continue
            assert not carried, (block.name, column.name, column.source)
            if block.name in CARD_BLOCKS:
                assert column.name not in result_names, (block.name, column.name)
    for block in AVAIL_BLOCKS:
        names = set(tables[block].schema.names)
        assert not names & result_names, (block, sorted(names & result_names))
        assert not any(n.startswith("y_") for n in names), block


# ---------------------------------------------------------------------------------------------
# Outline 4: the approximation tags, as feature_boundary reads them from the rules
# ---------------------------------------------------------------------------------------------


def test_results_derived_and_gated_columns_carry_their_tags(data: Path) -> None:
    # the expectation is the rules' own (feature_boundary reads them), under the store names
    by_rules = {
        **feature_boundary.approximations("races", ["field_size", "status", "going", "going_raw"]),
        **{
            f"runners.{k}": v
            for k, v in feature_boundary.approximations(
                "runners", ["is_scratched", *WEIGHTS_RUNNERS, "jockey_name"]
            ).items()
        },
    }
    assert by_rules["field_size"] == by_rules["status"] == {RESULTS_DERIVED}
    assert by_rules["runners.is_scratched"] == {RESULTS_DERIVED}
    assert by_rules["going"] == by_rules["runners.horse_wt_kg"] == {PUBLICATION_PROXY}
    assert by_rules["runners.jockey_name"] == frozenset()

    registry = frame_blocks.registry()
    seen = set()
    for block in AVAIL_BLOCKS:
        for column in registry[block].columns():
            if column.kind != "feature":
                continue
            seen.add(column.name)
            if column.name in LEAKED:
                want = {RESULTS_DERIVED}
            elif column.name in GATED:
                want = {PUBLICATION_PROXY}
            else:
                want = set()
            assert set(column.approximations) == want, (block, column.name, column.approximations)
    assert LEAKED | GATED <= seen, sorted((LEAKED | GATED) - seen)


# ---------------------------------------------------------------------------------------------
# DoD: names sit beside codes, as published for the race
# ---------------------------------------------------------------------------------------------


def test_names_sit_beside_codes(data: Path) -> None:
    tables = built(data)
    names = tables["card"].schema.names
    for code, name in (("jockey_code", "jockey_name"), ("trainer_code", "trainer_name")):
        assert names.index(name) == names.index(code) + 1, f"{name} is not beside {code}: {names}"
    assert "horse_name" in names

    card = by_key(rows_of(tables["card"]))
    picked = {
        key: (
            r["jockey_code"],
            r["jockey_name"],
            r["trainer_code"],
            r["trainer_name"],
            r["horse_name"],
        )
        for key, r in card.items()
    }
    # each race's own published names: J001, T010 and 2000100101 under two names each, J001 once
    # with none published (never filled from another race)
    assert picked[(TOK, "2000100101")] == (
        "J001",
        "Take Yutaka",
        "T010",
        "Fujisawa Kazuo",
        "Alpha Star",
    )
    assert picked[(DEC, "2000100101")] == (
        "J001",
        "Take Y.",
        "T010",
        "Fujisawa K.",
        "Alpha Star II",
    )
    assert picked[(NAK, "2001200202")][:2] == ("J001", None)
    assert picked[(NAK, "2001200201")][4] == "ベータ"
    stored = store_rows()
    for key, row in card.items():
        published = stored[key]["runners"]
        for column in (
            "jockey_key",
            "jockey_code",
            "jockey_name",
            "trainer_key",
            "trainer_code",
            "trainer_name",
            "horse_name",
        ):
            assert row[column] == published[column], (key, column)
    j001 = [r["jockey_name"] for r in card.values() if r["jockey_code"] == "J001"]
    assert sorted(j001, key=str) == sorted(["Take Yutaka", "Take Y.", None], key=str)


# ---------------------------------------------------------------------------------------------
# Outline 3: the times follow the availability rules, with no code change
# ---------------------------------------------------------------------------------------------


def moved_rules(raw: dict) -> dict:
    """The shipped availability rules with the card opening 90 min after 00:00 JST, the weights
    gate at post - 45 min and the going gate at post - 90 min."""
    moved = copy.deepcopy(raw)
    tables = moved["tables"]
    for table in ("races", "runners"):
        assert tables[table]["offset_min"] == 0, table
        tables[table]["offset_min"] = 90
    gates = {
        "races": ("going", -90),
        "runners": ("horse_wt_kg", -45),
    }
    for table, (column, offset) in gates.items():
        hits = [g for g in tables[table]["gated_columns"] if column in g["columns"]]
        assert len(hits) == 1 and hits[0]["offset_min"] == -60, (table, hits)
        hits[0]["offset_min"] = offset
    return moved


def test_avail_follows_the_availability_rules(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = expected_keys()
    tables = built(data)
    card = by_key(rows_of(tables["card"]))
    assert [card[k]["card_avail_utc"] for k in keys] == [midnight_jst_utc(k[0]) for k in keys]

    real = asof_module.load_country_yaml
    moved = moved_rules(real("japan", "availability"))

    def load_country_yaml(country: str, name: str) -> dict:
        return moved if (country, name) == ("japan", "availability") else real(country, name)

    monkeypatch.setattr(asof_module, "load_country_yaml", load_country_yaml)
    # the block module is imported afresh under the moved rules, then restored
    monkeypatch.delitem(sys.modules, card_module.__name__)
    monkeypatch.setattr(frame_blocks, "card", card_module)
    build_year(YEAR, blocks=list(CARD_BLOCKS))
    card = by_key(rows_of(pq.read_table(block_path(data, "card"))))
    weights = by_key(rows_of(pq.read_table(block_path(data, "card_weights"))))
    going = by_key(rows_of(pq.read_table(block_path(data, "card_going"))))

    assert card[(TOK, "2000100101")]["card_avail_utc"] == utc("2003-10-03T16:30:00Z")
    assert weights[(TOK, "2000100101")]["card_weights_avail_utc"] == utc("2003-10-04T05:55:00Z")
    assert going[(TOK, "2000100101")]["card_going_avail_utc"] == utc("2003-10-04T05:10:00Z")
    for key in keys:
        assert card[key]["card_avail_utc"] == shifted(midnight_jst_utc(key[0]), 90), key
        assert weights[key]["card_weights_avail_utc"] == shifted(post_of(key[0]), -45), key
        assert going[key]["card_going_avail_utc"] == shifted(post_of(key[0]), -90), key


# ---------------------------------------------------------------------------------------------
# The data dictionary: every built column is declared, with its kind, dtype, source and rule
# ---------------------------------------------------------------------------------------------


def expected_kind(block: str, name: str) -> str:
    if name in KEYS:
        return "key"
    if name == f"{block}_avail_utc":
        return "avail"
    if name == f"has_{block}" or (block == "y_result" and name.startswith("y_has_")):
        return "has"
    if name.startswith("y_"):
        return "label"
    return "feature"


def test_describe_covers_every_built_column(data: Path) -> None:
    tables = built(data)
    registry = frame_blocks.registry()
    rules = {"card": "avail", "card_weights": "avail", "card_going": "avail", "y_result": "label"}
    for block, table in tables.items():
        entry = registry[block]
        assert entry.rule == rules[block] and entry.panel == "runners", block
        assert "jravan" in entry.sources, (block, entry.sources)
        columns = {c.name: c for c in entry.columns()}
        assert list(columns) == table.schema.names, block
        for name, column in columns.items():
            kind = table.schema.field(name).type
            assert column.kind == expected_kind(block, name), (block, name, column.kind)
            assert declared_family_matches(column.dtype, kind), (block, name, column.dtype, kind)
            assert column.rule.strip(), (block, name)
            assert column.source.strip(), (block, name)
            if name in VALUES[block]:
                source_table, store_column = VALUES[block][name]
                assert column.source == f"jravan/{source_table}.{store_column}", (
                    block,
                    name,
                    column.source,
                )
        flags = {n for n, c in columns.items() if c.kind in ("avail", "has")}
        if block in AVAIL_BLOCKS:
            assert flags == {f"{block}_avail_utc", f"has_{block}"}, (block, flags)
        else:
            assert len(flags) == 1, (block, flags)
