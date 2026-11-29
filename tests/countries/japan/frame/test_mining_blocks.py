"""Ticket #917: the DM/TM mining and JG exclusion blocks of the Japan master frame.

Contract pinned here (the coder follows it):

- `frame.blocks.registry()` holds `mining_dm`, `mining_tm` (module `frame/blocks/mining.py`) and
  `exclusions` (module `frame/blocks/exclusions.py`): `runners` panel, `rule == "avail"`, first
  year at or before 2003, sources `processed/jravan/mining_predictions.parquet` and
  `.../exclusions.parquet` (their files reach the build record's `inputs`). Each holds exactly the
  spine's rows.
- `mining_<kind>` (kind `dm`, `tm`; rows of the table's `kind` `DM`, `TM`) joins by `race_id` and
  the spine's `horse_no`. Columns, in order: the keys, `mining_<kind>_value` (float64),
  `mining_<kind>_error_plus_s`, `mining_<kind>_error_minus_s` (float64), `mining_<kind>_rank`
  (int64), `mining_<kind>_avail_utc` (timestamp[us, UTC]) and `has_mining_<kind>` (int8).
  - The avail is the row's own `created_utc` (rule C: `mining_predictions`, kind column, no
    fallback), per row: a prediction created after the post has an avail after the post, so it is
    masked before it.
  - `has_` is 1 when the table has a row of that kind for the runner's (race_id, horse_no), else 0
    with every value and the avail null. Rows of horse numbers the spine lacks are dropped; a
    runner with a null `horse_no` has none.
  - Ruling: a row with a null `created_utc` keeps its values and has `has_ = 1`, its avail null
    ("no fallback: a null created_utc is in no view"), as `rules.avail_utc` returns null for a null
    column time; the avail, not the flag, keeps it out of every view.
- `exclusions` (JG; `exclusions` table, `offset` rule: race_date 00:00 Asia/Tokyo) is a `runners`
  block: every runner row carries its race's lists `exclusions_horse_ids`, `exclusions_entry_kinds`,
  `exclusions_exclusion_kinds` (`list<string>`, aligned, in the table's order: horse_id, then
  entry_order), `exclusions_avail_utc` (timestamp[us, UTC]) and `has_exclusions` (int8; 1 when the
  race has a JG row). A race with no JG row has empty lists (not null), `has_exclusions` 0 and the
  same avail rule (the rule is the race's, not the row's).
- The dictionary: `columns()` is exactly the file's columns, in order, with the dtype written.

`mask_at` (#894) is not imported: the no-look-ahead check keeps a value only where its own avail
column is at or before t. All data is synthetic, written under tmp_path.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths

# isort: split
# (its own block: the package this ticket extends sorts the same before and after)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.spec import FRAME_START, block_file, frame_dir
from horsetrack.countries.japan.jravan.exclusions import EXCLUSIONS_SCHEMA
from horsetrack.countries.japan.jravan.mining import MINING_PREDICTIONS_SCHEMA

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import Race, Runner

KEYS = ("race_id", "horse_id")
KINDS = ("dm", "tm")
EXCL = "exclusions"
EXCL_LISTS = ("exclusions_horse_ids", "exclusions_entry_kinds", "exclusions_exclusion_kinds")
EXCL_COLUMNS = (*EXCL_LISTS, "exclusions_avail_utc", "has_exclusions")


def mining_columns(kind: str) -> tuple[str, ...]:
    return (
        *(f"mining_{kind}_{c}" for c in ("value", "error_plus_s", "error_minus_s", "rank")),
        f"mining_{kind}_avail_utc",
        f"has_mining_{kind}",
    )


# ---- the synthetic store ----------------------------------------------------------------------

R0 = "jra:2003-10-03:NAK:01"  # before the frame starts
R1 = "jra:2003-10-04:TOK:11"  # post 15:40 JST = 06:40Z
R2 = "jra:2003-10-04:TOK:12"  # post 16:25 JST = 07:25Z
R3 = "jra:2003-12-28:NAK:09"  # post 14:25 JST = 05:25Z
R4 = "jra:2004-01-05:KYO:01"  # post 10:01 JST = 01:01Z
R_NO_RUNNERS = "jra:2003-10-04:TOK:10"  # in the JG table, no runner in the store
RACES = (
    Race(R0, "10:00"),
    Race(R1, "15:40"),
    Race(R2, "16:25"),
    Race(R3, "14:25"),
    Race(R4, "10:01"),
)
HA, HB, HC, HD, HE, HF, HG, HH, HI, HJ, HK = (f"200010{n:04d}" for n in range(1, 12))
RUNNERS = (
    Runner(R1, HD, 4),  # out of the spine's order on purpose
    Runner(R1, HA, 1),
    Runner(R1, HC, 3),
    Runner(R1, HB, 2),
    Runner(R2, HF, 2),
    Runner(R2, HE, 1),
    Runner(R3, HA, 2),  # horse A again, in another race
    Runner(R3, HG, 1),
    Runner(R4, HI, 2),
    Runner(R4, HH, 1),
    Runner(R4, HK, None),  # unnumbered: no mining row can reach it
    Runner(R0, HJ, 1),
)

Z = "2003-10-03T10:30:00Z"  # R1 DM: the evening before
R1_TM = "2003-10-04T08:10:00Z"  # R1 TM: 90 minutes after the post
R2_DM1 = "2003-10-04T01:00:00Z"
R3_DM = "2003-12-27T11:00:00Z"
R3_TM = "2003-12-28T05:25:00Z"  # exactly the post
R4_DM = "2004-01-04T12:00:00Z"
R4_TM1 = "2004-01-05T00:30:00Z"  # before the post (01:01Z)
R4_TM2 = "2004-01-05T02:00:00Z"  # after it
R0_DM = "2003-10-02T10:00:00Z"


def _mining(race_id, kind, no, value, plus, minus, rank, created):
    day = fs.day_of(race_id)
    return {
        "jurisdiction": "jra", "race_id": race_id, "race_date": day,
        "venue": fs.venue_of(race_id), "race_no": fs.race_no_of(race_id), "horse_no": no,
        "kind": kind, "value": value, "error_plus_s": plus, "error_minus_s": minus,
        "rank": rank, "data_kubun": "7",
        "created_utc": None if created is None else fs.utc(created),
    }  # fmt: skip


MINING = [
    _mining(R0, "DM", 1, 99.9, 0.1, 0.1, 1, R0_DM),
    _mining(R1, "DM", 1, 95.3, 0.5, 0.4, 2, Z),
    _mining(R1, "DM", 2, 94.8, 0.6, 0.3, 1, Z),
    _mining(R1, "DM", 3, None, 0.2, 0.2, None, Z),  # an unset time: no value, no rank
    _mining(R1, "DM", 4, 97.1, 0.7, 0.9, 3, Z),
    _mining(R1, "DM", 9, 90.0, 0.8, 0.8, 1, Z),  # no runner 9 in the spine
    _mining(R1, "TM", 1, 55.0, None, None, 2, R1_TM),
    _mining(R1, "TM", 2, 72.5, None, None, 1, R1_TM),
    _mining(R1, "TM", 3, 40.0, None, None, 3, R1_TM),  # no TM row for runner 4
    _mining(R2, "DM", 1, 101.2, 0.4, 0.4, 1, R2_DM1),
    _mining(R2, "DM", 2, 102.0, 0.5, 0.5, 2, None),  # no creation stamp
    _mining(R3, "DM", 1, 88.8, 1.0, 1.1, 1, R3_DM),
    _mining(R3, "TM", 1, 66.6, None, None, 1, R3_TM),
    _mining(R4, "DM", 1, 93.0, 0.3, 0.3, 1, R4_DM),
    _mining(R4, "DM", 2, 93.4, 0.3, 0.4, 2, R4_DM),
    _mining(R4, "TM", 1, 80.1, None, None, 1, R4_TM1),
    _mining(R4, "TM", 2, 70.2, None, None, 2, R4_TM2),
]


def _excl(race_id, horse_id, order, entry_kind, exclusion_kind):
    day = fs.day_of(race_id)
    return {
        "jurisdiction": "jra", "race_id": race_id, "race_date": day,
        "venue": fs.venue_of(race_id), "race_no": fs.race_no_of(race_id), "horse_id": horse_id,
        "horse_name": f"X-{horse_id}", "entry_order": order, "entry_kind": entry_kind,
        "exclusion_kind": exclusion_kind, "published_date": day,
    }  # fmt: skip


X1, X2, X3, X4, X5, X6, X7, X8 = (f"20009{n:05d}" for n in range(1, 9))
EXCLUSIONS = [
    _excl(R0, X8, 1, "1", "1"),  # before the frame starts
    _excl(R_NO_RUNNERS, X7, 1, "1", "1"),  # a race with no runner row
    _excl(R1, X1, 1, "1", "2"),
    _excl(R1, X2, 2, "1", "3"),
    _excl(R1, X3, 3, "2", "2"),
    _excl(R3, X4, 1, "2", "1"),
    _excl(R4, X5, 1, "1", "1"),
    _excl(R4, X6, 2, "2", None),  # an exclusion kind the file leaves blank
]
# the lists of each race, by hand, in the table's order (horse_id, then entry_order)
EXPECTED_LISTS = {
    R1: ([X1, X2, X3], ["1", "1", "2"], ["2", "3", "2"]),
    R2: ([], [], []),
    R3: ([X4], ["2"], ["1"]),
    R4: ([X5, X6], ["1", "2"], ["1", None]),
}
EXCL_AVAIL = {  # 00:00 JST of the race date, in UTC
    R1: fs.utc("2003-10-03T15:00:00Z"),
    R2: fs.utc("2003-10-03T15:00:00Z"),
    R3: fs.utc("2003-12-27T15:00:00Z"),
    R4: fs.utc("2004-01-04T15:00:00Z"),
}


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    folder = fs.write_store(root, RACES, RUNNERS)
    fs._write_days(folder / "mining_predictions.parquet", MINING, MINING_PREDICTIONS_SCHEMA)
    fs._write_days(folder / "exclusions.parquet", EXCLUSIONS, EXCLUSIONS_SCHEMA)
    return root


# ---- helpers ----------------------------------------------------------------------------------


def block_of(name: str):
    registry = frame_blocks.registry()
    assert name in registry, f"no frame block {name!r}: the blocks are {list(registry)}"
    return registry[name]


def built(year: int, *names: str) -> dict[str, list[dict]]:
    """Build `names` for `year` and read each block's file back as rows."""
    build_year(year, blocks=list(names))
    return {
        name: fs.plain_rows(pq.read_table(frame_dir() / block_file(block_of(name), year)))
        for name in names
    }


def spine(year: int) -> list[dict]:
    return fs.expected_spine(RACES, RUNNERS, year)


def expected_mining(kind: str, runner: dict) -> dict:
    """The row of `mining_<kind>` for a spine row, joined here by (race_id, horse_no) from the
    synthetic table (the code under test is not called)."""
    k = f"mining_{kind}_"
    hit = [
        m
        for m in MINING
        if m["kind"] == kind.upper()
        and m["race_id"] == runner["race_id"]
        and runner["horse_no"] is not None
        and m["horse_no"] == runner["horse_no"]
    ]
    assert len(hit) <= 1
    if not hit:
        return dict.fromkeys(mining_columns(kind)) | {f"has_mining_{kind}": 0}
    m = hit[0]
    return {
        k + "value": m["value"],
        k + "error_plus_s": m["error_plus_s"],
        k + "error_minus_s": m["error_minus_s"],
        k + "rank": m["rank"],
        k + "avail_utc": m["created_utc"],
        f"has_mining_{kind}": 1,
    }


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["race_id"], r["horse_id"]): r for r in rows}


def known_at(row: dict, kind: str, t: datetime) -> bool:
    """Whether the frame row's `kind` prediction is in a view at t: its own avail at or before t
    (a null avail is in no view)."""
    avail = row[f"mining_{kind}_avail_utc"]
    return avail is not None and avail <= t


def masked(row: dict, kind: str, t: datetime):
    """The row's value of `kind` at t, None where it is not yet known."""
    return row[f"mining_{kind}_value"] if known_at(row, kind, t) else None


# ---------------------------------------------------------------------------------------------
# DoD: DM and TM join per runner with their creation-stamp avail (rule C)
# ---------------------------------------------------------------------------------------------


def test_dm_and_tm_join_per_runner_with_their_created_utc(data: Path) -> None:
    for name in ("mining_dm", "mining_tm"):
        block = block_of(name)
        assert block.panel == "runners" and block.rule == "avail"
        assert block.first_year <= FRAME_START.year
    for year in (2003, 2004):
        rows = built(year, "mining_dm", "mining_tm")
        keys = [(r["race_id"], r["horse_id"]) for r in spine(year)]
        for kind in KINDS:
            got = rows[f"mining_{kind}"]
            # exactly the spine's rows, in its order: the pre-frame race, the unnumbered runner's
            # (no row) and the horse number 9 nobody wears add no row
            assert [(r["race_id"], r["horse_id"]) for r in got] == keys
            assert list(got[0]) == [*KEYS, *mining_columns(kind)]
            for runner, row in zip(spine(year), got, strict=True):
                want = expected_mining(kind, runner)
                assert {c: row[c] for c in mining_columns(kind)} == want, (kind, runner)

    # a few cells by hand: the join is by race and horse number, not by horse or by position
    rows3 = built(2003, "mining_dm", "mining_tm")
    d3, t3 = by_key(rows3["mining_dm"]), by_key(rows3["mining_tm"])
    assert d3[(R1, HB)]["mining_dm_value"] == 94.8 and d3[(R1, HB)]["mining_dm_rank"] == 1
    assert d3[(R1, HB)]["mining_dm_error_plus_s"] == 0.6
    assert d3[(R1, HB)]["mining_dm_error_minus_s"] == 0.3
    assert d3[(R1, HA)]["mining_dm_value"] == 95.3 and d3[(R1, HA)]["mining_dm_rank"] == 2
    assert d3[(R3, HA)]["has_mining_dm"] == 0  # horse A wears 2 in R3: no row
    assert d3[(R3, HG)]["mining_dm_value"] == 88.8
    assert t3[(R3, HG)]["mining_tm_value"] == 66.6 and t3[(R3, HG)]["mining_tm_rank"] == 1
    # the avail is the row's own created_utc, never the post, the card's midnight or a neighbour's
    assert d3[(R1, HB)]["mining_dm_avail_utc"] == fs.utc(Z)
    assert t3[(R1, HB)]["mining_tm_avail_utc"] == fs.utc(R1_TM)
    assert d3[(R2, HE)]["mining_dm_avail_utc"] == fs.utc(R2_DM1)
    # an unset DM time stays null with its errors as printed; its flag still says a row exists
    assert d3[(R1, HC)]["mining_dm_value"] is None and d3[(R1, HC)]["mining_dm_rank"] is None
    assert d3[(R1, HC)]["mining_dm_error_plus_s"] == 0.2 and d3[(R1, HC)]["has_mining_dm"] == 1
    # DM and TM are separate blocks over one table: neither carries the other's value
    assert t3[(R1, HB)]["mining_tm_value"] == 72.5 != d3[(R1, HB)]["mining_dm_value"]
    assert t3[(R1, HB)]["mining_tm_error_plus_s"] is None  # TM has no error figures
    # a runner the source lacks: flag 0 and every value and the avail null (not 0, not NaT)
    absent = t3[(R1, HD)]
    assert absent["has_mining_tm"] == 0
    assert all(absent[c] is None for c in mining_columns("tm") if c != "has_mining_tm")
    assert d3[(R2, HE)]["has_mining_dm"] == 1 and all(
        t3[(R2, horse)]["has_mining_tm"] == 0 for horse in (HE, HF)
    )


def test_mining_value_types_follow_the_dictionary_types(data: Path) -> None:
    built(2003, "mining_dm", "mining_tm")
    for kind in KINDS:
        schema = pq.read_schema(frame_dir() / block_file(block_of(f"mining_{kind}"), 2003))
        assert pa.types.is_float64(schema.field(f"mining_{kind}_value").type)
        assert pa.types.is_float64(schema.field(f"mining_{kind}_error_plus_s").type)
        assert pa.types.is_float64(schema.field(f"mining_{kind}_error_minus_s").type)
        assert pa.types.is_int64(schema.field(f"mining_{kind}_rank").type)
        assert schema.field(f"mining_{kind}_avail_utc").type == pa.timestamp("us", tz="UTC")
        assert pa.types.is_int8(schema.field(f"has_mining_{kind}").type)


# ---------------------------------------------------------------------------------------------
# DoD: no look-ahead, a prediction created after the post is masked before it
# ---------------------------------------------------------------------------------------------


def test_a_prediction_created_after_the_post_is_masked_before_it(data: Path) -> None:
    rows = built(2003, "mining_dm", "mining_tm")
    dm, tm = by_key(rows["mining_dm"]), by_key(rows["mining_tm"])
    post1 = fs.post_utc_of(date(2003, 10, 4), "15:40")  # 06:40Z
    assert post1 == fs.utc("2003-10-04T06:40:00Z")
    just_after_post = fs.utc("2003-10-04T06:41:00Z")

    # R1's DM stamp is the evening before: known at the post. Its TM stamp is 90 minutes after
    # the post: the row is not known at the post, nor a minute after it, only from its stamp on
    for horse in (HA, HB, HC, HD):
        row = dm[(R1, horse)]
        if row["has_mining_dm"]:
            assert row["mining_dm_avail_utc"] <= post1
    for horse in (HA, HB, HC):
        row = tm[(R1, horse)]
        assert row["mining_tm_avail_utc"] > post1
        assert masked(row, "tm", post1) is None
        assert masked(row, "tm", just_after_post) is None
        assert masked(row, "tm", fs.utc("2003-10-04T08:09:59Z")) is None
        assert masked(row, "tm", fs.utc(R1_TM)) == row["mining_tm_value"] is not None
    assert masked(dm[(R1, HB)], "dm", post1) == 94.8
    assert masked(tm[(R1, HB)], "tm", post1) is None  # the same runner: DM seen, TM not

    # the stamp at the post itself is in the view at the post (created_utc <= t)
    assert tm[(R3, HG)]["mining_tm_avail_utc"] == fs.post_utc_of(date(2003, 12, 28), "14:25")
    assert masked(tm[(R3, HG)], "tm", fs.utc(R3_TM)) == 66.6
    assert masked(tm[(R3, HG)], "tm", fs.utc("2003-12-28T05:24:59Z")) is None

    # a row with no creation stamp is in no view, however late t is, and has no fallback to the
    # post or to the card's midnight
    stampless = dm[(R2, HF)]
    assert stampless["mining_dm_value"] == 102.0 and stampless["has_mining_dm"] == 1
    assert stampless["mining_dm_avail_utc"] is None
    for t in ("2003-10-04T00:00:00Z", "2003-10-04T07:25:00Z", "2100-01-01T00:00:00Z"):
        assert masked(stampless, "dm", fs.utc(t)) is None
    # its neighbour with a stamp is known from it
    assert masked(dm[(R2, HE)], "dm", fs.utc(R2_DM1)) == 101.2
    assert masked(dm[(R2, HE)], "dm", fs.utc("2003-10-04T00:59:59Z")) is None

    # per row, not per race: in R4 one TM stamp is before the post and one after it
    rows4 = built(2004, "mining_dm", "mining_tm")
    t4 = by_key(rows4["mining_tm"])
    post4 = fs.post_utc_of(date(2004, 1, 5), "10:01")
    assert masked(t4[(R4, HH)], "tm", post4) == 80.1
    assert masked(t4[(R4, HI)], "tm", post4) is None
    assert masked(t4[(R4, HI)], "tm", fs.utc(R4_TM2)) == 70.2
    # and the unnumbered runner has nothing to know
    assert masked(t4[(R4, HK)], "tm", fs.utc("2100-01-01T00:00:00Z")) is None

    # at each runner's own post, a row is in the view exactly when its stamp is at or before it
    for year, built_rows in ((2003, rows), (2004, rows4)):
        for kind in KINDS:
            for runner, row in zip(spine(year), built_rows[f"mining_{kind}"], strict=True):
                created = expected_mining(kind, runner)[f"mining_{kind}_avail_utc"]
                post = runner["post_utc"]
                assert known_at(row, kind, post) == (created is not None and created <= post)


# ---------------------------------------------------------------------------------------------
# DoD: JG joins per race, as lists
# ---------------------------------------------------------------------------------------------


def test_exclusions_are_race_level_lists(data: Path) -> None:
    block = block_of(EXCL)
    assert block.panel == "runners" and block.rule == "avail"
    assert block.first_year <= FRAME_START.year
    for year in (2003, 2004):
        rows = built(year, EXCL)[EXCL]
        assert [(r["race_id"], r["horse_id"]) for r in rows] == [
            (r["race_id"], r["horse_id"]) for r in spine(year)
        ]
        assert list(rows[0]) == [*KEYS, *EXCL_COLUMNS]
        assert rows
        for row in rows:
            race = row["race_id"]
            ids, entry_kinds, kinds = EXPECTED_LISTS[race]
            # every runner of a race carries the same lists, whatever its horse
            assert row["exclusions_horse_ids"] == ids, (race, row["horse_id"])
            assert row["exclusions_entry_kinds"] == entry_kinds, race
            assert row["exclusions_exclusion_kinds"] == kinds, race
            assert row["exclusions_avail_utc"] == EXCL_AVAIL[race], race
            assert row["has_exclusions"] == (1 if ids else 0), race
            # a list column is a list (empty for no exclusion), never null
            assert all(row[c] is not None for c in EXCL_LISTS)
            assert len(ids) == len(entry_kinds) == len(kinds)

    rows = built(2003, EXCL)[EXCL]
    by_race: dict[str, set[tuple]] = {}
    for row in rows:
        by_race.setdefault(row["race_id"], set()).add(tuple(tuple(row[c]) for c in EXCL_LISTS))
    assert {len(v) for v in by_race.values()} == {1}  # one value of the lists per race
    assert set(by_race) == {R1, R2, R3}  # the pre-frame race, and the race with no runner: no row
    # a race's list is its own: R1's three entries, R3's one, R2's none
    assert len(next(iter(by_race[R1]))[0]) == 3 and len(next(iter(by_race[R3]))[0]) == 1
    assert next(iter(by_race[R2])) == ((), (), ())
    # the avail is the race's local midnight, before the post and not the post itself: card rule
    for runner, row in zip(spine(2003), rows, strict=True):
        assert row["exclusions_avail_utc"] < runner["post_utc"]
    # horse A runs twice in 2003 (R1, R3): each row has its own race's lists
    a = [r for r in rows if r["horse_id"] == HA]
    assert [r["exclusions_horse_ids"] for r in a] == [[X1, X2, X3], [X4]]
    # the blank exclusion kind of R4 is a null element of an aligned list
    r4 = built(2004, EXCL)[EXCL][0]
    assert r4["exclusions_exclusion_kinds"] == ["1", None]


def test_exclusion_value_types_follow_the_dictionary_types(data: Path) -> None:
    built(2003, EXCL)
    schema = pq.read_schema(frame_dir() / block_file(block_of(EXCL), 2003))
    for name in EXCL_LISTS:
        kind = schema.field(name).type
        assert pa.types.is_list(kind) and pa.types.is_string(kind.value_type), name
    assert schema.field("exclusions_avail_utc").type == pa.timestamp("us", tz="UTC")
    assert pa.types.is_int8(schema.field("has_exclusions").type)


# ---------------------------------------------------------------------------------------------
# The dictionary
# ---------------------------------------------------------------------------------------------


def dtype_word(kind: pa.DataType) -> str:
    if pa.types.is_date32(kind):
        return "date32"
    return str(kind)


NAMES = ("mining_dm", "mining_tm", EXCL)
SOURCES = {
    "mining_dm_value": "mining_predictions.value",
    "mining_dm_error_plus_s": "mining_predictions.error_plus_s",
    "mining_dm_error_minus_s": "mining_predictions.error_minus_s",
    "mining_dm_rank": "mining_predictions.rank",
    "mining_dm_avail_utc": "mining_predictions.created_utc",
    "mining_tm_value": "mining_predictions.value",
    "mining_tm_rank": "mining_predictions.rank",
    "mining_tm_avail_utc": "mining_predictions.created_utc",
    "exclusions_horse_ids": "exclusions.horse_id",
    "exclusions_entry_kinds": "exclusions.entry_kind",
    "exclusions_exclusion_kinds": "exclusions.exclusion_kind",
}


def test_describe_covers_every_built_column(data: Path) -> None:
    rows = built(2003, *NAMES)
    seen: dict[str, str] = {}
    for name in NAMES:
        block = block_of(name)
        declared = block.columns()
        schema = pq.read_schema(frame_dir() / block_file(block, 2003))
        # the dictionary is exactly the file: same columns, same order, the dtype written
        assert [c.name for c in declared] == schema.names == list(rows[name][0])
        flag = "has_exclusions" if name == EXCL else f"has_{name}"
        avail = "exclusions_avail_utc" if name == EXCL else f"{name}_avail_utc"
        prefix = "exclusions_" if name == EXCL else f"{name}_"
        for column in declared:
            assert dtype_word(schema.field(column.name).type) == column.dtype, column.name
            assert column.source.strip() and column.rule.strip(), column.name
            if column.name in KEYS:
                assert column.kind == "key"
            elif column.name == flag:
                assert column.kind == "has"
            elif column.name == avail:
                assert column.kind == "avail"
            else:
                assert column.kind == "feature" and column.name.startswith(prefix), column.name
            if column.name not in KEYS:
                assert column.name not in seen, f"{column.name} in {seen[column.name]} and {name}"
                seen[column.name] = name
        names = [c.name for c in declared]
        assert names[:2] == list(KEYS) and names[-2:] == [avail, flag]
    # each column names its table column
    columns = {c.name: c for name in NAMES for c in block_of(name).columns()}
    for name, source in SOURCES.items():
        assert source in columns[name].source, (name, columns[name].source)
    # the names are unique across every block of the registry, the other blocks' included
    frame_blocks.registry()
    assert set(seen) == {
        *mining_columns("dm"),
        *mining_columns("tm"),
        *EXCL_COLUMNS,
    }


# ---------------------------------------------------------------------------------------------
# Outline 4: every year is built
# ---------------------------------------------------------------------------------------------


def test_the_build_command_builds_the_three_blocks_for_every_year(data: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["japan", "frame", "build", *(a for n in NAMES for a in ("--block", n))],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    for year in (2003, 2004):
        for name in NAMES:
            path = frame_dir() / block_file(block_of(name), year)
            assert path.is_file(), path
            keys = [tuple(r[k] for k in KEYS) for r in fs.plain_rows(pq.read_table(path))]
            assert keys == [(r["race_id"], r["horse_id"]) for r in spine(year)], (name, year)
            record = fs.read_json(frame_dir() / "_build" / f"{name}-{year}.json")
            source = "exclusions" if name == EXCL else "mining_predictions"
            assert f"processed/jravan/{source}.parquet" in record["inputs"], (name, year)
            assert record["rows"] == len(spine(year))
    assert not (frame_dir() / block_file(block_of("mining_dm"), 2002)).exists()
    assert not (frame_dir() / block_file(block_of(EXCL), 2005)).exists()
