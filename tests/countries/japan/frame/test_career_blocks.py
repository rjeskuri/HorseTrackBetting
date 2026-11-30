"""Ticket #904: the CK career-count blocks `ck_horse`, `ck_jockey` and `ck_trainer`.

Contract pinned here (the coder follows it):

- `frame/blocks/career.py` declares three `runners` blocks, `ck_horse`, `ck_jockey` and
  `ck_trainer`, each with `rule=block_rule("career_counts")` ('avail'), built every year (from
  FRAME_START). Each reads jravan `career_counts` (`spec.read_year(..., source="jravan",
  touches_price=False)`) and writes one row per spine runner, in the spine's order:
  - `ck_<subject>_<period>_<slug>_<placing>` (int64, null where the count is null or the runner has
    no row), placing first, second, third, fourth, fifth, unplaced. The horse's period is `career`
    only; the jockey's and trainer's are `this_year` and `career` (the CK layout's periods,
    docs/specs/jravan.md).
  - `ck_jockey_id` / `ck_trainer_id` (string, the rows' subject_id) on the jockey / trainer block;
  - `ck_<subject>_source` (string), 'ck' where the runner has rows;
  - `ck_<subject>_avail_utc` (timestamp[us, UTC]), 00:00 Asia/Tokyo of race_date, and
    `has_ck_<subject>` (int8), 1 when the table holds the runner's rows for that subject on a race
    on or after 2007-10-06, else 0 with every feature column null (docs/specs/frame.md).
- The condition mapping: `career.CONDITIONS_PATH`, a `pathlib.Path` module attribute defaulting to
  the committed `src/horsetrack/countries/japan/frame/ck_conditions.yaml`, read on every call of a
  block's `columns()` and `build` (never cached at import: these tests monkeypatch it to a
  synthetic file). The YAML is a mapping per subject, `{horse: {<condition>: <slug>}, jockey: {...},
  trainer: {...}}`; a block declares one count column per period x condition of its subject's
  mapping (in any order) x placing, whether or not the data holds that condition. A row whose
  condition the mapping of its subject lacks stops the build with a ValueError or KeyError that
  names the condition, and no file of that block is written.
- The committed YAML maps exactly the conditions the CK layout gives each subject
  (`jravan.career_counts`), each to a unique ASCII slug.

The frame's column dictionary (#895's `dictionary()`) is not on main yet; "describe" here is the
blocks' own `columns()` declarations, which the dictionary is built from.

All data is synthetic and written under tmp_path; the holdout is a stand-in holding no day.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from horsetrack.core import paths
from horsetrack.countries.japan.jravan import career_counts as ck_source
from horsetrack.countries.japan.jravan import spec as jravan_spec

# isort: split
# (its own block: the module this ticket creates sorts the same before and after it exists)
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.blocks import career
from horsetrack.countries.japan.frame.build import build_year
from horsetrack.countries.japan.frame.rules import block_rule

# isort: split
# (its own block: the sibling helper module)
import frame_synth as fs
from frame_synth import CK, Race, Runner

REPO_ROOT = Path(__file__).resolve().parents[4]
COMMITTED_MAPPING = REPO_ROOT / "src" / "horsetrack" / "countries" / "japan" / "frame"
COMMITTED_MAPPING = COMMITTED_MAPPING / "ck_conditions.yaml"
CK_START = date(2007, 10, 6)  # the ticket's date, restated
SUBJECTS = ("horse", "jockey", "trainer")
BLOCKS = tuple(f"ck_{s}" for s in SUBJECTS)
PERIODS = {
    "horse": ("career",),
    "jockey": ("this_year", "career"),
    "trainer": ("this_year", "career"),
}
PLACES = fs.CK_PLACES
AB = {"A": "a", "B": "b"}
MAPPING_AB = {s: dict(AB) for s in SUBJECTS}

# R0 is the Sunday before CK starts; R1 and R2 are on its first day; R3 closes 2007; R4 opens
# 2008; R5 is a 2005 race. CK rows exist on R0 and R5 too: before 2007-10-06 they are not used.
R0 = "jra:2007-09-30:NAK:05"
R1 = "jra:2007-10-06:TOK:01"
R2 = "jra:2007-10-06:TOK:11"
R3 = "jra:2007-12-28:NAK:09"
R4 = "jra:2008-01-05:KYO:01"
R5 = "jra:2005-06-05:TOK:03"
RACES = (
    Race(R0, "12:20"),
    Race(R1, "10:05"),
    Race(R2, "15:40"),
    Race(R3, "14:25"),
    Race(R4, "10:01"),
    Race(R5, "11:00"),
)
H0, H11, H12, H13 = "2005100001", "2005100011", "2005100012", "2005100013"
H21, H22, H31, H41, H51 = "2005100021", "2005100022", "2005100031", "2006100041", "2003100051"
H99 = "2005100099"  # CK rows of R1, but not in the spine
# Horse numbers put the spine's order (by horse_no) apart from the table's (by horse_id).
RUNNERS = (
    Runner(R0, H0, 1),
    Runner(R1, H13, 1),
    Runner(R1, H11, 2),
    Runner(R1, H12, 3),
    Runner(R2, H21, 1),
    Runner(R2, H22, 2),
    Runner(R3, H31, 1),
    Runner(R3, H11, 2),
    Runner(R4, H41, 1),
    Runner(R5, H51, 1),
)
J1, J2, J3, T1, T2 = "01001", "01002", "01003", "00501", "00502"
# Who has which rows: H13 none; H22 horse rows only; H31 jockey and trainer rows only.
HORSE_ROWS = ((R0, H0), (R1, H11), (R1, H12), (R1, H99), (R2, H21), (R2, H22), (R3, H11),
              (R4, H41), (R5, H51))  # fmt: skip
JOCKEY_IDS = {(R0, H0): "01009", (R1, H11): J1, (R1, H12): J2, (R2, H21): J1, (R3, H11): J3,
              (R3, H31): J2, (R4, H41): J1, (R5, H51): J3}  # fmt: skip
TRAINER_IDS = {(R0, H0): "00509", (R1, H11): T1, (R1, H12): T1, (R2, H21): T2, (R3, H11): T1,
               (R3, H31): T2, (R4, H41): T2, (R5, H51): T1}  # fmt: skip
SUBJECT_IDS = {"jockey": JOCKEY_IDS, "trainer": TRAINER_IDS}
# The horse rows worked by hand (first, second, third, fourth, fifth, unplaced).
HAND = {
    (R1, H11, "A"): (3, 1, 0, 2, 0, 5),
    (R1, H11, "B"): (1, 0, 0, 0, 1, 2),
    (R1, H12, "A"): (0, 0, 1, 1, 0, 7),
    (R1, H12, "B"): (0, None, 2, 0, 0, 4),
    (R3, H11, "A"): (4, 1, 0, 2, 0, 6),
    (R3, H11, "B"): (1, 0, 1, 0, 1, 2),
}
NULL_JOCKEY = (R2, H21, "jockey", "career", "B")  # its third is null


def _seq(k: int) -> tuple[int, ...]:
    """Distinct synthetic counts for the k-th generated row."""
    return (k % 7, (3 * k) % 11, k % 5, (2 * k) % 9, k % 4, 20 + k)


def _long_rows() -> tuple[CK, ...]:
    rows, k = [], 0
    for race, horse in HORSE_ROWS:
        for cond in ("A", "B"):
            counts = HAND.get((race, horse, cond))
            if counts is None:
                k += 1
                counts = _seq(k)
            rows.append(CK(race, horse, "horse", horse, "career", cond, counts))
    for subject, ids in SUBJECT_IDS.items():
        for (race, horse), sid in ids.items():
            for period in PERIODS[subject]:
                for cond in ("A", "B"):
                    k += 1
                    counts = _seq(k)
                    if (race, horse, subject, period, cond) == NULL_JOCKEY:
                        counts = (counts[0], counts[1], None, *counts[3:])
                    rows.append(CK(race, horse, subject, sid, period, cond, counts))
    return tuple(rows)


LONG = _long_rows()


# ---------------------------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    fs.stand_in(monkeypatch, frozenset())
    return root


def use_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapping: dict) -> Path:
    path = tmp_path / "ck_conditions.yaml"
    path.write_text(yaml.safe_dump(mapping, allow_unicode=True, sort_keys=False), "utf-8")
    monkeypatch.setattr(career, "CONDITIONS_PATH", path)
    return path


def write_all(data: Path, long_rows=LONG) -> None:
    fs.write_store(data, RACES, RUNNERS)
    fs.write_career_counts(data, long_rows)


def block_path(data: Path, block: str, year: int) -> Path:
    return data / "processed" / "japan" / "frame" / "runners" / block / f"{year}.parquet"


def read_rows(data: Path, block: str, year: int) -> list[dict]:
    return fs.plain_rows(pq.read_table(block_path(data, block, year)))


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["race_id"], r["horse_id"]): r for r in rows}


def count_columns(subject: str, slugs: dict[str, str]) -> list[str]:
    return [
        f"ck_{subject}_{period}_{slug}_{place}"
        for period in PERIODS[subject]
        for slug in slugs.values()
        for place in PLACES
    ]


def expected_rows(subject: str, year: int, slugs: dict[str, str]) -> list[dict]:
    """The block's rows of `year` (but its avail column) worked out from the long rows: one per
    spine runner, in the spine's order."""
    found: dict[tuple[str, str], list[CK]] = {}
    for row in LONG:
        if row.subject == subject and fs.day_of(row.race_id) >= CK_START:
            found.setdefault((row.race_id, row.horse_id), []).append(row)
    out = []
    for runner in fs.expected_spine(RACES, RUNNERS, year):
        key = (runner["race_id"], runner["horse_id"])
        rows = found.get(key, [])
        want: dict = {"race_id": key[0], "horse_id": key[1]}
        for period in PERIODS[subject]:
            for cond, slug in slugs.items():
                hit = [r for r in rows if r.period == period and r.condition == cond]
                for i, place in enumerate(PLACES):
                    value = hit[0].counts[i] if hit else None
                    want[f"ck_{subject}_{period}_{slug}_{place}"] = value
        if subject != "horse":
            want[f"ck_{subject}_id"] = rows[0].subject_id if rows else None
        want[f"ck_{subject}_source"] = "ck" if rows else None
        want[f"has_ck_{subject}"] = 1 if rows else 0
        out.append(want)
    return out


def assert_block(data: Path, subject: str, year: int, slugs: dict[str, str]) -> list[dict]:
    """The block's file of `year` holds exactly the expected columns (and its avail) and rows."""
    want = expected_rows(subject, year, slugs)
    got = read_rows(data, f"ck_{subject}", year)
    assert set(got[0]) == set(want[0]) | {f"ck_{subject}_avail_utc"}, (subject, year)
    assert [{k: r[k] for k in want[0]} for r in got] == want, (subject, year)
    return got


# ---------------------------------------------------------------------------------------------
# DoD: CK pivots to one row per runner with hand-checked values
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("slugs", [AB, {"A": "b", "B": "a"}], ids=["a-b", "swapped"])
def test_long_ck_rows_pivot_to_one_row_per_runner(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slugs: dict[str, str]
) -> None:
    use_mapping(tmp_path, monkeypatch, {s: dict(slugs) for s in SUBJECTS})
    write_all(data)

    build_year(2007, blocks=list(BLOCKS))

    rows = assert_block(data, "horse", 2007, slugs)
    spine_keys = [(r["race_id"], r["horse_id"]) for r in fs.expected_spine(RACES, RUNNERS, 2007)]
    assert [(r["race_id"], r["horse_id"]) for r in rows] == spine_keys
    assert (R1, H99) not in by_key(rows), "a CK runner outside the spine has no row"

    # the hand-worked cells: condition A lands under A's slug, B under B's
    a, b = slugs["A"], slugs["B"]
    h11, h12, h11_later = by_key(rows)[(R1, H11)], by_key(rows)[(R1, H12)], by_key(rows)[(R3, H11)]
    assert [h11[f"ck_horse_career_{a}_{p}"] for p in PLACES] == [3, 1, 0, 2, 0, 5]
    assert [h11[f"ck_horse_career_{b}_{p}"] for p in PLACES] == [1, 0, 0, 0, 1, 2]
    assert h11[f"ck_horse_career_{a}_first"] == 3 and h11[f"ck_horse_career_{b}_first"] == 1
    assert [h12[f"ck_horse_career_{b}_{p}"] for p in PLACES] == [0, None, 2, 0, 0, 4]
    assert h12[f"ck_horse_career_{a}_unplaced"] == 7
    # the same horse in a later race carries that race's counts
    assert h11_later[f"ck_horse_career_{a}_first"] == 4
    assert h11_later[f"ck_horse_career_{a}_unplaced"] == 6
    assert h11_later[f"ck_horse_career_{b}_third"] == 1
    assert h11["ck_horse_source"] == "ck" and h11["has_ck_horse"] == 1

    schema = pq.read_schema(block_path(data, "ck_horse", 2007))
    for name in count_columns("horse", slugs):
        assert schema.field(name).type == pa.int64(), name
    assert not any("this_year" in n for n in schema.names), "a horse's CK period is career only"


# ---------------------------------------------------------------------------------------------
# DoD: every condition has a slug (the mapping)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "block", "condition"),
    [("mapped nowhere", "ck_horse", "ZZ未知"), ("another subject's", "ck_trainer", "芝直")],
)
def test_an_unmapped_condition_stops_the_build(
    data: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    block: str,
    condition: str,
) -> None:
    mapping = {s: dict(AB) for s in SUBJECTS}
    mapping["horse"]["芝直"] = "turf_straight"  # mapped for the horse, not for the trainer
    use_mapping(tmp_path, monkeypatch, mapping)
    subject = block.removeprefix("ck_")
    sid = H11 if subject == "horse" else T1
    extra = [
        CK(R1, H11, subject, sid, period, condition, (1, 2, 3, 4, 5, 6))
        for period in PERIODS[subject]
    ]
    write_all(data, LONG + tuple(extra))

    with pytest.raises((ValueError, KeyError)) as raised:
        build_year(2007, blocks=list(BLOCKS))
    assert condition in str(raised.value), (case, str(raised.value))
    assert not block_path(data, block, 2007).exists(), case


def test_the_committed_mapping_gives_each_subject_unique_ascii_slugs_and_their_columns() -> None:
    """Needs no workbook: the default path, each subject's slugs and the columns they declare."""
    assert Path(career.CONDITIONS_PATH).resolve() == COMMITTED_MAPPING.resolve()
    mapping = yaml.safe_load(COMMITTED_MAPPING.read_text(encoding="utf-8"))
    assert set(mapping) == set(SUBJECTS)

    # The CK blocks themselves, not the whole registry: other blocks' columns() (e.g. #903's
    # jrdb) read the data dir, which CI leaves unset.
    registry = {block.name: block for block in career.BLOCKS}
    assert set(registry) == set(BLOCKS)
    for subject in SUBJECTS:
        slugs = mapping[subject]
        assert isinstance(slugs, dict) and slugs, f"{subject}: no conditions mapped"
        values = list(slugs.values())
        assert len(set(values)) == len(values), f"{subject}: a slug repeats"
        bad = [v for v in values if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", str(v))]
        assert not bad, f"{subject}: not ASCII slugs {bad}"
        declared = [c.name for c in registry[f"ck_{subject}"].columns()]
        assert set(count_columns(subject, slugs)) <= set(declared), subject
        assert len(declared) == len(set(declared)), subject


@pytest.fixture
def ck_layout() -> jravan_spec.RecordSpec:
    """The licensed workbook's CK layout (D21: never in git); skipped where it is absent."""
    try:
        workbook = jravan_spec.spec_path()
    except paths.DataDirNotSet:
        pytest.skip(f"{paths.DATA_DIR_VAR} is not set: the JV-Data workbook is unavailable")
    if not workbook.is_file():
        pytest.skip(f"JV-Data workbook missing: {workbook}")
    return jravan_spec.record_spec("CK")


@pytest.mark.local
def test_the_committed_mapping_maps_exactly_each_subjects_layout_conditions(
    ck_layout: jravan_spec.RecordSpec,
) -> None:
    mapping = yaml.safe_load(COMMITTED_MAPPING.read_text(encoding="utf-8"))
    template, _ = ck_source._template(ck_layout)  # the layout's rows
    layout: dict[str, set[str]] = {s: set() for s in SUBJECTS}
    for row in template:
        layout[row.subject].add(row.condition)
    for subject in SUBJECTS:
        assert layout[subject], f"{subject}: the layout gives no conditions"
        assert set(mapping[subject]) == layout[subject], subject


# ---------------------------------------------------------------------------------------------
# The jockey and trainer blocks: their subject ids and both periods
# ---------------------------------------------------------------------------------------------


def test_jockey_and_trainer_rows_carry_their_subject_ids_and_both_periods(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_mapping(tmp_path, monkeypatch, MAPPING_AB)
    write_all(data)

    build_year(2007, blocks=list(BLOCKS))
    build_year(2008, blocks=list(BLOCKS))

    for subject in ("jockey", "trainer"):
        for year in (2007, 2008):
            assert_block(data, subject, year, AB)
    jockey = by_key(read_rows(data, "ck_jockey", 2007))
    trainer = by_key(read_rows(data, "ck_trainer", 2007))
    assert {k: r["ck_jockey_id"] for k, r in jockey.items()} == {
        (R0, H0): None,  # before 2007-10-06
        (R1, H13): None,
        (R1, H11): J1,
        (R1, H12): J2,
        (R2, H21): J1,
        (R2, H22): None,
        (R3, H31): J2,
        (R3, H11): J3,
    }
    assert {k: r["ck_trainer_id"] for k, r in trainer.items()} == {
        (R0, H0): None,
        (R1, H13): None,
        (R1, H11): T1,
        (R1, H12): T1,
        (R2, H21): T2,
        (R2, H22): None,
        (R3, H31): T2,
        (R3, H11): T1,
    }
    assert by_key(read_rows(data, "ck_jockey", 2008))[(R4, H41)]["ck_jockey_id"] == J1

    # both periods, and they hold different rows
    names = set(pq.read_schema(block_path(data, "ck_jockey", 2007)).names)
    for period in ("this_year", "career"):
        assert {f"ck_jockey_{period}_{s}_{p}" for s in "ab" for p in PLACES} <= names, period
    row = jockey[(R1, H11)]
    this_year = [row[f"ck_jockey_this_year_a_{p}"] for p in PLACES]
    career_ = [row[f"ck_jockey_career_a_{p}"] for p in PLACES]
    assert this_year != career_
    assert jockey[(R2, H21)]["ck_jockey_career_b_third"] is None  # a null count stays null
    assert jockey[(R2, H21)]["ck_jockey_career_b_unplaced"] is not None
    assert {r["ck_trainer_source"] for r in trainer.values() if r["has_ck_trainer"]} == {"ck"}
    assert "ck_jockey_id" not in set(pq.read_schema(block_path(data, "ck_trainer", 2007)).names)


# ---------------------------------------------------------------------------------------------
# Flags: has_ 0 for runners without CK and for races before 2007-10-06
# ---------------------------------------------------------------------------------------------

# (horse, jockey, trainer) per runner, worked out from who has which rows.
HAS = {
    2005: {(R5, H51): (0, 0, 0)},  # CK rows exist, but before 2007-10-06
    2007: {
        (R0, H0): (0, 0, 0),  # likewise, the Sunday before
        (R1, H13): (0, 0, 0),
        (R1, H11): (1, 1, 1),
        (R1, H12): (1, 1, 1),
        (R2, H21): (1, 1, 1),
        (R2, H22): (1, 0, 0),
        (R3, H31): (0, 1, 1),
        (R3, H11): (1, 1, 1),
    },
    2008: {(R4, H41): (1, 1, 1)},
}


def test_runners_without_ck_have_has_zero(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_mapping(tmp_path, monkeypatch, MAPPING_AB)
    write_all(data)

    for year, want in HAS.items():
        build_year(year, blocks=list(BLOCKS))
        for i, subject in enumerate(SUBJECTS):
            block = f"ck_{subject}"
            path = block_path(data, block, year)
            assert path.exists(), f"{block} is built for {year} too"
            assert pq.read_schema(path).field(f"has_{block}").type == pa.int8()
            rows = read_rows(data, block, year)
            assert {k: r[f"has_{block}"] for k, r in by_key(rows).items()} == {
                k: flags[i] for k, flags in want.items()
            }, (block, year)
            features = [c.name for c in career_columns(block) if c.kind == "feature"]
            for row in rows:
                if row[f"has_{block}"] == 0:
                    filled = {n: row[n] for n in features if row[n] is not None}
                    assert not filled, (block, year, row["horse_id"], filled)
        assert_block(data, "horse", year, AB)


def career_columns(block: str):
    return frame_blocks.registry()[block].columns()


# ---------------------------------------------------------------------------------------------
# DoD: the blocks open at race-day midnight JST
# ---------------------------------------------------------------------------------------------


def midnight_jst_utc(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=fs.TOKYO).astimezone(timezone.utc)


def test_blocks_open_at_race_day_midnight_jst(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_mapping(tmp_path, monkeypatch, MAPPING_AB)
    write_all(data)
    assert block_rule("career_counts") == "avail"  # the owner's rule, availability.yaml
    registry = frame_blocks.registry()
    for block in BLOCKS:
        assert registry[block].rule == "avail" and registry[block].panel == "runners", block
        assert "jravan" in registry[block].sources, block

    by_hand = {  # race -> its CK time, worked out by hand
        R1: "2007-10-05T15:00:00Z",
        R2: "2007-10-05T15:00:00Z",  # the same day, later post: the same time
        R3: "2007-12-27T15:00:00Z",
        R4: "2008-01-04T15:00:00Z",
    }
    for race in by_hand:
        assert fs.utc(by_hand[race]) == midnight_jst_utc(fs.day_of(race))
    posts = {r.race_id: fs.post_utc_of(r.day, r.post) for r in RACES}

    for year in (2007, 2008):
        build_year(year, blocks=list(BLOCKS))
        for subject in SUBJECTS:
            block = f"ck_{subject}"
            avail = f"{block}_avail_utc"
            kind = pq.read_schema(block_path(data, block, year)).field(avail).type
            assert pa.types.is_timestamp(kind) and kind.tz == "UTC", (block, kind)
            seen = 0
            for row in read_rows(data, block, year):
                if row[f"has_{block}"] != 1:
                    continue
                seen += 1
                assert row[avail] == fs.utc(by_hand[row["race_id"]]), (block, row["race_id"])
                assert row[avail] < posts[row["race_id"]]
            assert seen, (block, year)


# ---------------------------------------------------------------------------------------------
# The dictionary: every built column is declared, with its kind, dtype, source and rule
# ---------------------------------------------------------------------------------------------

DTYPES = {  # Column.dtype -> the Arrow type written
    "string": (pa.string(), pa.large_string()),
    "int64": (pa.int64(),),
    "int8": (pa.int8(),),
    "timestamp[us, UTC]": (pa.timestamp("us", tz="UTC"),),
}


def test_describe_covers_every_built_column(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slugs = {
        "horse": {"A": "alpha", "B": "beta2", "C": "gamma"},  # C: declared, absent from the data
        "jockey": {"A": "alpha", "B": "beta2"},
        "trainer": {"A": "alpha", "B": "beta2"},
    }
    use_mapping(tmp_path, monkeypatch, slugs)
    write_all(data)

    build_year(2007, blocks=list(BLOCKS))

    registry = frame_blocks.registry()
    assert {n for n in registry if n.startswith("ck_")} == set(BLOCKS)
    for subject in SUBJECTS:
        block = f"ck_{subject}"
        declared = registry[block].columns()
        schema = pq.read_schema(block_path(data, block, 2007))
        assert [c.name for c in declared] == schema.names, block

        kinds = {"race_id": "key", "horse_id": "key"}
        kinds |= {n: "feature" for n in count_columns(subject, slugs[subject])}
        kinds[f"ck_{subject}_source"] = "feature"
        if subject != "horse":
            kinds[f"ck_{subject}_id"] = "feature"
        kinds[f"ck_{subject}_avail_utc"] = "avail"
        kinds[f"has_{block}"] = "has"
        assert {c.name: c.kind for c in declared} == kinds, block

        for column in declared:
            name = column.name
            if name.startswith(f"ck_{subject}_") and name.split("_")[-1] in PLACES:
                want = "int64"
            elif column.kind == "avail":
                want = "timestamp[us, UTC]"
            elif column.kind == "has":
                want = "int8"
            else:
                want = "string"
            assert column.dtype == want, (block, name, column.dtype)
            assert schema.field(name).type in DTYPES[want], (block, name, schema.field(name).type)
            if column.kind != "key":
                assert "career_counts" in column.source, (block, name, column.source)
                assert "career_counts" in column.rule, (block, name, column.rule)
