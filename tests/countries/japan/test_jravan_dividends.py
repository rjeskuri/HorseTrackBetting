"""JV-Data HR (payout) records into the jravan store's `dividends` table (ticket #366).

Contract pinned here (the coder follows it), module `horsetrack.countries.japan.jravan.dividends`:
- `dividends_from_records(cols: Mapping[str, numpy.ndarray]) -> pandas.DataFrame`: `cols` is
  `records.decode` of HR records; one row per paid combination, in the columns of
  `schemas.TABLES['dividends']`, in that order.
- `build_dividends(*, years=None, raw=None, out=None) -> records.BuildReport`: reads
  `<raw>/stored/RACE/HR/<YYYY>.jvd` (`raw` is the export root, default
  `paths.raw_dir('jravan')`; `years` None reads every year file), with the layout
  `spec.record_spec('HR')`; keeps one version per race and JRA venues only; writes
  `<out>/dividends.parquet` (`out` a folder, default `paths.processed_dir('jravan')`) through
  `records.write_parquet`, in the declared column order and `tables.ARROW_TYPES`, stable-sorted
  by `race_id`. The report's name is `dividends`.
- `horsetrack japan jravan dividends`: the same build, then `records.write_build_report`
  (`<reports dir>/jravan-dividends.json`).

The workbook items each column comes from (HR, the JV-Data 4.9.0.1 workbook on this Mac; names
as `spec.record_spec` returns them, keys as `records.decode` builds them):
- `jurisdiction`: `jra`. Only records whose `競馬場コード` is a JRA venue (01-10) are kept.
- `race_id`: `keys.race_id(開催年, 開催月日, 競馬場コード, レース番号)`.
- one version per race: `records.latest_versions` on `開催年`, `開催月日`, `競馬場コード`,
  `開催回[第N回]`, `開催日目[N日目]`, `レース番号` (`データ作成年月日`, `データ区分`; a race whose
  latest record is a deletion, `データ区分` 0, has no rows).
- `pool`, `combination`, `dividend`: one row per slot of each payout group, the groups in this
  order (the `pool` codes of `config/jra.yaml`), the slots in the record's order:
    `単勝払戻/馬番` WIN, `複勝払戻/馬番` PLACE, `枠連払戻/組番` BRACKET_QUINELLA,
    `馬連払戻/組番` QUINELLA, `ワイド払戻/組番` QUINELLA_PLACE, `馬単払戻/組番` FORECAST,
    `3連複払戻/組番` TRIO, `3連単払戻/組番` TIERCE;
  `dividend` is the slot's `<group>/払戻金` (yen per 100, as printed), `<group>/人気順` unused.
  A `組番` holds the legs (1, 2 or 3) as equal-width numbers (the item's width / legs; a bracket
  is one digit, a horse two). `combination` joins them with `,`, leading zeros dropped:
  FORECAST and TIERCE in the printed (finishing) order, the others ascending by number.
- `is_refund`: false on every paid row; true only on a refund row (below).
- A slot writes a row only when every number of its combination and its payout are positive
  integers: blank slots, zero combinations (an unsold pool prints zeros and a blank payout) and
  zero or blank payouts write nothing. An unsold pool has no rows, never zeros.
- The pool flags `不成立フラグ<P>` (not established), `特払フラグ<P>` (special payout) and
  `返還フラグ<P>` (refund), P one of 単勝 複勝 枠連 馬連 ワイド 馬単 3連複 3連単, are set when
  `1`. A pool flagged not established or special payout writes no row, refund rows included (its
  slots hold zeros and the amount paid back). A refund flag writes no row of its own: the pool's
  paid combinations are still rows.
- Refund rows (ticket #443): `返還馬番情報(馬番01～28)` holds one `1` per refunded horse number,
  in horse order. For a kept JRA record with a refunded horse, every combination containing one,
  in each horse-number pool (WIN, PLACE, QUINELLA, QUINELLA_PLACE, FORECAST, TRIO, TIERCE), is a
  row with `is_refund` true and a null (NaN) `dividend`. The combinations are enumerated over the
  horse numbers 1..`登録頭数` (registered runners, not `出走頭数`) in the paid rows' text (legs
  joined with `,`, no leading zeros, FORECAST and TIERCE ordered permutations, the others
  ascending). BRACKET_QUINELLA: every bracket pair a,b (1 <= a <= b <= 8) containing a bracket set
  in `返還枠番情報(枠番1～8)`, and b,b for each bracket set in `返還同枠情報(枠番1～8)`. A record
  writes refund rows whatever its `返還フラグ<P>`; per record the pools stay in `POOLS` order, and
  the order of refund rows within a pool is not pinned beyond determinism.
- The report counts, per `開催年` (`by_year[year]`) and in total (`counts`), over the kept JRA
  records: `not_established`, `special_payout` and `refund` (races x pools flagged) and
  `refunded_horses` (horse numbers set); `counts['rows']` is the rows written.

Every layout here is made up in the workbook's shape (`jravan_workbook.write_workbook`): the item
names are the workbook's, the widths of the payouts and popularity, every repeat count and so every
position are invented, so nothing may be sliced by hand. Every record and value is invented too.
Expected rows are written out by hand.
"""

from __future__ import annotations

import io
import itertools
import json
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import horsetrack.core.eval.holdout as holdout_module
from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.core.store import schemas, tables
from horsetrack.core.store.asof import load_availability, read_asof, read_label

# isort: split
# (its own block: the sibling helper module, then the module this ticket creates)
import jravan_workbook as wb
import test_store_holdout_boundary as hb

from horsetrack.countries.japan.jravan import dividends, records, spec
from horsetrack.countries.japan.research import pool_scan as ps

SOURCE = "jravan"
UTC = timezone.utc
US = timedelta(microseconds=1)
COLUMNS = list(schemas.TABLES["dividends"].columns)

CODES = (
    "WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA", "QUINELLA_PLACE", "FORECAST", "TRIO", "TIERCE",
)  # fmt: skip
JV_NAMES = ("単勝", "複勝", "枠連", "馬連", "ワイド", "馬単", "3連複", "3連単")
JV_POOL = dict(zip(CODES, JV_NAMES, strict=True))
FLAGS = {"not_established": "不成立", "special_payout": "特払", "refund": "返還"}
REFUNDED_HORSES = "返還馬番情報(馬番01～28)"
VENUES = {  # number -> short code, as config/jra.yaml lists them
    "01": "SAP", "02": "HAK", "03": "FKS", "04": "NII", "05": "TOK",
    "06": "NAK", "07": "CKY", "08": "KYO", "09": "HSN", "10": "KOK",
}  # fmt: skip

# ------------------------------------------------------------------------------------------------
# A made-up HR layout: the workbook's item names, invented widths and repeats


PAY = 8  # bytes of 払戻金 (invented)
POP = 3  # bytes of 人気順 (invented)
HORSE_SLOTS = 18  # repeat of the refunded-horse item (invented)


@dataclass(frozen=True)
class Payout:
    group: str
    number: str
    width: int  # bytes of the number item: legs x digits
    repeat: int  # slots (invented)


PAYOUTS = {
    "WIN": Payout("単勝払戻", "馬番", 2, 3),
    "PLACE": Payout("複勝払戻", "馬番", 2, 4),
    "BRACKET_QUINELLA": Payout("枠連払戻", "組番", 2, 2),
    "QUINELLA": Payout("馬連払戻", "組番", 4, 3),
    "QUINELLA_PLACE": Payout("ワイド払戻", "組番", 4, 5),
    "FORECAST": Payout("馬単払戻", "組番", 4, 3),
    "TRIO": Payout("3連複払戻", "組番", 6, 2),
    "TIERCE": Payout("3連単払戻", "組番", 6, 4),
}
GROUP_POOL = {p.group: code for code, p in PAYOUTS.items()}

HEAD = (
    ("レコード種別ID", 2),
    ("データ区分", 1),
    ("データ作成年月日", 8),
    ("開催年", 4),
    ("開催月日", 4),
    ("競馬場コード", 2),
    ("開催回[第N回]", 2),
    ("開催日目[N日目]", 2),
    ("レース番号", 2),
    ("登録頭数", 2),
    ("出走頭数", 2),
)


@dataclass(frozen=True)
class Field:
    name: str
    length: int
    repeat: int = 1
    subs: tuple[tuple[str, int], ...] = ()

    @property
    def width(self) -> int:
        return sum(n for _, n in self.subs) if self.subs else self.length


def layout() -> tuple[Field, ...]:
    out = [Field(name, length) for name, length in HEAD]
    for kind in FLAGS.values():
        for code in CODES:
            out.append(Field(f"{kind}フラグ{JV_POOL[code]}", 1))
            if code == "QUINELLA_PLACE":
                out.append(Field("予備", 1))
    out += [
        Field(REFUNDED_HORSES, 1, HORSE_SLOTS),
        Field("返還枠番情報(枠番1～8)", 1, 8),
        Field("返還同枠情報(枠番1～8)", 1, 8),
    ]
    for code in CODES:
        p = PAYOUTS[code]
        out.append(
            Field(p.group, 0, p.repeat, ((p.number, p.width), ("払戻金", PAY), ("人気順", POP)))
        )
        if code == "QUINELLA_PLACE":
            out.append(Field("予備", 0, 2, (("予備", 4), ("予備", PAY), ("予備", POP))))
    out.append(Field("レコード区切", 2))
    return tuple(out)


def hr_section(number: int = 2) -> wb.Section:
    rows: list[wb.Row] = []
    pos = 1
    for no, f in enumerate(layout(), start=1):
        if f.subs:
            rows.append(wb.group(no, f"<{f.name}>", pos, f.width, f.repeat, desc="払戻（架空）"))
            rel = 1
            for i, (name, length) in enumerate(f.subs):
                rows.append(wb.sub(wb.letter_code(i), name, rel, length, desc="値（架空）"))
                rel += length
            pos += f.width * f.repeat
            continue
        if no == 1:
            rows.append(
                wb.item(1, f.name, 1, f.length, key="●", initial="HR", desc=wb.id_desc("HR"))
            )
        else:
            repeat = f.repeat if f.repeat > 1 else None
            rows.append(wb.item(no, f.name, pos, f.length, repeat=repeat, desc="（架空）"))
        pos += f.length * f.repeat
    return wb.Section(number, "払戻（架空）", pos - 1, tuple(rows))


def write_hr_workbook(path: Path) -> Path:
    decoy = wb.simple_section(1, "XQ", "架空その他", [("架空項目", 6)])
    return wb.write_workbook(path, [decoy, hr_section(2)], [])


def amount(yen: int) -> str:
    return f"{yen:0{PAY}d}"


def paid(number: str, yen: int) -> tuple[str, str]:
    """A paid slot: the number item as printed and the payout."""
    return number, amount(yen)


@dataclass
class HR:
    """One made-up HR record; unused slots are blank, flags and refund items `0`."""

    year: str = "2024"
    mmdd: str = "0601"
    venue: str = "05"
    race: str = "11"
    kai: str = "03"
    nichi: str = "02"
    kubun: str = "2"
    created: str = "20240603"
    pays: Mapping[str, Sequence[tuple[str, str]]] = field(default_factory=dict)
    flags: Mapping[str, Sequence[str]] = field(default_factory=dict)  # FLAGS key -> pool codes
    refunded: Sequence[int] = ()
    refunded_brackets: Sequence[int] = ()
    refunded_same: Sequence[int] = ()  # 返還同枠: brackets whose same-bracket pair is refunded
    registered: str = "16"  # 登録頭数
    starters: str = "16"  # 出走頭数

    def record(self) -> bytes:
        flat = dict(
            zip(
                [name for name, _ in HEAD],
                ("HR", self.kubun, self.created, self.year, self.mmdd, self.venue, self.kai,
                 self.nichi, self.race, self.registered, self.starters),
                strict=True,
            )
        )  # fmt: skip
        for key, kind in FLAGS.items():
            for code in CODES:
                flat[f"{kind}フラグ{JV_POOL[code]}"] = (
                    "1" if code in self.flags.get(key, ()) else "0"
                )
        out: list[str] = []
        for f in layout()[:-1]:
            if f.subs:
                slots = list(self.pays.get(GROUP_POOL[f.name], ())) if f.name != "予備" else []
                assert len(slots) <= f.repeat, (f.name, slots)
                for r in range(f.repeat):
                    number, pay = slots[r] if r < len(slots) else ("", "")
                    pop = f"{r + 1:0{POP}d}" if r < len(slots) else ""
                    for (_, length), value in zip(f.subs, (number, pay, pop), strict=True):
                        out.append(fit(value, length))
            elif f.name == REFUNDED_HORSES:
                out.append(
                    "".join("1" if h in self.refunded else "0" for h in range(1, HORSE_SLOTS + 1))
                )
            elif f.name.startswith("返還枠番"):
                out.append(
                    "".join("1" if b in self.refunded_brackets else "0" for b in range(1, 9))
                )
            elif f.name.startswith("返還同枠"):
                out.append("".join("1" if b in self.refunded_same else "0" for b in range(1, 9)))
            elif f.name == "予備":
                out.append(" " * f.length)
            else:
                out.append(fit(flat[f.name], f.length))
        body = "".join(out).encode("cp932")
        assert len(body) == hr_section().length - 2
        return body + b"\r\n"


def fit(value: str, length: int) -> str:
    """A field as printed: `value` at the field's exact width, or blank."""
    if value and len(value) != length:
        raise ValueError(f"{value!r} is not {length} wide")
    return value or " " * length


# ------------------------------------------------------------------------------------------------
# Helpers


@pytest.fixture(scope="module")
def hr_layout(tmp_path_factory: pytest.TempPathFactory) -> spec.RecordSpec:
    path = write_hr_workbook(tmp_path_factory.mktemp("workbook") / wb.WORKBOOK_NAME)
    return spec.record_spec("HR", path)


def from_records(layout_: spec.RecordSpec, races: Sequence[HR]) -> pd.DataFrame:
    cols = records.decode(b"".join(r.record() for r in races), layout_)
    return dividends.dividends_from_records(cols)


Row = tuple[str, str, str, float]


def rows_of(frame: pd.DataFrame) -> list[Row]:
    """(race_id, pool, combination, dividend) per row, after checking the fixed columns."""
    assert list(frame.columns) == COLUMNS
    assert frame["jurisdiction"].tolist() == ["jra"] * len(frame)
    assert [x is False or x is np.False_ for x in frame["is_refund"].tolist()] == [True] * len(
        frame
    ), frame["is_refund"].tolist()
    return [
        (r, p, c, float(d))
        for r, p, c, d in zip(
            frame["race_id"], frame["pool"], frame["combination"], frame["dividend"], strict=True
        )
    ]


def by_race(rows: Sequence[Row]) -> list[Row]:
    """Rows stable-sorted by race_id: the in-race order is kept, whatever the race order."""
    return sorted(rows, key=lambda row: row[0])


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data dir with the made-up workbook and an empty export."""
    root = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_hr_workbook(root / "specs" / "jravan" / wb.WORKBOOK_NAME)
    (root / "raw" / SOURCE / "stored" / "RACE" / "HR").mkdir(parents=True)
    return root


def write_year(data: Path, year: int, races: Sequence[HR]) -> Path:
    path = data / "raw" / SOURCE / "stored" / "RACE" / "HR" / f"{year}.jvd"
    return wb.write_jvd(path, [r.record() for r in races])


def store_rows() -> list[Row]:
    return rows_of(tables.read_table(SOURCE, "dividends"))


Refund = tuple[str, str, str]  # (race_id, pool, combination)


def paid_and_refunds(frame: pd.DataFrame) -> tuple[list[Row], list[Refund]]:
    """The paid rows (is_refund false, in frame order) and the refund rows (is_refund true), after
    checking the fixed columns and that every refund row has a null dividend."""
    assert list(frame.columns) == COLUMNS
    assert frame["jurisdiction"].tolist() == ["jra"] * len(frame)
    flags = frame["is_refund"].tolist()
    assert all(isinstance(x, (bool, np.bool_)) for x in flags), flags[:10]
    refund = np.array(flags, dtype=bool)
    assert frame.loc[refund, "dividend"].isna().all()
    paid_rows = rows_of(frame.loc[~refund].reset_index(drop=True))
    refunds = list(
        zip(
            frame.loc[refund, "race_id"],
            frame.loc[refund, "pool"],
            frame.loc[refund, "combination"],
            strict=True,
        )
    )
    return paid_rows, refunds


HORSE_POOLS = {  # pool -> (legs, ordered), the horse-number pools
    "WIN": (1, False),
    "PLACE": (1, False),
    "QUINELLA": (2, False),
    "QUINELLA_PLACE": (2, False),
    "FORECAST": (2, True),
    "TRIO": (3, False),
    "TIERCE": (3, True),
}


def all_combinations(pool: str, runners: int) -> list[str]:
    """Every combination of `pool` over horses 1..runners, in the store's text."""
    legs, ordered = HORSE_POOLS[pool]
    make = itertools.permutations if ordered else itertools.combinations
    return [",".join(map(str, c)) for c in make(range(1, runners + 1), legs)]


def containing(pool: str, runners: int, horses: Sequence[int]) -> set[str]:
    """The combinations of `pool` over 1..runners holding any of `horses`."""
    wanted = {str(h) for h in horses}
    return {c for c in all_combinations(pool, runners) if wanted & set(c.split(","))}


def bracket_refunds(brackets: Sequence[int], same: Sequence[int]) -> set[str]:
    pairs = itertools.combinations_with_replacement(range(1, 9), 2)
    out = {f"{a},{b}" for a, b in pairs if a in brackets or b in brackets}
    return out | {f"{b},{b}" for b in same}


def expected_refunds(
    race_id: str,
    runners: int,
    horses: Sequence[int],
    *,
    pools: Sequence[str] = tuple(HORSE_POOLS),
    brackets: Sequence[int] = (),
    same: Sequence[int] = (),
) -> set[Refund]:
    out = {(race_id, p, c) for p in pools for c in containing(p, runners, horses)}
    return out | {(race_id, "BRACKET_QUINELLA", c) for c in bracket_refunds(brackets, same)}


# ------------------------------------------------------------------------------------------------
# dividends_from_records


def test_each_paid_combination_is_one_row_with_the_jra_pool_codes(
    hr_layout: spec.RecordSpec,
) -> None:
    a = HR(
        year="2024", mmdd="0601", venue="05", race="11",
        pays={
            "WIN": [paid("04", 350)],
            "PLACE": [paid("04", 140), paid("12", 310), paid("07", 160)],
            "BRACKET_QUINELLA": [paid("26", 1230)],
            "QUINELLA": [paid("0412", 2450)],
            "QUINELLA_PLACE": [paid("0412", 820), paid("0407", 450), paid("0712", 1310)],
            "FORECAST": [paid("0412", 4380)],
            "TRIO": [paid("040712", 6720)],
            "TIERCE": [paid("041207", 35890)],
        },
    )  # fmt: skip
    b = HR(
        year="2019", mmdd="1228", venue="06", race="09", kai="05", nichi="09", created="20191230",
        pays={
            "WIN": [paid("16", 12340)],
            "PLACE": [paid("16", 2870), paid("01", 190), paid("09", 650)],
            "BRACKET_QUINELLA": [paid("18", 5560)],
            "QUINELLA": [paid("0116", 18900)],
            "QUINELLA_PLACE": [paid("0116", 5230), paid("0916", 14320), paid("0109", 2110)],
            "FORECAST": [paid("1601", 61250)],
            "TRIO": [paid("010916", 152340)],
            "TIERCE": [paid("160109", 98765430)],
        },
    )  # fmt: skip
    ra, rb = "jra:2024-06-01:TOK:11", "jra:2019-12-28:NAK:09"
    expected = [
        (ra, "WIN", "4", 350.0),
        (ra, "PLACE", "4", 140.0),
        (ra, "PLACE", "12", 310.0),
        (ra, "PLACE", "7", 160.0),
        (ra, "BRACKET_QUINELLA", "2,6", 1230.0),
        (ra, "QUINELLA", "4,12", 2450.0),
        (ra, "QUINELLA_PLACE", "4,12", 820.0),
        (ra, "QUINELLA_PLACE", "4,7", 450.0),
        (ra, "QUINELLA_PLACE", "7,12", 1310.0),
        (ra, "FORECAST", "4,12", 4380.0),
        (ra, "TRIO", "4,7,12", 6720.0),
        (ra, "TIERCE", "4,12,7", 35890.0),
        (rb, "WIN", "16", 12340.0),
        (rb, "PLACE", "16", 2870.0),
        (rb, "PLACE", "1", 190.0),
        (rb, "PLACE", "9", 650.0),
        (rb, "BRACKET_QUINELLA", "1,8", 5560.0),
        (rb, "QUINELLA", "1,16", 18900.0),
        (rb, "QUINELLA_PLACE", "1,16", 5230.0),
        (rb, "QUINELLA_PLACE", "9,16", 14320.0),
        (rb, "QUINELLA_PLACE", "1,9", 2110.0),
        (rb, "FORECAST", "16,1", 61250.0),
        (rb, "TRIO", "1,9,16", 152340.0),
        (rb, "TIERCE", "16,1,9", 98765430.0),
    ]
    # Every JRA venue, each race paying another horse another amount.
    races = [a, b]
    for i, (number, code) in enumerate(VENUES.items()):
        races.append(
            HR(year="2010", mmdd="0815", venue=number, race=f"{i + 1:02d}", created="20100816",
               pays={"WIN": [paid(f"{i + 3:02d}", 100 + 70 * i)]})
        )  # fmt: skip
        expected.append((f"jra:2010-08-15:{code}:{i + 1:02d}", "WIN", str(i + 3), 100.0 + 70 * i))

    frame = from_records(hr_layout, races)
    got = rows_of(frame)
    assert by_race(got) == by_race(expected)
    assert {row[1] for row in got} == set(CODES)


ORDER_CASES = [  # (pool, number item as printed, combination)
    ("BRACKET_QUINELLA", "53", "3,5"),
    ("BRACKET_QUINELLA", "77", "7,7"),
    ("BRACKET_QUINELLA", "18", "1,8"),
    ("QUINELLA", "1203", "3,12"),
    ("QUINELLA", "0901", "1,9"),
    ("QUINELLA", "1018", "10,18"),
    ("QUINELLA_PLACE", "1602", "2,16"),
    ("QUINELLA_PLACE", "0510", "5,10"),
    ("FORECAST", "1203", "12,3"),
    ("FORECAST", "0102", "1,2"),
    ("FORECAST", "0910", "9,10"),
    ("FORECAST", "1009", "10,9"),
    ("TRIO", "120309", "3,9,12"),
    ("TRIO", "100201", "1,2,10"),
    ("TRIO", "011805", "1,5,18"),
    ("TIERCE", "120309", "12,3,9"),
    ("TIERCE", "100201", "10,2,1"),
    ("TIERCE", "011805", "1,18,5"),
    ("WIN", "09", "9"),
    ("PLACE", "10", "10"),
]


def test_ordered_pools_keep_finishing_order_and_the_others_sort(
    hr_layout: spec.RecordSpec,
) -> None:
    races, expected = [], []
    for i, (pool, printed, combination) in enumerate(ORDER_CASES):
        race = f"{i + 1:02d}"
        races.append(
            HR(mmdd="0915", venue="07", race=race, pays={pool: [paid(printed, 200 + 30 * i)]})
        )
        expected.append((f"jra:2024-09-15:CKY:{race}", pool, combination, 200.0 + 30 * i))
    assert by_race(rows_of(from_records(hr_layout, races))) == by_race(expected)


def test_dead_heat_winners_each_get_a_row(hr_layout: spec.RecordSpec) -> None:
    two = HR(
        mmdd="0602", venue="05", race="05",
        pays={
            "WIN": [paid("03", 230), paid("08", 410)],
            "PLACE": [paid("03", 110), paid("08", 150), paid("11", 320), paid("05", 290)],
            "QUINELLA": [paid("0308", 680)],
            "QUINELLA_PLACE": [
                paid("0308", 250), paid("0311", 900), paid("0811", 1120), paid("0305", 870),
                paid("0508", 1040),
            ],
            "FORECAST": [paid("0308", 1150), paid("0803", 1420)],
            "TRIO": [paid("030811", 2300), paid("030508", 2010)],
            "TIERCE": [
                paid("030811", 9870), paid("080311", 11230), paid("030805", 8640),
                paid("080305", 10110),
            ],
        },
    )  # fmt: skip
    three = HR(
        mmdd="0602", venue="05", race="06",
        pays={"WIN": [paid("02", 510), paid("14", 620), paid("07", 380)]},
    )  # fmt: skip
    r5, r6 = "jra:2024-06-02:TOK:05", "jra:2024-06-02:TOK:06"
    expected = [
        (r5, "WIN", "3", 230.0),
        (r5, "WIN", "8", 410.0),
        (r5, "PLACE", "3", 110.0),
        (r5, "PLACE", "8", 150.0),
        (r5, "PLACE", "11", 320.0),
        (r5, "PLACE", "5", 290.0),
        (r5, "QUINELLA", "3,8", 680.0),
        (r5, "QUINELLA_PLACE", "3,8", 250.0),
        (r5, "QUINELLA_PLACE", "3,11", 900.0),
        (r5, "QUINELLA_PLACE", "8,11", 1120.0),
        (r5, "QUINELLA_PLACE", "3,5", 870.0),
        (r5, "QUINELLA_PLACE", "5,8", 1040.0),
        (r5, "FORECAST", "3,8", 1150.0),
        (r5, "FORECAST", "8,3", 1420.0),
        (r5, "TRIO", "3,8,11", 2300.0),
        (r5, "TRIO", "3,5,8", 2010.0),
        (r5, "TIERCE", "3,8,11", 9870.0),
        (r5, "TIERCE", "8,3,11", 11230.0),
        (r5, "TIERCE", "3,8,5", 8640.0),
        (r5, "TIERCE", "8,3,5", 10110.0),
        (r6, "WIN", "2", 510.0),
        (r6, "WIN", "14", 620.0),
        (r6, "WIN", "7", 380.0),
    ]
    assert by_race(rows_of(from_records(hr_layout, [two, three]))) == by_race(expected)


def test_empty_slots_write_no_row(hr_layout: spec.RecordSpec) -> None:
    blank = ""
    # A year before Quinella, Exacta, Trio and Trifecta: those pools print zeros or nothing.
    unsold = HR(
        year="1990", mmdd="0506", venue="05", race="10", created="19900507",
        pays={
            "WIN": [paid("05", 420)],
            "PLACE": [paid("05", 160), paid("09", 220), paid("02", 180)],
            "BRACKET_QUINELLA": [paid("35", 990)],
            "QUINELLA": [("0000", blank)],
            "FORECAST": [("0000", blank)],
            "TRIO": [("000000", blank)],
        },
    )  # fmt: skip
    # A small field: Place pays two, its third slot prints zeros.
    small = HR(
        year="1990", mmdd="0506", venue="05", race="11", created="19900507",
        pays={"WIN": [paid("06", 250)], "PLACE": [paid("06", 130), paid("01", 170), ("00", blank)]},
    )  # fmt: skip
    # Each other empty form next to a paid slot.
    forms = HR(
        year="1990", mmdd="0506", venue="05", race="12", created="19900507",
        pays={
            "WIN": [paid("07", 560), ("00", amount(0)), ("08", blank)],
            "PLACE": [("03", amount(0)), paid("07", 190), ("  ", amount(150))],
            "QUINELLA": [("0700", amount(880))],
            "QUINELLA_PLACE": [paid("0307", 300), ("    ", amount(500)), ("0307", blank)],
            "FORECAST": [("0703", blank)],
            "TRIO": [("000000", amount(7000))],
            "TIERCE": [paid("070308", 12340)],
        },
    )  # fmt: skip
    # A race with no payout at all.
    nothing = HR(year="1990", mmdd="0506", venue="05", race="09", created="19900507")
    r10, r11, r12 = (f"jra:1990-05-06:TOK:{n}" for n in ("10", "11", "12"))
    expected = [
        (r10, "WIN", "5", 420.0),
        (r10, "PLACE", "5", 160.0),
        (r10, "PLACE", "9", 220.0),
        (r10, "PLACE", "2", 180.0),
        (r10, "BRACKET_QUINELLA", "3,5", 990.0),
        (r11, "WIN", "6", 250.0),
        (r11, "PLACE", "6", 130.0),
        (r11, "PLACE", "1", 170.0),
        (r12, "WIN", "7", 560.0),
        (r12, "PLACE", "7", 190.0),
        (r12, "QUINELLA_PLACE", "3,7", 300.0),
        (r12, "TIERCE", "7,3,8", 12340.0),
    ]
    got = rows_of(from_records(hr_layout, [unsold, small, forms, nothing]))
    assert by_race(got) == by_race(expected)

    # Only blank records: an empty frame with the declared columns.
    empty = from_records(hr_layout, [nothing])
    assert list(empty.columns) == COLUMNS
    assert len(empty) == 0


# ------------------------------------------------------------------------------------------------
# Refund rows (ticket #443)


def winners_race(
    race: str,
    registered: int,
    starters: int,
    refunded: Sequence[int],
    *,
    flagged: bool,
    mmdd: str = "0707",
    venue: str = "05",
) -> tuple[HR, list[Row]]:
    """A race whose first three unrefunded horses finish 1-2-3, with its expected paid rows."""
    w1, w2, w3 = [h for h in range(1, registered + 1) if h not in refunded][:3]
    n = lambda *hs: "".join(f"{h:02d}" for h in hs)  # noqa: E731
    asc = lambda *hs: ",".join(map(str, sorted(hs)))  # noqa: E731
    base = 100 * int(race)
    hr = HR(
        mmdd=mmdd, venue=venue, race=race, registered=f"{registered:02d}",
        starters=f"{starters:02d}", refunded=refunded,
        flags={"refund": CODES} if flagged else {},
        pays={
            "WIN": [paid(n(w1), base + 10)],
            "PLACE": [paid(n(w1), base + 20), paid(n(w2), base + 30), paid(n(w3), base + 40)],
            "QUINELLA": [paid(n(w2, w1), base + 50)],
            "QUINELLA_PLACE": [paid(n(w1, w2), base + 60), paid(n(w3, w1), base + 70),
                               paid(n(w2, w3), base + 80)],
            "FORECAST": [paid(n(w1, w2), base + 90)],
            "TRIO": [paid(n(w3, w1, w2), base + 110)],
            "TIERCE": [paid(n(w1, w2, w3), base + 120)],
        },
    )  # fmt: skip
    rid = f"jra:2024-{mmdd[:2]}-{mmdd[2:]}:{VENUES[venue]}:{race}"
    rows = [
        (rid, "WIN", str(w1), base + 10.0),
        (rid, "PLACE", str(w1), base + 20.0),
        (rid, "PLACE", str(w2), base + 30.0),
        (rid, "PLACE", str(w3), base + 40.0),
        (rid, "QUINELLA", asc(w1, w2), base + 50.0),
        (rid, "QUINELLA_PLACE", asc(w1, w2), base + 60.0),
        (rid, "QUINELLA_PLACE", asc(w1, w3), base + 70.0),
        (rid, "QUINELLA_PLACE", asc(w2, w3), base + 80.0),
        (rid, "FORECAST", f"{w1},{w2}", base + 90.0),
        (rid, "TRIO", asc(w1, w2, w3), base + 110.0),
        (rid, "TIERCE", f"{w1},{w2},{w3}", base + 120.0),
    ]
    return hr, rows


REFUND_CASES = [  # (race, 登録頭数, 出走頭数, refunded horses, refund flags set)
    ("01", 6, 5, (3,), True),
    ("02", 6, 4, (2, 5), False),
    ("03", 10, 9, (10,), True),
    ("04", 18, 16, (1, 18), True),
    ("05", 12, 11, (7,), False),
    ("06", 8, 8, (), True),  # refund flags but no refunded horse: no refund row
]


def test_refunded_horses_give_a_refund_row_for_every_combination_holding_one(
    hr_layout: spec.RecordSpec,
) -> None:
    races, want_paid, want_refunds = [], [], set()
    for race, registered, starters, refunded, flagged in REFUND_CASES:
        hr, rows = winners_race(race, registered, starters, refunded, flagged=flagged)
        races.append(hr)
        want_paid += rows
        want_refunds |= expected_refunds(rows[0][0], registered, refunded)
    frame = from_records(hr_layout, races)
    got_paid, got_refunds = paid_and_refunds(frame)

    # The paid rows are unchanged and keep their order; the refunds are exactly the enumeration.
    assert got_paid == want_paid
    assert len(got_refunds) == len(set(got_refunds))
    assert set(got_refunds) == want_refunds
    assert {(r, p, c) for r, p, c, _ in got_paid}.isdisjoint(got_refunds)

    # Race 01 by hand: 6 registered, horse 3 refunded.
    r01 = "jra:2024-07-07:TOK:01"
    mine = {}
    for r, p, c in got_refunds:
        if r == r01:
            mine.setdefault(p, set()).add(c)
    assert {p: len(cs) for p, cs in mine.items()} == {
        "WIN": 1, "PLACE": 1, "QUINELLA": 5, "QUINELLA_PLACE": 5, "FORECAST": 10, "TRIO": 10,
        "TIERCE": 60,
    }  # fmt: skip
    assert mine["WIN"] == mine["PLACE"] == {"3"}
    assert mine["QUINELLA"] == mine["QUINELLA_PLACE"] == {"1,3", "2,3", "3,4", "3,5", "3,6"}
    assert mine["FORECAST"] == {
        "3,1", "3,2", "3,4", "3,5", "3,6", "1,3", "2,3", "4,3", "5,3", "6,3",
    }  # fmt: skip
    # Race 04: 18 registered, 1 and 18 refunded, 16 starters: horse 17 is still enumerated.
    r04 = "jra:2024-07-07:TOK:04"
    assert (r04, "WIN", "18") in got_refunds and (r04, "TIERCE", "17,18,2") in got_refunds
    assert (r04, "TRIO", "2,3,17") not in got_refunds

    # Per race the pools stay in POOLS order, refund rows included.
    position = {code: i for i, code in enumerate(CODES)}
    for race_id, rows in frame.groupby("race_id", sort=False):
        order = [position[p] for p in rows["pool"]]
        assert order == sorted(order), race_id


def test_dropped_pools_and_other_jurisdictions_write_no_refund_row(
    hr_layout: spec.RecordSpec,
) -> None:
    dropped = HR(
        mmdd="0708", venue="08", race="03", registered="08", starters="07", refunded=(4,),
        refunded_brackets=(2,),
        flags={"refund": CODES, "not_established": ("TRIO", "BRACKET_QUINELLA"),
               "special_payout": ("FORECAST",)},
        pays={"WIN": [paid("01", 450)], "QUINELLA": [paid("0106", 1230)],
              "FORECAST": [("0000", amount(70))], "TRIO": [("000000", amount(70))]},
    )  # fmt: skip
    nar = HR(mmdd="0708", venue="30", race="04", registered="08", refunded=(2,),
             flags={"refund": CODES}, pays={"WIN": [paid("01", 300)]})  # fmt: skip
    rid = "jra:2024-07-08:KYO:03"
    got_paid, got_refunds = paid_and_refunds(from_records(hr_layout, [dropped, nar]))
    assert got_paid == [(rid, "WIN", "1", 450.0), (rid, "QUINELLA", "1,6", 1230.0)]
    assert set(got_refunds) == expected_refunds(
        rid, 8, (4,), pools=("WIN", "PLACE", "QUINELLA", "QUINELLA_PLACE", "TIERCE")
    )
    assert len(got_refunds) == len(set(got_refunds))

    # Only the NAR record: no row at all.
    assert len(from_records(hr_layout, [nar])) == 0


def test_refunded_brackets_give_bracket_quinella_refund_rows(hr_layout: spec.RecordSpec) -> None:
    a = HR(mmdd="0709", venue="06", race="10", registered="16", refunded=(3,),
           refunded_brackets=(2,), refunded_same=(5,),
           pays={"WIN": [paid("09", 520)], "BRACKET_QUINELLA": [paid("47", 1880)]})  # fmt: skip
    b = HR(mmdd="0709", venue="06", race="11", registered="14", refunded=(11,),
           refunded_same=(6,), pays={"BRACKET_QUINELLA": [paid("13", 940)]})  # fmt: skip
    ra, rb = "jra:2024-07-09:NAK:10", "jra:2024-07-09:NAK:11"
    got_paid, got_refunds = paid_and_refunds(from_records(hr_layout, [a, b]))
    assert got_paid == [
        (ra, "WIN", "9", 520.0),
        (ra, "BRACKET_QUINELLA", "4,7", 1880.0),
        (rb, "BRACKET_QUINELLA", "1,3", 940.0),
    ]
    brackets = {(r, c) for r, p, c in got_refunds if p == "BRACKET_QUINELLA"}
    assert brackets == {
        (ra, c) for c in ("1,2", "2,2", "2,3", "2,4", "2,5", "2,6", "2,7", "2,8", "5,5")
    } | {(rb, "6,6")}
    assert set(got_refunds) == expected_refunds(
        ra, 16, (3,), brackets=(2,), same=(5,)
    ) | expected_refunds(rb, 14, (11,), same=(6,))


# ------------------------------------------------------------------------------------------------
# The refund rows reach pool_scan (ticket #443)

SCAN_RUNNERS, SCAN_REFUNDED = 6, 3
SCAN_EDGES = (5.0, 20.0)


def scan_board(race_ids: Sequence[str], pool: str) -> pd.DataFrame:
    """A final board of `pool` for each race: the pool row and every combination of horses
    1..SCAN_RUNNERS priced, the refunded horse's too (it was withdrawn after the final board)."""
    rows = []
    for race_id in race_ids:
        rows.append((race_id, pool, ps.POOL_ROW, np.nan))
        for i, combination in enumerate(all_combinations(pool, SCAN_RUNNERS)):
            rows.append((race_id, pool, combination, 1.5 + 0.75 * i))
    return pd.DataFrame(rows, columns=["race_id", "pool", "combination", "odds"])


@pytest.mark.parametrize("pool", ps.POOLS)
def test_a_refunded_jravan_horse_is_refunded_in_the_pool_scan(
    hr_layout: spec.RecordSpec, pool: str
) -> None:
    hr, rows = winners_race("07", SCAN_RUNNERS, SCAN_RUNNERS - 1, (SCAN_REFUNDED,),
                            flagged=True, mmdd="0713", venue="09")  # fmt: skip
    clean, clean_rows = winners_race("08", SCAN_RUNNERS, SCAN_RUNNERS, (), flagged=False,
                                     mmdd="0713", venue="09")  # fmt: skip
    hit, miss = rows[0][0], clean_rows[0][0]
    paid_frame = from_records(hr_layout, [hr, clean])

    out = ps.combination_returns(scan_board([hit, miss], pool), paid_frame, pool=pool)
    everything = set(all_combinations(pool, SCAN_RUNNERS))
    holding = containing(pool, SCAN_RUNNERS, (SCAN_REFUNDED,))
    assert holding and holding < everything
    for race_id, refunded in ((hit, holding), (miss, set())):
        mine = out[out["race_id"] == race_id]
        assert set(mine["combination"]) == everything, race_id
        assert set(mine.loc[mine["refunded"].astype(bool), "combination"]) == refunded, race_id
        winners = {c for r, p, c, _ in (rows if race_id == hit else clean_rows) if p == pool}
        assert set(mine.loc[mine["won"].astype(bool), "combination"]) == winners, race_id

    rr = ps.race_returns(out, payout_rate=0.8, band_edges=SCAN_EDGES)
    sums = rr.groupby("race_id")[["n_staked", "n_refunded", "ret_sum"]].sum()
    assert int(sums.loc[hit, "n_refunded"]) == len(holding)
    assert int(sums.loc[hit, "n_staked"]) == len(everything) - len(holding)
    assert int(sums.loc[miss, "n_refunded"]) == 0
    assert int(sums.loc[miss, "n_staked"]) == len(everything)
    for race_id, race_rows in ((hit, rows), (miss, clean_rows)):
        want = sum(d for _, p, _, d in race_rows if p == pool) / 100
        assert sums.loc[race_id, "ret_sum"] == pytest.approx(want), race_id


# ------------------------------------------------------------------------------------------------
# build_dividends


def build_races() -> dict[int, list[HR]]:
    """Two year files, the races out of race_id order, one NAR race."""
    return {
        2024: [
            HR(year="2024", mmdd="0602", venue="05", race="11", created="20240604",
               pays={"WIN": [paid("04", 350)], "PLACE": [paid("04", 140), paid("12", 310)],
                     "TIERCE": [paid("041207", 35890)]}),
            HR(year="2024", mmdd="0602", venue="08", race="02", created="20240604",
               pays={"WIN": [paid("12", 2210)], "QUINELLA_PLACE": [paid("0612", 990)]}),
            HR(year="2024", mmdd="0602", venue="30", race="05", created="20240604",
               pays={"WIN": [paid("03", 500)]}),
            HR(year="2024", mmdd="0601", venue="05", race="01", created="20240603",
               pays={"WIN": [paid("01", 180)], "TRIO": [paid("010203", 1500)]}),
        ],
        2023: [
            HR(year="2023", mmdd="1228", venue="06", race="11", created="20231229",
               pays={"WIN": [paid("05", 670)], "FORECAST": [paid("0905", 4530)]}),
        ],
    }  # fmt: skip


ROWS_2023 = [
    ("jra:2023-12-28:NAK:11", "WIN", "5", 670.0),
    ("jra:2023-12-28:NAK:11", "FORECAST", "9,5", 4530.0),
]
ROWS_2024 = [
    ("jra:2024-06-01:TOK:01", "WIN", "1", 180.0),
    ("jra:2024-06-01:TOK:01", "TRIO", "1,2,3", 1500.0),
    ("jra:2024-06-02:KYO:02", "WIN", "12", 2210.0),
    ("jra:2024-06-02:KYO:02", "QUINELLA_PLACE", "6,12", 990.0),
    ("jra:2024-06-02:TOK:11", "WIN", "4", 350.0),
    ("jra:2024-06-02:TOK:11", "PLACE", "4", 140.0),
    ("jra:2024-06-02:TOK:11", "PLACE", "12", 310.0),
    ("jra:2024-06-02:TOK:11", "TIERCE", "4,12,7", 35890.0),
]


def test_build_writes_dividends_readable_through_the_store(data: Path, tmp_path: Path) -> None:
    for year, races in build_races().items():
        write_year(data, year, races)

    report = dividends.build_dividends()
    assert isinstance(report, records.BuildReport)
    assert report.name == "dividends"
    path = tables.table_path(SOURCE, "dividends")
    assert path == data.resolve() / "processed" / SOURCE / "dividends.parquet"
    assert path.is_file()
    declared = schemas.TABLES["dividends"].columns
    assert pq.read_schema(path) == pa.schema(
        [(c, tables.ARROW_TYPES[k]) for c, k in declared.items()]
    )
    # Every JRA payout, sorted by race_id with each race's own order kept; no NAR row.
    assert store_rows() == ROWS_2023 + ROWS_2024
    assert report.counts["rows"] == len(ROWS_2023) + len(ROWS_2024)

    # One year only.
    dividends.build_dividends(years=[2023])
    assert store_rows() == ROWS_2023

    # Another export and another output folder; the store's file is left alone.
    other = tmp_path / "elsewhere" / "jravan"
    shutil.copytree(data / "raw" / SOURCE, other)
    out = tmp_path / "out"
    report = dividends.build_dividends(years=[2024], raw=other, out=out)
    assert report.counts["rows"] == len(ROWS_2024)
    assert rows_of(pq.read_table(out / "dividends.parquet").to_pandas()) == ROWS_2024
    assert store_rows() == ROWS_2023


def write_races(rows: Sequence[dict]) -> None:
    """A synthetic jravan races table: the declared columns, only the keys and post time set."""
    declared = schemas.TABLES["races"].columns
    columns = {c: [row.get(c) for row in rows] for c in declared}
    table = pa.table(
        {c: pa.array(v, type=tables.ARROW_TYPES[declared[c]]) for c, v in columns.items()}
    )
    path = tables.table_path(SOURCE, "races")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def race_row(race_id: str, post: str | None) -> dict:
    _, day, venue, race_no = race_id.split(":")
    return {
        "jurisdiction": "jra",
        "race_id": race_id,
        "meeting_id": race_id.rsplit(":", 1)[0],
        "race_date": date.fromisoformat(day),
        "venue": venue,
        "race_no": int(race_no),
        "post_time_local": post,
    }


def test_dividends_enter_the_views_at_post_plus_30_through_jravan_races(data: Path) -> None:
    a, b, c, d = (
        "jra:2024-06-01:TOK:11", "jra:2024-06-01:KYO:01", "jra:2024-06-02:TOK:05",
        "jra:2024-06-01:HSN:03",
    )  # fmt: skip
    write_year(
        data,
        2024,
        [
            HR(mmdd="0601", venue="05", race="11",
               pays={"WIN": [paid("04", 350)], "QUINELLA": [paid("0412", 2450)]}),
            HR(mmdd="0601", venue="08", race="01", pays={"WIN": [paid("09", 1720)]}),
            HR(mmdd="0602", venue="05", race="05", pays={"WIN": [paid("02", 260)]}),
            HR(mmdd="0601", venue="09", race="03", pays={"WIN": [paid("06", 440)]}),
        ],
    )  # fmt: skip
    dividends.build_dividends()
    # a posts 15:40 JST (06:40 UTC), b 9:50 (00:50 UTC); c has no post time, d no races row.
    write_races([race_row(a, "15:40"), race_row(b, "9:50"), race_row(c, None)])

    rules = load_availability("japan")
    con = tables.connect(SOURCE)
    rows_a = {(a, "WIN", "4", 350.0), (a, "QUINELLA", "4,12", 2450.0)}
    rows_b = {(b, "WIN", "9", 1720.0)}
    a_open = datetime(2024, 6, 1, 7, 10, tzinfo=UTC)
    b_open = datetime(2024, 6, 1, 1, 20, tzinfo=UTC)
    probes = {
        b_open - US: set(),
        b_open: rows_b,
        a_open - US: rows_b,
        a_open: rows_a | rows_b,
        datetime(2024, 6, 30, tzinfo=UTC): rows_a | rows_b,
    }
    for at, expected in probes.items():
        view = read_asof(con, "dividends", at, rules=rules)
        got = {
            (r, p, cb, float(dv))
            for r, p, cb, dv in zip(view["race_id"], view["pool"], view["combination"],
                                    view["dividend"], strict=True)
        }  # fmt: skip
        assert got == expected, at

    # read_label returns the table whole, every race, as on the jra store.
    label = read_label(con, "dividends", rules=rules)
    whole = store_rows()
    assert len(label) == len(whole) == 5
    assert sorted(rows_of(label[COLUMNS])) == sorted(whole)
    assert {row[0] for row in whole} == {a, b, c, d}


def test_flagged_pools_write_no_row_and_are_counted(data: Path) -> None:
    write_year(
        data,
        2023,
        [
            # Horse 5 scratched after sales: Win, Place and Quinella refund it, the winners pay.
            HR(year="2023", mmdd="0415", venue="09", race="11", created="20230417",
               flags={"refund": ("WIN", "PLACE", "QUINELLA")}, refunded=(5,),
               pays={"WIN": [paid("10", 680)],
                     "PLACE": [paid("10", 230), paid("03", 150), paid("14", 410)],
                     "QUINELLA": [paid("0310", 1960)]}),
            # Special payouts on Trio and Exacta, Trifecta not established.
            HR(year="2023", mmdd="0415", venue="09", race="12", created="20230417",
               flags={"special_payout": ("TRIO", "FORECAST"), "not_established": ("TIERCE",)},
               pays={"WIN": [paid("01", 150)], "TRIO": [("000000", amount(70))],
                     "FORECAST": [("0102", amount(70))], "TIERCE": [("000000", amount(100))]}),
        ],
    )  # fmt: skip
    write_year(
        data,
        2024,
        [
            HR(year="2024", mmdd="1124", venue="05", race="12", created="20241126",
               flags={"not_established": ("PLACE",), "refund": CODES}, refunded=(2, 14),
               refunded_brackets=(1,),
               pays={"WIN": [paid("07", 920)], "PLACE": [("00", amount(100))],
                     "BRACKET_QUINELLA": [paid("47", 3380)], "QUINELLA": [paid("0708", 4410)],
                     "QUINELLA_PLACE": [paid("0708", 1500)], "FORECAST": [paid("0708", 8800)],
                     "TRIO": [paid("070811", 15220)], "TIERCE": [paid("070811", 66660)]}),
            HR(year="2024", mmdd="1124", venue="05", race="01", created="20241126",
               pays={"WIN": [paid("02", 310)]}),
        ],
    )  # fmt: skip
    h11, h12 = "jra:2023-04-15:HSN:11", "jra:2023-04-15:HSN:12"
    t01, t12 = "jra:2024-11-24:TOK:01", "jra:2024-11-24:TOK:12"
    expected = [
        (h11, "WIN", "10", 680.0),
        (h11, "PLACE", "10", 230.0),
        (h11, "PLACE", "3", 150.0),
        (h11, "PLACE", "14", 410.0),
        (h11, "QUINELLA", "3,10", 1960.0),
        (h12, "WIN", "1", 150.0),
        (t01, "WIN", "2", 310.0),
        (t12, "WIN", "7", 920.0),
        (t12, "BRACKET_QUINELLA", "4,7", 3380.0),
        (t12, "QUINELLA", "7,8", 4410.0),
        (t12, "QUINELLA_PLACE", "7,8", 1500.0),
        (t12, "FORECAST", "7,8", 8800.0),
        (t12, "TRIO", "7,8,11", 15220.0),
        (t12, "TIERCE", "7,8,11", 66660.0),
    ]
    want_years = {
        2023: {"not_established": 1, "special_payout": 2, "refund": 3, "refunded_horses": 1},
        2024: {"not_established": 1, "special_payout": 0, "refund": 8, "refunded_horses": 2},
    }
    want_total = {k: sum(y[k] for y in want_years.values()) for k in want_years[2023]}

    # The refunded horses' combinations are refund rows in every pool not dropped (#443).
    refunds = expected_refunds(h11, 16, (5,)) | expected_refunds(
        t12, 16, (2, 14), pools=[p for p in HORSE_POOLS if p != "PLACE"], brackets=(1,)
    )

    def stored() -> tuple[list[Row], set[Refund]]:
        got_paid, got_refunds = paid_and_refunds(tables.read_table(SOURCE, "dividends"))
        assert len(got_refunds) == len(set(got_refunds))
        return got_paid, set(got_refunds)

    report = dividends.build_dividends()
    assert stored() == (expected, refunds)
    for year, counts in want_years.items():
        got = {k: report.by_year.get(year, {}).get(k, 0) for k in counts}
        assert got == counts, year
    assert {k: report.counts.get(k, 0) for k in want_total} == want_total
    assert report.counts["rows"] == len(expected) + len(refunds)

    # The command builds the same table and writes the report, counts only.
    result = CliRunner().invoke(app, ["japan", "jravan", "dividends"])
    assert result.exit_code == 0, result.output
    assert stored() == (expected, refunds)
    written = paths.reports_dir() / "jravan-dividends.json"
    assert written.is_file()
    parsed = json.loads(written.read_text(encoding="utf-8"))
    assert parsed["name"] == "dividends"
    for year, counts in want_years.items():
        got = {k: parsed["by_year"].get(str(year), {}).get(k, 0) for k in counts}
        assert got == counts, year
    assert {k: parsed["counts"].get(k, 0) for k in want_total} == want_total
    assert parsed["counts"]["rows"] == len(expected) + len(refunds)


def test_the_latest_version_of_a_payout_is_kept(data: Path) -> None:
    def kyo(race: str, kubun: str, created: str, pays: dict) -> HR:
        return HR(mmdd="0608", venue="08", race=race, kubun=kubun, created=created, pays=pays)

    write_year(
        data,
        2024,
        [
            kyo("10", "2", "20240610", {"WIN": [paid("06", 480)],
                                        "PLACE": [paid("06", 170), paid("11", 260),
                                                  paid("02", 200)]}),
            kyo("11", "1", "20240608", {"WIN": [paid("13", 990)]}),
            kyo("10", "1", "20240608", {"WIN": [paid("06", 470)],
                                        "PLACE": [paid("06", 170), paid("11", 250)],
                                        "QUINELLA": [paid("0611", 1990)]}),
            kyo("12", "2", "20240610", {"WIN": [paid("01", 220)]}),
            kyo("11", "0", "20240611", {}),
            # Same day and race number at another venue: another race.
            HR(mmdd="0608", venue="05", race="10", created="20240608",
               pays={"WIN": [paid("09", 330)]}),
        ],
    )  # fmt: skip
    dividends.build_dividends()
    assert store_rows() == [
        ("jra:2024-06-08:KYO:10", "WIN", "6", 480.0),
        ("jra:2024-06-08:KYO:10", "PLACE", "6", 170.0),
        ("jra:2024-06-08:KYO:10", "PLACE", "11", 260.0),
        ("jra:2024-06-08:KYO:10", "PLACE", "2", 200.0),
        ("jra:2024-06-08:KYO:12", "WIN", "1", 220.0),
        ("jra:2024-06-08:TOK:10", "WIN", "9", 330.0),
    ]


def test_two_builds_write_identical_bytes(data: Path) -> None:
    for year, races in build_races().items():
        write_year(data, year, races)
    refunding = HR(year="2010", mmdd="0105", venue="06", race="01", created="20100106",
                   registered="09", refunded=(4,), refunded_brackets=(3,),
                   pays={"WIN": [paid("08", 1110)]})  # fmt: skip
    write_year(data, 2010, [refunding])
    first_report = dividends.build_dividends()
    path = tables.table_path(SOURCE, "dividends")
    first = path.read_bytes()
    assert tables.read_table(SOURCE, "dividends")["is_refund"].astype(bool).any()  # #443's rows

    # The same inputs rewritten (new mtimes): the same bytes and the same report.
    for year, races in build_races().items():
        write_year(data, year, races)
    second_report = dividends.build_dividends()
    assert path.read_bytes() == first
    assert second_report.to_json() == first_report.to_json()
    assert sorted(p.name for p in path.parent.iterdir()) == ["dividends.parquet"]


# ------------------------------------------------------------------------------------------------
# #908: a row group per race day of the race_id order, and `read_dividends`


def day_of_race(race_id: str) -> date:
    return date.fromisoformat(race_id.split(":")[1])


def spread_races() -> dict[int, list[HR]]:
    """`build_races` and more races: two venues on 2023-12-28, a day before 2024-06-01 and one
    after 2024-06-02 with two venues, written out of race_id order."""
    races = build_races()
    races[2023].insert(0, HR(year="2023", mmdd="1228", venue="09", race="01", created="20231229",
                             pays={"WIN": [paid("02", 450)]}))  # fmt: skip
    races[2024] += [
        HR(year="2024", mmdd="0608", venue="09", race="03", created="20240610",
           pays={"WIN": [paid("07", 830)], "PLACE": [paid("07", 250), paid("01", 180)]}),
        HR(year="2024", mmdd="0526", venue="05", race="12", created="20240528",
           pays={"WIN": [paid("03", 290)]}),
        HR(year="2024", mmdd="0608", venue="01", race="10", created="20240610",
           pays={"WIN": [paid("11", 1420)]}),
    ]  # fmt: skip
    return races


SPREAD_ROWS = by_race(
    [
        ("jra:2023-12-28:HSN:01", "WIN", "2", 450.0),
        *ROWS_2023,
        ("jra:2024-05-26:TOK:12", "WIN", "3", 290.0),
        *ROWS_2024,
        ("jra:2024-06-08:HSN:03", "WIN", "7", 830.0),
        ("jra:2024-06-08:HSN:03", "PLACE", "7", 250.0),
        ("jra:2024-06-08:HSN:03", "PLACE", "1", 180.0),
        ("jra:2024-06-08:SAP:10", "WIN", "11", 1420.0),
    ]
)


def race_id_groups(path: Path) -> list[tuple[str, str, int]]:
    """Each row group's race_id statistics (min, max) and its row count; the statistics must be
    recorded, with no null."""
    meta = pq.read_metadata(path)
    at = meta.schema.names.index("race_id")
    out = []
    for g in range(meta.num_row_groups):
        stats = meta.row_group(g).column(at).statistics
        assert stats is not None and stats.has_min_max, f"row group {g} has no race_id min/max"
        assert stats.has_null_count and stats.null_count == 0, f"row group {g}: race_id nulls"
        out.append((stats.min, stats.max, meta.row_group(g).num_rows))
    return out


def test_written_a_row_group_per_race_day_of_its_race_ids(data: Path) -> None:
    """HR (#908): `build_dividends` writes one row group per race day, in race_id order: each
    group's race_id statistics fall within one race day, the groups' days strictly ascend (a day
    is never split across groups nor shares one), and the rows, their order and the bytes are
    unchanged by the grouping and stable across builds."""
    for year, races in spread_races().items():
        write_year(data, year, races)

    dividends.build_dividends()
    path = tables.table_path(SOURCE, "dividends")
    assert store_rows() == SPREAD_ROWS

    groups = race_id_groups(path)
    days = [(day_of_race(lo), day_of_race(hi)) for lo, hi, _ in groups]
    split = [(lo, hi) for lo, hi in days if lo != hi]
    assert not split, f"row groups holding more than one race day: {split}"
    per_day = Counter(day_of_race(race_id) for race_id, *_ in SPREAD_ROWS)
    # 2023-12-28 (two venues), 2024-05-26, 06-01, 06-02 and 06-08: days in one week, in a
    # month and across years.
    assert sorted(per_day) == [
        date(2023, 12, 28), date(2024, 5, 26), date(2024, 6, 1), date(2024, 6, 2),
        date(2024, 6, 8),
    ]  # fmt: skip
    assert [lo for lo, _ in days] == sorted(per_day), "not one row group per race day, ascending"
    assert [n for _, _, n in groups] == [per_day[d] for d, _ in days]
    for (_, hi, _), (lo, _, _) in zip(groups, groups[1:], strict=False):
        assert hi < lo, "the groups do not follow race_id order"
    file = pq.ParquetFile(path)
    for g, (day, _) in enumerate(days):
        ids = file.read_row_group(g, columns=["race_id"]).column("race_id").to_pylist()
        assert {day_of_race(r) for r in ids} == {day}, g

    # Rebuilt from the same inputs (rewritten, new mtimes): the same bytes.
    first = path.read_bytes()
    for year, races in spread_races().items():
        write_year(data, year, races)
    dividends.build_dividends()
    assert path.read_bytes() == first
    assert sorted(p.name for p in path.parent.iterdir()) == ["dividends.parquet"]


# `read_dividends(race_dates, *, columns) -> pyarrow.Table` (#908, D14): the rows of
# `processed/jravan/dividends.parquet` whose race day (the race_id's date) is one of `race_dates`
# and a development day (`core.eval.holdout.is_holdout_day`, looked up at call time), holding
# exactly `columns` in the order asked, in the file's row order. Its predicate is the race_id
# ranges of those development days, so on a file written a row group per race day it reads no
# byte of a holdout day's group, nor of a day it was not asked for. The file is opened with
# `pyarrow.memory_map` or `pyarrow.OSFile` (looked up on `pyarrow` at call time) and every byte
# comes through that handle by byte range, as the store's development readers do (the spy is
# `test_store_holdout_boundary`'s, refusing every read over a holdout day's group). A file still
# holding groups that mix days (not yet rebuilt) reads the same rows: test_prices' fixtures.

DIVIDEND_SCHEMA = pa.schema(
    [(c, tables.ARROW_TYPES[k]) for c, k in schemas.TABLES["dividends"].columns.items()]
)


def read_rows(span: Sequence[tuple[date, bool, int]]) -> list[dict]:
    """Store-shaped dividends rows of `span` (day, holdout, races), in store order (race_id, the
    race's own order kept): per race every pool's paid rows and some refund rows, the values set
    by the day, the race, the pool and the slot."""
    rows = []
    for k, (day, _, races) in enumerate(span):
        for r in range(1, races + 1):
            race_id = f"jra:{day.isoformat()}:{hb.VENUES[r - 1]}:{r:02d}"
            for p, pool in enumerate(CODES):
                for s in range(2 + (k + r + p) % 3):
                    refund = (k + 2 * p + s) % 7 == 0
                    legs = 1 if p < 2 else 2 if p < 6 else 3
                    combination = ",".join(str(1 + (s + 3 * i + k) % 16) for i in range(legs))
                    rows.append({
                        "jurisdiction": "jra", "race_id": race_id, "pool": pool,
                        "combination": combination,
                        "dividend": None if refund else float(100 + 37 * k + 11 * r + 3 * p + s),
                        "is_refund": refund,
                    })  # fmt: skip
    return sorted(rows, key=lambda row: row["race_id"])  # stable


def race_id_layout(data: bytes) -> hb.Layout:
    """`hb.file_layout` with each row group's days taken from its race_ids (no race_date)."""
    file = pq.ParquetFile(io.BytesIO(data))
    meta = file.metadata
    chunks, extents, days = [], [], []
    for g in range(meta.num_row_groups):
        group = meta.row_group(g)
        mine = {}
        for c in range(group.num_columns):
            chunk = group.column(c)
            first = chunk.data_page_offset
            if chunk.has_dictionary_page and chunk.dictionary_page_offset is not None:
                first = min(first, chunk.dictionary_page_offset)
            mine[chunk.path_in_schema] = (first, first + chunk.total_compressed_size)
        chunks.append(mine)
        extents.append((min(lo for lo, _ in mine.values()), max(hi for _, hi in mine.values())))
        ids = file.read_row_group(g, columns=["race_id"]).column("race_id").to_pylist()
        days.append(frozenset(day_of_race(r) for r in ids))
    return hb.Layout(tuple(chunks), tuple(extents), tuple(days), hb.footer_reads(data))


def write_read_store(root: Path, span: Sequence[tuple[date, bool, int]]) -> hb.Store:
    """`span`'s dividends as `processed/jravan/dividends.parquet`, one row group per race day,
    uncompressed and without dictionaries: every group under pyarrow's pre-buffer hole (a
    coalesced read across a holdout group between development groups would reach it), the file
    well over pyarrow's footer read."""
    rows = read_rows(span)
    path = root / "processed" / SOURCE / "dividends.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=DIVIDEND_SCHEMA)
    days = [day for day, _, _ in span]
    of_day = [day_of_race(r) for r in table.column("race_id").to_pylist()]
    with pq.ParquetWriter(path, DIVIDEND_SCHEMA, compression="none", use_dictionary=False) as w:
        for day in days:
            part = table.filter(pa.array([d == day for d in of_day]))
            w.write_table(part, row_group_size=part.num_rows)
    data = path.read_bytes()
    layout = race_id_layout(data)
    assert [sorted(d) for d in layout.days] == [[day] for day in days]
    assert max(hi - lo for lo, hi in layout.extents) < hb.COALESCE_HOLE, "every group is small"
    assert len(data) > 2 * hb.FOOTER_READ, "the file is well over pyarrow's footer read"
    held = frozenset(day for day, holdout, _ in span if holdout)
    first_footer = min(lo for lo, _ in layout.footer)
    clear = [g for g, (_, hi) in enumerate(layout.extents) if hi <= first_footer]
    assert any(layout.days[g] & held for g in clear), "no holdout group before the footer read"
    assert any(not layout.days[g] & held for g in clear), "no development group before it"
    return hb.Store(root, tuple(rows), held, tuple(days), layout, source=SOURCE, table="dividends")


@pytest.fixture(scope="module")
def read_stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, hb.Store]:
    spans = {"stand-in": hb.STAND_IN_SPAN, "committed": hb.committed_span()}
    return {
        rule: write_read_store(tmp_path_factory.mktemp(f"div-{rule}").resolve(), span)
        for rule, span in spans.items()
    }


ALL_COLUMNS = ("jurisdiction", "race_id", "pool", "combination", "dividend", "is_refund")
DIVIDEND_READS = {  # id -> (rule, race_dates, columns)
    "every-day-of-the-span": (
        "stand-in", [day for day, _, _ in hb.STAND_IN_SPAN], ALL_COLUMNS,
    ),
    "development-days-between-holdout-days-no-race-id": (
        "stand-in", [hb.day_at(2), hb.day_at(8), hb.day_at(20)], ("pool", "dividend"),
    ),
    "one-development-day-between-holdout-days": (
        "stand-in", [hb.day_at(8)], ("race_id", "combination"),
    ),
    "holdout-and-development-days-unsorted-repeated-and-off-the-file": (
        "stand-in",
        [hb.day_at(31), hb.day_at(23), hb.day_at(5), hb.day_at(31), date(2024, 1, 1),
         hb.day_at(0), hb.day_at(39)],
        ("combination", "race_id", "is_refund"),
    ),
    "holdout-days-only": ("stand-in", [hb.day_at(3), hb.day_at(21)], ("race_id", "dividend")),
    "committed-rule-every-day": (
        "committed", list(hb.COMMITTED_DAYS), ("race_id", "pool", "dividend"),
    ),
    "committed-rule-from-the-holdout-start": (
        "committed", [d for d in hb.COMMITTED_DAYS if d >= hb.COMMITTED_START], ("race_id",),
    ),
}  # fmt: skip


@pytest.mark.parametrize("read_id", list(DIVIDEND_READS))
def test_read_dividends_touches_no_holdout_row_group(
    read_stores: dict[str, hb.Store], monkeypatch: pytest.MonkeyPatch, read_id: str
) -> None:
    """D14 (#908): `read_dividends(race_dates, columns=...)` returns the development days' rows
    of the days asked, the columns asked in their order and the rows in file order, and reads no
    byte of a holdout day's row group, nor of a group of a day it was not asked for."""
    rule, race_dates, columns = DIVIDEND_READS[read_id]
    store = read_stores[rule]
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(store.root))
    asked = None
    if rule == "stand-in":
        asked = hb.stand_in(monkeypatch, store.held)
        # also where the module may hold the rule by name (it is looked up at call time)
        monkeypatch.setattr(
            dividends, "is_holdout_day", holdout_module.is_holdout_day, raising=False
        )
    spy = hb.ByteSpy(monkeypatch, store)

    error, got = None, None
    try:
        got = dividends.read_dividends(list(race_dates), columns=list(columns))
    except Exception as exc:  # judged below: a refused holdout read first
        error = exc

    wanted = set(race_dates) - store.held
    kept = [r for r in store.rows if day_of_race(r["race_id"]) in wanted]
    if kept:
        spy.assert_boundary(error, columns, Counter(day_of_race(r["race_id"]) for r in kept))
    else:
        assert not spy.refused, f"the read reached holdout row groups: {spy.refused}"
        if error is not None:
            raise error
    assert isinstance(got, pa.Table)
    assert got.column_names == list(columns)
    cells = [got.column(c).to_pylist() for c in columns]
    assert [tuple(row) for row in zip(*cells, strict=True)] == [
        tuple(r[c] for c in columns) for r in kept
    ]
    # No group of a day it was not asked for (holdout or not) was read either.
    layout = store.layout
    reads = [r for f in spy.copies for r in f.reads if r[1] > r[0] and r not in layout.footer]
    opened = {
        g for g, (lo, hi) in enumerate(layout.extents) if any(a < hi and b > lo for a, b in reads)
    }
    stray = sorted(g for g in opened if not layout.days[g] <= wanted)
    assert not stray, f"read row groups of days not asked for: {layout.describe(stray)}"
    if asked is not None:
        assert asked, "the holdout rule was not consulted"
    if read_id == "holdout-days-only":
        assert not kept
    else:
        assert kept, "the read returns development rows"


# ------------------------------------------------------------------------------------------------
# The real export (local: needs $HORSETRACK_DATA_DIR with the export and the workbook)

REAL_YEAR = 2024
HORSE = r"(?:[1-9]|1[0-8])"


@pytest.mark.local
def test_a_real_year_maps(tmp_path: Path) -> None:
    export, workbook = wb.real_export_or_skip()
    source = export / "stored" / "RACE" / "HR" / f"{REAL_YEAR}.jvd"
    if not source.is_file():
        pytest.skip(f"no HR file for {REAL_YEAR}")
    out = tmp_path / "out"
    report = dividends.build_dividends(years=[REAL_YEAR], out=out)
    got = pq.read_table(out / "dividends.parquet")
    assert got.schema.names == COLUMNS
    df = got.to_pandas()
    n = len(df)
    assert n > 0 and report.counts["rows"] == n
    assert set(df["pool"]) == set(CODES)
    assert (df["jurisdiction"] == "jra").all()
    # #443: refund rows carry no dividend; every other row is a paid row.
    refund = df["is_refund"].astype(bool)
    assert df.loc[refund, "dividend"].isna().all()
    assert refund.any() == (report.counts["refunded_horses"] > 0)
    paid_df = df.loc[~refund]
    venues = "|".join(VENUES.values())
    race_re = re.compile(rf"jra:{REAL_YEAR}-\d\d-\d\d:(?:{venues}):\d\d")
    assert df["race_id"].map(lambda r: bool(race_re.fullmatch(r))).all()
    assert df["race_id"].is_monotonic_increasing
    assert not df.duplicated(["race_id", "pool", "combination"]).any()
    assert ((paid_df["dividend"] >= 100) & (paid_df["dividend"] % 10 == 0)).all()

    legs = {"WIN": 1, "PLACE": 1, "BRACKET_QUINELLA": 2, "QUINELLA": 2, "QUINELLA_PLACE": 2,
            "FORECAST": 2, "TRIO": 3, "TIERCE": 3}  # fmt: skip
    bad = 0
    for pool, combination in zip(df["pool"], df["combination"], strict=True):
        token = r"[1-8]" if pool == "BRACKET_QUINELLA" else HORSE
        parts = combination.split(",")
        if len(parts) != legs[pool] or not all(re.fullmatch(token, p) for p in parts):
            bad += 1
            continue
        numbers = [int(p) for p in parts]
        if pool == "BRACKET_QUINELLA":
            bad += numbers != sorted(numbers)
        elif pool in ("QUINELLA", "QUINELLA_PLACE", "TRIO"):
            bad += numbers != sorted(set(numbers))
        else:
            bad += len(set(numbers)) != len(numbers)
    assert bad == 0, f"{bad} malformed combinations"

    # Independently of the module: every JRA race with a positive Win payout has a Win row.
    layout_ = spec.record_spec("HR", workbook)
    cols = records.decode(source.read_bytes(), layout_)
    jra = np.isin(cols["競馬場コード"], [v.encode() for v in VENUES])
    win_paid = (records.integer(cols["単勝払戻/払戻金"]) > 0).any(axis=1)
    keys = np.char.add(np.char.add(cols["開催月日"], cols["競馬場コード"]), cols["レース番号"])[
        jra & win_paid
    ]
    assert paid_df.loc[paid_df["pool"] == "WIN", "race_id"].nunique() == len(np.unique(keys))
    assert paid_df["race_id"].nunique() == len(np.unique(keys))

    # The flag counts, from the decoded flags of the same file.
    kept = jra
    for key, kind in FLAGS.items():
        flagged = sum(int((cols[f"{kind}フラグ{JV_POOL[c]}"][kept] == b"1").sum()) for c in CODES)
        assert report.by_year.get(REAL_YEAR, {}).get(key, 0) == flagged, key
    horses = int((cols[REFUNDED_HORSES][kept] == b"1").sum())
    assert report.by_year.get(REAL_YEAR, {}).get("refunded_horses", 0) == horses
