"""Ticket #1220: `teamnave build` stopped at one vendor quirk (a WIDE reply whose `wide-min` and
`wide-max` hold 179 and 180 snapshots). One race's quirk must not stop the whole build.

Everything here is synthetic and offline (D21: no Team-Nave page in git). The replies are made up
in the API's real shape (see tests/test_teamnave.py); every expected value is worked out from the
boards below, never by calling the code under test.

Contract pinned here (the coder follows it).

parse   FUKU and WIDE pair their `-min` and `-max` snapshots by the stamp label (`rlsdttm`), not
        by position. `seq` is the snapshot's 0-based index in the `-min` list (the low side's
        order). A snapshot on the `-min` side only keeps its rows with `odds_hi` None; one on the
        `-max` side only gives no row. Labels both sides hold but in a different order are still a
        ValueError. `parse.odds_columns(body, *, race_id, kind, unpaired=None)`: when `unpaired`
        is a mutable mapping (the tests pass a `collections.Counter`), the reply's counts are added
        under "min_only" (snapshots kept with odds_hi None) and "max_only" (snapshots dropped).
        `odds_rows` and existing calls without `unpaired` keep working.
tables  `tables.build()` returns a Mapping {(kind, year): rows written}, as before, which also
        carries `.skipped` ({(kind, year): the paths of the replies skipped}) and `.unpaired`
        ({(kind, year): {"min_only": n, "max_only": n}}). A reply that cannot be read (a parse
        ValueError, a ret that is not 0, a file that is not zstd) is skipped and counted, never
        stopping the build; the other replies of that day, kind and year are still written. An
        I/O failure (a table file that cannot be written) still fails the build.
CLI     `horsetrack japan teamnave build` exits 0 with a skipped reply and prints each skipped
        path and the count per kind and year; it exits non-zero on an I/O failure.
"""

from __future__ import annotations

import importlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from horsetrack.core import env, paths

PKG = "horsetrack.countries.japan.teamnave"
BUILT = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU")
TWO_PRICE = ("FUKU", "WIDE")
COMBOS = {  # reply key -> the combination as the table writes it
    "TAN": {"01": "1", "02": "2"},
    "FUKU": {"01": "1", "02": "2", "03": "3"},
    "UMAFUKU": {"01-02": "1,2"},
    "WAKU": {"1-2": "1,2"},
    "WIDE": {"01-02": "1,2", "01-03": "1,3"},
    "UMATAN": {"01-02": "1,2", "02-01": "2,1"},
    "SANFUKU": {"01-02-03": "1,2,3"},
}
# The quirk race's labels and their UTC times, converted by hand (JST = UTC + 9 h).
LABELS = ["202211270930", "202211271000", "202211271030", "202211271100", "LAST-ODDS"]
LABEL_UTC = {
    "202211270930": datetime(2022, 11, 27, 0, 30, tzinfo=timezone.utc),
    "202211271000": datetime(2022, 11, 27, 1, 0, tzinfo=timezone.utc),
    "202211271030": datetime(2022, 11, 27, 1, 30, tzinfo=timezone.utc),
    "202211271100": datetime(2022, 11, 27, 2, 0, tzinfo=timezone.utc),
    "LAST-ODDS": None,
}
VENUE_CODES = {"SAP": "01", "TOK": "05", "NAK": "06", "HSN": "09"}
QUIRK_DAY = date(2022, 11, 27)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def mod(name: str) -> Any:
    return importlib.import_module(f"{PKG}.{name}")


def text(label: str, values: dict[str, str]) -> str:
    return json.dumps({**values, "rlsdttm": label}, ensure_ascii=False, separators=(",", ":"))


def low_price(index: int, j: int) -> str:
    """The `-min` price of label LABELS[index], combination j: distinct per label."""
    return f"{1 + index + j / 10:.1f}"


def high_price(index: int, j: int) -> str:
    """The `-max` price: distinct from every low price and per label, so a pairing by position
    after a missing snapshot shows."""
    return f"{20 + 2 * index + j / 10:.1f}"


def two_price_reply(kind: str, min_at: list[int], max_at: list[int]) -> bytes:
    """A FUKU or WIDE reply whose `-min` list holds LABELS[i] for i in `min_at` and whose `-max`
    list holds LABELS[i] for i in `max_at`, each in the order given."""
    keys = list(COMBOS[kind])
    name = kind.lower()
    lows = [text(LABELS[i], {k: low_price(i, j) for j, k in enumerate(keys)}) for i in min_at]
    highs = [text(LABELS[i], {k: high_price(i, j) for j, k in enumerate(keys)}) for i in max_at]
    results = {f"{name}-min": lows, f"{name}-max": highs}
    return json.dumps({"results": results, "ret": 0, "msg": ""}).encode()


def expected_two_price(
    kind: str, race_id: str, min_at: list[int], max_at: list[int]
) -> set[tuple[Any, ...]]:
    """(race_id, kind, seq, label, stamp_utc, combination, odds, odds_hi, scratched) by hand: seq
    is the index in the min list; odds_hi only where the max list holds the same label."""
    out = set()
    for seq, i in enumerate(min_at):
        for j, key in enumerate(COMBOS[kind]):
            hi = float(high_price(i, j)) if i in max_at else None
            out.add(
                (race_id, kind, seq, LABELS[i], LABEL_UTC[LABELS[i]], COMBOS[kind][key],
                 float(low_price(i, j)), hi, False)
            )  # fmt: skip
    return out


def as_tuples(rows: list[dict[str, Any]]) -> set[tuple[Any, ...]]:
    out = set()
    for r in rows:
        stamp = r["stamp_utc"]
        if stamp is not None:
            stamp = stamp.astimezone(timezone.utc)
        out.add(
            (r["race_id"], r["kind"], int(r["seq"]), r["stamp_label"], stamp, r["combination"],
             r["odds"], r["odds_hi"], bool(r["scratched"]))
        )  # fmt: skip
    return out


def one_price_reply(kind: str, day: date, scale: float) -> bytes:
    """A plain reply: a stamp on the day and LAST-ODDS, each over the kind's combinations."""
    keys = list(COMBOS[kind])
    stamp = f"{day:%Y%m%d}1000"
    snaps = []
    for s, label in enumerate((stamp, "LAST-ODDS")):
        snaps.append((label, {k: f"{scale + s + j / 10:.1f}" for j, k in enumerate(keys)}))
    name = kind.lower()
    if kind in TWO_PRICE:
        results = {
            f"{name}-min": [text(label, values) for label, values in snaps],
            f"{name}-max": [
                text(label, {k: f"{float(v) + 5:.1f}" for k, v in values.items()})
                for label, values in snaps
            ],
        }
    else:
        results = {name: [text(label, values) for label, values in snaps]}
    return json.dumps({"results": results, "ret": 0, "msg": ""}).encode()


def zst(data: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor(level=19).compress(data)


def race_id(day: date, venue: str, race_no: int) -> str:
    return f"jra:{day.isoformat()}:{venue}:{race_no:02d}"


def plain(output: str) -> str:
    return _ANSI.sub("", output)


# ---------------------------------------------------------------------------------------------
# DoD: the 2022-11-27 05-04 WIDE reply parses (unpaired snapshot counted)
# ---------------------------------------------------------------------------------------------

ALL = [0, 1, 2, 3, 4]
# case -> (min list, max list, min_only, max_only)
PAIRING = {
    "paired": (ALL, ALL, 0, 0),
    "max_extra_middle": ([0, 1, 3, 4], ALL, 0, 1),  # the 179 / 180 quirk
    "max_extra_first_and_last": ([1, 2, 3], ALL, 0, 2),
    "min_extra_middle": (ALL, [0, 1, 2, 4], 1, 0),
    "min_extra_label": (ALL, [0, 1, 2, 3], 1, 0),  # max lacks LAST-ODDS
    "both_sides_equal_length": ([0, 1, 3, 4], [0, 1, 2, 4], 1, 1),
    "min_empty": ([], ALL, 0, 5),
}


@pytest.mark.parametrize("kind", TWO_PRICE)
@pytest.mark.parametrize("case", list(PAIRING))
def test_min_and_max_snapshots_pair_by_stamp_label(kind: str, case: str) -> None:
    parse = mod("parse")
    min_at, max_at, min_only, max_only = PAIRING[case]
    rid = race_id(QUIRK_DAY, "TOK", 4)
    body = two_price_reply(kind, min_at, max_at)

    rows = parse.odds_rows(body, race_id=rid, kind=kind)
    assert as_tuples(rows) == expected_two_price(kind, rid, min_at, max_at)
    assert len(rows) == len(min_at) * len(COMBOS[kind]), "one row per min snapshot x combination"

    counts: Counter = Counter()
    columns = parse.odds_columns(body, race_id=rid, kind=kind, unpaired=counts)
    assert (counts["min_only"], counts["max_only"]) == (min_only, max_only)
    assert len(columns["race_id"]) == len(rows)
    assert sorted(columns["seq"]) == sorted(r["seq"] for r in rows)


def test_a_one_price_kind_counts_nothing_unpaired() -> None:
    parse = mod("parse")
    rid = race_id(QUIRK_DAY, "TOK", 4)
    counts: Counter = Counter()
    columns = parse.odds_columns(
        one_price_reply("TAN", QUIRK_DAY, 3.0), race_id=rid, kind="TAN", unpaired=counts
    )
    assert len(columns["race_id"]) == 4
    assert all(hi is None for hi in columns["odds_hi"])
    assert (counts["min_only"], counts["max_only"]) == (0, 0)


@pytest.mark.parametrize("kind", TWO_PRICE)
@pytest.mark.parametrize(
    ("min_at", "max_at"),
    [
        ([0, 1, 2], [0, 2, 1]),  # the same labels, two swapped
        (ALL, [4, 3, 2, 1, 0]),  # reversed
        (ALL, [0, 3, 1]),  # a subset whose shared labels disagree in order
        ([0, 1, 3, 4], [1, 0, 2, 3, 4]),  # unequal lengths, shared labels out of order
    ],
)
def test_labels_both_sides_hold_in_a_different_order_are_still_an_error(
    kind: str, min_at: list[int], max_at: list[int]
) -> None:
    parse = mod("parse")
    rid = race_id(QUIRK_DAY, "TOK", 4)
    with pytest.raises(ValueError):
        parse.odds_rows(two_price_reply(kind, min_at, max_at), race_id=rid, kind=kind)
    # The control: the same label sets, both lists in time order (every min list above is), parse
    # and count, so the error above is about the order and not about the sets.
    assert min_at == sorted(min_at)
    counts: Counter = Counter()
    columns = parse.odds_columns(
        two_price_reply(kind, min_at, sorted(max_at)), race_id=rid, kind=kind, unpaired=counts
    )
    assert len(columns["race_id"]) == len(min_at) * len(COMBOS[kind])
    assert counts["min_only"] == len(set(min_at) - set(max_at))
    assert counts["max_only"] == len(set(max_at) - set(min_at))


# ---------------------------------------------------------------------------------------------
# Build fixtures
# ---------------------------------------------------------------------------------------------


class Store:
    def __init__(self, data: Path) -> None:
        self.data = data
        self.raw = data / "raw" / "teamnave"
        self.root = data / "processed" / "teamnave" / "teamnave_odds"

    def path(self, rid: str, kind: str) -> Path:
        _, day, venue, race_no = rid.split(":")
        return self.raw / "odds" / day / f"{VENUE_CODES[venue]}-{race_no}-{kind}.json.zst"

    def put(self, rid: str, kind: str, body: bytes, *, compress: bool = True) -> Path:
        path = self.path(rid, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zst(body) if compress else body)
        return path.resolve()

    def table(self, kind: str, year: int) -> Path:
        return self.root / kind / f"{year:04d}.parquet"

    def rows(self, kind: str, year: int) -> list[dict[str, Any]]:
        return pq.read_table(self.table(kind, year)).to_pylist()


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    data = (tmp_path / "data").resolve()
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'fake'\n", encoding="utf-8")
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    monkeypatch.setattr(mod("tables"), "is_holdout_day", lambda country, day: False)
    return Store(data)


def skipped_of(result: Any) -> dict[tuple[str, int], set[Path]]:
    """`.skipped` as {(kind, year): resolved paths}, empty entries dropped."""
    out = {}
    for key, found in dict(result.skipped).items():
        found = {Path(p).resolve() for p in found}
        if found:
            out[(str(key[0]), int(key[1]))] = found
    return out


def unpaired_of(result: Any, kind: str, year: int) -> tuple[int, int]:
    counts = dict(result.unpaired).get((kind, year)) or {}
    return int(counts.get("min_only", 0)), int(counts.get("max_only", 0))


# ---------------------------------------------------------------------------------------------
# DoD: `teamnave build` writes every kind 2020-2026 (the quirk replies included)
# ---------------------------------------------------------------------------------------------

YEARS = range(2020, 2027)


def test_build_writes_every_kind_of_every_year_with_the_quirk_replies(store: Store) -> None:
    tables = mod("tables")
    quirk = race_id(QUIRK_DAY, "TOK", 4)
    min_extra = race_id(date(2024, 11, 24), "HSN", 11)
    expected: dict[tuple[str, int], int] = {}
    for year in YEARS:
        day = date(year, 11, 24) if year != 2022 else QUIRK_DAY
        for n, kind in enumerate(BUILT):
            store.put(race_id(day, "NAK", 1), kind, one_price_reply(kind, day, 2.0 + n))
            expected[(kind, year)] = 2 * len(COMBOS[kind])
    store.put(quirk, "WIDE", two_price_reply("WIDE", [0, 1, 3, 4], ALL))
    expected[("WIDE", 2022)] += 4 * len(COMBOS["WIDE"])
    store.put(min_extra, "FUKU", two_price_reply("FUKU", ALL, [0, 2, 3, 4]))
    expected[("FUKU", 2024)] += 5 * len(COMBOS["FUKU"])

    result = tables.build()

    assert isinstance(result, Mapping)
    assert dict(result) == expected
    for kind in BUILT:
        for year in YEARS:
            assert store.table(kind, year).is_file(), (kind, year)
            assert len(store.rows(kind, year)) == expected[(kind, year)], (kind, year)
    wide = [r for r in store.rows("WIDE", 2022) if r["race_id"] == quirk]
    assert as_tuples(wide) == expected_two_price("WIDE", quirk, [0, 1, 3, 4], ALL)
    fuku = [r for r in store.rows("FUKU", 2024) if r["race_id"] == min_extra]
    assert as_tuples(fuku) == expected_two_price("FUKU", min_extra, ALL, [0, 2, 3, 4])
    assert unpaired_of(result, "WIDE", 2022) == (0, 1)
    assert unpaired_of(result, "FUKU", 2024) == (1, 0)
    for kind in BUILT:
        for year in YEARS:
            if (kind, year) not in {("WIDE", 2022), ("FUKU", 2024)}:
                assert unpaired_of(result, kind, year) == (0, 0), (kind, year)
    assert skipped_of(result) == {}


# ---------------------------------------------------------------------------------------------
# DoD: an unreadable reply is skipped and counted, not fatal
# ---------------------------------------------------------------------------------------------

UNREADABLE = {  # name -> (bytes, zstd-compressed?)
    "order": (two_price_reply("WIDE", [0, 1, 2], [0, 2, 1]), True),
    "not_json_snapshot": (
        b'{"results": {"wide-min": ["{nope"], "wide-max": ["{nope"]}, "ret": 0, "msg": ""}',
        True,
    ),  # fmt: skip
    "ret_not_zero": (b'{"ret": -1, "msg": "no data"}', True),
}


def test_an_unreadable_reply_is_skipped_and_counted_and_the_rest_is_written(store: Store) -> None:
    tables = mod("tables")
    good_wide = race_id(QUIRK_DAY, "TOK", 1)
    quirk = race_id(QUIRK_DAY, "TOK", 4)
    store.put(good_wide, "WIDE", one_price_reply("WIDE", QUIRK_DAY, 3.0))
    store.put(quirk, "WIDE", two_price_reply("WIDE", [0, 1, 3, 4], ALL))
    bad_wide = set()
    for n, (body, compress) in enumerate(UNREADABLE.values()):
        bad = race_id(QUIRK_DAY, "TOK", 6 + n)
        bad_wide.add(store.put(bad, "WIDE", body, compress=compress))
    store.put(race_id(QUIRK_DAY, "TOK", 1), "TAN", one_price_reply("TAN", QUIRK_DAY, 4.0))
    fuku_day = date(2023, 5, 14)
    good_fuku = race_id(fuku_day, "SAP", 2)
    store.put(good_fuku, "FUKU", one_price_reply("FUKU", fuku_day, 5.0))
    corrupt = store.put(race_id(fuku_day, "SAP", 9), "FUKU", b"not a zstd file", compress=False)

    result = tables.build()

    assert dict(result) == {
        ("FUKU", 2023): 2 * 3,
        ("WIDE", 2022): 2 * 2 + 4 * 2,
        ("TAN", 2022): 2 * 2,
    }
    assert skipped_of(result) == {("WIDE", 2022): bad_wide, ("FUKU", 2023): {corrupt}}
    assert unpaired_of(result, "WIDE", 2022) == (0, 1), "a skipped reply adds no count"
    wide = store.rows("WIDE", 2022)
    assert {r["race_id"] for r in wide} == {good_wide, quirk}
    assert as_tuples([r for r in wide if r["race_id"] == quirk]) == expected_two_price(
        "WIDE", quirk, [0, 1, 3, 4], ALL
    )
    assert {r["race_id"] for r in store.rows("FUKU", 2023)} == {good_fuku}
    assert len(store.rows("TAN", 2022)) == 4


def test_teamnave_build_reports_skipped_replies_and_fails_only_on_io(store: Store) -> None:
    from horsetrack.cli import app

    good = race_id(QUIRK_DAY, "TOK", 1)
    store.put(good, "WIDE", one_price_reply("WIDE", QUIRK_DAY, 3.0))
    store.put(good, "TAN", one_price_reply("TAN", QUIRK_DAY, 4.0))
    bad = []
    for n, (body, compress) in enumerate(UNREADABLE.values()):
        bad.append(store.put(race_id(QUIRK_DAY, "TOK", 6 + n), "WIDE", body, compress=compress))

    runner = CliRunner()
    done = runner.invoke(app, ["japan", "teamnave", "build"])
    out = plain(done.output)
    assert done.exit_code == 0, out
    lines = out.splitlines()
    for path in bad:
        assert any(path.name in line and QUIRK_DAY.isoformat() in line for line in lines), (
            f"{path} not reported in:\n{out}"
        )
    count_lines = [
        line
        for line in lines
        if "skip" in line.lower() and "WIDE" in line and "2022" in line and ".json.zst" not in line
    ]
    assert any(re.search(r"\b3\b", line) for line in count_lines), out
    assert {r["race_id"] for r in store.rows("WIDE", 2022)} == {good}
    assert len(store.rows("TAN", 2022)) == 4

    store.table("WIDE", 2022).unlink()
    store.table("WIDE", 2022).parent.rmdir()
    store.table("WIDE", 2022).parent.write_text("a file where the kind's directory goes")
    failed = runner.invoke(app, ["japan", "teamnave", "build"])
    assert failed.exit_code != 0, "an I/O failure must fail the build"
