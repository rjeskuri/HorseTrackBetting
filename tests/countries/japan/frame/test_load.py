"""Ticket #894: `load_frame` and `load_pairs` over the master frame's files.

Contract pinned here (the coder follows it):

- `frame.load.load_frame(years=None, *, groups=None, columns=None, fill=None, blocks=None)` reads
  `<frame_dir>/runners/<block>/<YYYY>.parquet` (docs/specs/frame.md). `blocks`, when given, is the
  whole block set (name -> `spec.Block`, the spine included) in place of `registry()`; these tests
  pass their own synthetic set (`load_synth.BLOCKS`), so no registry block runs here.
- The result is the spine's rows of each year, years ascending, in the spine file's order, with a
  RangeIndex from 0 and the stored dtypes. Its columns are the spine's, always first and in their
  order, then the asked columns and their blocks' `has` and `avail` columns (by `Column.kind`; a
  label block's `y_has_` flag is its `has`). `groups` names blocks: all their columns. With neither
  groups nor columns, every `runners` block (not a `pairs` or `long` one) in the mapping's order,
  each block's non-key columns in declared order. `years=None` is every year that has a spine file.
- Only the files and columns asked for are read: an unasked block's or year's file is never
  opened, and an unasked column of an asked file is never read (the tests poison those).
- `fill` replaces nulls in numeric `feature` columns only: keys, `avail`, `has`, `y_` and string
  columns keep their nulls.
- A missing file is a FileNotFoundError naming `horsetrack japan frame build --year Y --block B`.
  An unknown group or column is a KeyError naming it.
- `frame.load.load_pairs(years=None, *, pools=None, checkpoints=None, columns=None, blocks=None)`
  reads every `pairs` block's files, concatenated (columns unioned) and sorted by the blocks' key
  (`race_id, pool, checkpoint, combo` here) as `sort_values` sorts the values, RangeIndex.
  `pools` keeps rows whose `pool` is listed, `checkpoints` those whose `checkpoint` is.

All data is synthetic and written under tmp_path (HORSETRACK_DATA_DIR points there).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.frame.load import load_frame, load_pairs

# isort: split
# (its own block: the sibling helper module)
import load_synth as ls

YEARS = list(ls.YEARS)
SPINE_COLUMNS = list(ls.SPINE_COLUMNS)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    return root


def assert_range_index(frame: pd.DataFrame, n: int) -> None:
    assert isinstance(frame.index, pd.RangeIndex), type(frame.index)
    assert (frame.index.start, frame.index.step, len(frame)) == (0, 1, n)


def expected(years, names, columns=None) -> list[dict]:
    rows = ls.frame_rows(years, names)
    return ls.plain_rows(rows, columns or ls.columns_of(names))


# ---------------------------------------------------------------------------------------------
# DoD: it returns the spine's columns, the asked columns and their blocks' has_ and avail columns
# ---------------------------------------------------------------------------------------------


def test_load_frame_joins_blocks_on_the_spine_keys(data: Path) -> None:
    ls.write_frame(data)

    frame = load_frame(YEARS, groups=["card", "odds"], blocks=ls.BLOCKS)

    want = expected(YEARS, ["card", "odds"])
    assert list(frame.columns) == ls.columns_of(["card", "odds"])
    assert_range_index(frame, len(want))
    assert ls.plain(frame) == want
    # the spine's order: 2003's rows then 2004's, each year sorted by race_id, horse_no, horse_id
    spine_keys = [(r["race_id"], r["horse_id"]) for y in YEARS for r in ls.spine_rows(y)]
    assert list(zip(frame["race_id"], frame["horse_id"], strict=True)) == spine_keys
    assert frame["race_id"].iloc[0] == "jra:2003-10-04:NAK:02"
    assert frame["race_id"].iloc[-1] == "jra:2004-01-06:TOK:03"
    # stored dtypes kept
    assert frame["race_no"].dtype == np.int64
    assert frame["era_pre_reform"].dtype == np.int8
    assert frame["card_weight"].dtype == np.float64
    assert frame["has_card"].dtype == np.int8
    for column in ("post_utc", "card_avail_utc", "odds_avail_utc"):
        assert isinstance(frame[column].dtype, pd.DatetimeTZDtype), (column, frame[column].dtype)
        assert str(frame[column].dtype.tz) == "UTC", (column, frame[column].dtype)

    # one year is that year's rows alone; no years is every year with a spine file
    only = load_frame([2004], groups=["card", "odds"], blocks=ls.BLOCKS)
    assert ls.plain(only) == expected([2004], ["card", "odds"])
    assert_range_index(only, len(ls.spine_rows(2004)))
    assert ls.plain(load_frame(groups=["card", "odds"], blocks=ls.BLOCKS)) == want

    # neither groups nor columns: every runners block, none of the pairs blocks
    everything = load_frame(YEARS, blocks=ls.BLOCKS)
    assert list(everything.columns) == ls.columns_of(ls.RUNNER_BLOCKS)
    assert ls.plain(everything) == expected(YEARS, list(ls.RUNNER_BLOCKS))
    assert everything["horse_birth_year"].dtype == np.int64
    assert not any(c.startswith(("pair", "log_pair", "has_pairs", "has_log")) for c in everything)


def test_columns_bring_their_blocks_has_and_avail_columns(data: Path) -> None:
    ls.write_frame(data)
    cases = [
        ({"columns": ["card_weight"]}, ["card_weight", "card_avail_utc", "has_card"]),
        (
            {"columns": ["card_sex", "odds_win"]},
            ["card_sex", "card_avail_utc", "has_card", "odds_win", "odds_avail_utc", "has_odds"],
        ),
        ({"columns": ["horse_sire"]}, ["horse_sire", "has_horse"]),
        ({"columns": ["y_finish"]}, ["y_finish", "y_has_result"]),
        ({"columns": ["extra_x"]}, ["extra_x", "extra_avail_utc", "has_extra"]),
        ({"columns": ["post_utc"]}, []),
        ({"groups": ["horse"]}, ["horse_sire", "horse_birth_year", "has_horse"]),
        (
            {"groups": ["result"], "columns": ["card_weight"]},
            ["y_finish", "y_has_result", "card_weight", "card_avail_utc", "has_card"],
        ),
    ]
    rows = ls.frame_rows([2003], list(ls.RUNNER_BLOCKS))
    for asked, brought in cases:
        frame = load_frame([2003], blocks=ls.BLOCKS, **asked)
        columns = list(frame.columns)
        assert columns[: len(SPINE_COLUMNS)] == SPINE_COLUMNS, asked
        assert sorted(columns[len(SPINE_COLUMNS) :]) == sorted(brought), (asked, columns)
        assert ls.plain(frame) == ls.plain_rows(rows, columns), asked


# ---------------------------------------------------------------------------------------------
# DoD: load_frame reads only the files and columns asked for, year by year
# ---------------------------------------------------------------------------------------------


def test_only_the_asked_columns_are_read(data: Path) -> None:
    ls.write_frame(data)
    # unasked columns of asked files: any read of their chunks fails
    ls.poison_column(ls.block_path(data, "card", 2003), "card_sex")
    ls.poison_column(ls.block_path(data, "horse", 2003), "horse_birth_year")
    # unasked blocks and years: any open of the file fails
    for name in ("odds", "result", "extra"):
        ls.garble(ls.block_path(data, name, 2003))
    for name in ("spine", *ls.RUNNER_BLOCKS):
        ls.garble(ls.block_path(data, name, 2004))
    # the poison works: a read of the poisoned column fails, one of the others does not
    with pytest.raises(Exception):  # noqa: B017 (pyarrow's error type is its own business)
        pq.read_table(ls.block_path(data, "card", 2003), columns=["card_sex"])
    pq.read_table(ls.block_path(data, "card", 2003), columns=["race_id", "card_weight"])

    rows = ls.frame_rows([2003], list(ls.RUNNER_BLOCKS))
    for asked in (["card_weight"], ["card_weight", "horse_sire"], ["horse_sire", "post_utc"]):
        frame = load_frame([2003], columns=asked, blocks=ls.BLOCKS)
        assert "card_sex" not in frame.columns and "horse_birth_year" not in frame.columns
        assert ls.plain(frame) == ls.plain_rows(rows, list(frame.columns)), asked
        assert set(asked) <= set(frame.columns), asked


# ---------------------------------------------------------------------------------------------
# DoD: fill replaces nulls in numeric feature columns only
# ---------------------------------------------------------------------------------------------


def test_fill_replaces_nulls_in_numeric_features_only(data: Path) -> None:
    ls.write_frame(data)
    names = list(ls.RUNNER_BLOCKS)
    kinds = ls.column_kinds()
    filled = {c for c, (kind, dtype) in kinds.items() if kind == "feature" and dtype in ls.NUMERIC}
    assert filled == {"card_weight", "odds_win", "horse_birth_year", "extra_x"}
    kept = ["card_sex", "card_avail_utc", "odds_avail_utc", "has_horse", "y_finish"]
    kept += ["y_has_result", "extra_avail_utc", "post_utc"]

    plain = load_frame(YEARS, blocks=ls.BLOCKS)
    for column in [*kept, "card_weight", "odds_win", "extra_x"]:
        assert plain[column].isna().any(), f"the fixture holds a null {column}"

    for fill in (-1, -7):
        frame = load_frame(YEARS, fill=fill, blocks=ls.BLOCKS)
        want = expected(YEARS, names)
        for row in want:
            for column in filled:
                if row[column] is None:
                    row[column] = fill
        assert ls.plain(frame) == want, fill
        for column in kept:  # keys, avail, has_, y_, strings and times keep their nulls
            assert frame[column].isna().sum() == plain[column].isna().sum(), (fill, column)
        assert frame["card_weight"].dtype == np.float64
        assert frame["horse_birth_year"].dtype == np.int64
        assert frame["has_card"].dtype == np.int8


# ---------------------------------------------------------------------------------------------
# DoD: an unknown block or column is an error naming it, a missing file one naming the build
# ---------------------------------------------------------------------------------------------


def test_a_missing_block_file_names_the_build_command(data: Path) -> None:
    cases = [
        (("odds", 2004), {"years": YEARS}),
        (("card", 2003), {"years": [2003], "columns": ["card_weight"]}),
        (("spine", 2003), {"years": [2003], "groups": ["horse"]}),
        (("result", 2004), {"years": [2004], "groups": ["result"]}),
    ]
    for (name, year), asked in cases:
        ls.write_frame(data)
        ls.block_path(data, name, year).unlink()
        with pytest.raises(FileNotFoundError) as caught:
            load_frame(blocks=ls.BLOCKS, **asked)
        command = f"horsetrack japan frame build --year {year} --block {name}"
        assert command in str(caught.value), (name, year, str(caught.value))

    # a missing file of a block not asked for is never looked for
    ls.write_frame(data)
    ls.block_path(data, "odds", 2004).unlink()
    frame = load_frame([2004], groups=["card"], blocks=ls.BLOCKS)
    assert ls.plain(frame) == expected([2004], ["card"])


def test_an_unknown_group_or_column_is_a_key_error(data: Path) -> None:
    ls.write_frame(data)
    cases = [
        ({"groups": ["no_such_block"]}, "no_such_block"),
        ({"groups": ["card", "cardd"]}, "cardd"),
        ({"columns": ["no_such_column"]}, "no_such_column"),
        ({"columns": ["card_weight", "odds_wim"]}, "odds_wim"),
        ({"groups": ["odds"], "columns": ["y_nothing"]}, "y_nothing"),
    ]
    for asked, name in cases:
        with pytest.raises(KeyError) as caught:
            load_frame([2003], blocks=ls.BLOCKS, **asked)
        assert re.search(rf"\b{name}\b", str(caught.value)), (asked, str(caught.value))


# ---------------------------------------------------------------------------------------------
# The pair panel
# ---------------------------------------------------------------------------------------------


def test_load_pairs_filters_pools_and_checkpoints(data: Path) -> None:
    ls.write_frame(data)
    ls.write_pairs(data)
    value_columns = {
        name: [c for c in ls.non_key_columns(name)] for name in ("pairs_board", "log_pairs")
    }
    every_column = sorted({c for cs in value_columns.values() for c in cs} | set(ls.PAIRS_KEY))

    def rows(years, pools=None, checkpoints=None) -> list[dict]:
        out = []
        for year in years:
            for name, own in value_columns.items():
                for r in ls.pair_rows(name, year):
                    if pools is not None and r["pool"] not in pools:
                        continue
                    if checkpoints is not None and r["checkpoint"] not in checkpoints:
                        continue
                    row = {c: None for c in every_column}
                    row.update({k: r[k] for k in ls.PAIRS_KEY})
                    fixture = ls.PAIR_FIXTURES[name]
                    row.update({c: fixture.values[c](r) for c in own})
                    out.append(row)
        out.sort(key=lambda r: tuple(r[k] for k in ls.PAIRS_KEY))
        return ls.plain_rows(out, every_column)

    def got(frame: pd.DataFrame) -> list[dict]:
        assert sorted(frame.columns) == every_column
        assert_range_index(frame, len(frame))
        return [{c: r[c] for c in every_column} for r in ls.plain(frame)]

    cases = [
        ({}, rows(YEARS)),
        ({"years": [2004]}, rows([2004])),
        ({"pools": ["BRACKET_QUINELLA"]}, rows(YEARS, pools={"BRACKET_QUINELLA"})),
        ({"pools": ["QUINELLA"]}, rows(YEARS, pools={"QUINELLA"})),
        ({"checkpoints": ["t6", "t2"]}, rows(YEARS, checkpoints={"t6", "t2"})),
        ({"checkpoints": ["eve"]}, rows(YEARS, checkpoints={"eve"})),
        (
            {"years": [2003], "pools": ["QUINELLA"], "checkpoints": ["morning", "t3"]},
            rows([2003], pools={"QUINELLA"}, checkpoints={"morning", "t3"}),
        ),
    ]
    for asked, want in cases:
        assert want, asked
        frame = load_pairs(blocks=ls.BLOCKS, **asked)
        assert got(frame) == want, asked
        keys = frame.loc[:, list(ls.PAIRS_KEY)]
        assert keys.equals(keys.sort_values(list(ls.PAIRS_KEY), ignore_index=True)), asked
    # both pools and every checkpoint of both blocks are there unfiltered
    whole = load_pairs(blocks=ls.BLOCKS)
    assert set(whole["pool"]) == set(ls.POOLS)
    assert set(whole["checkpoint"]) == {"eve", "morning", "t6", "t3", "t2"}


# ---------------------------------------------------------------------------------------------
# #1221: `load_pairs` accepts every checkpoint of the single grid (#1199), not a stale literal.
# `frame.load.CHECKPOINTS` is the names `load_pairs(checkpoints=...)` accepts: exactly
# `blocks.pairs.PAIR_CHECKPOINTS` with `blocks.logs.CHECKPOINTS`' names; any other is a ValueError.
# ---------------------------------------------------------------------------------------------

# names of #1199's grid the old literal refused (docs/specs/frame.md, frame.checkpoints.GRID)
GRID_ONLY = ("open", "t55", "t15", "t10", "t5", "t4", "t1")


def _pair_keys(checkpoints: set[str]) -> list[tuple]:
    """The fixture's pair keys at `checkpoints`, one per block row, in key order."""
    keys = [
        tuple(r[k] for k in ls.PAIRS_KEY)
        for year in YEARS
        for name in ls.PAIR_FIXTURES
        for r in ls.pair_rows(name, year)
        if r["checkpoint"] in checkpoints
    ]
    return sorted(keys)


def test_load_pairs_accepts_every_grid_checkpoint(
    data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horsetrack.countries.japan.frame.blocks.pairs import PAIR_CHECKPOINTS

    assert set(GRID_ONLY) <= set(PAIR_CHECKPOINTS)
    # the synthetic pair block carries a row set at every checkpoint of the pair panel
    monkeypatch.setitem(ls.PAIRS_CHECKPOINTS, "pairs_board", tuple(PAIR_CHECKPOINTS))
    ls.write_frame(data)
    ls.write_pairs(data)

    def keys(frame: pd.DataFrame) -> list[tuple]:
        return [tuple(r) for r in frame.loc[:, list(ls.PAIRS_KEY)].itertuples(index=False)]

    for cp in PAIR_CHECKPOINTS:
        frame = load_pairs(blocks=ls.BLOCKS, checkpoints=[cp])
        assert set(frame["checkpoint"]) == {cp}, cp
        assert keys(frame) == _pair_keys({cp}), cp
    asked = ["open", "t5", "t1", "t3"]
    frame = load_pairs(blocks=ls.BLOCKS, checkpoints=asked)
    assert keys(frame) == _pair_keys(set(asked))
    frame = load_pairs(blocks=ls.BLOCKS, years=[2004], pools=["QUINELLA"], checkpoints=["t15"])
    assert keys(frame) == [
        k for k in _pair_keys({"t15"}) if k[0].startswith("jra:2004") and k[1] == "QUINELLA"
    ]
    assert len(frame) == len(ls.COMBOS)


@pytest.mark.parametrize(
    "asked", [["t7"], ["noon"], ["t0"], ["t65"], ["T5"], ["t5", "t7"], ["open", "close"]]
)
def test_load_pairs_refuses_a_checkpoint_off_the_grid(data: Path, asked: list[str]) -> None:
    ls.write_frame(data)
    ls.write_pairs(data)
    bad = [cp for cp in asked if cp not in ("t5", "open")]
    with pytest.raises(ValueError, match=re.escape(repr(bad))):
        load_pairs(blocks=ls.BLOCKS, checkpoints=asked)


def test_load_checkpoints_are_the_pair_grid_and_the_log_checkpoints() -> None:
    from horsetrack.countries.japan.frame import load
    from horsetrack.countries.japan.frame.blocks import logs, pairs

    assert set(load.CHECKPOINTS) == set(pairs.PAIR_CHECKPOINTS) | set(logs.CHECKPOINTS)
    assert set(GRID_ONLY) <= set(load.CHECKPOINTS)
