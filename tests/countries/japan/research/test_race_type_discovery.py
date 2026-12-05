"""Ticket #1031: the race-type search's discovery stage, `research/race_type_search.py`.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.race_type_search``:

- ``SearchSpec(family_id, ticket, options, columns=SEGMENT_COLUMNS, crossings=True, min_races,
  min_meetings, discovery_share=0.5, fdr_q=0.10, bar, seed)``; the tests pass every field by
  keyword. ``options`` is a tuple of ledger option ids (a within-race placebo twin, its ledger rows
  placebo True, is listed as its own option); ``bar`` is the confirmation bar's name (#1032's
  ``break_even``, ``beats_all_races`` or ``both``), which discovery only freezes.
- ``split_quarters(bets, share) -> pd.Series`` on ``bets.index``: per option, its scored quarters
  (calendar quarters of race_date holding one of its bets) in date order; the first
  max(1, floor(share x n)) are ``"discovery"``, the rest ``"confirmation"`` (a boolean Series is
  read as True for discovery).
- ``discover(bets, labels, spec, *, registry, out_dir) -> SearchDiscovery(table, survivors,
  tested, placebo_survivors)``. ``bets`` holds the ledger columns (`bet_ledger.LEDGER_COLUMNS`,
  one settled ticket a row, race_date a ``datetime.date``), ``labels`` is
  `race_types.history_labels`' format (race_id, race_date, checkpoint, every SEGMENT_COLUMNS
  column). Only the options of ``spec.options`` are searched.
- A cell's name is #1033's segment convention: its 'column:level' pairs joined by '&' (one pair,
  or two of different columns for a crossing; the order of the pairs is not pinned).
- ``table``: one row per (run, option, cell) listed, with at least the columns ``run`` ("real"
  for the real run, another value for the label placebo), ``option_id``, ``placebo`` (the
  option's ledger flag: a within-race twin), ``cell``, ``tested``, ``n_races`` and
  ``n_meetings`` (in the option's discovery window, races not tickets), ``return_per_100``,
  ``se_per_100`` (meeting-clustered), ``p_break_even`` (one-sided, H0 return <= 100),
  ``p_beats_all_races`` (one-sided, H0 return <= the option's return on its other races in the
  window), ``bh_break_even`` and ``bh_beats_all_races`` (Benjamini-Hochberg at fdr_q, each p
  separately). Every cell with a race of the option in its window is listed; one under the
  minimum is ``tested`` False with its honest counts and no BH survival.
- ``survivors``: the real run's surviving (option, cell)s, each with ``option_id`` and ``cell``;
  never a placebo twin's. ``tested``: the number of tested (option, cell) of the real run.
- Records: ``<family_id>-discovery`` (the real run) and ``<family_id>-placebo-discovery`` (the
  label placebo), both frozen, one record per tested (option, cell) with
  ``params['option_id']``, ``params['cell']`` (the name) and ``params['n_tested']`` (its
  option's tested count in that run), so each family's ``variant_count`` is its tested count and
  a cell under the minimum has no record. The ticket's outline says "one record per option";
  its test name and the epic ("every tested cell is a private row") need the count of tested
  cells as the family's variant count, which only a record per tested cell gives.
- Refused before anything is frozen, recorded or written: a bet on a holdout day, in either
  window (ValueError or RuntimeError); a missing ledger column, a bet without a label at its
  (race, checkpoint), or labels without a searched column (KeyError or ValueError); an out_dir
  inside the repository (``LicensedOutputInRepo``).
- A private report through ``write_report`` under out_dir; the command
  ``horsetrack japan race-types discover``.

Every bet and label is synthetic (``race_type_search_support``); each statistical test checks its
own premise with the support module's reference maths before it reads the result.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
from dataclasses import fields
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import race_type_search_support as S

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry, variant_count
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.research.race_types import SEGMENT_COLUMNS

TICKET = 1031
BAR = "break_even"
FAMILY = "japan-synth-plans-v1"  # the ledgers' own family
PLANTED = f"{FAMILY}/WIN-top1@T-11"
TWIN = f"{FAMILY}/WIN-top1@T-11/placebo"
NOISE = f"{FAMILY}/PLACE-top2@T-11"
UNLISTED = f"{FAMILY}/WIN-dirt@T-11"  # in the bets, never in a spec's options
OPTION_A, OPTION_B = f"{FAMILY}/A@T-11", f"{FAMILY}/B@T-11"
RACES_SEED, PLANTED_SEED, TWIN_SEED, NOISE_SEED = 31, 20, 520, 920
SIGNAL_P = 1e-6  # the planted cell's reference p values are below this
SE_TOLERANCE = 0.10  # a clustered SE within 10% of the reference (small-sample factors differ)

STAND_IN_START = date(2021, 6, 1)
STAND_IN_SEED = "t1031-stand-in-seed"


def search():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import race_type_search as module

    return module


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(path))
    return path


@pytest.fixture
def registry(tmp_path, data_dir) -> Registry:
    return Registry(tmp_path / "registry" / "japan.jsonl", holdout_log=tmp_path / "holdout.jsonl")


@pytest.fixture
def out_dir(data_dir) -> Path:
    return data_dir / "reports" / "race-types"


@pytest.fixture(autouse=True)
def no_holdout_open(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: discovery never opens the holdout")

    monkeypatch.setattr(holdout_module.LockedHoldout, "open", never)


def stand_in_rule(day: date) -> bool:
    """#71's rule under the stand-in definition, derived here."""
    digest = hashlib.sha256(f"{STAND_IN_SEED}:{day.isoformat()}".encode()).hexdigest()
    return day >= STAND_IN_START and int(digest, 16) % 2 == 0


@pytest.fixture
def stand_in_holdout(monkeypatch):
    """`core.eval.holdout` answers from the stand-in definition, however the module reaches it."""

    def definition(countries_dir, country):
        return STAND_IN_START, STAND_IN_SEED, ZoneInfo("Asia/Tokyo")

    monkeypatch.setattr(holdout_module, "_load_definition", definition)
    for d in S.SMALL_DAYS:
        assert not holdout_module.is_holdout_day("japan", d), d


def other_registry(registry: Registry, name: str) -> Registry:
    return Registry(registry.path.with_name(f"{name}.jsonl"), holdout_log=registry.holdout_log)


# --------------------------------------------------------------------------- ledgers


def planted_multiple(race) -> float:
    return 1.4 if S.is_planted(race) else 0.75


def unlisted_multiple(race) -> float:
    return 3.0 if race["surface"] == "dirt" else 0.5


def planted_ledgers() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bets, labels): the planted option, its within-race twin (noise at 0.75, placebo True), a
    pure-noise option and an option no spec lists, every race of 80 meetings over 8 quarters."""
    races = S.planted_races(seed=RACES_SEED)
    bets = pd.concat(
        [
            S.make_bets(
                races,
                family_id=FAMILY,
                option_id=PLANTED,
                multiple=planted_multiple,
                hit=0.8,
                seed=PLANTED_SEED,
            ),
            S.make_bets(
                races,
                family_id=FAMILY,
                option_id=TWIN,
                multiple=lambda r: 0.75,
                hit=0.4,
                seed=TWIN_SEED,
                placebo=True,
            ),
            S.make_bets(
                races,
                family_id=FAMILY,
                option_id=NOISE,
                multiple=lambda r: 0.75,
                hit=0.4,
                seed=NOISE_SEED,
                pool="PLACE",
            ),
            S.make_bets(
                races,
                family_id=FAMILY,
                option_id=UNLISTED,
                multiple=unlisted_multiple,
                hit=1.0,
                seed=1,
            ),
        ],
        ignore_index=True,
    )
    return bets, S.labels_of(races)


def small_ledgers() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bets, labels): option A, two tickets on every race of the small fixture, and option B,
    one ticket on each meeting's first four races only (different counts per option)."""
    races = small_races_cached()
    first_four = races[races["race_no"] <= 4]
    bets = pd.concat(
        [
            S.make_bets(
                races,
                family_id=FAMILY,
                option_id=OPTION_A,
                multiple=lambda r: 0.8,
                hit=0.5,
                seed=3,
                tickets=2,
            ),
            S.make_bets(
                first_four,
                family_id=FAMILY,
                option_id=OPTION_B,
                multiple=lambda r: 0.8,
                hit=0.5,
                seed=4,
            ),
        ],
        ignore_index=True,
    )
    return bets, S.labels_of(races)


_SMALL: list[pd.DataFrame] = []


def small_races_cached() -> pd.DataFrame:
    if not _SMALL:
        _SMALL.append(S.small_races(seed=7))
    return _SMALL[0].copy()


# --------------------------------------------------------------------------- helpers


def make_spec(family_id: str, options, **overrides):
    values = {
        "family_id": family_id,
        "ticket": TICKET,
        "options": tuple(options),
        "columns": S.PLANTED_COLUMNS,
        "crossings": True,
        "min_races": 20,
        "min_meetings": 8,
        "discovery_share": 0.5,
        "fdr_q": 0.10,
        "bar": BAR,
        "seed": 11,
    }
    values.update(overrides)
    values["columns"] = tuple(values["columns"])
    return search().SearchSpec(**values)


def small_spec(family_id: str, options=(OPTION_A, OPTION_B), **overrides):
    values = {
        "columns": ("class_group", "venue"),
        "crossings": False,
        "min_races": S.SMALL_MIN_RACES,
        "min_meetings": S.SMALL_MIN_MEETINGS,
    }
    values.update(overrides)
    return make_spec(family_id, options, **values)


def discover(bets, labels, spec, registry, out_dir):
    return search().discover(bets, labels, spec, registry=registry, out_dir=out_dir)


def real_rows(table: pd.DataFrame, option: str | None = None) -> pd.DataFrame:
    rows = table[table["run"] == "real"]
    return rows if option is None else rows[rows["option_id"] == option]


def label_rows(table: pd.DataFrame, option: str | None = None) -> pd.DataFrame:
    rows = table[table["run"] != "real"]
    assert rows["run"].nunique() == 1, "the label placebo is one run"
    return rows if option is None else rows[rows["option_id"] == option]


def by_cell(rows: pd.DataFrame) -> dict[frozenset, pd.Series]:
    out = {}
    for _, row in rows.iterrows():
        key = S.cell_key(row["cell"])
        assert key not in out, f"cell {row['cell']} listed twice for one option and run"
        out[key] = row
    return out


def survivor_keys(result) -> set[tuple[str, frozenset]]:
    return {(str(s.option_id), S.cell_key(s.cell)) for s in result.survivors}


def bh_true(rows: pd.DataFrame) -> pd.Series:
    return rows["bh_break_even"].astype(bool) | rows["bh_beats_all_races"].astype(bool)


def files_under(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


def assert_nothing_written(registry: Registry, out_dir: Path, family_id: str) -> None:
    assert registry.records() == []
    for stage in ("discovery", "placebo-discovery"):
        assert registry.frozen_spec_hash(f"{family_id}-{stage}") is None, stage
    assert files_under(out_dir) == []


def discovery_bets(bets: pd.DataFrame, option: str, share: float = 0.5) -> pd.DataFrame:
    rows = bets[bets["option_id"] == option]
    return rows[S.reference_discovery(rows, share)]


def sorted_table(table: pd.DataFrame) -> pd.DataFrame:
    keys = table["cell"].map(lambda c: "&".join(sorted(f"{a}:{b}" for a, b in S.cell_key(c))))
    out = table.assign(_key=keys).sort_values(["run", "option_id", "_key"], kind="stable")
    return out.drop(columns="_key").reset_index(drop=True)


# --------------------------------------------------------------------------- the interface


def test_the_spec_defaults_are_the_outline_s():
    module = search()
    spec = module.SearchSpec(
        family_id="japan-race-type-search-t1031-defaults",
        ticket=TICKET,
        options=(PLANTED,),
        min_races=30,
        min_meetings=10,
        bar=BAR,
        seed=1,
    )
    assert tuple(spec.columns) == SEGMENT_COLUMNS
    assert spec.crossings is True
    assert spec.discovery_share == pytest.approx(0.5)
    assert spec.fdr_q == pytest.approx(0.10)
    assert {f.name for f in fields(module.SearchDiscovery)} >= {
        "table",
        "survivors",
        "tested",
        "placebo_survivors",
    }


# --------------------------------------------------------------------------- DoD 1: signal vs noise


@pytest.mark.parametrize("case", ["planted", "pure-noise"])
def test_a_planted_race_type_survives_and_noise_does_not(case, registry, out_dir):
    bets, labels = planted_ledgers()
    options = (PLANTED, TWIN) if case == "planted" else (NOISE,)
    columns = S.PLANTED_COLUMNS
    # the premise, from the test's own maths on each option's discovery bets
    ref: dict[str, dict] = {}
    for option in options:
        mine = discovery_bets(bets, option)
        cells = S.reference_cells(
            labels[labels["race_id"].isin(set(mine["race_id"]))], columns, crossings=True
        )
        ref[option] = {k: (races, S.reference_stats(mine, races)) for k, races in cells.items()}
        assert mine["race_date"].map(S.quarter_of).nunique() == 4
        assert mine["meeting_id"].nunique() == 40
    for which in ("p_break_even", "p_beats_all_races"):
        keys = [(o, k) for o in options for k in ref[o]]
        ps = [ref[o][k][1][which] for o, k in keys]
        mask = S.bh(ps, 2 * 0.10)  # twice q: no threshold the module uses reaches the noise
        noise = [(o, k) for (o, k), m in zip(keys, mask, strict=True) if m]
        if case == "planted":
            assert ref[PLANTED][S.PLANTED_CELL][1][which] < SIGNAL_P
            assert all(o == PLANTED and S.overlaps_planted(k) for o, k in noise), noise
            for k, (_, stats) in ref[PLANTED].items():
                if not S.overlaps_planted(k):
                    assert stats[which] > 0.5, (k, which)
        else:
            assert noise == []

    family = f"japan-race-type-search-t1031-{case}"
    result = discover(bets.copy(), labels.copy(), make_spec(family, options), registry, out_dir)

    table = result.table
    assert isinstance(table, pd.DataFrame)
    assert set(table["option_id"]) == set(options)  # only the spec's options are searched
    real = real_rows(table)
    found = survivor_keys(result)  # well-formed names, parsed
    for option in options:
        rows = by_cell(real_rows(table, option))
        for key, (races, stats) in ref[option].items():
            row = rows[key]
            assert bool(row["tested"])
            assert int(row["n_races"]) == len(races)
            assert int(row["n_meetings"]) == int(stats["n_meetings"])
            assert float(row["return_per_100"]) == pytest.approx(stats["return_per_100"], rel=1e-9)
            se = float(row["se_per_100"])
            assert se == pytest.approx(stats["se_per_100"], rel=SE_TOLERANCE)
            # one-sided: under 0.5 when the return is clearly above 100, over 0.5 when below
            gap = stats["return_per_100"] - 100.0
            if abs(gap) > 0.5 * stats["se_per_100"]:
                assert (float(row["p_break_even"]) < 0.5) == (gap > 0), row["cell"]
    if case == "planted":
        planted = by_cell(real_rows(table, PLANTED))[S.PLANTED_CELL]
        assert bool(planted["bh_break_even"]) and bool(planted["bh_beats_all_races"])
        assert (PLANTED, S.PLANTED_CELL) in found
        assert all(o == PLANTED and S.overlaps_planted(k) for o, k in found), found
        survived = real[bh_true(real)]
        assert all(
            o == PLANTED and S.overlaps_planted(S.cell_key(c))
            for o, c in zip(survived["option_id"], survived["cell"], strict=True)
        )
        assert not bh_true(real_rows(table, TWIN)).any()
    else:
        assert found == set()
        assert not bh_true(real).any()
    reports = files_under(out_dir)
    assert reports, "no private report was written under out_dir"
    assert any(options[0] in p.read_text(encoding="utf-8") for p in reports)


# --------------------------------------------------------------------------- DoD 2: the window


def test_confirmation_window_bets_are_never_read(registry, out_dir):
    bets, labels = planted_ledgers()
    options = (PLANTED, TWIN)
    family = "japan-race-type-search-t1031-window"
    later = pd.Series(False, index=bets.index)
    for option in options:
        rows = bets["option_id"] == option
        later |= rows & ~S.reference_discovery(bets[rows], 0.5).reindex(bets.index, fill_value=True)
    assert later.any() and (bets.loc[later, "race_date"] >= date(2019, 1, 1)).all()

    def garbled(mask: pd.Series) -> pd.DataFrame:
        out = bets.copy()
        out.loc[mask, "paid"] = out.loc[mask, "paid"] * 37.0 + 1e5
        out.loc[mask, "stake"] = 1.0
        out.loc[mask, "combination"] = "garbage"
        return out

    clean = discover(bets.copy(), labels.copy(), make_spec(family, options), registry, out_dir)
    dirty = discover(
        garbled(later),
        labels.copy(),
        make_spec(family, options),
        other_registry(registry, "dirty"),
        out_dir.with_name("dirty-reports"),
    )
    pd.testing.assert_frame_equal(sorted_table(dirty.table), sorted_table(clean.table))
    assert survivor_keys(dirty) == survivor_keys(clean)
    assert dirty.tested == clean.tested

    # the control: the same garbage in the discovery window does change the table
    earlier = bets["option_id"].isin(options) & ~later
    read = discover(
        garbled(earlier),
        labels.copy(),
        make_spec(family, options),
        other_registry(registry, "control"),
        out_dir.with_name("control-reports"),
    )
    before = by_cell(real_rows(clean.table, PLANTED))[S.PLANTED_CELL]["return_per_100"]
    after = by_cell(real_rows(read.table, PLANTED))[S.PLANTED_CELL]["return_per_100"]
    assert float(after) != pytest.approx(float(before), rel=1e-6)


@pytest.mark.parametrize(
    ("share", "expected_a", "expected_b"),
    [(0.5, 4, 3), (0.25, 2, 1), (0.75, 6, 5), (0.1, 1, 1)],
    ids=["half", "quarter", "three-quarters", "at-least-one"],
)
def test_each_option_splits_its_own_scored_quarters(share, expected_a, expected_b):
    # A: 8 scored quarters 2018-Q1..2019-Q4; B: 7 scored quarters with gaps from 2018-Q2; C: one
    a_quarters = S.quarters((2018, 1), 8)
    b_quarters = [(2018, 2), (2018, 3), (2019, 1), (2019, 2), (2019, 3), (2020, 1), (2020, 4)]
    rows = []
    for option, qs in ((OPTION_A, a_quarters), (OPTION_B, b_quarters), ("C", [(2019, 2)])):
        for year, q in qs:  # each quarter's first and last day and one between
            for day in (
                S.quarter_start(year, q),
                S.quarter_days(year, q, 3)[2],
                S.quarter_end(year, q),
            ):
                rows.append({"option_id": option, "race_date": day, "race_id": f"{option}{day}"})
    frame = pd.DataFrame(rows)
    bets = pd.DataFrame(
        {
            "family_id": FAMILY,
            "option_id": frame["option_id"],
            "race_id": frame["race_id"],
            "race_date": frame["race_date"],
            "meeting_id": frame["race_date"].astype(str) + "-Tokyo",
            "checkpoint": 11,
            "pool": "WIN",
            "combination": "1",
            "stake": 100.0,
            "paid": 0.0,
            "placebo": False,
        }
    )
    rng = np.random.default_rng(5)
    bets = bets.iloc[rng.permutation(len(bets))]  # not in date order
    bets.index = pd.Index([f"row{i}" for i in rng.permutation(len(bets))])

    split = search().split_quarters(bets.copy(), share)

    assert isinstance(split, pd.Series)
    assert split.index.equals(bets.index)
    if split.dtype == bool:
        early = split
    else:
        assert set(split.astype(str)) <= {"discovery", "confirmation"}
        early = split.astype(str) == "discovery"
    quarter = bets["race_date"].map(S.quarter_of)
    for option, qs, n_early in (
        (OPTION_A, a_quarters, expected_a),
        (OPTION_B, b_quarters, expected_b),
        ("C", [(2019, 2)], 1),
    ):
        mine = bets["option_id"] == option
        assert set(quarter[mine & early]) == set(qs[:n_early]), option
        assert set(quarter[mine & ~early]) == set(qs[n_early:]), option
    if share == 0.5:  # the ticket's figures: 8 quarters split 4 and 4, 7 split 3 and 4
        assert quarter[(bets["option_id"] == OPTION_A) & early].nunique() == 4
        assert quarter[(bets["option_id"] == OPTION_A) & ~early].nunique() == 4
        assert quarter[(bets["option_id"] == OPTION_B) & early].nunique() == 3
        assert quarter[(bets["option_id"] == OPTION_B) & ~early].nunique() == 4
        # 2019-Q1 is A's confirmation and B's discovery: each option splits its own quarters
        q1 = quarter == (2019, 1)
        assert not early[q1 & (bets["option_id"] == OPTION_A)].any()
        assert early[q1 & (bets["option_id"] == OPTION_B)].all()
    assert S.reference_discovery(bets, share).equals(early.astype(bool))


# --------------------------------------------------------------------------- cells and counts


@pytest.mark.parametrize("crossings", [False, True], ids=["singles", "with-crossings"])
def test_cells_under_the_minimum_are_listed_not_tested(crossings, registry, out_dir):
    bets, labels = small_ledgers()
    columns = ("class_group", "venue")
    family = f"japan-race-type-search-t1031-minimum-{int(crossings)}"

    result = discover(bets, labels, small_spec(family, crossings=crossings), registry, out_dir)

    real = real_rows(result.table)
    expected_tested = 0
    for option in (OPTION_A, OPTION_B):
        mine = bets[bets["option_id"] == option]
        counts = S.reference_counts(mine, labels, columns, crossings=crossings)
        rows = by_cell(real_rows(result.table, option))
        assert set(counts) <= set(rows), set(counts) - set(rows)
        for key, row in rows.items():
            n_races, n_meetings = counts.get(key, (0, 0))
            assert int(row["n_races"]) == n_races, (option, row["cell"])
            assert int(row["n_meetings"]) == n_meetings, (option, row["cell"])
            tested = n_races >= S.SMALL_MIN_RACES and n_meetings >= S.SMALL_MIN_MEETINGS
            assert bool(row["tested"]) == tested, (option, row["cell"])
            if not tested:
                assert not bool(row["bh_break_even"]) and not bool(row["bh_beats_all_races"])
            assert len(key) <= (2 if crossings else 1)
        expected_tested += sum(
            1
            for n_races, n_meetings in counts.values()
            if n_races >= S.SMALL_MIN_RACES and n_meetings >= S.SMALL_MIN_MEETINGS
        )
    # the fixture's named boundaries, for option A (two tickets a race: races, not tickets)
    a = by_cell(real_rows(result.table, OPTION_A))
    graded, opened = (
        a[frozenset({("class_group", "graded")})],
        a[frozenset({("class_group", "open")})],
    )
    debut, niigata = a[frozenset({("class_group", "debut")})], a[frozenset({("venue", "Niigata")})]
    assert (int(graded["n_races"]), int(graded["n_meetings"]), bool(graded["tested"])) == (
        3,
        3,
        False,
    )
    assert (int(opened["n_races"]), int(opened["n_meetings"]), bool(opened["tested"])) == (
        5,
        3,
        True,
    )
    assert (int(debut["n_races"]), int(debut["n_meetings"]), bool(debut["tested"])) == (4, 4, False)
    assert (int(niigata["n_races"]), int(niigata["n_meetings"]), bool(niigata["tested"])) == (
        6,
        2,
        False,
    )
    assert result.tested == expected_tested == int(real["tested"].astype(bool).sum())
    assert registry.family_size(f"{family}-discovery") == expected_tested


def test_crossings_of_two_columns_are_tested(registry, out_dir):
    bets, labels = small_ledgers()
    columns = ("class_group", "fav_band", "surface")  # race class x odds band, as the owner asked
    a = bets[bets["option_id"] == OPTION_A]
    counts = S.reference_counts(a, labels, columns, crossings=True)
    crossed = {k for k, (n, m) in counts.items() if len(k) == 2 and n >= 5 and m >= 3}
    assert any({c for c, _ in k} == {"class_group", "fav_band"} for k in crossed)

    on = discover(
        bets,
        labels,
        small_spec("japan-race-type-search-t1031-crossed", columns=columns, crossings=True),
        registry,
        out_dir,
    )
    off = discover(
        bets,
        labels,
        small_spec("japan-race-type-search-t1031-uncrossed", columns=columns, crossings=False),
        registry,
        out_dir,
    )

    rows = by_cell(real_rows(on.table, OPTION_A))
    cells = S.reference_cells(labels, columns, crossings=True)
    for key in crossed:
        row = rows[key]
        assert bool(row["tested"]), row["cell"]
        assert int(row["n_races"]) == counts[key][0]
        assert float(row["return_per_100"]) == pytest.approx(
            S.reference_return(a, cells[key]), rel=1e-9
        )
    for key in rows:  # pairs of two different columns, never more
        assert len(key) in (1, 2) and len({c for c, _ in key}) == len(key)
    singles = {k for k in counts if len(k) == 1}
    assert {k for k in rows if len(k) == 1} >= singles
    off_rows = by_cell(real_rows(off.table, OPTION_A))
    assert all(len(k) == 1 for k in off_rows)
    tested_singles = sum(
        1
        for o in (OPTION_A, OPTION_B)
        for n, m in S.reference_counts(
            bets[bets["option_id"] == o], labels, columns, crossings=False
        ).values()
        if n >= 5 and m >= 3
    )
    tested_all = sum(
        1
        for o in (OPTION_A, OPTION_B)
        for n, m in S.reference_counts(
            bets[bets["option_id"] == o], labels, columns, crossings=True
        ).values()
        if n >= 5 and m >= 3
    )
    assert off.tested == tested_singles
    assert on.tested == tested_all > tested_singles


def test_the_default_search_crosses_race_class_with_the_odds_band(registry, out_dir):
    bets, labels = small_ledgers()
    spec = search().SearchSpec(
        family_id="japan-race-type-search-t1031-default-columns",
        ticket=TICKET,
        options=(OPTION_A,),
        min_races=S.SMALL_MIN_RACES,
        min_meetings=S.SMALL_MIN_MEETINGS,
        bar=BAR,
        seed=11,
    )
    a = bets[bets["option_id"] == OPTION_A]
    counts = S.reference_counts(a, labels, SEGMENT_COLUMNS, crossings=True)

    result = discover(bets, labels, spec, registry, out_dir)

    rows = by_cell(real_rows(result.table, OPTION_A))
    class_by_odds = {k for k in counts if {c for c, _ in k} == {"class_group", "fav_band"}}
    assert class_by_odds and class_by_odds <= set(rows)
    for key in class_by_odds:
        assert int(rows[key]["n_races"]) == counts[key][0]
    tested = {k for k, (n, m) in counts.items() if n >= 5 and m >= 3}
    assert {k for k, row in rows.items() if bool(row["tested"])} == tested
    assert result.tested == len(tested)


# --------------------------------------------------------------------------- DoD 3: the placebos


def test_the_label_placebo_permutes_labels_within_race_day(registry, out_dir):
    bets, labels = planted_ledgers()
    family = "japan-race-type-search-t1031-label-placebo"
    runs = {}
    for name, seed in (("first", 11), ("again", 11), ("reseeded", 12)):
        runs[name] = discover(
            bets.copy(),
            labels.copy(),
            make_spec(f"{family}-{name}", (PLANTED,), seed=seed),
            other_registry(registry, name),
            out_dir.with_name(f"{name}-reports"),
        )
    table = runs["first"].table
    real, placebo = by_cell(real_rows(table, PLANTED)), by_cell(label_rows(table, PLANTED))
    assert set(placebo) == set(real)

    # the going is one level a race day: permuted within the day, its cells keep their races
    for level in ("good", "soft"):
        key = frozenset({("going", level)})
        for column in ("n_races", "n_meetings"):
            assert int(placebo[key][column]) == int(real[key][column]), (level, column)
        assert float(placebo[key]["return_per_100"]) == pytest.approx(
            float(real[key]["return_per_100"]), rel=1e-12
        )
    # each day keeps its count of each class: the class cells keep their sizes
    for level in ("maiden", "c1", "c2"):
        key = frozenset({("class_group", level)})
        assert int(placebo[key]["n_races"]) == int(real[key]["n_races"]), level
    # but the labels moved between the day's races: the planted cell's races are not its own
    planted = placebo[S.PLANTED_CELL]
    assert float(planted["return_per_100"]) < float(real[S.PLANTED_CELL]["return_per_100"]) - 10
    assert not bool(planted["bh_break_even"]) and not bool(planted["bh_beats_all_races"])

    # the seed sets the permutation; the real run does not depend on it
    def label_table(name):
        return sorted_table(label_rows(runs[name].table)).drop(columns="run")

    pd.testing.assert_frame_equal(label_table("again"), label_table("first"))
    kept = ["option_id", "cell", "tested", "n_races", "n_meetings", "return_per_100"]
    for name in ("again", "reseeded"):
        pd.testing.assert_frame_equal(
            sorted_table(real_rows(runs[name].table))[kept], sorted_table(real_rows(table))[kept]
        )
    reseeded = by_cell(label_rows(runs["reseeded"].table, PLANTED))
    assert float(reseeded[S.PLANTED_CELL]["return_per_100"]) != pytest.approx(
        float(planted["return_per_100"]), rel=1e-9
    )


def test_both_placebos_run_the_same_pipeline(registry, out_dir):
    bets, labels = planted_ledgers()
    family = "japan-race-type-search-t1031-placebos"

    result = discover(
        bets.copy(), labels.copy(), make_spec(family, (PLANTED, TWIN)), registry, out_dir
    )

    table = result.table
    stat_columns = ("return_per_100", "se_per_100", "p_break_even", "p_beats_all_races")
    # the within-race twin is searched as its own option, flagged a placebo
    assert set(real_rows(table)["option_id"]) == {PLANTED, TWIN}
    assert real_rows(table, TWIN)["placebo"].astype(bool).all()
    assert not real_rows(table, PLANTED)["placebo"].astype(bool).any()
    planted, twin = by_cell(real_rows(table, PLANTED)), by_cell(real_rows(table, TWIN))
    assert set(twin) == set(planted)  # the same races, so the same cells and counts
    twin_bets = discovery_bets(bets, TWIN)
    for key, row in twin.items():
        for column in ("tested", "n_races", "n_meetings"):
            assert row[column] == planted[key][column], (row["cell"], column)
        if bool(row["tested"]):
            for column in stat_columns:
                assert math.isfinite(float(row[column])), (row["cell"], column)
            races = S.reference_cells(
                labels[labels["race_id"].isin(set(twin_bets["race_id"]))],
                S.PLANTED_COLUMNS,
                crossings=True,
            )[key]
            assert float(row["return_per_100"]) == pytest.approx(
                S.reference_return(twin_bets, races), rel=1e-9
            )
    assert all(o != TWIN for o, _ in survivor_keys(result))
    assert (PLANTED, S.PLANTED_CELL) in survivor_keys(result)

    # the label placebo: every option, every listed cell, the same statistics and screens
    placebo = label_rows(table)
    assert set(placebo["option_id"]) == {PLANTED, TWIN}
    assert set(placebo["cell"].map(S.cell_key)) >= {k for k in planted if len(k) == 1}
    tested = placebo[placebo["tested"].astype(bool)]
    assert len(tested) > 0
    for column in stat_columns:
        assert np.isfinite(tested[column].to_numpy(dtype=float)).all(), column
    assert len(placebo[bh_true(placebo)]) < len(
        real_rows(table, PLANTED)[bh_true(real_rows(table, PLANTED))]
    )

    # both runs frozen and recorded: every tested row of either run is one record
    for stage in ("discovery", "placebo-discovery"):
        assert registry.frozen_spec_hash(f"{family}-{stage}") is not None, stage
        assert registry.family_size(f"{family}-{stage}") > 0, stage
    total = registry.family_size(f"{family}-discovery") + registry.family_size(
        f"{family}-placebo-discovery"
    )
    assert total == int(table["tested"].astype(bool).sum())
    assert result.placebo_survivors is not None


# --------------------------------------------------------------------------- DoD 4: the counts


@pytest.mark.parametrize(
    ("columns", "crossings", "min_races", "min_meetings"),
    [
        (("class_group", "venue"), False, 5, 3),
        (("class_group", "venue"), True, 5, 3),
        (("class_group", "surface", "fav_band"), True, 10, 4),
        (("venue", "class_group"), False, 1, 1),
    ],
    ids=["two-singles", "two-crossed", "three-crossed", "every-cell"],
)
def test_variant_count_is_every_tested_cell(
    columns, crossings, min_races, min_meetings, registry, out_dir
):
    bets, labels = small_ledgers()
    family = f"japan-race-type-search-t1031-count-{len(columns)}{int(crossings)}{min_races}"
    expected: dict[str, set] = {}
    for option in (OPTION_A, OPTION_B):
        mine = bets[bets["option_id"] == option]
        expected[option] = set(
            S.reference_tested(
                mine,
                labels,
                columns,
                crossings=crossings,
                min_races=min_races,
                min_meetings=min_meetings,
            )
        )
    n = sum(len(v) for v in expected.values())
    assert n > 0 and len(expected[OPTION_A]) != len(expected[OPTION_B])

    result = discover(
        bets,
        labels,
        small_spec(
            family,
            columns=columns,
            crossings=crossings,
            min_races=min_races,
            min_meetings=min_meetings,
        ),
        registry,
        out_dir,
    )

    assert result.tested == n
    records = registry.records(f"{family}-discovery")
    assert variant_count(records) == n
    assert registry.family_size(f"{family}-discovery") == n
    assert len(records) == n
    assert {r.ticket for r in records} == {TICKET}
    named = [(str(r.params["option_id"]), S.cell_key(r.params["cell"])) for r in records]
    assert len(set(named)) == n
    assert set(named) == {(o, k) for o, keys in expected.items() for k in keys}
    for record in records:
        option = str(record.params["option_id"])
        assert record.params["n_tested"] == len(expected[option]), option
    # the label placebo's family counts its own tested cells the same way
    placebo = registry.records(f"{family}-placebo-discovery")
    placebo_tested = int(label_rows(result.table)["tested"].astype(bool).sum())
    assert variant_count(placebo) == placebo_tested == len(placebo)
    for record in placebo:
        option = str(record.params["option_id"])
        mine = label_rows(result.table, option)
        assert record.params["n_tested"] == int(mine["tested"].astype(bool).sum()), option


# --------------------------------------------------------------------------- refusals


def _first(days, rule) -> date:
    return next(d for d in days if rule(d))


def _days(first: date, last: date) -> list[date]:
    return [date.fromordinal(o) for o in range(first.toordinal(), last.toordinal() + 1)]


@pytest.mark.parametrize(
    "case", ["held-day-in-discovery", "held-day-in-confirmation", "out-dir-in-repo"]
)
def test_holdout_days_and_an_out_dir_in_the_repository_are_refused(
    case, registry, out_dir, stand_in_holdout
):
    june = _days(date(2021, 6, 1), date(2021, 6, 30))  # 2021-Q2, the small fixture's quarter
    autumn = _days(date(2021, 10, 1), date(2021, 12, 31))  # 2021-Q4
    held = {
        "held-day-in-discovery": _first(june, stand_in_rule),
        "held-day-in-confirmation": _first(autumn, stand_in_rule),
    }
    open_day = _first(june, lambda d: not stand_in_rule(d))
    for day in held.values():
        assert holdout_module.is_holdout_day("japan", day), day
    assert not holdout_module.is_holdout_day("japan", open_day)
    bets, labels = small_ledgers()

    def with_race(day: date) -> tuple[pd.DataFrame, pd.DataFrame]:
        race = S.extra_race(day, seed=day.toordinal())
        extra = S.make_bets(
            race,
            family_id=FAMILY,
            option_id=OPTION_A,
            multiple=lambda r: 0.8,
            hit=0.5,
            seed=9,
            tickets=2,
        )
        return (
            pd.concat([bets, extra], ignore_index=True),
            pd.concat([labels, S.labels_of(race)], ignore_index=True),
        )

    family = f"japan-race-type-search-t1031-refused-{case}"
    # the control: a development day after the stand-in start is read like any other
    ok_bets, ok_labels = with_race(open_day)
    control = discover(
        ok_bets,
        ok_labels,
        small_spec(f"{family}-control"),
        other_registry(registry, "ok"),
        out_dir.with_name("ok-reports"),
    )
    assert control.tested > 0

    if case == "out-dir-in-repo":
        inside = env.repo_root() / "race-type-1031-report-must-not-exist"
        assert not inside.exists()
        try:
            with pytest.raises(LicensedOutputInRepo):
                discover(bets, labels, small_spec(family), registry, inside)
            assert files_under(inside) == []
            assert_nothing_written(registry, out_dir, family)
        finally:
            shutil.rmtree(inside, ignore_errors=True)
        return

    tainted_bets, tainted_labels = with_race(held[case])
    with pytest.raises((ValueError, RuntimeError)) as info:
        discover(tainted_bets, tainted_labels, small_spec(family), registry, out_dir)
    assert not isinstance(info.value, LicensedOutputInRepo)
    assert_nothing_written(registry, out_dir, family)


@pytest.mark.parametrize(
    "case",
    [
        "no-meeting-id",
        "no-placebo",
        "no-paid",
        "a-bet-without-a-label",
        "a-label-at-another-checkpoint",
        "labels-without-a-searched-column",
    ],
)
def test_a_missing_ledger_column_or_label_is_refused(case, registry, out_dir):
    bets, labels = small_ledgers()
    race = bets.loc[bets["option_id"] == OPTION_B, "race_id"].iloc[5]
    if case == "no-meeting-id":
        bets = bets.drop(columns="meeting_id")
    elif case == "no-placebo":
        bets = bets.drop(columns="placebo")
    elif case == "no-paid":
        bets = bets.drop(columns="paid")
    elif case == "a-bet-without-a-label":
        labels = labels[labels["race_id"] != race]
    elif case == "a-label-at-another-checkpoint":
        labels = labels.copy()
        labels.loc[labels["race_id"] == race, "checkpoint"] = 6
    else:
        labels = labels.drop(columns="venue")
    family = f"japan-race-type-search-t1031-missing-{case}"

    with pytest.raises((KeyError, ValueError)):
        discover(bets, labels, small_spec(family), registry, out_dir)
    assert_nothing_written(registry, out_dir, family)


# --------------------------------------------------------------------------- the command


def test_the_race_types_discover_command_is_registered(data_dir):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    def plain(output: str) -> str:
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)

    group = CliRunner().invoke(app, ["japan", "race-types", "--help"])
    assert group.exit_code == 0, plain(group.output)
    assert "discover" in plain(group.output)
    command = CliRunner().invoke(app, ["japan", "race-types", "discover", "--help"])
    assert command.exit_code == 0, plain(command.output)


# --------------------------------------------------------------------------- review round 1


def test_discovery_reads_the_registry_a_fixed_number_of_times(registry, out_dir, monkeypatch):
    """One batched write per family: the registry is parsed a fixed number of times whatever the
    number of tested cells, and a rerun adds no record."""
    from horsetrack.core.eval import registry as registry_module

    bets, labels = small_ledgers()
    configs = {
        "singles": {"columns": ("class_group", "venue"), "crossings": False},
        "crossed": {
            "columns": ("class_group", "surface", "fav_band"),
            "crossings": True,
            "min_races": 10,
            "min_meetings": 4,
        },
    }
    calls = {"parse": 0}
    real_parse = registry_module._parse

    def counting_parse(data):
        calls["parse"] += 1
        return real_parse(data)

    monkeypatch.setattr(registry_module, "_parse", counting_parse)
    counts: dict[tuple[str, str], int] = {}
    tested: dict[str, int] = {}
    for name, overrides in configs.items():
        target = other_registry(registry, f"reads-{name}")
        family = f"japan-race-type-search-t1031-reads-{name}"
        for attempt in ("first", "again"):
            calls["parse"] = 0
            result = discover(
                bets,
                labels,
                small_spec(family, **overrides),
                target,
                out_dir.with_name(f"reads-{name}-{attempt}"),
            )
            counts[(name, attempt)] = calls["parse"]
            tested[name] = result.tested
            assert len(target.records(f"{family}-discovery")) == result.tested, (name, attempt)
        target.verify()

    assert tested["crossed"] >= tested["singles"] + 10, tested  # the premise: many more cells
    for attempt in ("first", "again"):
        assert counts[("singles", attempt)] == counts[("crossed", attempt)], counts
    assert max(counts.values()) <= 10, counts


# the frame's board_t<k> blocks (frame/checkpoints.MINUTES): #1199's grid, every 5 minutes from 60
# to 5, then 4 to 1, and the legacy 11 and 6
BOARDED = (60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 4, 3, 2, 1, 11, 6)
UNBOARDED_FAMILY = "japan-synth-coplacer-refine-v1"


def write_ledger_file(bets: pd.DataFrame, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from horsetrack.countries.japan.research.bet_ledger import SCHEMA

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(bets, schema=SCHEMA, preserve_index=False), path)


@pytest.mark.parametrize("k", [7, 12, 90])
def test_the_command_refuses_a_ledger_checkpoint_without_a_t_k_board(k, data_dir, monkeypatch):
    from typer.testing import CliRunner

    from horsetrack.cli import app
    from horsetrack.countries.japan.research import race_types

    assert k not in BOARDED
    races = small_races_cached()
    boarded = S.make_bets(
        races, family_id=FAMILY, option_id=OPTION_A, multiple=lambda r: 0.8, hit=0.5, seed=3
    )
    unboarded = S.make_bets(
        races,
        family_id=UNBOARDED_FAMILY,
        option_id=f"{UNBOARDED_FAMILY}/PLACE-pair-am",
        multiple=lambda r: 0.8,
        hit=0.5,
        seed=5,
        checkpoint=k,
    )
    ledgers = data_dir / "reports" / "ledgers"
    write_ledger_file(boarded, ledgers / f"{FAMILY}-0123456789ab.parquet")
    write_ledger_file(unboarded, ledgers / f"{UNBOARDED_FAMILY}-ba9876543210.parquet")

    asked: list[list[int]] = []

    def history_labels(years, *, checkpoints=(11, 6)):
        ks = [int(c) for c in checkpoints]
        asked.append(ks)
        missing = [c for c in ks if c not in BOARDED]
        if missing:  # as the real frame answers: no such board column
            raise KeyError(f"no frame column ['board_t{missing[0]}_win_odds']")
        return pd.concat([S.labels_of(races, c) for c in ks], ignore_index=True)

    monkeypatch.setattr(race_types, "history_labels", history_labels)

    def plain(result) -> str:
        text = result.output + (getattr(result, "stderr", "") or "")
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)

    family = f"japan-race-type-search-t1031-unboarded-{k}"
    refused = CliRunner().invoke(app, ["japan", "race-types", "discover", "--family", family])
    text = plain(refused)

    assert refused.exit_code != 0, text
    assert isinstance(refused.exception, SystemExit), repr(refused.exception)
    assert re.search(rf"(?<![0-9])T-{k}(?![0-9])|checkpoints?\W{{0,3}}{k}(?![0-9])", text), text
    assert UNBOARDED_FAMILY in text, text  # the ledger: its family, option or file
    assert any(flag in text for flag in ("--ledgers", "--options", "--labels")), text
    assert all(k not in ks for ks in asked), asked
    registry_file = data_dir / "registry" / "japan.jsonl"
    if registry_file.exists():
        held = Registry(registry_file, holdout_log=data_dir / "unused-holdout.jsonl")
        assert held.records() == []
        for stage in ("discovery", "placebo-discovery"):
            assert held.frozen_spec_hash(f"{family}-{stage}") is None, stage
    assert files_under(data_dir / "reports" / "race-types") == []

    if k != 2:
        return
    # the control: --options keeps the boarded ledger only, and it runs
    control = CliRunner().invoke(
        app,
        [
            "japan",
            "race-types",
            "discover",
            "--family",
            f"{family}-control",
            "--options",
            OPTION_A,
            "--min-races",
            str(S.SMALL_MIN_RACES),
            "--min-meetings",
            str(S.SMALL_MIN_MEETINGS),
        ],
    )
    assert control.exit_code == 0, plain(control)
    assert all(k not in ks for ks in asked), asked
    assert files_under(data_dir / "reports" / "race-types") != []
