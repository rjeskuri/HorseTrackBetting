"""Ticket #1032: the race-type search's confirmation stage, `research/race_type_search.py`.

Contract pinned here, in ``horsetrack.countries.japan.research.race_type_search`` beside #1031's
discovery half (the owner's tiered bar, epic #1022's second-round answers, binding):

- ``confirmation_spec(spec, discovery, *, n_boot=1000) -> dict``: plain JSON, the body the caller
  freezes on ``<family_id>-confirmation``. It holds the survivors, the cells, the bar
  (``spec.bar``), the confirmation minimums (the discovery spec's ``min_races`` and
  ``min_meetings``) and the bootstrap (n_boot, the spec's seed, D7's level), so changing any of
  them changes the body. Equal inputs give an equal body.
- ``confirm(bets, labels, spec, discovery, *, registry, out_dir, n_boot=1000, stacks)
  -> SearchConfirmation``:
  - refused (ValueError, e.g. a ``FamilyNotFrozen``, or RuntimeError) unless
    ``<family_id>-confirmation`` is frozen with exactly ``confirmation_spec(spec, discovery,
    n_boot=n_boot)``; refused on a bet on a holdout day (D14) and on an ``out_dir`` inside the
    repository (``LicensedOutputInRepo``, D21). A refusal records, writes and points nothing.
  - ``stacks``: a mapping of every option of ``spec.options`` to the stack member its bets read
    (the name a stack export carries, e.g. 'stack_c4_v2') or None for an option that needs no
    model.
  - one record per option of ``spec.options`` (a within-race twin included) on
    ``<family_id>-confirmation``, ``params['option_id']`` the option; per tested cell of the
    discovery's real run with a confirmation race, fold 'confirmation' metrics
    ``return_per_100[<cell>]`` (n its races, with its one-sided bounds), ``se_per_100[<cell>]``
    (meeting-clustered) and ``n_meetings[<cell>]``. Only the option's confirmation-window bets
    (``split_quarters``) are read. A cell name inside the brackets is #1033's convention (the
    order of a crossing's pairs is not pinned).
  - ``SearchConfirmation.short_list``: one entry per real discovery survivor, a mapping or an
    object with ``option_id``, ``cell``, ``family`` (the option's ledger family_id),
    ``checkpoint``, ``pool``, ``status``, ``discovery`` and ``confirmation`` (each with
    ``return_per_100`` and ``n_races``) and ``live`` (a bool).
  - status: 'provisional' when the survivor has fewer confirmation races or meetings than the
    frozen minimums, whatever its figures; else 'confirmed' when the bar freezes the break-even
    tier ('break_even', 'both') and the confirmation return's one-sided lower bound is above 100;
    else 'promising' when the bar freezes the paired tier ('beats_all_races', 'both') and the
    paired lower bound against the option's other confirmation races is above 0; else
    'not_confirmed'. 'confirmed' never means less than the break-even bound.
  - live: True for an option whose stack is None; for a stack, True only when it is the 'member'
    of the live fit file that the pointer's 'ensemble' entry names
    (``models/v0/loader.current_pointer()``); no pointer, no 'ensemble' entry or a missing fit
    file gives False. An option missing from ``stacks`` is refused or never live.
  - writes the short list to ``out_dir/short-list-<12 hex>.json`` (its entries as a JSON list, or
    the one list of entries a JSON object holds) and sets the pointer's 'race_types' entry
    {"file": the short list (absolute, or relative to the pointer's folder), "spec_hash": the
    confirmation family's frozen hash}; every other pointer entry and file stays as it was, and
    ``load_shadow_models`` still loads it.
- ``stack_win_bets(stack, frame, *, ks) -> DataFrame``: a stack export (race_id, horse_id,
  member '<stack>-t<k>', logp, p, member_fold, member_train_end) joined to the frame's rows
  (race_id, horse_id, horse_no, race_date, meeting_id, checkpoint, won, win_dividend, ln_q_proj,
  starter) as ledger bets (``bet_ledger.LEDGER_COLUMNS``): one option per k, a Win ticket on
  every runner with p / exp(ln_q_proj) >= k (``mining.win_bets``), combination its horse number,
  paid the win dividend per 100 yen staked when it won, the stake back when it was scratched
  after the decision, else 0. Two stacks' bets never share an option id.
- The leaderboard (``leaderboard_backfill.legacy_rows``): every tested (option, cell) is one
  non-descriptive row of the confirmation family, its segment the cell and its option id naming
  the ledger option; a tested cell without a confirmation race is an unmeasured row with a note.
- The commands ``horsetrack japan race-types freeze`` and ``race-types confirm``.

Every bet, label and fit is synthetic (``race_type_confirm_support``); each statistical test
checks its own premise with the support module's reference maths before it reads the result.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import shutil
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import race_type_confirm_support as C
import race_type_search_support as S

from horsetrack.core import env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo

STAND_IN_START = date(2021, 6, 1)
STAND_IN_SEED = "t1032-stand-in-seed"
BRACKETED = re.compile(r"^([A-Za-z0-9_]+)\[(.+)\]$")


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    path = (tmp_path / "data").resolve()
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
        raise AssertionError("LockedHoldout.open was called: confirmation never opens the holdout")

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


def pointer_path() -> Path:
    from horsetrack.countries.japan.models.v0.loader import current_pointer

    return current_pointer()


def copy_registry(registry: Registry, name: str) -> Registry:
    """A copy of the registry's chain under another file: the same frozen families and records."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    path = registry.path.with_name(f"{slug}.jsonl")
    shutil.copyfile(registry.path, path)
    copy = Registry(path, holdout_log=registry.holdout_log)
    copy.verify()
    return copy


def discover(bets, labels, spec, registry, out_dir):
    return C.search().discover(bets, labels, spec, registry=registry, out_dir=out_dir)


def survivor_keys(discovery) -> set[tuple[str, frozenset]]:
    return {(str(s.option_id), S.cell_key(s.cell)) for s in discovery.survivors}


def bracketed(record) -> dict[tuple[str, frozenset], object]:
    """A record's '<name>[<cell>]' metrics by (name, cell)."""
    out = {}
    for metric in record.metrics:
        match = BRACKETED.match(metric.metric)
        if match is None:
            continue
        key = (match.group(1), S.cell_key(match.group(2)))
        assert key not in out, f"{metric.metric} recorded twice"
        out[key] = metric
    return out


def metric_rows(record) -> set[tuple]:
    def plain(value):
        return "nan" if isinstance(value, float) and math.isnan(value) else value

    return {
        (m.fold, m.metric, plain(m.value), plain(m.lo), plain(m.hi), m.n) for m in record.metrics
    }


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def garbled(bets: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    out = bets.copy()
    out.loc[mask, "paid"] = out.loc[mask, "paid"] * 37.0 + 1e5
    out.loc[mask, "stake"] = 1.0
    out.loc[mask, "combination"] = "garbage"
    return out


def in_discovery_window(bets: pd.DataFrame, options) -> pd.Series:
    early = pd.Series(False, index=bets.index)
    for option in options:
        rows = bets["option_id"] == option
        early |= S.reference_discovery(bets[rows], 0.5).reindex(bets.index, fill_value=False)
    return early


def figures(entry, which: str):
    return C.field(entry, which)


# ------------------------------------------------------------------------ DoD 1: pre-registration


def test_confirm_refuses_an_unfrozen_or_changed_spec(registry, out_dir, data_dir):
    module = C.search()
    bets, labels = C.keep_everything_ledgers()
    options = (C.HELD, C.TWIN)
    family = "japan-race-type-search-t1032-refusal"
    spec = C.make_spec(family, options)
    discovery = discover(bets, labels, spec, registry, out_dir)
    assert len(discovery.survivors) >= 2  # the premise: survivors to drop one of
    stacks = dict.fromkeys(options)
    pointer = C.write_pointer(pointer_path())
    held_files = C.files_under(out_dir)
    held_pointer = pointer.read_bytes()
    n_records = len(registry.records())

    exact = module.confirmation_spec(spec, discovery, n_boot=C.N_BOOT)
    assert json.loads(json.dumps(exact)) == exact  # plain JSON
    assert module.confirmation_spec(spec, discovery, n_boot=C.N_BOOT) == exact
    other_survivors = dataclasses.replace(discovery, survivors=list(discovery.survivors[1:]))
    bodies = {
        "unfrozen": None,
        "another bar": module.confirmation_spec(
            dataclasses.replace(spec, bar="break_even"), discovery, n_boot=C.N_BOOT
        ),
        "other minimums": module.confirmation_spec(
            dataclasses.replace(spec, min_races=C.MIN_RACES + 5), discovery, n_boot=C.N_BOOT
        ),
        "another bootstrap": module.confirmation_spec(spec, discovery, n_boot=C.N_BOOT + 1),
        "other survivors": module.confirmation_spec(spec, other_survivors, n_boot=C.N_BOOT),
    }
    for case, body in bodies.items():
        if body is not None:
            assert body != exact, f"{case}: the confirmation spec does not hold it"
        target = copy_registry(registry, case)
        frozen = None if body is None else target.freeze_family(f"{family}-confirmation", body)

        with pytest.raises((ValueError, RuntimeError)) as info:
            C.confirm(bets.copy(), labels.copy(), spec, discovery, target, out_dir, stacks=stacks)

        assert not isinstance(info.value, LicensedOutputInRepo), case
        assert target.records(f"{family}-confirmation") == [], case
        assert len(target.records()) == n_records, case
        assert target.frozen_spec_hash(f"{family}-confirmation") == frozen, case
        assert C.files_under(out_dir) == held_files, case
        assert pointer.read_bytes() == held_pointer, case

    # the control: frozen with exactly that spec, the stage runs and records every option
    target = copy_registry(registry, "exact")
    C.freeze(target, spec, discovery)
    result = C.confirm(bets.copy(), labels.copy(), spec, discovery, target, out_dir, stacks=stacks)
    records = target.records(f"{family}-confirmation")
    assert sorted(str(r.params["option_id"]) for r in records) == sorted(options)
    assert {k for k in C.entries_by_key(result.short_list)} == survivor_keys(discovery)
    assert pointer.read_bytes() != held_pointer


# --------------------------------------------------------------------------- DoD 2: keep everything


def test_every_tested_cell_is_a_segment_row_on_the_confirmation_window(registry, out_dir, data_dir):
    from horsetrack.countries.japan.research import leaderboard_backfill

    bets, labels = C.keep_everything_ledgers()
    options = (C.HELD, C.TWIN, C.NOISE)
    family = "japan-race-type-search-t1032-every-cell"
    spec = C.make_spec(family, options)
    only_confirmation = frozenset({C.ONLY_CONFIRMATION_LEVEL})
    # the premise, from the test's own maths
    tested = {o: C.tested_cells(bets, labels, o) for o in options}
    later = {o: C.confirmation_cells(bets, labels, o) for o in options}
    for option in options:
        assert C.ONLY_DISCOVERY in tested[option] and C.ONLY_DISCOVERY not in later[option]
        assert only_confirmation in later[option] and only_confirmation not in tested[option]
        assert len([k for k in tested[option] if k in later[option]]) >= 10

    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    assert discovery.tested == sum(len(v) for v in tested.values())
    C.freeze(registry, spec, discovery)
    dirty_registry = copy_registry(registry, "dirty")
    control_registry = copy_registry(registry, "control")
    before = C.files_under(out_dir)

    result = C.confirm(
        bets.copy(),
        labels.copy(),
        spec,
        discovery,
        registry,
        out_dir,
        stacks=dict.fromkeys(options),
    )

    assert result.short_list is not None
    written = set(C.files_under(out_dir)) - set(before)
    assert any(re.fullmatch(r"short-list-[0-9a-f]{12}\.json", p.name) for p in written), written
    assert len(written) >= 2, "no private report beside the short list"

    records = registry.records(f"{family}-confirmation")
    assert sorted(str(r.params["option_id"]) for r in records) == sorted(options)
    clean = {}
    for record in records:
        option = str(record.params["option_id"])
        clean[option] = metric_rows(record)
        mine = C.confirmation_bets(bets, option)
        found = bracketed(record)
        assert {cell for _, cell in found} <= tested[option], option  # only tested cells
        for name in ("return_per_100", "se_per_100", "n_meetings"):
            for (metric, _), value in found.items():
                if metric == name:
                    assert value.fold == "confirmation", value
        measured = {cell for metric, cell in found if metric == "return_per_100"}
        assert measured == {k for k in tested[option] if k in later[option]}, option
        for cell in measured:
            races_in = later[option][cell]
            ref = C.cell_figures(mine, races_in)
            ret = found[("return_per_100", cell)]
            assert ret.value == pytest.approx(ref["return_per_100"], rel=1e-9), (option, cell)
            assert ret.n == len(races_in), (option, cell)
            assert ret.lo is not None and ret.lo <= ret.value + 1e-9, (option, cell)
            meetings = found[("n_meetings", cell)]
            assert meetings.value == pytest.approx(ref["n_meetings"]), (option, cell)
            se = found[("se_per_100", cell)]
            assert se.value == pytest.approx(ref["se_per_100"], rel=0.25), (option, cell)

    # every tested (option, cell), survivor or not, twin too: one segment row of the family
    rows = [
        r
        for r in leaderboard_backfill.legacy_rows(registry)
        if r.family_id == f"{family}-confirmation" and not r.descriptive
    ]
    seen = {}
    for row in rows:
        key = (C.option_in(row.option_id, options), S.cell_key(row.segment))
        assert key not in seen, f"{key} is two rows"
        seen[key] = row
    assert set(seen) == {(o, k) for o in options for k in tested[o]}
    for option in options:
        empty = seen[(option, C.ONLY_DISCOVERY)]  # tested, no confirmation race: kept, unmeasured
        assert empty.return_per_100 is None and empty.note, empty

    # the discovery window is never read: garbling its bets changes no confirmation figure
    early = in_discovery_window(bets, options)
    assert early.any() and (bets.loc[early, "race_date"] < C.CONFIRMATION_START).all()
    C.confirm(
        garbled(bets, early),
        labels.copy(),
        spec,
        discovery,
        dirty_registry,
        out_dir.with_name("dirty-reports"),
        stacks=dict.fromkeys(options),
    )
    dirty = {
        str(r.params["option_id"]): metric_rows(r)
        for r in dirty_registry.records(f"{family}-confirmation")
    }
    assert dirty == clean
    # the control: the same garbage in the confirmation window does change them
    C.confirm(
        garbled(bets, bets["option_id"].isin(options) & ~early),
        labels.copy(),
        spec,
        discovery,
        control_registry,
        out_dir.with_name("control-reports"),
        stacks=dict.fromkeys(options),
    )
    control = {
        str(r.params["option_id"]): bracketed(r)
        for r in control_registry.records(f"{family}-confirmation")
    }
    planted_after = control[C.HELD][("return_per_100", S.PLANTED_CELL)].value
    planted_before = C.cell_figures(
        C.confirmation_bets(bets, C.HELD), later[C.HELD][S.PLANTED_CELL]
    )["return_per_100"]
    assert planted_after != pytest.approx(planted_before, rel=1e-6)


# --------------------------------------------------------------------------- DoD 1: the bar

BAR_OPTIONS = (C.HELD, C.FADED, C.GONE)
LEDGER = {
    C.HELD: {"family": C.FAMILY, "pool": "WIN", "checkpoint": 11},
    C.FADED: {"family": C.FAMILY, "pool": "WIN", "checkpoint": 11},
    C.GONE: {"family": C.OTHER_FAMILY, "pool": "PLACE", "checkpoint": 6},
}
PLANTED_STATUS = {  # the owner's tiers on the planted cell of each option
    "break_even": {C.HELD: "confirmed", C.FADED: "not_confirmed", C.GONE: "not_confirmed"},
    "beats_all_races": {C.HELD: "promising", C.FADED: "promising", C.GONE: "not_confirmed"},
    "both": {C.HELD: "confirmed", C.FADED: "promising", C.GONE: "not_confirmed"},
}
ALLOWED = {
    "break_even": {"confirmed", "not_confirmed"},
    "beats_all_races": {"promising", "not_confirmed"},
    "both": {"confirmed", "promising", "not_confirmed"},
}


def bar_ledgers() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = C.races()
    seeds = {C.HELD: 20, C.FADED: 21, C.GONE: 22}
    patterns = {C.HELD: "held", C.FADED: "faded", C.GONE: "gone"}
    bets = pd.concat(
        [
            C.option_bets(
                frame,
                option,
                multiple=C.PATTERNS[patterns[option]],
                seed=seeds[option],
                family=LEDGER[option]["family"],
                pool=LEDGER[option]["pool"],
                checkpoint=LEDGER[option]["checkpoint"],
            )
            for option in BAR_OPTIONS
        ],
        ignore_index=True,
    )
    return bets, C.labels(frame)


def check_entry(entry, option, cell, bets, labels, discovery, bar=None):
    """The entry's identity and figures against the test's own maths; its expected status (None
    when its figures sit too near a bar to say) under `bar`."""
    survivor = next(
        s for s in discovery.survivors if str(s.option_id) == option and S.cell_key(s.cell) == cell
    )
    ledger = bets[bets["option_id"] == option].iloc[0]
    assert C.field(entry, "family") == ledger["family_id"], (option, cell)
    assert int(C.field(entry, "checkpoint")) == int(ledger["checkpoint"]), (option, cell)
    assert C.field(entry, "pool") == ledger["pool"], (option, cell)
    early = figures(entry, "discovery")
    assert float(C.field(early, "return_per_100")) == pytest.approx(survivor.return_per_100)
    assert int(C.field(early, "n_races")) == survivor.n_races
    mine = C.confirmation_bets(bets, option)
    races_in = C.confirmation_cells(bets, labels, option).get(cell, set())
    late = figures(entry, "confirmation")
    assert int(C.field(late, "n_races")) == len(races_in), (option, cell)
    if not races_in:
        return "provisional"
    ref = C.cell_figures(mine, races_in)
    assert float(C.field(late, "return_per_100")) == pytest.approx(ref["return_per_100"], rel=1e-9)
    if ref["n_races"] < C.MIN_RACES or ref["n_meetings"] < C.MIN_MEETINGS:
        return "provisional"
    if bar is None:
        return None
    z_be, z_pa = C.z_values(mine, races_in)
    return C.expected_status(bar, C.clear(z_be), C.clear(z_pa))


@pytest.mark.parametrize("bar", ["break_even", "beats_all_races", "both"])
def test_the_short_list_applies_the_bar(bar, registry, out_dir, data_dir):
    bets, labels = bar_ledgers()
    planted = {C.HELD: (True, True), C.FADED: (False, True), C.GONE: (False, False)}
    # the premise: each plant is far from both bars on confirmation, and strong in discovery
    for option, (be, pa) in planted.items():
        races_in = C.confirmation_cells(bets, labels, option)[S.PLANTED_CELL]
        mine = C.confirmation_bets(bets, option)
        assert len(races_in) >= C.MIN_RACES and mine["meeting_id"].nunique() >= C.MIN_MEETINGS
        z_be, z_pa = C.z_values(mine, races_in)
        assert (C.clear(z_be), C.clear(z_pa)) == (be, pa), (option, z_be, z_pa)
        early = C.discovery_bets(bets, option)
        at = C.labels_at(labels, LEDGER[option]["checkpoint"])
        cells = S.reference_cells(
            at[at["race_id"].isin(set(early["race_id"]))], C.COLUMNS, crossings=True
        )
        assert S.reference_stats(early, cells[S.PLANTED_CELL])["p_break_even"] < 1e-6
    faded = C.cell_figures(
        C.confirmation_bets(bets, C.FADED),
        C.confirmation_cells(bets, labels, C.FADED)[S.PLANTED_CELL],
    )
    assert faded["return_per_100"] < 100  # the ticket's survivor: beats its other races, under 100

    family = f"japan-race-type-search-t1032-bar-{bar.replace('_', '-')}"
    spec = C.make_spec(family, BAR_OPTIONS, bar=bar)
    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    survivors = survivor_keys(discovery)
    assert all((option, S.PLANTED_CELL) in survivors for option in BAR_OPTIONS)
    C.freeze(registry, spec, discovery)

    result = C.confirm(
        bets.copy(),
        labels.copy(),
        spec,
        discovery,
        registry,
        out_dir,
        stacks=dict.fromkeys(BAR_OPTIONS),
    )

    entries = C.entries_by_key(result.short_list)
    assert set(entries) == survivors  # every real survivor, each with its status
    for option, status in PLANTED_STATUS[bar].items():
        assert C.field(entries[(option, S.PLANTED_CELL)], "status") == status, option
    for (option, cell), entry in entries.items():
        status = C.field(entry, "status")
        assert status in C.STATUSES, status
        expected = check_entry(entry, option, cell, bets, labels, discovery, bar)
        if expected is None:
            assert status in ALLOWED[bar], (option, sorted(cell), status)
        else:
            assert status == expected, (option, sorted(cell), status)
        if status != "provisional":
            assert status in ALLOWED[bar], (option, sorted(cell), status)


# --------------------------------------------------------------------------- provisional

SPARSE = f"{C.FAMILY}/WIN-sparse@T-11"


def sparse_ledgers(case: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HELD on every race, and SPARSE: every 2018 race as HELD's plant, then on 2019's c1 and c2
    races (0.75) and only a few maiden turf races at 3.0 (hit 0.9): race 1 of 10 meetings (10
    races, 10 meetings) or races 1-3 of 7 meetings (21 races, 7 meetings)."""
    frame = C.races()
    early = frame[frame["race_date"] < C.CONFIRMATION_START]
    late = frame[frame["race_date"] >= C.CONFIRMATION_START]
    meetings = sorted(late["meeting_id"].unique())
    if case == "too-few-races":
        chosen = late["meeting_id"].isin(meetings[:10]) & (late["race_no"] == 1)
    else:
        chosen = late["meeting_id"].isin(meetings[:7]) & late["race_no"].isin([1, 2, 3])
    planted = late.apply(S.is_planted, axis=1)
    assert planted[chosen].all()
    bets = pd.concat(
        [
            C.option_bets(frame, C.HELD, multiple=C.PATTERNS["held"], seed=20),
            C.option_bets(early, SPARSE, multiple=C.PATTERNS["held"], seed=23),
            C.option_bets(
                late[late["class_group"] != "maiden"], SPARSE, multiple=lambda r: 0.75, seed=24
            ),
            C.option_bets(late[chosen], SPARSE, multiple=lambda r: 3.0, seed=25, hit=0.9),
        ],
        ignore_index=True,
    )
    return bets, C.labels(frame)


@pytest.mark.parametrize(
    ("case", "counts"), [("too-few-races", (10, 10)), ("too-few-meetings", (21, 7))]
)
def test_a_survivor_with_too_few_confirmation_races_is_provisional(
    case, counts, registry, out_dir, data_dir
):
    bets, labels = sparse_ledgers(case)
    options = (C.HELD, SPARSE)
    # the premise: SPARSE's plant is under a minimum on confirmation, though its figures clear
    # the bar; HELD's has every race and clears it
    sparse_cell = C.confirmation_cells(bets, labels, SPARSE)[S.PLANTED_CELL]
    mine = C.confirmation_bets(bets, SPARSE)
    ref = C.cell_figures(mine, sparse_cell)
    assert (int(ref["n_races"]), int(ref["n_meetings"])) == counts
    assert counts[0] < C.MIN_RACES or counts[1] < C.MIN_MEETINGS
    assert C.clear(C.z_values(mine, sparse_cell)[0]) is True
    assert mine["race_date"].map(S.quarter_of).nunique() == 4  # the split is still 4 and 4
    held_cell = C.confirmation_cells(bets, labels, C.HELD)[S.PLANTED_CELL]
    assert C.clear(C.z_values(C.confirmation_bets(bets, C.HELD), held_cell)[0]) is True

    family = f"japan-race-type-search-t1032-provisional-{case}"
    spec = C.make_spec(family, options, bar="both")
    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    survivors = survivor_keys(discovery)
    assert (SPARSE, S.PLANTED_CELL) in survivors and (C.HELD, S.PLANTED_CELL) in survivors
    C.freeze(registry, spec, discovery)

    result = C.confirm(
        bets.copy(),
        labels.copy(),
        spec,
        discovery,
        registry,
        out_dir,
        stacks=dict.fromkeys(options),
    )

    entries = C.entries_by_key(result.short_list)
    assert set(entries) == survivors
    sparse = entries[(SPARSE, S.PLANTED_CELL)]
    assert C.field(sparse, "status") == "provisional"
    assert int(C.field(figures(sparse, "confirmation"), "n_races")) == counts[0]
    assert C.field(entries[(C.HELD, S.PLANTED_CELL)], "status") == "confirmed"
    n_provisional = 0
    for (option, cell), entry in entries.items():
        expected = check_entry(entry, option, cell, bets, labels, discovery)
        status = C.field(entry, "status")
        if expected == "provisional":
            n_provisional += 1
            assert status == "provisional", (option, sorted(cell), status)
        else:
            assert status != "provisional", (option, sorted(cell), status)
    assert n_provisional >= 2


# --------------------------------------------------------------------------- live paths

NO_MODEL = f"{C.OTHER_FAMILY}/PLACE-cover@T-11"
ON_V2 = "japan-synth-plans-v2/WIN-top1@T-11"
ON_V3 = "japan-synth-plans-v3/WIN-top1@T-11"
LIVE_OPTIONS = (NO_MODEL, ON_V2, ON_V3)
STACKS = {NO_MODEL: None, ON_V2: "stack_c4_v2", ON_V3: "stack_c4_v3"}
LIVE_CASES = {
    # case: (pointer, the stacks passed, each option's live path)
    "the pointer names v2": ("v2", STACKS, {NO_MODEL: True, ON_V2: True, ON_V3: False}),
    "the pointer names v3": ("v3", STACKS, {NO_MODEL: True, ON_V2: False, ON_V3: True}),
    "no pointer": ("none", STACKS, {NO_MODEL: True, ON_V2: False, ON_V3: False}),
    "no ensemble entry": ("no-entry", STACKS, {NO_MODEL: True, ON_V2: False, ON_V3: False}),
    "the live fit is missing": ("no-fit", STACKS, {NO_MODEL: True, ON_V2: False, ON_V3: False}),
}


def live_ledgers() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = C.races()
    families = {
        NO_MODEL: C.OTHER_FAMILY,
        ON_V2: "japan-synth-plans-v2",
        ON_V3: "japan-synth-plans-v3",
    }
    bets = pd.concat(
        [
            C.option_bets(
                frame,
                option,
                multiple=C.PATTERNS["held"],
                seed=30 + i,
                family=families[option],
                pool="PLACE" if option == NO_MODEL else "WIN",
            )
            for i, option in enumerate(LIVE_OPTIONS)
        ],
        ignore_index=True,
    )
    return bets, C.labels(frame)


def set_pointer(case: str) -> Path:
    pointer = pointer_path()
    if pointer.parent.exists():
        shutil.rmtree(pointer.parent)
    if case == "none":
        return pointer
    if case == "no-entry":
        return C.write_pointer(pointer, ensemble=None)
    if case == "no-fit":
        return C.write_pointer(pointer, ensemble="v2", write_fit=False)
    return C.write_pointer(pointer, ensemble=case)


def test_entries_say_whether_the_option_has_a_live_path(registry, out_dir, data_dir):
    bets, labels = live_ledgers()
    family = "japan-race-type-search-t1032-live"
    spec = C.make_spec(family, LIVE_OPTIONS)
    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    by_option = {o: [k for (s, k) in survivor_keys(discovery) if s == o] for o in LIVE_OPTIONS}
    assert all(by_option.values()), by_option  # the premise: every option has a survivor
    C.freeze(registry, spec, discovery)

    for case, (pointer_case, stacks, live) in LIVE_CASES.items():
        pointer = set_pointer(pointer_case)
        assert pointer.exists() == (pointer_case != "none")
        result = C.confirm(
            bets.copy(),
            labels.copy(),
            spec,
            discovery,
            copy_registry(registry, case),
            out_dir.with_name(f"live-{slug(case)}"),
            stacks=stacks,
        )
        entries = C.entries_by_key(result.short_list)
        assert set(entries) == survivor_keys(discovery), case
        for (option, cell), entry in entries.items():
            value = C.field(entry, "live")
            assert isinstance(value, (bool, np.bool_)), (case, option, value)
            assert bool(value) is live[option], (case, option, sorted(cell))

    # an option the caller names no stack for is never called live
    set_pointer("v2")
    missing = {NO_MODEL: None, ON_V3: "stack_c4_v3"}  # ON_V2 left out
    try:
        result = C.confirm(
            bets.copy(),
            labels.copy(),
            spec,
            discovery,
            copy_registry(registry, "missing stack"),
            out_dir.with_name("live-missing"),
            stacks=missing,
        )
    except (KeyError, ValueError):
        return  # refused: as safe
    for (option, _), entry in C.entries_by_key(result.short_list).items():
        if option == ON_V2:
            assert not bool(C.field(entry, "live")), option


# --------------------------------------------------------------------------- the stack's Win rows


def stack_inputs(stack_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the stack export, the frame) of four races at T-11; R4 has no stack prediction."""
    d1, d2 = date(2019, 1, 6), date(2019, 1, 13)
    nan = math.nan
    runners = [
        # race, day, venue, horse_no, p, q, won, win_dividend, starter
        ("R1", d1, "Tokyo", 1, 0.30, 0.20, True, 520.0, True),
        ("R1", d1, "Tokyo", 2, 0.20, 0.50, False, nan, True),
        ("R1", d1, "Tokyo", 3, 0.50, 0.30, False, nan, True),
        ("R2", d1, "Kyoto", 1, 0.40, 0.10, True, 1030.0, True),
        ("R2", d1, "Kyoto", 2, 0.35, 0.45, False, nan, True),
        ("R2", d1, "Kyoto", 3, 0.25, 0.45, False, nan, True),
        ("R3", d2, "Tokyo", 1, 0.45, 0.20, False, nan, False),  # scratched after the decision
        ("R3", d2, "Tokyo", 2, 0.35, 0.30, False, nan, True),
        ("R3", d2, "Tokyo", 3, 0.20, 0.50, True, 210.0, True),
        ("R4", d2, "Kyoto", 1, None, 0.10, True, 900.0, True),
        ("R4", d2, "Kyoto", 2, None, 0.90, False, nan, True),
    ]
    frame = pd.DataFrame(
        {
            "race_id": [f"{r[1].isoformat()}-{r[2]}-{r[0]}" for r in runners],
            "horse_id": [f"H{r[0]}{r[3]}" for r in runners],
            "horse_no": [r[3] for r in runners],
            "race_date": [r[1] for r in runners],
            "meeting_id": [f"{r[1].isoformat()}-{r[2]}" for r in runners],
            "checkpoint": 11,
            "won": [r[6] for r in runners],
            "win_dividend": [r[7] for r in runners],
            "ln_q_proj": [math.log(r[5]) for r in runners],
            "starter": [r[8] for r in runners],
        }
    )
    has_p = [r[4] is not None for r in runners]
    p = np.array([r[4] for r in runners if r[4] is not None], dtype=float)
    stack = pd.DataFrame(
        {
            "race_id": frame.loc[has_p, "race_id"].to_numpy(),
            "horse_id": frame.loc[has_p, "horse_id"].to_numpy(),
            "member": f"{stack_name}-t11",
            "logp": np.log(p),
            "p": p,
            "member_fold": "2019-01-01",
            "member_train_end": np.full(len(p), np.datetime64("2018-12-28", "ns")),
        }
    )
    return stack, frame


def test_stack_win_rows_become_ledger_bets_at_each_k():
    from horsetrack.countries.japan.research.bet_ledger import LEDGER_COLUMNS

    module = C.search()
    ks = (1.25, 1.75, 3.0)
    stack, frame = stack_inputs("stack_c4_v2")
    # the test's own selection: p / q >= k on the rows the stack predicts
    joined = frame.merge(stack[["race_id", "horse_id", "p"]], on=["race_id", "horse_id"])
    ratio = joined["p"] / np.exp(joined["ln_q_proj"])
    expected = {}
    for k in ks:
        chosen = joined[ratio >= k]
        expected[k] = frozenset(zip(chosen["race_id"], chosen["horse_no"].astype(int), strict=True))
    assert len(set(expected.values())) == len(ks) and all(expected.values())
    r1 = joined[(joined["race_id"].str.endswith("R1")) & (joined["horse_no"] == 1)].iloc[0]
    assert r1["p"] == 0.30 and math.exp(r1["ln_q_proj"]) == pytest.approx(0.20)
    assert ratio[r1.name] >= 1.25 > 0  # p 0.30 and q 0.20 at k 1.25 is a bet

    bets = module.stack_win_bets(stack, frame, ks=ks)

    assert set(LEDGER_COLUMNS) <= set(bets.columns)
    assert (bets["pool"] == "WIN").all() and not bets["placebo"].astype(bool).any()
    assert (bets["checkpoint"].astype(int) == 11).all()
    assert bets["family_id"].map(lambda v: isinstance(v, str) and bool(v)).all()
    assert (bets["stake"].astype(float) > 0).all()
    assert bets.duplicated(["option_id", "race_id", "combination"]).sum() == 0
    by_race = frame.drop_duplicates("race_id").set_index("race_id")
    for row in bets.itertuples(index=False):
        assert pd.Timestamp(row.race_date).date() == by_race.loc[row.race_id, "race_date"]
        assert row.meeting_id == by_race.loc[row.race_id, "meeting_id"]
    got = {
        option: frozenset(zip(rows["race_id"], rows["combination"].astype(int), strict=True))
        for option, rows in bets.groupby("option_id")
    }
    assert len(got) == len(ks)  # one option per k
    assert sorted(got.values(), key=len) == sorted(expected.values(), key=len)
    runner = frame.set_index(["race_id", "horse_no"])
    for row in bets.itertuples(index=False):
        horse = runner.loc[(row.race_id, int(row.combination))]
        per_100 = 100.0 * float(row.paid) / float(row.stake)
        if not bool(horse["starter"]):
            assert per_100 == pytest.approx(100.0)  # scratched after the decision: stake back
        elif bool(horse["won"]):
            assert per_100 == pytest.approx(float(horse["win_dividend"]))
        else:
            assert float(row.paid) == 0.0
    first = bets[bets["race_id"].str.endswith("R1") & (bets["combination"].astype(int) == 1)]
    assert len(first) == 1  # only at k 1.25
    assert 100.0 * float(first["paid"].iloc[0]) / float(first["stake"].iloc[0]) == 520.0

    # another stack's export: the same bets under option ids of its own
    other = module.stack_win_bets(stack_inputs("stack_c4_v3")[0], frame, ks=ks)
    assert len(other) == len(bets)
    assert not set(other["option_id"]) & set(bets["option_id"])


# --------------------------------------------------------------------------- the pointer


def test_the_pointer_gains_a_race_types_entry_and_keeps_the_others(registry, out_dir, data_dir):
    from horsetrack.countries.japan.models.v0.loader import load_shadow_models

    pointer = C.write_pointer(pointer_path(), ensemble="v2", segments=True)
    before = json.loads(pointer.read_text(encoding="utf-8"))
    others = {p: p.read_bytes() for p in pointer.parent.iterdir() if p != pointer}
    loaded_before = load_shadow_models(pointer)
    assert loaded_before is not None and loaded_before.ensemble is not None  # the premise

    bets, labels = C.keep_everything_ledgers()
    options = (C.HELD, C.TWIN)
    family = "japan-race-type-search-t1032-pointer"
    spec = C.make_spec(family, options)
    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    assert discovery.survivors
    spec_hash = C.freeze(registry, spec, discovery)

    result = C.confirm(
        bets.copy(),
        labels.copy(),
        spec,
        discovery,
        registry,
        out_dir,
        stacks={C.HELD: "stack_c4_v2", C.TWIN: "stack_c4_v2"},
    )

    after = json.loads(pointer.read_text(encoding="utf-8"))
    assert set(after) == set(before) | {"race_types"}
    for key, value in before.items():  # every other entry as it was
        assert json.dumps(after[key], sort_keys=True) == json.dumps(value, sort_keys=True), key
    for path, data in others.items():
        assert path.read_bytes() == data, path
    entry = after["race_types"]
    assert isinstance(entry, dict) and {"file", "spec_hash"} <= set(entry)
    assert entry["spec_hash"] == spec_hash == registry.frozen_spec_hash(f"{family}-confirmation")
    short_list = C.resolve(pointer, entry["file"])
    assert short_list.is_file(), short_list
    assert re.fullmatch(r"short-list-[0-9a-f]{12}\.json", short_list.name), short_list.name
    assert short_list.parent.resolve() == out_dir.resolve()

    written = C.short_list_file_entries(json.loads(short_list.read_text(encoding="utf-8")))
    on_file = {}
    for item in written:
        key = (str(item["option_id"]), S.cell_key(item["cell"]))
        assert isinstance(item["live"], bool), item
        on_file[key] = (item["status"], item["live"])
    returned = {
        key: (C.field(e, "status"), bool(C.field(e, "live")))
        for key, e in C.entries_by_key(result.short_list).items()
    }
    assert on_file == returned
    assert set(on_file) == survivor_keys(discovery)
    assert all(live for _, live in on_file.values())  # both read the pointer's stack

    # board-serve keeps working: the loader reads the pointer as it did
    loaded = load_shadow_models(pointer)
    assert loaded is not None
    assert loaded.ids == loaded_before.ids
    assert loaded.ensemble.fit == loaded_before.ensemble.fit
    assert loaded.ensemble.members == loaded_before.ensemble.members
    assert set(loaded.ensemble_segments) == set(loaded_before.ensemble_segments) == {"debut_maiden"}


# --------------------------------------------------------------------------- DoD 4: refusals


def _first(days, rule) -> date:
    return next(d for d in days if rule(d))


@pytest.mark.parametrize("case", ["held-day-in-confirmation", "out-dir-in-repo"])
def test_confirm_refuses_holdout_days_and_an_out_dir_in_the_repository(
    case, registry, out_dir, data_dir, stand_in_holdout
):
    june = [date(2021, 6, d) for d in range(1, 31)]
    held_day = _first(june, stand_in_rule)
    open_day = _first(june, lambda d: not stand_in_rule(d))
    assert holdout_module.is_holdout_day("japan", held_day)
    assert not holdout_module.is_holdout_day("japan", open_day)
    bets, labels = C.keep_everything_ledgers()
    assert not any(holdout_module.is_holdout_day("japan", d) for d in set(bets["race_date"]))
    options = (C.HELD, C.TWIN)
    family = f"japan-race-type-search-t1032-refused-{case}"
    spec = C.make_spec(family, options)
    discovery = discover(bets.copy(), labels.copy(), spec, registry, out_dir)
    C.freeze(registry, spec, discovery)
    pointer = C.write_pointer(pointer_path())
    held_pointer = pointer.read_bytes()
    held_files = C.files_under(out_dir)
    stacks = dict.fromkeys(options)

    def with_race(day: date) -> tuple[pd.DataFrame, pd.DataFrame]:
        race = S.extra_race(day, seed=day.toordinal())
        extra = C.option_bets(race, C.HELD, multiple=lambda r: 0.8, seed=9)
        return (
            pd.concat([bets, extra], ignore_index=True),
            pd.concat([labels, C.labels(race)], ignore_index=True),
        )

    def nothing_written():
        assert registry.records(f"{family}-confirmation") == []
        assert C.files_under(out_dir) == held_files
        assert pointer.read_bytes() == held_pointer

    if case == "out-dir-in-repo":
        inside = env.repo_root() / "race-type-1032-report-must-not-exist"
        assert not inside.exists()
        try:
            with pytest.raises(LicensedOutputInRepo):
                C.confirm(
                    bets.copy(), labels.copy(), spec, discovery, registry, inside, stacks=stacks
                )
            assert C.files_under(inside) == {}
            nothing_written()
        finally:
            shutil.rmtree(inside, ignore_errors=True)
    else:
        tainted_bets, tainted_labels = with_race(held_day)  # a later quarter: confirmation
        with pytest.raises((ValueError, RuntimeError)) as info:
            C.confirm(
                tainted_bets, tainted_labels, spec, discovery, registry, out_dir, stacks=stacks
            )
        assert not isinstance(info.value, LicensedOutputInRepo)
        nothing_written()

    # the control: a development day after the stand-in start is read like any other
    ok_bets, ok_labels = with_race(open_day)
    result = C.confirm(ok_bets, ok_labels, spec, discovery, registry, out_dir, stacks=stacks)
    assert len(registry.records(f"{family}-confirmation")) == len(options)
    assert result.short_list is not None


# --------------------------------------------------------------------------- the commands


def test_the_race_types_freeze_and_confirm_commands_are_registered(data_dir):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    def plain(output: str) -> str:
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)

    group = CliRunner().invoke(app, ["japan", "race-types", "--help"])
    assert group.exit_code == 0, plain(group.output)
    for name in ("discover", "freeze", "confirm"):
        assert name in plain(group.output), name
    for name in ("freeze", "confirm"):
        command = CliRunner().invoke(app, ["japan", "race-types", name, "--help"])
        assert command.exit_code == 0, plain(command.output)
