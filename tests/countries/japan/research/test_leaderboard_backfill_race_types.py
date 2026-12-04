"""Ticket #1032: the race-type search's confirmation rows on the leaderboard.

Contract pinned here, ``horsetrack.countries.japan.research.leaderboard_backfill.legacy_rows``
on a registry holding a ``japan-race-type-search-*`` family's discovery and confirmation records,
written by #1031's ``discover`` and #1032's ``confirm`` (``research/race_type_search.py``):

- every tested (option, cell) of the discovery's real run is one non-descriptive row of the
  ``<family>-confirmation`` family, its option id naming the ledger option, its segment the
  cell (#1033's convention), its pool the option's ledger pool;
- variants_searched on every such row is the discovery family's count (``family_size`` of
  ``<family>-discovery``, the number of tested (option, cell)), not the confirmation family's
  size (one record per option);
- a row is measured on the confirmation window: its return per ¥100 over the cell's
  confirmation races, n those races (n_unit 'races'), n_meetings their meetings, a one-sided
  lower bound; a tested cell with no confirmation race is an unmeasured row with a note;
- the rows are licensed (JRA-VAN, D21: withheld from the public text).

Every bet and label is synthetic (``race_type_confirm_support``); the registry is a temp file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import race_type_confirm_support as C
import race_type_search_support as S

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry

OPTIONS = (C.HELD, C.TWIN, C.NOISE)
POOLS = {C.HELD: "WIN", C.TWIN: "WIN", C.NOISE: "PLACE"}
CONFIGS = {  # two searches whose discovery counts differ
    "japan-race-type-search-t1032-lb-crossed": {"crossings": True},
    "japan-race-type-search-t1032-lb-singles": {"crossings": False},
}


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    path = (tmp_path / "data").resolve()
    path.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(path))
    return path


@pytest.fixture
def registry(tmp_path, data_dir) -> Registry:
    return Registry(tmp_path / "registry" / "japan.jsonl", holdout_log=tmp_path / "holdout.jsonl")


@pytest.fixture(autouse=True)
def no_holdout_open(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    monkeypatch.setattr(holdout_module.LockedHoldout, "open", never)


def test_rows_carry_the_discovery_count(registry, data_dir):
    from horsetrack.countries.japan.research import leaderboard_backfill

    module = C.search()
    bets, labels = C.keep_everything_ledgers()
    out_dir = data_dir / "reports" / "race-types"
    counts = {}
    for family, config in CONFIGS.items():
        spec = C.make_spec(family, OPTIONS, **config)
        discovery = module.discover(
            bets.copy(), labels.copy(), spec, registry=registry, out_dir=out_dir
        )
        C.freeze(registry, spec, discovery)
        C.confirm(
            bets.copy(),
            labels.copy(),
            spec,
            discovery,
            registry,
            out_dir,
            stacks=dict.fromkeys(OPTIONS),
        )
        counts[family] = registry.family_size(f"{family}-discovery")
        # the premise: the discovery count is the tested cells, and not the confirmation's size
        tested = {o: C.tested_cells(bets, labels, o, **config) for o in OPTIONS}
        assert counts[family] == discovery.tested == sum(len(v) for v in tested.values())
        assert counts[family] != registry.family_size(f"{family}-confirmation")
    assert len(set(counts.values())) == len(CONFIGS)

    rows = leaderboard_backfill.legacy_rows(registry)

    for family, config in CONFIGS.items():
        mine = [r for r in rows if r.family_id == f"{family}-confirmation" and not r.descriptive]
        tested = {o: C.tested_cells(bets, labels, o, **config) for o in OPTIONS}
        later = {o: C.confirmation_cells(bets, labels, o, **config) for o in OPTIONS}
        seen = {}
        for row in mine:
            option = C.option_in(row.option_id, OPTIONS)
            key = (option, S.cell_key(row.segment))
            assert key not in seen, f"{key} is two rows"
            seen[key] = row
            assert row.variants_searched == counts[family], row.option_id
            assert row.pool == POOLS[option], row.option_id
            assert row.licensed, row.option_id
        assert set(seen) == {(o, k) for o in OPTIONS for k in tested[o]}, family

        n_measured = 0
        for (option, cell), row in seen.items():
            races_in = later[option].get(cell)
            if not races_in:
                assert row.return_per_100 is None and row.note, row.option_id
                continue
            n_measured += 1
            ref = C.cell_figures(C.confirmation_bets(bets, option), races_in)
            assert row.return_per_100 == pytest.approx(ref["return_per_100"], rel=1e-9)
            assert row.n == len(races_in) and row.n_unit == "races", row.option_id
            assert row.n_meetings == int(ref["n_meetings"]), row.option_id
            assert row.ci_lo is not None and row.ci_lo <= row.return_per_100 + 1e-9
        assert n_measured >= 10
        assert any(cell == C.ONLY_DISCOVERY for _, cell in seen)
