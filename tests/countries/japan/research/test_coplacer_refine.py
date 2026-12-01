"""Ticket #1028: the co-placer refinement family, pre-registered (`research/coplacer_refine.py`).

Contract pinned here, in ``horsetrack.countries.japan.research.coplacer_refine``:

Constants and the grid
- ``FAMILY == "japan-coplacer-refine-v1"``, ``FAMILY_10AM == "japan-coplacer-refine-10am-v1"``,
  an exception class ``FamilyNotFrozen``.
- ``CoplacerSpec(fav_max: float, ranks: tuple[int, ...], k: float | None)``, a dataclass with those
  fields; ``GRID``: a sequence of the 96 CoplacerSpecs fav_max in {1.3, 1.4, 1.5, 1.6, 1.8, 2.0} x
  ranks in {(2, 3), (2, 3, 4), (2,), (3,)} x k in {None, 1.0, 1.1, 1.25}, each once. Plain E15 is
  ``CoplacerSpec(1.5, (2, 3), None)``.
- ``pick(spec, board, *, model_place=None, crowd_place=None) -> TicketSet | None``: ``board`` a
  ``RaceBoard`` (the projected board). The Win ranks by ascending price on ``board.win``, ties to
  the lower horse number; it fires when the favourite is at or under ``spec.fav_max`` and every
  rank of ``spec.ranks`` is priced; it buys one Place ticket (pool "PLACE", combination ``(h,)``)
  on each of those ranks. With ``spec.k``, ``model_place`` and ``crowd_place`` are Place chances
  keyed as ``betting.plans.model_chances`` / ``plans.crowd_chances`` key them, ``{(h,): chance}``,
  and a runner stays only when both hold it and model >= k x crowd. None when nothing is bought.

The pre-registration
- ``family_spec(stack: str) -> dict``: the main family's plain-JSON spec; ``stack`` the member stem
  of the stack (``stack_c4_v2``: its export's members are ``<stem>-t11`` and ``<stem>-t6``). It
  names the stack, depends on it, and lists every GRID variant as a mapping with "fav_max",
  "ranks" and "k".
- ``family_spec_10am() -> dict``: the 10am family's, listing the 24 variants with k None so.
- ``freeze(registry)``: reads ``$HORSETRACK_DATA_DIR/models/japan/v0/current.json``'s "ensemble"
  entry and its live fit file's "member" (the stack), and freezes ``FAMILY`` with
  ``family_spec(<that member>)`` and ``FAMILY_10AM`` with ``family_spec_10am()``.

The main run
- ``run_study(races, *, stack, nowcast_for, ordering_for, registry, out_dir, seed, n_boot)``:
  ``races`` #798's ``predicted_final.RaceInput``s (boards at T-11 and T-6, the dividends with
  ``is_refund``); ``stack`` the members' export (``plans_run.load_stack``'s shape: race_id,
  horse_id, horse_no, member, logp, p, member_fold, member_train_end), of which only the rows of
  the frozen spec's stack (``<stem>-t<k>`` at T-k) are the model, never another stack's, whatever
  the pointer says by run time; ``nowcast_for(race_date)`` and ``ordering_for(race_date)`` the
  race's own fold's fits (a KeyError: the race is not scored). It refuses with ``FamilyNotFrozen``
  before it reads a race or asks either lookup unless ``FAMILY`` is frozen with exactly
  ``family_spec(<the stack its frozen spec names>)``; drops a holdout day's race before asking its
  fold (``LockedHoldout.open`` is never called). Per scored race and checkpoint k: the T-k board
  projected with the fold's nowcast (``predicted_final.project_board``); the crowd's Place chances
  ``plans.crowd_chances("PLACE", projected, ordering)``; the model's
  ``plans.model_chances("PLACE", p, ordering, starters=<runners at the start of sales: priced
  plus scratched on the T-k board>, brackets=race.brackets)`` of the stack's p of the runners on
  the board; every GRID variant picked by ``pick``; 100 yen per ticket settled at the race's final
  Place dividends as #713 settles them (a paying row's dividend per 100 yen, a refund row the 100
  yen back, else 0; a race without a Place dividend row is no bet).
  - Each variant with k has a placebo twin: the same variant with the stack's p shuffled among the
    runners of each race (seeded by ``seed``). A variant without k has none.
  - Each variant's paired gain over plain E15 at the same checkpoint, on the races plain E15 bet
    (``member_filter.paired_gain``'s convention, as #716, #816 and #1045 pair): 100 x the
    variant's returned / staked on its bets in those races less plain E15's over all of them; none
    when the variant staked nothing there.
- ``run_10am(data, *, registry, out_dir, seed, n_boot)``: ``data`` shaped as
  ``studies.jrdb_board.read_development()`` returns it ("races", "runners", "jrdb_post_race",
  "dividends": the PLACE rows); the grid with k None selected by ``pick`` on JRDB's 10am Win board
  (``jrdb_board.board_10am``, #84's reader at the JRDB release time, each race at its decision
  time) and settled at the final Place dividends; a holdout day's race never read. It refuses with
  ``FamilyNotFrozen`` before it reads ``data`` unless ``FAMILY_10AM`` is frozen with
  ``family_spec_10am()``. Its selection never reads a final price (SED's ``sed_win_odds`` or
  ``sed_place_odds_low``, the runners' ``win_odds``).
- Both refuse an ``out_dir`` inside the repository (``LicensedOutputInRepo``) before anything is
  recorded, and write a private report under ``out_dir`` through ``write_report``.

Records, rows and ledgers
- One record per variant x checkpoint (and per placebo twin) in ``FAMILY``, ticket 1028, licensed,
  ``(family_id, variant)`` unique, params "fav_max", "ranks", "k", "checkpoint_min" and "placebo";
  one record per 10am variant in ``FAMILY_10AM`` (params "fav_max", "ranks", "k"), sources holding
  "jrdb" (D21). Failures (a variant with no bet) included.
- Each record is one leaderboard row ``<family>/<variant>`` (``leaderboard_backfill.legacy_rows``,
  by an adapter or the ``params['leaderboard']`` convention): kind "rule" ("comparator" for a
  placebo), withheld, selection ``predicted_final@T-<k>`` (the 10am family's "decision_time"),
  measured at the return per 100 yen when it bet, unmeasured when not. Each real variant but plain
  E15 also has one descriptive row ``<family>/<variant>/<...>``, its pairing: the gain when there
  is one, unmeasured otherwise.
- Each run writes its bet ledger through #1023's ``research/bet_ledger.py``:
  ``$HORSETRACK_DATA_DIR/reports/ledgers/<family>-<frozen spec_hash[:12]>.parquet``,
  ``bet_ledger.LEDGER_COLUMNS``, one row per ticket of every variant and placebo: option_id the
  record's row ``<family>/<variant>``, checkpoint its T-k (main family), pool "PLACE", combination
  the horse number, stake 100, paid what the ticket returned, placebo True on a twin's tickets.

All data is synthetic (``coplacer_refine_support``, whose reference re-derives every pick and
checks at import that each wrong reading gives another table); registries are temp files and the
data directory a temp directory.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import coplacer_refine_support as C
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, _spec_hash, is_licensed_record
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.research import bet_ledger
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

REPO_ROOT = Path(__file__).resolve().parents[4]


def cr():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import coplacer_refine as module

    return module


class Forbidden(AssertionError):
    pass


def horses_of(tickets) -> frozenset[int] | None:
    """A pick's horses (None: no ticket); every ticket a Place single."""
    if tickets is None:
        return None
    assert tickets.pool == "PLACE", tickets
    out = []
    for combo in tickets.combinations:
        legs = tuple(int(h) for h in combo)
        assert len(legs) == 1, f"a Place ticket is one horse, got {combo}"
        out.append(legs[0])
    assert len(out) == len(set(out)), f"a horse bought twice: {tickets}"
    return frozenset(out) or None


def board(win: Mapping[int, float], scratched=()) -> RaceBoard:
    at = datetime(2020, 2, 15, 3, 0, tzinfo=timezone.utc)
    return RaceBoard(
        race_id="jra:2020-02-15:NAK:07",
        post_utc=at + timedelta(minutes=11),
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(win),
        place={},
        wide={},
        totals={},
        scratched=frozenset(scratched),
    )


def race_for(b: RaceBoard):
    return pf.RaceInput(
        race_id=b.race_id,
        race_date=date(2020, 2, 15),
        meeting_id="jra:2020-02-15:NAK",
        race_class="MAIDEN",
        surface="turf",
        boards={11: b},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
    )


# --------------------------------------------------------------------------- the runs


@dataclass
class Run:
    registry: Registry
    data: Path
    out_dir: Path
    records: list  # the family's variant records (params with "fav_max")
    rows: dict  # option_id -> LeaderboardRow of the family
    ledger: pd.DataFrame
    ledger_path: Path
    key_of: dict  # option_id -> (key, checkpoint or None, placebo)
    nowcasts: C.Spy | None = None
    orderings: C.Spy | None = None
    opened: list | None = None


def variant_key(record) -> tuple:
    """(key, checkpoint, placebo) of a main-family record; the 10am family's checkpoint None."""
    p = record.params
    k = p.get("checkpoint_min") if record.family_id == C.FAMILY else None
    return (
        C.key_of(p["fav_max"], p["ranks"], p.get("k")),
        None if k is None else int(k),
        bool(p.get("placebo", False)),
    )


def collect(registry: Registry, family: str, data: Path, out_dir: Path) -> Run:
    records = [r for r in registry.records(family) if "fav_max" in r.params]
    rows = {r.option_id: r for r in legacy_rows(registry) if r.family_id == family}
    spec_hash = registry.frozen_spec_hash(family)
    path = data / "reports" / "ledgers" / f"{family}-{spec_hash[:12]}.parquet"
    ledger = pd.read_parquet(path) if path.is_file() else pd.DataFrame(columns=list(LEDGER))
    keys = {f"{family}/{r.variant}": variant_key(r) for r in records}
    return Run(registry, data, out_dir, records, rows, ledger, path, keys)


def pairing_rows(run: Run, option: str) -> list:
    """The descriptive rows '<option>/<name>' of a variant's row (its pairing)."""
    prefix = option + "/"
    return [
        row
        for o, row in run.rows.items()
        if row.descriptive and o.startswith(prefix) and "/" not in o[len(prefix) :]
    ]


LEDGER = bet_ledger.LEDGER_COLUMNS


def run_main(root: Path, *, nowcasts: C.Spy, orderings: C.Spy) -> Run:
    module = cr()
    data = root / "data"
    out_dir = data / "reports" / "coplacer-refine"
    registry = C.temp_registry(root)
    registry.freeze_family(C.FAMILY, module.family_spec(C.STACK))
    module.run_study(
        races=C.study_races(),
        stack=C.stack_frame(),
        nowcast_for=nowcasts,
        ordering_for=orderings,
        registry=registry,
        out_dir=out_dir,
        seed=C.SEED,
        n_boot=C.N_BOOT,
    )
    return collect(registry, C.FAMILY, data, out_dir)


def run_ten_am(root: Path, *, final: str = "keep") -> Run:
    module = cr()
    data = root / "data"
    out_dir = data / "reports" / "coplacer-refine-10am"
    registry = C.temp_registry(root)
    registry.freeze_family(C.FAMILY_10AM, module.family_spec_10am())
    module.run_10am(
        data=C.ten_am_data(final=final),
        registry=registry,
        out_dir=out_dir,
        seed=C.SEED,
        n_boot=C.N_BOOT,
    )
    return collect(registry, C.FAMILY_10AM, data, out_dir)


def _forbid_holdout(mp, opened: list) -> None:
    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the run reads development days only")

    mp.setattr(holdout.LockedHoldout, "open", no_open)


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("coplacer-refine").resolve()
    nowcasts = C.Spy(C.fold_nowcasts().nowcast_for)
    orderings = C.Spy(C.ordering_folds().for_date)
    opened: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(C.DATA_VAR, str(root / "data"))
        _forbid_holdout(mp, opened)
        run = run_main(root, nowcasts=nowcasts, orderings=orderings)
    run.nowcasts, run.orderings, run.opened = nowcasts, orderings, opened
    return run


@pytest.fixture(scope="module")
def ten_am(tmp_path_factory) -> Run:
    root = tmp_path_factory.mktemp("coplacer-refine-10am").resolve()
    opened: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(C.DATA_VAR, str(root / "data"))
        _forbid_holdout(mp, opened)
        run = run_ten_am(root)
    run.opened = opened
    return run


def ledger_picks(run: Run, option: str, names=C.NAME_OF) -> dict[str, frozenset[int]]:
    """race name -> the horses an option's ledger rows bought there."""
    rows = run.ledger.loc[run.ledger["option_id"].astype(str).to_numpy() == option]
    out: dict[str, set[int]] = {}
    for rid, combo in zip(
        rows["race_id"].astype(str), rows["combination"].astype(str), strict=True
    ):
        assert re.fullmatch(r"\d+", combo), f"{option}: a Place combination is a horse number"
        out.setdefault(names[rid], set()).add(int(combo))
    return {n: frozenset(h) for n, h in out.items()}


def options_by_key(run: Run) -> dict[tuple, str]:
    out = {}
    for option, key in run.key_of.items():
        assert key not in out, f"{key} is two records"
        out[key] = option
    return out


def picks_table(run: Run) -> dict[tuple, dict[str, frozenset[int]]]:
    """(key, checkpoint) -> the real variant's ledger picks."""
    return {
        (key, ck): ledger_picks(run, option)
        for (key, ck, placebo), option in options_by_key(run).items()
        if not placebo
    }


def shown(picks: Mapping[str, frozenset[int]]) -> dict:
    return {n: sorted(h) for n, h in sorted(picks.items())}


# --------------------------------------------------------------------------- the grid


def test_the_grid_is_pre_registered():
    """GRID holds the 96 variants, plain E15 among them; each frozen spec lists its family's
    variants (the main family all 96, the 10am family the 24 with k None) and names its stack."""
    module = cr()
    grid = list(module.GRID)
    keys = [C.key_of(s.fav_max, s.ranks, s.k) for s in grid]
    assert len(keys) == 96 and len(set(keys)) == 96, len(keys)
    assert set(keys) == {C.key_of(*k) for k in C.GRID_KEYS}
    assert module.CoplacerSpec(1.5, (2, 3), None) in grid, "plain E15 is not in the grid"

    def listed(spec: dict) -> set[tuple]:
        found, todo = set(), [spec]
        while todo:
            node = todo.pop()
            if isinstance(node, dict):
                if {"fav_max", "ranks", "k"} <= set(node):
                    found.add(C.key_of(node["fav_max"], node["ranks"], node["k"]))
                todo += list(node.values())
            elif isinstance(node, list):
                todo += node
        return found

    main = module.family_spec(C.STACK)
    assert json.loads(json.dumps(main)) == main, "the spec is plain JSON"
    assert main == module.family_spec(C.STACK), "the spec is the same on every call"
    assert C.STACK in json.dumps(main), "the spec does not name the stack it reads"
    assert module.family_spec(C.OTHER_STACK) != main, "another stack is another spec"
    assert listed(main) == {C.key_of(*k) for k in C.GRID_KEYS}
    ten = module.family_spec_10am()
    assert json.loads(json.dumps(ten)) == ten
    assert listed(ten) == {C.key_of(*k) for k in C.UNFILTERED}
    assert _spec_hash(ten) != _spec_hash(main)


# --------------------------------------------------------------------------- the picks


def _boards() -> Iterator[RaceBoard]:
    """Hand-built edge boards, then seeded random ones: ties at every rank, unpriced horse
    numbers, favourites at, just over and far over 1.5, fields of 1 to 12."""
    yield board({1: 1.4, 2: 3.5, 3: 5.0, 4: 8.0, 5: 20.0})
    yield board({1: 1.5, 2: 3.5, 3: 5.0})  # exactly 1.5
    yield board({1: 1.51, 2: 3.5, 3: 5.0})
    yield board({1: 1.2, 2: 4.0})  # two runners
    yield board({1: 1.2})
    yield board({})
    yield board({1: 1.4, 2: 1.4, 3: 5.0, 4: 7.0})  # tied favourites
    yield board({1: 1.3, 2: 4.0, 3: 4.0, 4: 6.0})  # tied for rank 2
    yield board({1: 6.0, 2: 4.0, 3: 1.3, 4: 4.0, 5: 4.0})  # three tied behind
    yield board({2: 1.45, 5: 6.0, 7: 3.2, 9: 11.0}, scratched={1, 3})  # unpriced numbers
    yield board({3: 1.1, 8: 2.5, 11: 2.5}, scratched={1, 2})
    rng = np.random.default_rng(713)
    prices = (1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.0, 4.5, 4.5, 7.0, 12.0, 30.0)
    for _ in range(300):
        n = int(rng.integers(1, 13))
        numbers = sorted(rng.choice(np.arange(1, 17), size=n, replace=False).tolist())
        yield board({int(h): float(rng.choice(prices)) for h in numbers})


def test_plain_e15_picks_what_798s_e15_rule_picks(study):
    """The baseline is the leaderboard's E15: plain E15 picks exactly what #798's rule
    `e15:PLACE:ranks2-3:fav-le1.5` (`predicted_final.select`, `_e15`) picks, on boards with ties
    and unpriced runners; and in the run, plain E15's tickets at each checkpoint are that rule's
    on each scored race's board projected with its own fold's nowcast."""
    module = cr()
    plain = module.CoplacerSpec(1.5, (2, 3), None)
    fired = idle = tied = 0
    for b in _boards():
        want = horses_of(pf.select(C.E15_RULE, b, race=race_for(b)))
        got = horses_of(module.pick(plain, b))
        assert got == want, f"{b.win}: E15 picks {want}, plain E15 picked {got}"
        fired, idle = fired + (want is not None), idle + (want is None)
        order = sorted(b.win.values())
        tied += len(order) >= 3 and len(set(order[:4])) < len(order[:4])
    assert fired >= 40 and idle >= 40 and tied >= 20, (fired, idle, tied)

    by_key = options_by_key(study)
    for ck in C.CHECKPOINTS:
        want = {}
        for name in C.SCORED:
            if not C.RACES[name].has_place:
                continue
            projected = pf.project_board(
                C.make_board(name, ck),
                nowcast=C.fold_nowcast(C.FOLD_OF[name]),
                checkpoint_min=ck,
            )
            picked = horses_of(pf.select(C.E15_RULE, projected, race=C.make_race(name)))
            if picked:
                want[name] = picked
        got = ledger_picks(study, by_key[(C.PLAIN, ck, False)])
        assert got == want, f"T-{ck}: E15 bought {shown(want)}, plain E15 {shown(got)}"
        assert want, f"T-{ck}: the fixture's E15 bets somewhere"


def test_grid_variants_pick_hand_built_tickets():
    """On Win board {1: 1.4, 2: 3.5, 3: 5.0, 4: 8.0, 5: 20.0}: (1.5, (2, 3)) buys Place on 2 and 3,
    (1.3, (2, 3)) nothing, (1.5, (2, 3, 4)) 2, 3 and 4; then every variant without k on boards
    whose numbers, favourite and field change the answer."""
    module = cr()

    def pick(win, fav_max, ranks, scratched=()):
        return horses_of(
            module.pick(module.CoplacerSpec(fav_max, ranks, None), board(win, scratched))
        )

    w = {1: 1.4, 2: 3.5, 3: 5.0, 4: 8.0, 5: 20.0}
    assert pick(w, 1.5, (2, 3)) == {2, 3}
    assert pick(w, 1.3, (2, 3)) is None
    assert pick(w, 1.5, (2, 3, 4)) == {2, 3, 4}
    assert pick(w, 1.5, (2,)) == {2}
    assert pick(w, 1.5, (3,)) == {3}
    assert pick(w, 1.4, (2, 3)) == {2, 3}, "a favourite at fav_max fires (at or under)"
    # the same prices on other numbers: the ranks follow the prices, not the numbers
    v = {1: 8.0, 2: 20.0, 3: 1.6, 4: 5.0, 5: 3.5}
    assert pick(v, 1.5, (2, 3)) is None
    assert pick(v, 1.6, (2, 3)) == {5, 4}
    assert pick(v, 2.0, (2, 3, 4)) == {5, 4, 1}
    assert pick(v, 1.8, (3,)) == {4}
    # every rank must be priced: three runners (two scratched) give no rank 4
    t = {1: 3.5, 2: 1.30, 3: 4.5}
    assert pick(t, 1.5, (2, 3), scratched={4, 5}) == {1, 3}
    assert pick(t, 1.5, (2, 3, 4), scratched={4, 5}) is None
    assert pick(t, 1.5, (3,), scratched={4, 5}) == {3}
    # ties go to the lower horse number
    tie = {1: 1.3, 2: 4.0, 3: 4.0, 4: 6.0}
    assert pick(tie, 1.3, (2,)) == {2}
    assert pick(tie, 1.3, (3,)) == {3}
    assert pick({4: 1.2, 2: 1.2, 9: 3.0, 6: 5.0}, 1.3, (2, 3)) == {4, 9}

    # every k-None variant on every board, from first principles
    boards = [w, v, t, tie, {1: 1.95, 2: 2.2, 3: 2.4, 4: 2.6}, {7: 1.35, 3: 2.0, 5: 2.0, 1: 9.0}]
    for win in boards:
        for key in C.UNFILTERED:
            want = C.ref_pick(key, win) or None
            assert pick(win, key[0], key[1]) == want, (win, key, want)


def test_the_stack_filter_keeps_runners_at_k_times_the_crowds_place_chance():
    """With k a runner of the spec's ranks stays only when its model Place chance is at least k x
    the crowd's: model {2: 0.50, 3: 0.30} against the crowd's {2: 0.40, 3: 0.35} keeps horse 2 at
    k 1.1; the filter never adds a rank, never fires a race the favourite does not, and a runner
    without a chance on either side does not stay."""
    module = cr()
    w = board({1: 1.4, 2: 3.5, 3: 5.0, 4: 8.0, 5: 20.0})

    def pick(spec_key, model, crowd, b=w):
        spec = module.CoplacerSpec(*spec_key)
        return horses_of(module.pick(spec, b, model_place=model, crowd_place=crowd))

    # the ticket's case
    model, crowd = {(2,): 0.50, (3,): 0.30}, {(2,): 0.40, (3,): 0.35}
    assert pick((1.5, (2, 3), 1.1), model, crowd) == {2}
    assert pick((1.5, (2, 3), 1.0), model, crowd) == {2}
    assert pick((1.5, (3,), 1.0), model, crowd) is None

    # model / crowd: 1 at 1.125, 2 at 1.30, 3 at 1.0286, 4 at 2.25, 5 at 0.33 (off every k)
    model = {(1,): 0.90, (2,): 0.52, (3,): 0.36, (4,): 0.45, (5,): 0.05}
    crowd = {(1,): 0.80, (2,): 0.40, (3,): 0.35, (4,): 0.20, (5,): 0.15}
    assert pick((1.5, (2, 3), 1.0), model, crowd) == {2, 3}
    assert pick((1.5, (2, 3), 1.1), model, crowd) == {2}
    assert pick((1.5, (2, 3), 1.25), model, crowd) == {2}
    assert pick((1.5, (2, 3, 4), 1.25), model, crowd) == {2, 4}
    assert pick((1.5, (3,), 1.0), model, crowd) == {3}
    assert pick((1.5, (3,), 1.1), model, crowd) is None
    # horse 4 rates far above the crowd but is not a rank of (2, 3): never bought
    assert pick((1.5, (2, 3), 1.0), model, crowd) == {2, 3}
    # the favourite over fav_max: no bet whatever the chances
    assert pick((1.3, (2, 3), 1.0), model, crowd) is None
    # a runner without a model or a crowd chance does not stay
    assert pick((1.5, (2, 3), 1.0), {(3,): 0.9}, crowd) == {3}
    assert pick((1.5, (2, 3), 1.0), model, {(3,): 0.1}) == {3}
    assert pick((1.5, (2, 3), 1.0), {}, {}) is None
    # k None reads no chance at all
    assert pick((1.5, (2, 3), None), None, None) == {2, 3}
    assert pick((1.5, (2, 3), None), {}, {}) == {2, 3}

    # every filtered variant on two boards (other numbers at the ranks), from first principles
    v = board({1: 8.0, 2: 20.0, 3: 1.6, 4: 5.0, 5: 3.5})
    assert pick((2.0, (2, 3, 4), 1.1), model, crowd, v) == {4, 1}
    for b in (w, v):
        for key in C.FILTERED:
            want = C.ref_pick(key, b.win, model, crowd) or None
            assert pick(key, model, crowd, b) == want, (b.win, key, want)


# --------------------------------------------------------------------------- the main run


def test_each_variant_is_paired_with_plain_e15_on_the_same_races(study):
    """Each real variant but plain E15 has one descriptive pairing row: its return per 100 yen
    less plain E15's at the same checkpoint on the races plain E15 bet (the variant's bets among
    them; unmeasured when it staked nothing there). The support module has checked that the
    rows' own difference and the races both bet give other gains."""
    measured = 0
    for (key, ck, placebo), option in options_by_key(study).items():
        if placebo or key == C.PLAIN:
            continue
        mine = pairing_rows(study, option)
        assert len(mine) == 1, f"{option}: {len(mine)} pairing rows"
        row = mine[0]
        want = C.ref_gain(C.RIGHT, key, ck)
        if want is None:
            assert row.return_per_100 is None, (option, row.return_per_100)
            continue
        assert row.return_per_100 == pytest.approx(want, abs=1e-9), (
            f"{option}: gain {row.return_per_100}, want {want} (on both: "
            f"{C.ref_gain(C.RIGHT, key, ck, on='both')}, rows' own: "
            f"{C.ref_gain(C.RIGHT, key, ck, on='own')})"
        )
        if row.ci_lo is not None and row.ci_hi is not None:
            assert row.ci_lo <= row.ci_hi
        measured += 1
    assert measured >= 40, measured


def test_the_placebo_shuffles_the_stack_within_race(study):
    """Each filtered variant's placebo twin (a comparator) bets what the filter keeps when the
    stack's p is permuted among the runners of each race at that checkpoint: in every race a pick
    set that some assignment of the race's own model Place chances to its runners gives (so never
    a runner the unfiltered variant does not buy); where the race's p is the same for every runner
    (A3 at T-6, B2 at T-11) exactly the real picks; and not the real picks everywhere."""
    by_key = options_by_key(study)
    uniform_kept = differs = 0
    for key in C.FILTERED:
        for ck in C.CHECKPOINTS:
            option = by_key[(key, ck, True)]
            assert study.rows[option].kind == "comparator", option
            twin = ledger_picks(study, option)
            real = C.RIGHT[(key, ck)]
            assert set(twin) <= set(C.SCORED), f"{option} bet an unscored race"
            for name in C.SCORED:
                if not C.RACES[name].has_place:
                    continue
                picks = twin.get(name, frozenset())
                base = sorted(C.RIGHT[(C.unfiltered(key), ck)].get(name, ()))
                assert C.placebo_possible(name, ck, key, picks), (
                    f"{option}: {name} bought {sorted(picks)}, which no shuffle of {name}'s own "
                    f"p at T-{ck} gives (unfiltered {base})"
                )
            for name, at in C.UNIFORM:
                if at == ck:
                    assert twin.get(name) == real.get(name), (
                        f"{option}: a within-race shuffle of equal p moved {name}'s picks"
                    )
                    uniform_kept += bool(real.get(name))
            differs += twin != real
    assert uniform_kept >= 4, "the fixture's uniform races keep a filtered pick"
    assert differs >= 10, f"the placebo equals the real picks in all but {differs} variants"


def test_place_bets_settle_at_the_final_dividends_with_refunds(study):
    """100 yen a Place ticket at the race's final dividends: a paying row's dividend, the 100 yen
    back on a refund row (horse 4 of RF, scratched after T-6), nothing for an unplaced horse; a race
    without a Place dividend row (NP) is no bet; every row's return is its tickets' ratio."""
    by_key = options_by_key(study)

    def paid(key, ck, name) -> dict[int, float]:
        rows = study.ledger.loc[
            (study.ledger["option_id"].astype(str) == by_key[(key, ck, False)]).to_numpy()
            & (study.ledger["race_id"].astype(str) == C.race_id(name)).to_numpy()
        ]
        assert (rows["stake"].astype(float) == 100.0).all()
        return {int(c): float(p) for c, p in zip(rows["combination"], rows["paid"], strict=True)}

    # written out by hand from the fixture's boards and dividends
    assert paid(C.PLAIN, 6, "RF") == {2: 160.0, 4: 100.0}  # 2 placed; 4 refunded
    assert paid((2.0, (2, 3, 4), None), 11, "RF") == {2: 160.0, 4: 100.0, 1: 420.0}
    assert paid(C.PLAIN, 11, "RF") == {}  # its favourite is projected at 1.55
    assert paid(C.PLAIN, 6, "T3") == {1: 190.0, 3: 0.0}  # two places of five drawn
    assert paid(C.PLAIN, 11, "A1") == {4: 170.0, 3: 0.0}
    assert paid((1.5, (2, 3, 4), None), 11, "A1") == {4: 170.0, 3: 0.0, 1: 290.0}
    for key in C.GRID_KEYS:
        for ck in C.CHECKPOINTS:
            assert paid(key, ck, "NP") == {}, (key, ck)

    ledger = study.ledger
    assert not (ledger["race_id"].astype(str) == C.race_id("NP")).any(), "NP has no Place row"
    for (key, ck, placebo), option in by_key.items():
        rows = ledger.loc[ledger["option_id"].astype(str).to_numpy() == option]
        for rid, combo, p in zip(rows["race_id"], rows["combination"], rows["paid"], strict=True):
            assert float(p) == pytest.approx(C.ref_paid(C.NAME_OF[str(rid)], int(combo))), option
        row = study.rows[option]
        if placebo:
            continue
        want = C.ref_return(C.RIGHT[(key, ck)])
        if want is None:
            assert row.return_per_100 is None, option
        else:
            assert row.return_per_100 == pytest.approx(want, abs=1e-9), (option, want)


# --------------------------------------------------------------------------- pre-registration


class Reads(Mapping):
    """A mapping of frames that records every key read."""

    def __init__(self, frames: Mapping[str, pd.DataFrame]) -> None:
        self.frames = dict(frames)
        self.read: list[str] = []

    def __getitem__(self, key):
        self.read.append(key)
        return self.frames[key]

    def __iter__(self):
        self.read.append("<iter>")
        return iter(self.frames)

    def __len__(self) -> int:
        self.read.append("<len>")
        return len(self.frames)


MAIN_CASES = ("nothing-frozen", "frozen-with-another-spec", "the-spec-under-another-family")
TEN_AM_CASES = ("nothing-frozen", "frozen-with-another-spec", "only-the-main-family-frozen")


@pytest.mark.parametrize("case", MAIN_CASES)
def test_run_refuses_before_the_family_is_frozen(case, tmp_path, monkeypatch):
    """`run_study` refuses with FamilyNotFrozen before it reads a race or asks a fold unless
    FAMILY is frozen with its spec; nothing is recorded or written. `run_10am` likewise before
    it reads any of its frames unless FAMILY_10AM is frozen with its own."""
    module = cr()
    data = tmp_path / "data"
    monkeypatch.setenv(C.DATA_VAR, str(data))
    registry = C.temp_registry(tmp_path)
    if case == "frozen-with-another-spec":
        registry.freeze_family(C.FAMILY, {"family_id": C.FAMILY, "not": "the spec"})
    elif case == "the-spec-under-another-family":
        registry.freeze_family("japan-coplacer-refine-v0", module.family_spec(C.STACK))
    read: list = []

    def races():
        read.append(True)
        yield from C.study_races()

    nowcasts = C.Spy(C.fold_nowcasts().nowcast_for)
    orderings = C.Spy(C.ordering_folds().for_date)
    out_dir = data / "reports" / "coplacer-refine"
    with pytest.raises(module.FamilyNotFrozen):
        module.run_study(
            races=races(),
            stack=C.stack_frame(),
            nowcast_for=nowcasts,
            ordering_for=orderings,
            registry=registry,
            out_dir=out_dir,
            seed=C.SEED,
            n_boot=C.N_BOOT,
        )
    assert read == [], "a race was read before the freeze was checked"
    assert nowcasts.asked == [] and orderings.asked == [], "a fold was asked before the check"
    assert registry.records(C.FAMILY) == []
    assert C.files_under(data) == [], "a file was written before the freeze was checked"


@pytest.mark.parametrize("case", TEN_AM_CASES)
def test_run_10am_refuses_before_its_family_is_frozen(case, tmp_path, monkeypatch):
    module = cr()
    data = tmp_path / "data"
    monkeypatch.setenv(C.DATA_VAR, str(data))
    registry = C.temp_registry(tmp_path)
    if case == "frozen-with-another-spec":
        registry.freeze_family(C.FAMILY_10AM, {"family_id": C.FAMILY_10AM, "not": "the spec"})
    elif case == "only-the-main-family-frozen":
        registry.freeze_family(C.FAMILY, module.family_spec(C.STACK))
    frames = Reads(C.ten_am_data())
    with pytest.raises(module.FamilyNotFrozen):
        module.run_10am(
            data=frames,
            registry=registry,
            out_dir=data / "reports" / "coplacer-refine-10am",
            seed=C.SEED,
            n_boot=C.N_BOOT,
        )
    assert frames.read == [], f"{frames.read} read before the freeze was checked"
    assert registry.records(C.FAMILY_10AM) == []
    assert C.files_under(data) == []


def test_freeze_names_the_stack_the_pointer_names(tmp_path, monkeypatch):
    """`freeze` freezes both families, the main one on the stack whose live fit current.json's
    "ensemble" entry names; once frozen, the family runs on that stack's p even after the pointer
    moves to another stack (a rerun on a later stack is a new family)."""
    module = cr()
    data = tmp_path / "data"
    monkeypatch.setenv(C.DATA_VAR, str(data))
    C.write_pointer(data, stack=C.STACK, family=C.STACK_FAMILY, fit_id="aaaaaaaaaaaa")
    registry = C.temp_registry(tmp_path)
    module.freeze(registry)
    assert registry.frozen_spec_hash(C.FAMILY) == _spec_hash(module.family_spec(C.STACK))
    assert registry.frozen_spec_hash(C.FAMILY_10AM) == _spec_hash(module.family_spec_10am())

    C.write_pointer(data, stack=C.OTHER_STACK, family=C.OTHER_FAMILY, fit_id="bbbbbbbbbbbb")
    races = C.study_races(C.POINTER_RACES)
    module.run_study(
        races=races,
        stack=C.stack_frame(),
        nowcast_for=C.fold_nowcasts().nowcast_for,
        ordering_for=C.ordering_folds().for_date,
        registry=registry,
        out_dir=data / "reports" / "coplacer-refine",
        seed=C.SEED,
        n_boot=C.N_BOOT,
    )
    run = collect(registry, C.FAMILY, data, data / "reports" / "coplacer-refine")
    want = C.ref_picks(C.reading(races=C.POINTER_RACES))
    got = picks_table(run)
    assert set(got) == set(want)
    for key, picks in want.items():
        assert got[key] == picks, f"{key}: {shown(got[key])}, the frozen stack's {shown(picks)}"


def test_holdout_days_are_dropped(study, ten_am):
    """A holdout day's race (dividends planted to move every total) is dropped before its fold is
    asked; the holdout is never opened; neither ledger nor any row reads it."""
    held = C.RACES["HELD"].day
    for run in (study, ten_am):
        assert run.opened == [], "LockedHoldout.open was called"
        days = pd.to_datetime(run.ledger["race_date"]).dt.date
        assert not any(is_holdout_day("japan", d) for d in set(days)), "a holdout day is bet"
        assert len(run.ledger), "the ledger is empty"
    assert held not in study.nowcasts.asked and held not in study.orderings.asked
    scored_days = {C.RACES[n].day for n in C.SCORED}
    assert scored_days <= set(study.nowcasts.asked) and scored_days <= set(study.orderings.asked)
    assert C.race_id("HELD") not in set(study.ledger["race_id"].astype(str))
    assert C.ten_am_race_id("JHELD") not in set(ten_am.ledger["race_id"].astype(str))
    for (key, ck, placebo), option in options_by_key(study).items():
        if not placebo:
            want = C.ref_return(C.RIGHT[(key, ck)])
            got = study.rows[option].return_per_100
            assert (got is None) == (want is None) and (want is None or got == pytest.approx(want))
    for (key, _, _), option in options_by_key(ten_am).items():
        want = C.ten_am_return(C.TEN_AM_RIGHT[key])
        got = ten_am.rows[option].return_per_100
        assert (got is None) == (want is None) and (want is None or got == pytest.approx(want))


# --------------------------------------------------------------------------- the 10am family


def ledger_set(run: Run) -> set[tuple]:
    frame = run.ledger
    return set(
        zip(
            frame["option_id"].astype(str),
            frame["race_id"].astype(str),
            frame["combination"].astype(str),
            frame["stake"].astype(float),
            frame["paid"].astype(float),
            strict=True,
        )
    )


@pytest.mark.parametrize("final", ["drop", "scramble"])
def test_10am_selection_never_reads_final_odds(final, ten_am, tmp_path, monkeypatch):
    """The 10am selection is the 10am board's: removing every final price (SED's final Win and
    Place figures, the runners' final Win odds), or rewriting them so they would pick otherwise in
    every race, leaves every pick, ticket and row unchanged."""
    by_key = options_by_key(ten_am)
    for key in C.TEN_AM_KEYS:
        got = ledger_picks(ten_am, by_key[(key, None, False)], C.TEN_AM_NAME_OF)
        assert got == C.TEN_AM_RIGHT[key], (key, shown(got), shown(C.TEN_AM_RIGHT[key]))
    assert C.ten_am_picks("win_final") != C.TEN_AM_RIGHT  # the final prices pick otherwise
    early = C.ten_am_race_id("JEARLY")  # decided at 09:53, before any 10am release
    assert early not in set(ten_am.ledger["race_id"].astype(str)), "a board read after its t"

    monkeypatch.setenv(C.DATA_VAR, str(tmp_path / "data"))
    other = run_ten_am(tmp_path, final=final)
    assert ledger_set(other) == ledger_set(ten_am), f"{final}: the tickets moved"
    assert set(other.rows) == set(ten_am.rows)
    for option, row in ten_am.rows.items():
        assert other.rows[option].return_per_100 == row.return_per_100, option


# --------------------------------------------------------------------------- the ledgers


def test_the_ledger_holds_every_bet_of_every_variant(study, ten_am):
    """Both ledgers exist where #1023's ledgers live, in its columns, one row per ticket of every
    variant and placebo, under the variant's row; every real variant's tickets are the reference's
    (each race on its own fold's nowcast and ordering and the frozen stack's p at that checkpoint),
    and every option's tickets sum to its row's return."""
    for run, family in ((study, C.FAMILY), (ten_am, C.FAMILY_10AM)):
        assert run.ledger_path.is_file(), f"no ledger at {run.ledger_path}"
        ledger = run.ledger
        assert tuple(ledger.columns) == LEDGER
        assert (ledger["family_id"].astype(str) == family).all()
        assert (ledger["pool"].astype(str) == "PLACE").all()
        assert (ledger["stake"].astype(float) == 100.0).all()
        options = set(ledger["option_id"].astype(str))
        assert options <= set(run.key_of), "a ledger ticket under no variant's row"
        assert options <= set(run.rows)
        for option, (_, ck, placebo) in run.key_of.items():
            mine = ledger.loc[ledger["option_id"].astype(str).to_numpy() == option]
            assert (mine["placebo"].astype(bool) == placebo).all(), option
            if ck is not None:
                assert (mine["checkpoint"].astype(int) == ck).all(), option
            row = run.rows[option]
            if mine.empty:
                assert row.return_per_100 is None, option
                continue
            ratio = 100.0 * mine["paid"].astype(float).sum() / mine["stake"].astype(float).sum()
            assert row.return_per_100 == pytest.approx(ratio, abs=1e-9), option

    # every real variant's tickets, race by race
    table = picks_table(study)
    assert set(table) == set(C.RIGHT)
    for key, picks in C.RIGHT.items():
        assert table[key] == picks, f"{key}: {shown(table[key])}, want {shown(picks)}"
    names = C.NAME_OF
    for rid, meeting, day in zip(
        study.ledger["race_id"], study.ledger["meeting_id"], study.ledger["race_date"], strict=True
    ):
        name = names[str(rid)]
        assert str(meeting) == C.meeting_id(name) and pd.Timestamp(day).date() == C.RACES[name].day
    by_key = options_by_key(ten_am)
    for key in C.TEN_AM_KEYS:
        got = ledger_picks(ten_am, by_key[(key, None, False)], C.TEN_AM_NAME_OF)
        assert got == C.TEN_AM_RIGHT[key], key


# --------------------------------------------------------------------------- records and rows


def test_every_variant_pairing_and_placebo_is_a_record_and_a_row(study, ten_am):
    """One licensed record per variant x checkpoint and per placebo twin (none for a variant
    without k), each one leaderboard row, withheld, with its kind and selection; a variant that
    never bet (every (1.3, ...) at T-11) is an unmeasured row, not a missing one. The 10am family:
    one record per k-None variant, its sources holding JRDB, selection decision_time."""
    want = {(C.key_of(*key), ck, False) for key in C.GRID_KEYS for ck in C.CHECKPOINTS}
    want |= {(C.key_of(*key), ck, True) for key in C.FILTERED for ck in C.CHECKPOINTS}
    got = [variant_key(r) for r in study.records]
    assert len(got) == len(set(got)) == len(want) == 336, len(got)
    assert set(got) == want
    variants = [(r.family_id, r.variant) for r in study.records]
    assert len(variants) == len(set(variants)), "a (family_id, variant) recorded twice"
    for record in study.records:
        key, ck, placebo = variant_key(record)
        assert record.ticket == C.TICKET and is_licensed_record(record), record.variant
        row = study.rows[f"{C.FAMILY}/{record.variant}"]
        assert row.kind == ("comparator" if placebo else "rule"), record.variant
        assert row.selection == C.label(ck), (record.variant, row.selection)
        assert row.withheld and not row.descriptive, record.variant
        assert (row.return_per_100 is not None) == bool(
            ledger_picks(study, f"{C.FAMILY}/{record.variant}")
        ), record.variant
        if not placebo and key != C.PLAIN:
            assert len(pairing_rows(study, f"{C.FAMILY}/{record.variant}")) == 1, record.variant
    for ranks in C.RANK_SETS:
        for k in C.KS:
            option = options_by_key(study)[(C.key_of(1.3, ranks, k), 11, False)]
            assert study.rows[option].return_per_100 is None, f"{option} never bet"

    got = [variant_key(r) for r in ten_am.records]
    assert sorted(got) == sorted((C.key_of(*key), None, False) for key in C.UNFILTERED), got
    for record in ten_am.records:
        assert "jrdb" in {s.lower() for s in record.sources}, record.sources
        assert is_licensed_record(record) and record.ticket == C.TICKET
        row = ten_am.rows[f"{C.FAMILY_10AM}/{record.variant}"]
        assert row.kind == "rule" and row.selection == "decision_time" and row.withheld
        key = variant_key(record)[0]
        want_return = C.ten_am_return(C.TEN_AM_RIGHT[key])
        if want_return is None:
            assert row.return_per_100 is None, record.variant
        else:
            assert row.return_per_100 == pytest.approx(want_return, abs=1e-9), record.variant


def test_reports_are_private(study, ten_am, tmp_path, monkeypatch):
    """Each run writes its report under out_dir; an out_dir inside the repository is refused
    (LicensedOutputInRepo) with nothing recorded and nothing created there."""
    assert C.files_under(study.out_dir), "the main run wrote no report"
    assert C.files_under(ten_am.out_dir), "the 10am run wrote no report"
    module = cr()
    monkeypatch.setenv(C.DATA_VAR, str(tmp_path / "data"))
    registry = C.temp_registry(tmp_path)
    registry.freeze_family(C.FAMILY, module.family_spec(C.STACK))
    registry.freeze_family(C.FAMILY_10AM, module.family_spec_10am())
    target = REPO_ROOT / "coplacer-refine-reports-must-not-exist"
    with pytest.raises(LicensedOutputInRepo):
        module.run_study(
            races=C.study_races(C.POINTER_RACES),
            stack=C.stack_frame(),
            nowcast_for=C.fold_nowcasts().nowcast_for,
            ordering_for=C.ordering_folds().for_date,
            registry=registry,
            out_dir=target,
            seed=C.SEED,
            n_boot=C.N_BOOT,
        )
    with pytest.raises(LicensedOutputInRepo):
        module.run_10am(
            data=C.ten_am_data(), registry=registry, out_dir=target, seed=C.SEED, n_boot=C.N_BOOT
        )
    assert not target.exists()
    assert registry.records(C.FAMILY) == [] and registry.records(C.FAMILY_10AM) == []


def test_the_commands_are_registered():
    """`horsetrack japan coplacer-refine` has freeze, run and run-10am."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    result = CliRunner().invoke(app, ["japan", "coplacer-refine", "--help"])
    assert result.exit_code == 0, result.output
    # Typer colours the help under CI (GITHUB_ACTIONS, FORCE_COLOR): read it without the escapes.
    plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)
    names = set(re.findall(r"(?m)^\W*([a-z][a-z0-9-]*)\s", plain))
    assert {"freeze", "run", "run-10am"} <= names, plain
