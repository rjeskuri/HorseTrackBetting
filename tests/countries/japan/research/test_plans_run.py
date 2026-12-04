"""Ticket #816: the plan family scored on history per walk-forward fold (provisional),
`research/plans_run.py`.

Contract pinned here, in ``horsetrack.countries.japan.research.plans_run``:

- ``FAMILY == "japan-plans-v1-provisional"``, ``CHECKPOINTS == (11, 6)``, an exception class
  ``FamilyNotFrozen`` and ``family_spec() -> dict``, the spec frozen before any scored read: plain
  JSON naming the family, every ``betting.plans.PLAN_GRID`` variant as a mapping with its "pool",
  "cover_n" and "k", the checkpoints [11, 6] and the model ``stack_c4_v1`` (its crowd-chance rule,
  bootstrap, pairing and placebo are the spec's to state; the reviewer reads them).
- ``run_study(*, races, oof_p, nowcast_for, ordering_for, registry, out_dir, seed, n_boot)``:
  - ``races``: ``predicted_final.RaceInput``s (#798's: boards at T-11 and T-6 with Win, Quinella
    and bracket prices, the dividends with ``is_refund``, horse -> bracket);
  - ``oof_p``: the members' export (``models.stacking``'s long format: race_id, horse_id, member,
    logp, p, member_fold, member_train_end) with each runner's ``horse_no``; the model p of a race
    at T-k is its rows of member ``stack_c4_v1-t<k>``, no other member's and no other checkpoint's;
  - ``nowcast_for(race_date) -> NowcastV0`` (``FoldNowcasts.nowcast_for``) and
    ``ordering_for(race_date) -> OrderingFit`` (``OrderingFolds.for_date``): the race's own fold's
    fits; a KeyError from either and the race is not scored.
  It refuses with ``FamilyNotFrozen`` before it reads a race or asks either lookup unless
  ``FAMILY`` is frozen with ``family_spec()``; refuses (``models.stacking.InvalidProvenance``) a
  stack row that is not out of fold for its race (``member_train_end`` missing, or on or after the
  race day), appending no record and writing no file; and drops a holdout day's race before asking
  its fold (``LockedHoldout.open`` is never called). Per scored race and checkpoint k it projects
  the T-k board with the fold's nowcast (``predicted_final.project_board``), takes the crowd's
  chances (``plans.crowd_chances`` on that projection) and the model's (``plans.model_chances`` of
  the stack's p), both with the fold's ordering fit, builds every ``PLAN_GRID`` plan
  (``plans.build_plan``, the runners on the T-k board as starters) and settles 100 yen per ticket
  at the race's dividends as #713 settles them (``spread_scan._settle``: a paying row's dividend,
  a refund row the stake back, else nothing). A race without the stack's p at T-k is not scored
  at T-k.
  - The placebo: every ``PLAN_GRID`` variant again with the stack's p shuffled among the runners
    of each race (seeded by ``seed``).
  - The pairing of (pool, cover_n, k), both set, at T-k: that plan against (pool, None, k) on the
    races where both bet (the races upside-only bet: cover + upside holds its tickets), cover +
    upside's return per 100 yen less upside-only's, one meeting bootstrap for both sides.
- It returns a result with
  - ``rows``: one dict per (variant, checkpoint), the placebo's included: "family_id", "pool",
    "cover_n", "k", "checkpoint_min", "placebo" (bool), "kind" ("rule"; a placebo's "rule" or
    "comparator"), "selection" (``predicted_final@T-k``), "rule" (text naming the pool, the cover
    size and k, one text per row of a checkpoint), "note" (holding 'provisional: board and form
    members'), "n_bets" (races with a ticket), "n_tickets", "n_meetings", "staked_yen",
    "returned_yen", "return_per_100" (None without a bet), "ci_lo", "ci_hi" (D7's meeting
    bootstrap, set from two meetings on);
  - ``pairings``: one dict per pairing and checkpoint: "pool", "cover_n", "k", "checkpoint_min",
    "n_races", "gain" (None without a paired race), "gain_lo", "gain_hi";
  - ``report_path``: the private report, through ``write_report`` under ``out_dir``.
- Records: one per (variant, checkpoint) in ``FAMILY``, the placebo's included, ``(family_id,
  variant)`` unique, ticket 816, licensed (JRA-VAN boards), a walk-forward fold scheme, params
  "pool", "cover_n", "k", "checkpoint_min", "placebo" and "selection"; each names the nowcast and
  ordering fit ids of every fold that scored a race. The pairing of (pool, cover_n, k) at T-k
  rides on that variant's record.
- Rows on the leaderboard (``leaderboard_backfill.legacy_rows``, which ``leaderboard_build``
  reads): per record one row, option id ``<FAMILY>/<variant>``, with the result row's kind,
  selection, rule, note and return; per pairing one descriptive row (a difference, not a return:
  shown, never ranked) whose option id extends its cover + upside variant's, the gain its value.

The inputs are synthetic (``plans_run_support``, whose reference re-derives every plan and checks
at import that each wrong reading gives another table); registries are temp files and the data
directory a temp directory.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party.
from __future__ import annotations  # noqa: I001

import itertools
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import plans_run_support as P
from day_cap_support import legacy_hash
from horsetrack.core.eval import holdout
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.leaderboard import KINDS
from horsetrack.core.eval.registry import Registry, _spec_hash, is_licensed_record
from horsetrack.countries.japan.betting.plans import PLAN_GRID
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

REPO_ROOT = Path(__file__).resolve().parents[4]
N_GRID = len(PLAN_GRID)  # 66


def plans_run():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import plans_run as module

    return module


class Forbidden(AssertionError):
    pass


def frozen_registry(root: Path) -> Registry:
    registry = P.temp_registry(root)
    registry.freeze_family(plans_run().FAMILY, plans_run().family_spec())
    return registry


def run(registry, out_dir, *, races, oof_p, nowcast_for, ordering_for):
    return plans_run().run_study(
        races=races,
        oof_p=oof_p,
        nowcast_for=nowcast_for,
        ordering_for=ordering_for,
        registry=registry,
        out_dir=out_dir,
        seed=P.SEED,
        n_boot=P.N_BOOT,
    )


def k_of(value) -> float | None:
    return None if value is None else float(value)


def row_key(row) -> tuple:
    return (row["pool"], row["cover_n"], k_of(row["k"]), int(row["checkpoint_min"]))


def rows_by_key(rows) -> dict[tuple, dict]:
    """(pool, cover_n, k, checkpoint, placebo) -> the result row; each key once."""
    out = {}
    for row in rows:
        key = (*row_key(row), bool(row["placebo"]))
        assert key not in out, f"{key} is two rows"
        out[key] = row
    return out


def record_key(record) -> tuple:
    p = record.params
    return (p["pool"], p["cover_n"], k_of(p["k"]), int(p["checkpoint_min"]), bool(p["placebo"]))


def expected_keys() -> set[tuple]:
    return {(*P.key_of(s, ck), placebo) for s in PLAN_GRID for ck in P.CHECKPOINTS
            for placebo in (False, True)}  # fmt: skip


def totals(row) -> tuple:
    return (
        row["n_bets"],
        row["n_tickets"],
        row["n_meetings"],
        row["staked_yen"],
        row["returned_yen"],
    )


def names_variant(rule: str, pool: str, cover_n, k) -> bool:
    """The rule text names the pool (its code or in words), the cover size and k."""
    text = rule.lower().replace("_", " ")
    if pool.lower().replace("_", " ") not in text:
        return False
    if cover_n is not None and str(cover_n) not in rule:
        return False
    return k is None or f"{float(k):g}" in rule


def on_record(r) -> str:
    return json.dumps(
        {"c": r.components, "p": r.params, "b": r.data_builds, "n": r.notes},
        default=str,
        sort_keys=True,
    )


def values(tree) -> list:
    """Every value in a JSON tree, containers included."""
    out = [tree]
    if isinstance(tree, dict):
        for v in tree.values():
            out += values(v)
    elif isinstance(tree, list):
        for v in tree:
            out += values(v)
    return out


@dataclass
class Study:
    result: object
    registry: Registry
    root: Path
    out_dir: Path
    nowcasts: P.Spy
    orderings: P.Spy
    opened: list
    board: list  # the family's leaderboard rows


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Study:
    root = tmp_path_factory.mktemp("plans-run").resolve()
    out_dir = root / "data" / "reports"
    opened: list = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise Forbidden("LockedHoldout.open was called: the run reads development days only")

    nowcasts = P.Spy(P.fold_nowcasts().nowcast_for)
    orderings = P.Spy(P.ordering_folds().for_date)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(root / "data"))
        mp.setattr(holdout.LockedHoldout, "open", no_open)
        registry = frozen_registry(root)
        result = run(
            registry,
            out_dir,
            races=P.study_races(),
            oof_p=P.oof_frame(),
            nowcast_for=nowcasts,
            ordering_for=orderings,
        )
        board = [r for r in legacy_rows(registry) if r.family_id == P.FAMILY]
    return Study(result, registry, root, out_dir, nowcasts, orderings, opened, board)


@pytest.fixture(scope="module")
def rows(study) -> dict:
    return rows_by_key(study.result.rows)


# --------------------------------------------------------------------------- settlement

# One designed race, read on a nowcast that moves nothing (the projection is the board): ten
# runners, horse 7 scratched after T-6 (its Win, Place and Quinella tickets are refunded; its
# bracket 7 keeps horse 8), the finish 4-1-3.
S_DAY = date(2020, 2, 15)
S_ID = "jra:2020-02-15:NAK:05"
S_ODDS = {1: 6.2, 2: 9.5, 3: 12.0, 4: 2.8, 5: 15.0, 6: 30.0, 7: 7.4, 8: 25.0, 9: 48.0, 10: 60.0}
S_P = {1: 0.15, 2: 0.12, 3: 0.06, 4: 0.30, 5: 0.03, 6: 0.046, 7: 0.22, 8: 0.02, 9: 0.044, 10: 0.01}
S_BRACKETS = P.jra_draw(10)  # 7 and 8 share bracket 7, 9 and 10 bracket 8
S_PAID = [
    ("WIN", "4", 280.0, False),
    ("PLACE", "4", 130.0, False),
    ("PLACE", "1", 190.0, False),
    ("PLACE", "3", 260.0, False),
    ("QUINELLA", "1,4", 870.0, False),
    ("BRACKET_QUINELLA", "1,4", 820.0, False),
    ("FORECAST", "4,1", 1_510.0, False),
    ("WIN", "7", 100.0, True),
    ("PLACE", "7", 100.0, True),
    *(("QUINELLA", f"{min(h, 7)},{max(h, 7)}", 100.0, True) for h in S_ODDS if h != 7),
]
S_UPSIDE_WIN = {1.1: {2, 6, 7, 9}, 1.25: {6, 7, 9}, 1.5: {7, 9}, 2.0: {9}}  # by hand below


def settlement_world() -> P.World:
    horses = tuple(sorted(S_ODDS))
    pairs = {c: 40.0 + 3 * c[0] + c[1] for c in itertools.combinations(horses, 2)}
    brackets = {}
    for a, b in itertools.combinations(horses, 2):
        key = tuple(sorted((S_BRACKETS[a], S_BRACKETS[b])))
        brackets[key] = 30.0 + 2 * key[0] + key[1]
    by_ck = {ck: dict(S_ODDS) for ck in P.CHECKPOINTS}
    return P.World(
        horses=horses,
        brackets=dict(S_BRACKETS),
        win=by_ck,
        quinella={ck: dict(pairs) for ck in P.CHECKPOINTS},
        bracket={ck: dict(brackets) for ck in P.CHECKPOINTS},
        stack={ck: dict(S_P) for ck in P.CHECKPOINTS},
        decoy={ck: dict(S_P) for ck in P.CHECKPOINTS},
        finish=(4, 1, 3),
    )


def settlement_race(world: P.World):
    from horsetrack.countries.japan.research import predicted_final as pf

    post = datetime(2020, 2, 15, 3, 30, tzinfo=timezone.utc)
    return pf.RaceInput(
        race_id=S_ID,
        race_date=S_DAY,
        meeting_id="jra:2020-02-15:NAK",
        race_class="MAIDEN",
        surface="turf",
        boards={ck: P.make_board(S_ID, post, ck, world, ck) for ck in P.CHECKPOINTS},
        final=P.make_board(S_ID, post, 0, world, 6, final=True),
        paid=P.paid_frame(S_ID, S_PAID),
        brackets=dict(S_BRACKETS),
    )


def settlement_oof() -> pd.DataFrame:
    rows = [
        {
            "race_id": S_ID,
            "horse_id": f"{S_ID}-H{h:02d}",
            "horse_no": h,
            "member": f"{P.STACK}-t{ck}",
            "logp": math.log(p),
            "p": p,
            "member_fold": "2020-01-01",
            "member_train_end": pd.Timestamp("2019-12-02"),
        }
        for ck in P.CHECKPOINTS
        for h, p in S_P.items()
    ]
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = frame["member_train_end"].astype("datetime64[ns]")
    return frame


def hand_settle(pool: str, combos) -> tuple[float, float]:
    """100 yen a ticket: a paying row's dividend per 100 yen, a refund row the 100 yen back."""
    staked = returned = 0.0
    for combo in combos:
        text = ",".join(str(h) for h in sorted(combo))
        staked += 100.0
        for p, c, dividend, refund in S_PAID:
            if p == pool and c == text:
                returned += 100.0 if refund else dividend
    return staked, returned


def test_a_plan_is_settled_at_the_final_dividends_ticket_by_ticket(tmp_path, monkeypatch):
    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    registry = frozen_registry(tmp_path)
    flat = P.make_nowcast(0.0, "synthetic-flat")  # mu = 0 everywhere: projected = observed
    fit = P.ordering_fit("2020Q1")
    result = run(
        registry,
        tmp_path / "data" / "reports",
        races=[settlement_race(settlement_world())],
        oof_p=settlement_oof(),
        nowcast_for=lambda day: flat,
        ordering_for=lambda day: fit,
    )
    got = rows_by_key(result.rows)

    # the designed race from first principles: model chance = p, crowd chance = normalised 1/odds
    total = sum(1.0 / o for o in S_ODDS.values())
    q = {h: (1.0 / o) / total for h, o in S_ODDS.items()}
    ranked = sorted(S_P, key=lambda h: -S_P[h])
    assert ranked[:4] == [4, 7, 1, 2]
    for k, horses in S_UPSIDE_WIN.items():
        assert {h for h in S_P if S_P[h] / q[h] >= k} == horses, k
        assert min(abs(S_P[h] / q[h] / k - 1.0) for h in S_P) > 0.03, "a ratio sits on k"

    def cover(pool: str, n: int | None) -> set:
        if n is None:
            return set()
        top = ranked[:n]
        if pool in ("WIN", "PLACE"):
            return {(h,) for h in top}
        if pool == "QUINELLA":
            return set(itertools.combinations(sorted(top), 2))
        return {
            tuple(sorted((S_BRACKETS[a], S_BRACKETS[b]))) for a, b in itertools.combinations(top, 2)
        }

    checked = 0
    for spec in PLAN_GRID:
        if spec.pool == "WIN":
            tickets = cover("WIN", spec.cover_n) | {
                (h,) for h in (S_UPSIDE_WIN[float(spec.k)] if spec.k is not None else ())
            }
        elif spec.k is None:
            tickets = cover(spec.pool, spec.cover_n)
        else:
            continue  # Place, Quinella and bracket upside: the walk-forward test's reference
        staked, returned = hand_settle(spec.pool, tickets)
        for ck in P.CHECKPOINTS:
            row = got[(*P.key_of(spec, ck), False)]
            assert row["n_tickets"] == len(tickets), (spec, ck)
            assert row["staked_yen"] == pytest.approx(staked), (spec, ck)
            assert row["returned_yen"] == pytest.approx(returned), (spec, ck)
            assert row["n_bets"] == (1 if tickets else 0), (spec, ck)
            if tickets:
                assert row["return_per_100"] == pytest.approx(100.0 * returned / staked)
            else:
                assert row["return_per_100"] is None, (spec, ck)
            checked += 1
    assert checked == 2 * (14 + 2 + 3 + 3)

    # anchors written out by hand: a refund pays the stake back, every ticket pays on its own
    def one(pool, n, k):
        row = got[(pool, n, k, 6, False)]
        return row["staked_yen"], row["returned_yen"]

    assert one("WIN", 2, None) == pytest.approx((200.0, 380.0))  # 4 wins 280, 7 refunded
    assert one("WIN", None, 1.1) == pytest.approx((400.0, 100.0))  # 2, 6, 9 lose, 7 refunded
    assert one("PLACE", 2, None) == pytest.approx((200.0, 230.0))  # 4 places 130, 7 refunded
    assert one("QUINELLA", 3, None) == pytest.approx((300.0, 1070.0))  # 1-4 870, 1-7 and 4-7 back
    assert one("BRACKET_QUINELLA", 3, None) == pytest.approx((300.0, 820.0))  # 1-4; 4-7, 1-7 lose
    assert one("BRACKET_QUINELLA", 2, None) == pytest.approx((100.0, 0.0))  # bracket 7 still runs


# --------------------------------------------------------------------------- walk-forward


def test_each_race_uses_its_folds_nowcast_ordering_and_oof_p(study, rows):
    """Every plan x checkpoint equals the reference where each race reads its own fold's nowcast,
    its own fold's ordering and the stack's p of that race at that checkpoint; the support
    module has checked that a shared or swapped nowcast or ordering, the observed boards, the
    other checkpoint's p, another member's p and B2 scored at T-11 each give another table."""
    shared = dict.fromkeys(P.SCORED, "2020Q2")
    assert not P.same_table(P.ref_table(P.reading(nowcast_on=shared)), P.RIGHT)
    assert not P.same_table(P.ref_table(P.reading(ordering_on=shared)), P.RIGHT)
    for name in ("PRE", "NOORD", "NOFIT"):
        assert not P.same_table(P.leaked_table(name), P.RIGHT), name

    for spec in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            key = P.key_of(spec, ck)
            row = rows[(*key, False)]
            expected = P.RIGHT[key]
            assert P.same(totals(row), expected), (key, totals(row), expected)
            if expected[0]:
                assert row["return_per_100"] == pytest.approx(100.0 * expected[4] / expected[3])
            else:
                assert row["return_per_100"] is None, key

    day = {name: P.CARD[name][0] for name in P.CARD}
    scored_days = {day[n] for n in P.SCORED}
    for spy, what in ((study.nowcasts, "nowcast_for"), (study.orderings, "ordering_for")):
        asked = set(spy.asked)
        assert scored_days <= asked, f"a scored race's date was not asked of {what}"
        assert asked <= set(day.values()), f"{what} was asked a date no race has"


def test_the_cover_pairing_is_on_the_same_races(study):
    """For each (pool, cover_n, k) at each checkpoint, cover + upside against upside-only on the
    races where both bet; the support module has checked that each plan on its own races (the
    two rows' plain difference) gives other gains."""
    loose = P.ref_pairings(same_races=False)
    assert any(not P.same(P.RIGHT_PAIRS[key], loose[key]) for key in P.RIGHT_PAIRS)

    pairings = [p for p in study.result.pairings if not p.get("placebo", False)]
    got = {}
    for p in pairings:
        key = row_key(p)
        assert key not in got, f"{key} is paired twice"
        got[key] = p
    assert set(got) == set(P.pairing_keys())
    measured = 0
    for key, (n_races, gain) in P.RIGHT_PAIRS.items():
        p = got[key]
        assert p["n_races"] == n_races, (key, p["n_races"], n_races)
        if gain is None:
            assert p["gain"] is None, key
            continue
        assert p["gain"] == pytest.approx(gain, abs=1e-9), (key, p["gain"], gain)
        if p["gain_lo"] is not None and p["gain_hi"] is not None:
            assert p["gain_lo"] <= p["gain_hi"], key
        measured += 1
    assert measured >= 20


# --------------------------------------------------------------------------- pre-registration


def test_the_frozen_spec_names_the_grid_checkpoints_and_model():
    module = plans_run()
    assert module.FAMILY == P.FAMILY
    assert tuple(module.CHECKPOINTS) == P.CHECKPOINTS
    spec = module.family_spec()
    assert json.loads(json.dumps(spec)) == spec, "the spec is plain JSON"
    assert spec == module.family_spec(), "the spec is the same on every call"
    found = values(spec)
    assert P.FAMILY in found, "the spec does not name its family"
    assert list(P.CHECKPOINTS) in found, "the spec does not name the checkpoints [11, 6]"
    assert P.STACK in json.dumps(spec), "the spec does not name the model stack_c4_v1"
    entries = [v for v in found if isinstance(v, dict) and {"pool", "cover_n", "k"} <= set(v)]
    named = {(v["pool"], v["cover_n"], k_of(v["k"])) for v in entries}
    for s in PLAN_GRID:
        assert (s.pool, s.cover_n, k_of(s.k)) in named, f"{s} is not in the frozen grid"


def _refused(registry: Registry, out_dir: Path, error, *, oof_p=None, lookups_untouched=True):
    read: list = []
    nowcasts = P.Spy(P.fold_nowcasts().nowcast_for)
    orderings = P.Spy(P.ordering_folds().for_date)

    def races():
        read.append(True)
        yield from P.study_races()

    with pytest.raises(error):
        run(
            registry,
            out_dir,
            races=races() if lookups_untouched else P.study_races(),
            oof_p=P.oof_frame() if oof_p is None else oof_p,
            nowcast_for=nowcasts,
            ordering_for=orderings,
        )
    if lookups_untouched:
        assert read == [], "a race was read before the freeze was checked"
        assert nowcasts.asked == [], "nowcast_for was asked before the freeze was checked"
        assert orderings.asked == [], "ordering_for was asked before the freeze was checked"
    assert [r for r in registry.records() if r.family_id == P.FAMILY] == []
    assert P.files_under(out_dir) == []


def test_run_refuses_before_the_family_is_frozen(tmp_path, monkeypatch):
    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    module = plans_run()
    spec = module.family_spec()
    cases = {
        "nothing-frozen": lambda reg: None,
        "frozen-with-another-spec": lambda reg: reg.freeze_family(
            P.FAMILY, {"family_id": P.FAMILY, "not": "the spec", "ticket": P.TICKET}
        ),
        "the-spec-frozen-under-another-family": lambda reg: reg.freeze_family(
            "japan-plans-v0-provisional", spec
        ),
    }
    for name, freeze in cases.items():
        root = tmp_path / name
        registry = P.temp_registry(root)
        freeze(registry)
        _refused(registry, tmp_path / "data" / name, module.FamilyNotFrozen)
        assert registry.frozen_spec_hash(P.FAMILY) != _spec_hash(spec)


@pytest.mark.parametrize("bad", ["trained-on-the-race-day", "no-train-end"])
def test_a_stack_p_not_out_of_fold_for_its_race_is_refused(tmp_path, monkeypatch, bad):
    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    registry = frozen_registry(tmp_path)
    oof = P.oof_frame()
    if bad == "trained-on-the-race-day":
        at = (oof["race_id"] == P.race_id("A2")) & (oof["member"] == f"{P.STACK}-t6")
        oof.loc[at, "member_train_end"] = pd.Timestamp(P.CARD["A2"][0])
    else:
        at = (oof["race_id"] == P.race_id("B1")) & (oof["member"] == f"{P.STACK}-t11")
        oof.loc[oof.index[at.to_numpy()][:1], "member_train_end"] = pd.NaT
    assert at.sum() > 0
    _refused(
        registry,
        tmp_path / "data" / "reports",
        stacking.InvalidProvenance,
        oof_p=oof,
        lookups_untouched=False,
    )


# --------------------------------------------------------------------------- rows and records


def test_rows_are_labelled_provisional_with_their_checkpoint(study, rows):
    assert set(rows) == expected_keys(), "one row per variant x checkpoint, the placebo's too"
    texts: dict[int, set[str]] = {ck: set() for ck in P.CHECKPOINTS}
    for (pool, n, k, ck, placebo), row in rows.items():
        assert row["family_id"] == P.FAMILY
        assert row["selection"] == P.label(ck)
        assert row["kind"] in (("rule", "comparator") if placebo else ("rule",)), row["kind"]
        assert isinstance(row["rule"], str) and names_variant(row["rule"], pool, n, k), row["rule"]
        assert row["rule"] not in texts[ck], f"two rows at T-{ck} read {row['rule']!r}"
        texts[ck].add(row["rule"])
        assert P.PROVISIONAL in (row["note"] or ""), (pool, n, k, ck, placebo)
        if row["n_meetings"] >= 2:
            assert row["ci_lo"] is not None and row["ci_hi"] is not None, (pool, n, k, ck)
            assert row["ci_lo"] <= row["ci_hi"]

    # on the leaderboard: every variant, the placebo's too, and every pairing
    records = study.registry.records(P.FAMILY)
    base = {f"{P.FAMILY}/{r.variant}": r for r in records}
    owned: dict[str, list] = {b: [] for b in base}
    for lb in study.board:
        owners = [b for b in base if lb.option_id.startswith(b)]
        assert owners, f"{lb.option_id} belongs to no record of the family"
        owned[max(owners, key=len)].append(lb)
    pairing = {row_key(p): p for p in study.result.pairings if not p.get("placebo", False)}
    for b, r in base.items():
        key = record_key(r)
        pool, n, k, ck, placebo = key
        mine = owned[b]
        plain = [lb for lb in mine if lb.option_id == b]
        assert len(plain) == 1 and not plain[0].descriptive, f"{b}: {len(plain)} rows"
        lb, row = plain[0], rows[key]
        assert lb.kind == row["kind"] and lb.selection == P.label(ck)
        assert lb.rule == row["rule"] and lb.pool == pool
        assert P.PROVISIONAL in (lb.note or ""), b
        assert lb.withheld, f"{b} is built on JRA-VAN and must be withheld (D21)"
        if row["return_per_100"] is None:
            assert lb.return_per_100 is None, b
        else:
            assert lb.return_per_100 == pytest.approx(row["return_per_100"]), b
        others = [x for x in mine if x.option_id != b]
        if placebo or n is None or k is None:
            assert others == [], f"{b} is not a pairing's variant but owns {others}"
            continue
        assert len(others) == 1, f"{b}: the pairing is {len(others)} rows"
        pair, expected = others[0], pairing[(pool, n, k, ck)]
        assert pair.descriptive, f"{pair.option_id}: a difference must not be ranked"
        assert pair.kind in KINDS and pair.selection == P.label(ck) and pair.pool == pool
        assert names_variant(pair.rule, pool, n, k), pair.rule
        assert P.PROVISIONAL in (pair.note or ""), pair.option_id
        if expected["gain"] is None:
            assert pair.return_per_100 is None, pair.option_id
        else:
            assert pair.return_per_100 == pytest.approx(expected["gain"]), pair.option_id


def test_every_variant_pairing_and_placebo_is_recorded(study):
    records = study.registry.records()
    assert {r.family_id for r in records} == {P.FAMILY}
    assert len({(r.family_id, r.variant) for r in records}) == len(records), "a variant twice"
    keys = [record_key(r) for r in records]
    assert len(keys) == len(set(keys)) == 2 * N_GRID * len(P.CHECKPOINTS)
    assert set(keys) == expected_keys(), "one record per variant x checkpoint, placebo included"
    for r in records:
        pool, n, k, ck, placebo = record_key(r)
        assert r.ticket == P.TICKET
        assert r.params["selection"] == P.label(ck)
        assert r.fold_scheme.startswith("walk_forward"), r.fold_scheme
        assert is_licensed_record(r), "the boards are JRA-VAN: the record is licensed (D21)"
        assert r.holdout_open is None
        text = on_record(r)
        for fold in P.SCORED_FOLDS:
            assert P.nowcast_fit_id(fold) in text, f"{fold}'s nowcast fit is not on {r.variant}"
            assert P.ordering_fit_id(fold) in text, f"{fold}'s ordering fit is not on {r.variant}"
    assert study.registry.frozen_spec_hash(P.FAMILY) == _spec_hash(plans_run().family_spec())
    path = Path(study.result.report_path).resolve()
    assert path.is_file() and path.is_relative_to(study.out_dir.resolve())
    assert not path.is_relative_to(REPO_ROOT)


def test_the_placebo_shuffles_model_p_within_each_race(tmp_path, monkeypatch, rows):
    # the main study's p differs by runner: the placebo moves some plan's totals
    assert any(
        totals(rows[(*P.key_of(s, ck), False)]) != totals(rows[(*P.key_of(s, ck), True)])
        for s in PLAN_GRID
        for ck in P.CHECKPOINTS
    ), "the placebo is the real run: model p was not shuffled"

    # p uniform within each race (1/9, 1/10, 1/11 by field): a shuffle within the race moves
    # nothing, a shuffle across races would
    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    names = ("A1", "A2", "B1")
    worlds = {n: P.make_world(100 + i, P.CARD[n][3], uniform_p=True) for i, n in enumerate(names)}
    assert len({len(worlds[n].horses) for n in names}) == 3
    result = run(
        frozen_registry(tmp_path),
        tmp_path / "data" / "reports",
        races=[P.make_race(n, world=worlds[n], rows=P.paid_rows(n, worlds[n])) for n in names],
        oof_p=P.oof_frame(names, worlds),
        nowcast_for=P.fold_nowcasts().nowcast_for,
        ordering_for=P.ordering_folds().for_date,
    )
    uniform = rows_by_key(result.rows)
    assert set(uniform) == expected_keys()
    bet = 0
    for s in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            real, placebo = uniform[(*P.key_of(s, ck), False)], uniform[(*P.key_of(s, ck), True)]
            assert P.same(totals(placebo), totals(real)), (s, ck, totals(placebo), totals(real))
            bet += real["n_bets"] > 0
    assert bet >= N_GRID


# --------------------------------------------------------------------------- D14


def test_holdout_days_are_dropped(study, rows):
    """HELD is a holdout day inside a fold with a nowcast, an ordering and the stack's p, and it
    pays 99,990 yen on every combination: scoring it moves every total."""
    assert study.opened == [], "LockedHoldout.open was called"
    held = P.CARD["HELD"][0]
    assert is_holdout_day("japan", held)
    assert not P.same_table(P.leaked_table("HELD"), P.RIGHT)
    assert held not in study.nowcasts.asked, "the holdout day's nowcast fold was asked"
    assert held not in study.orderings.asked, "the holdout day's ordering fold was asked"
    for key, row in rows.items():
        assert row["returned_yen"] < P.PLANTED, f"{key} paid a holdout race's planted dividend"
    for spec in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            assert P.same(totals(rows[(*P.key_of(spec, ck), False)]), P.RIGHT[P.key_of(spec, ck)])
    for r in study.registry.records():
        text = on_record(r)
        assert P.nowcast_fit_id("2026Q4") not in text, "the holdout race was projected"
        assert P.ordering_fit_id("2026Q4") not in text, "the holdout race was ordered"
        assert P.race_id("HELD") not in text
    report = Path(study.result.report_path).read_text()
    assert P.race_id("HELD") not in report


# --------------------------------------------------------------------------- #835: v2 on stack v2
#
# Contract pinned below (ticket #835): ``V2``, the keywords that ``family_spec`` and
# ``run_study`` take for the v2 plan family: ``family_spec(**V2)`` is the spec of
# ``japan-plans-v2`` (the same ``PLAN_GRID`` and checkpoints as v1, the model ``stack_c4_v2``),
# and ``run_study(..., **V2)`` refuses (``FamilyNotFrozen``) before it reads a race unless that
# family is frozen with that spec, then reads member ``stack_c4_v2-t<k>`` of the export, records
# under ``japan-plans-v2`` beside v1's family, and ``family_spec()`` / ``run_study`` without
# ``V2`` stay v1 on ``stack_c4_v1``.

V2_FAMILY = "japan-plans-v2"
V2_STACK = "stack_c4_v2"


def _relabel(frame: pd.DataFrame, old: str, new: str) -> pd.DataFrame:
    rows = frame.loc[frame["member"].str.startswith(f"{old}-")].copy()
    rows["member"] = rows["member"].str.replace(old, new, regex=False)
    return rows


def both_stacks_frame() -> pd.DataFrame:
    """The export with both stacks: stack_c4_v2 the study's stack p (B2 at T-11 left out, as
    P.NO_STACK_P), stack_c4_v1 the decoy's p on every race and checkpoint, the decoy too."""
    base = P.oof_frame()
    v2 = _relabel(base, P.STACK, V2_STACK)
    v1 = _relabel(base, P.DECOY, P.STACK)
    decoy = base.loc[base["member"].str.startswith(f"{P.DECOY}-")]
    return pd.concat([v2, v1, decoy], ignore_index=True)


def grid_of(spec: dict) -> set[tuple]:
    entries = [
        v for v in values(spec) if isinstance(v, dict) and {"pool", "cover_n", "k"} <= set(v)
    ]
    return {(v["pool"], v["cover_n"], k_of(v["k"])) for v in entries}


def test_v2_plans_read_the_v2_stack(tmp_path):
    """Wiring: japan-plans-v2 is frozen with its own spec (v1's grid on stack_c4_v2) before any
    race is read, and scores every plan from stack_c4_v2's p, not v1's; v1 run on the same export
    still reads stack_c4_v1, its records beside v2's."""
    module = plans_run()
    spec_v1, spec_v2 = module.family_spec(), module.family_spec(**module.V2)
    assert json.loads(json.dumps(spec_v2)) == spec_v2, "the spec is plain JSON"
    assert V2_FAMILY in values(spec_v2) and P.FAMILY not in values(spec_v2)
    assert V2_STACK in json.dumps(spec_v2)
    assert (
        grid_of(spec_v2) == grid_of(spec_v1) == {(s.pool, s.cover_n, k_of(s.k)) for s in PLAN_GRID}
    )
    assert list(P.CHECKPOINTS) in values(spec_v2)

    # premise: reading v1's rows (the decoy's p, B2 at T-11 too) gives another table
    v1_table = P.ref_table(P.reading(p_on=lambda n, ck: (P.DECOY, n, ck)))
    assert not P.same_table(v1_table, P.RIGHT)

    root = tmp_path.resolve()
    oof = both_stacks_frame()
    read: list = []

    def races():
        read.append(True)
        yield from P.study_races()

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(root / "data"))
        mp.setattr(holdout.LockedHoldout, "open", lambda *a, **k: pytest.fail("holdout opened"))
        registry = frozen_registry(root)  # v1 frozen, v2 not yet
        nowcasts, orderings = (
            P.Spy(P.fold_nowcasts().nowcast_for),
            P.Spy(P.ordering_folds().for_date),
        )
        with pytest.raises(module.FamilyNotFrozen):
            module.run_study(
                races=races(),
                oof_p=oof,
                nowcast_for=nowcasts,
                ordering_for=orderings,
                registry=registry,
                out_dir=root / "data" / "reports" / "v2",
                seed=P.SEED,
                n_boot=P.N_BOOT,
                **module.V2,
            )
        assert read == [] and nowcasts.asked == [] and orderings.asked == []
        assert registry.records() == [] and P.files_under(root / "data" / "reports") == []

        registry.freeze_family(V2_FAMILY, spec_v2)
        result_v2 = module.run_study(
            races=P.study_races(),
            oof_p=oof,
            nowcast_for=P.fold_nowcasts().nowcast_for,
            ordering_for=P.ordering_folds().for_date,
            registry=registry,
            out_dir=root / "data" / "reports" / "v2",
            seed=P.SEED,
            n_boot=P.N_BOOT,
            **module.V2,
        )
        result_v1 = run(
            registry,
            root / "data" / "reports" / "v1",
            races=P.study_races(),
            oof_p=oof,
            nowcast_for=P.fold_nowcasts().nowcast_for,
            ordering_for=P.ordering_folds().for_date,
        )
        board = legacy_rows(registry)

    for result, expected, family in (
        (result_v2, P.RIGHT, V2_FAMILY),
        (result_v1, v1_table, P.FAMILY),
    ):
        got = rows_by_key(result.rows)
        assert set(got) == expected_keys(), family
        for spec in PLAN_GRID:
            for ck in P.CHECKPOINTS:
                key = P.key_of(spec, ck)
                row = got[(*key, False)]
                assert row["family_id"] == family, (family, key)
                assert P.same(totals(row), expected[key]), (family, key, totals(row), expected[key])

    records = {family: registry.records(family) for family in (V2_FAMILY, P.FAMILY)}
    assert {r.family_id for r in registry.records()} == {V2_FAMILY, P.FAMILY}
    for family, recs in records.items():
        keys = [record_key(r) for r in recs]
        assert len(keys) == len(set(keys)) == 2 * N_GRID * len(P.CHECKPOINTS), family
        assert set(keys) == expected_keys(), family
    for r in records[V2_FAMILY]:
        assert V2_STACK in on_record(r), f"{r.variant} does not name stack_c4_v2"
        assert is_licensed_record(r), r.variant
    for r in records[P.FAMILY]:
        assert V2_STACK not in on_record(r), f"v1's {r.variant} names stack_c4_v2"

    # on the leaderboard beside v1's
    on_board = {lb.family_id for lb in board}
    assert {V2_FAMILY, P.FAMILY} <= on_board
    v2_options = {lb.option_id for lb in board if lb.family_id == V2_FAMILY}
    assert {f"{V2_FAMILY}/{r.variant}" for r in records[V2_FAMILY]} <= v2_options


# --------------------------------------------------------------------------- #1065: flat only
#
# Contract pinned below (ticket #1065; owner 2026-12-01, "get jumps out of the ensemble"): the
# keywords ``family_spec`` and ``run_study`` take gain ``flat_only`` (default False: v1's and v2's
# specs byte for byte, the hashes below). ``family_spec(family_id=<base>-flat, flat_only=True)``
# is the flat family's spec, ``"flat_only": true``; ``horsetrack japan plans-run freeze`` is flat
# only by default and freezes it as ``japan-plans-v1-provisional-flat`` (with ``--v2``,
# ``japan-plans-v2-flat`` on ``family_spec(**V2, family_id=..., flat_only=True)``).
# ``run_study(..., family_id=<base>-flat, flat_only=True)`` scores no race whose
# ``RaceInput.surface`` is "jump", even with the stack's p for it in the export, and a record of
# the run carries the number excluded under a key naming jumps.

GOLDEN_PLANS_HASH = {
    P.FAMILY: "313e40a354cdb779a4643e68144c9c4cce1764fa081a7f0dc20fa9a566982f2e",
    V2_FAMILY: "1574d11c6532183a1c1a5a53822d45ed1991853ae6831c094888887e4cba9c62",
}
V1_FLAT_PLANS = f"{P.FAMILY}-flat"
V2_FLAT_PLANS = f"{V2_FAMILY}-flat"
JUMP_RACES = ("B1", "C1")


def test_plans_run_flat_only_scores_no_jump_race(tmp_path):
    import dataclasses

    import ensemble_support as ES
    from typer.testing import CliRunner

    from horsetrack.core.eval.registry import default_registry

    module = plans_run()
    # the frozen bodies, less the research cap a family frozen now records (#1162)
    assert legacy_hash(module.family_spec()) == GOLDEN_PLANS_HASH[P.FAMILY]
    assert legacy_hash(module.family_spec(**module.V2)) == GOLDEN_PLANS_HASH[V2_FAMILY]
    flat_names = {"family_id": V1_FLAT_PLANS, "flat_only": True}
    flat_spec = module.family_spec(**flat_names)
    assert flat_spec.get("flat_only") is True
    assert grid_of(flat_spec) == grid_of(module.family_spec())

    # the reference: the study's table without the jump races, which is another table
    flat_races = tuple(n for n in P.SCORED if n not in JUMP_RACES)
    expected = P.ref_table(P.reading(races=flat_races))
    assert not P.same_table(expected, P.RIGHT), "premise: the jump races move the totals"
    jump_ids = {P.race_id(n) for n in JUMP_RACES}
    races = [
        dataclasses.replace(r, surface="jump") if r.race_id in jump_ids else r
        for r in P.study_races()
    ]

    root = tmp_path.resolve()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(root / "data"))
        mp.setattr(holdout.LockedHoldout, "open", lambda *a, **k: pytest.fail("holdout opened"))
        runner = CliRunner()
        for args in (["freeze"], ["freeze", "--v2"]):
            out = runner.invoke(module.plans_run_app, args)
            assert out.exit_code == 0, f"{args}: {out.output}\n{out.exception!r}"
        registry = default_registry("japan")
        assert registry.frozen_spec(V1_FLAT_PLANS) == flat_spec
        assert registry.frozen_spec(V2_FLAT_PLANS).get("flat_only") is True
        assert registry.frozen_spec_hash(P.FAMILY) is None, "the flat freeze froze v1's family"
        assert registry.frozen_spec_hash(V2_FAMILY) is None, "the flat freeze froze v2's family"

        result = module.run_study(
            races=races,
            oof_p=P.oof_frame(),
            nowcast_for=P.fold_nowcasts().nowcast_for,
            ordering_for=P.ordering_folds().for_date,
            registry=registry,
            out_dir=root / "data" / "reports",
            seed=P.SEED,
            n_boot=P.N_BOOT,
            **flat_names,
        )

    got = rows_by_key(result.rows)
    assert set(got) == expected_keys()
    for spec in PLAN_GRID:
        for ck in P.CHECKPOINTS:
            key = P.key_of(spec, ck)
            row = got[(*key, False)]
            assert P.same(totals(row), expected[key]), (key, totals(row), expected[key])
    records = registry.records(V1_FLAT_PLANS)
    assert len(records) == 2 * N_GRID * len(P.CHECKPOINTS)
    for r in records:
        assert not [rid for rid in jump_ids if rid in on_record(r)], r.variant
    assert ES.recorded_jump_counts(records) & {len(JUMP_RACES), 2 * len(JUMP_RACES)}, (
        "no record carries the jump races excluded"
    )
