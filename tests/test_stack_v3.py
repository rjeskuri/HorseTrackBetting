"""Ticket #1160 (epic #1136): stack v3 with the JRDB and debut members, its Win rule p x Ô_final
>= 1 + margin scored uncapped against both nulls and cash.

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.stack_v3``:

- ``V3``: a mapping of ``ensemble.ensemble_spec`` keyword overrides, as ``ensemble.V2`` is:
  ``ensemble.ensemble_spec(**V3)`` is the family ``japan-ensemble-c4-v3`` exporting the member
  ``stack_c4_v3``; its members are v2's (``jrdb_v1``, which has no export, may stay or go) plus
  ``jrdb_v2`` (input group "jrdb") and ``debut_v1`` ("form"), covering all four input groups. A
  race a member does not cover at all stays in the stack with that member inert (``absent``
  "zero", #1026): debut_v1 covers only debut and maiden races. ``ensemble.V2`` is unchanged.
- ``V3Spec`` and ``v3_spec(**overrides) -> V3Spec``: the run's pre-registered spec. Fields:
  ``stack`` (an ``ensemble.EnsembleSpec``, by default ``ensemble_spec(**V3)``), ``margins`` (by
  default 0.05, the owner's 5% target, and 0.0, the break-even comparator), ``stake_yen`` (by
  default 1000, flat), ``null_seeds`` (at least ``nulls.MIN_SEEDS`` distinct ints) and
  ``odds_edges`` (the odds-matched null's Win bands). The tests override ``stack`` only.
- ``projected_dividend(ln_q_proj, payout_rate) -> np.ndarray``: Ô_final, the projected final Win
  dividend in yen per 100, elementwise: 100 x payout_rate / q̂ (q̂ = exp(ln_q_proj)) floored to
  jra.yaml WIN's ``dividend_step`` (10) and never under its ``min_dividend`` (110). The floor
  tolerates float noise as ``betting.formations.paid_dividend`` does (a quotient within 1e-9 of a
  step is that step), so q̂ = exp(log 0.1) at 80% pays 800, not 790. (``formations.paid_dividend``
  itself refuses "WIN": it takes combination pools only.)
- ``rule_bets(rows, *, margin, stake_yen) -> pd.DataFrame``: the rule. ``rows`` hold race_id,
  horse_id, meeting_id, p, ln_q_proj, payout_rate (the race's Win payout rate,
  ``takeout.payout_rate``), won, win_dividend and starter. The bets are the rows with
  p x projected_dividend / 100 >= 1 + margin (p as given, never renormalised; a NaN p or
  ln_q_proj never bets), every column kept, plus ``stake`` (stake_yen) and ``payout`` in yen: a
  runner scratched after the decision (starter False) its stake back, a winner stake x
  win_dividend / 100 (the final dividend, not Ô), else 0.
- ``joined(member_files, *, frame, spec) -> dict[int, pd.DataFrame]``: per checkpoint of
  ``spec.stack``, the level-2 rows the stack fits on (``ensemble._levels``' join): the frame's rows
  at T-k (race_id and horse_id as str) with one column per member stem holding that member's
  ``<stem>-t<k>`` logp for the same race_id x horse_id (0.0 on a race the member does not cover).
- ``run(member_files, *, frame, spec, registry, out_dir)``: the study. ``frame`` is the stack's
  harness frame (``ensemble.stack``'s columns) plus ``payout_rate`` (per race, the real inputs
  attach it from ``takeout.payout_rate``), ``win_odds`` (the checkpoint board's Win price, for the
  odds-matched null) and ``surface``. It
  - refuses with a ValueError before any freeze, record or file a frame holding a holdout day
    (``core.eval.holdout.is_holdout_day``) or without ``payout_rate``, and never opens the holdout;
  - stacks the members present (``ensemble.present_members``): a spec member without
    ``<stem>-t<k>`` rows at some checkpoint is on the result's ``missing`` (stem -> reason naming
    the ``<stem>-t<k>`` lacking) and a failed record of the family with that reason, never dropped
    in silence; the run goes on with the rest;
  - freezes the family before its first record; the frozen body holds the declared members,
    ``margins``, the nulls' ``seeds`` (``body["nulls"]["seeds"]``, as #1148's protocol-2 bodies)
    and no race-day cap (``day_cap.frozen_cap(body) is None``: ``research_day_cap_yen`` null, D19
    as amended 2026-12-05);
  - exports ``stack_c4_v3-t<k>`` out of fold under ``features/japan/members/``;
  - records the rule per margin on the T-6 board at least: params ``member``
    ``stack_c4_v3-t<k>``, ``checkpoint`` k, ``margin``, ``stake_yen`` 1000; metrics ``n_bets`` and
    ``return_per_100`` (the pooled ``walk_forward`` one) of every bet of ``rule_bets`` on the
    export's p at that checkpoint, uncapped; params ``p_against_cash``, ``bets_needed``
    (``nulls.bets_for_edge`` of the per-bet SD at +5%) and ``nulls`` {"placebo_full",
    "odds_matched"} entries over the spec's seeds (#1148's format);
  - a variant is a policy x margin (a record's ``member`` stem with its ``margin``; the
    checkpoints are its boards): at most 6, the stack's own at every margin among them. Its
    comparators (v2 at the rule, JRDB alone) are the coder's and the frozen spec's; on these
    inputs there is no stack_c4_v2 export and the run still completes;
  - every record of the family is licensed and names "jrdb" among its sources when jrdb_v2 is
    stacked (D21).
- ``real_inputs(end)`` (fix round 1): #811's cached mining frame as ``ensemble._real_inputs``
  gives it, every row kept, those without a finite ``ln_q_proj`` (the form history's early rows)
  among them, as v2's ``ensemble.stack`` run keeps them: the walk-forward calendar starts at the
  frame's earliest day, so D9's five seasons of member predictions, not the first projected
  price, set the first scored fold. ``payout_rate`` is the race's Win rate on the rows with a
  finite ``ln_q_proj`` and NaN on the rest; ``run`` takes such a frame (a NaN rate never bets).

The world is #812's (``ensemble_support``): one meeting every 28 days from 2014-06-08, here 12 races
a meeting so a scored race day holds more than ¥30,000 of ¥1,000 bets; the board member carries a
planted signal, form, jrdb_v2 and debut_v1 are noise, debut_v1 only on every third race. Every
race pays 80% but every fourth (from R01), boosted to 85%. All values are synthetic (D21);
registries, data directories and reports are temporary.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, RunRecord, is_licensed_record
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research import nulls

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
import ensemble_support as S  # noqa: E402

FAMILY = "japan-ensemble-c4-v3"
STACK = "stack_c4_v3"
JRDB2, DEBUT = "jrdb_v2", "debut_v1"
MEMBERS = (S.BOARD, S.FORM, JRDB2, DEBUT)
RACES_PER_MEETING = 12
BASE_RATE, BOOSTED_RATE = 0.8, 0.85
STAKE_YEN = 1000
EPS = 1e-9  # the breakage floor's float tolerance (formations._EPS)
STEP, MIN_DIVIDEND = 10.0, 110.0  # jra.yaml WIN: dividend_step, min_dividend


def stack_v3():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import stack_v3 as module

    return module


# --------------------------------------------------------------------------- the world


def race_no(race_id: str) -> int:
    return int(str(race_id).rsplit("-R", 1)[1])


def debut_race(race_id: str) -> bool:
    """The races debut_v1 covers (its debut and maiden races): every third."""
    return race_no(race_id) % 3 == 0


def boosted_race(race_id: str) -> bool:
    return race_no(race_id) % 4 == 1


def noise_member(world: S.World, stem: str, seed: int, *, keep=None) -> pd.DataFrame:
    """A member `stem` on the form member's rows and provenance (out of fold), its logp a
    softmax of fresh draws per race x checkpoint (independent at T-11 and T-6, distinct per
    horse); only the races `keep` passes when given."""
    base = world.members.loc[world.members["member"].str.startswith(f"{S.FORM}-")]
    if keep is not None:
        base = base.loc[base["race_id"].map(keep).to_numpy(dtype=bool)]
    out = base.loc[:, list(S.EXPORT)].copy()
    out["member"] = out["member"].str.replace(S.FORM, stem, regex=False)
    weight = pd.Series(np.exp(np.random.default_rng(seed).normal(0.0, 1.0, len(out))))
    weight.index = out.index
    total = weight.groupby([out["race_id"], out["member"]]).transform("sum")
    out["p"] = (weight / total).to_numpy()
    out["logp"] = np.log(out["p"].to_numpy())
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class World:
    frame: pd.DataFrame  # the harness frame plus payout_rate, win_odds, surface
    base: pd.DataFrame  # board and form members (ensemble_support's long format)
    jrdb: pd.DataFrame  # jrdb_v2-t11 and -t6
    debut: pd.DataFrame  # debut_v1-t11 and -t6, every third race


def make_world(seed: int = 1160) -> World:
    w = S.make_world(seed=seed, beta_board=1.2, beta_form=0.0, races_per_meeting=RACES_PER_MEETING)
    race = w.frame["race_id"].astype(str)
    frame = w.frame.assign(
        payout_rate=np.where(race.map(boosted_race).to_numpy(dtype=bool), BOOSTED_RATE, BASE_RATE),
        win_odds=BASE_RATE / np.exp(w.frame["ln_q_proj"].to_numpy(dtype=float)),
        surface="turf",
    )
    return World(
        frame=frame,
        base=w.members,
        jrdb=noise_member(w, JRDB2, seed + 1),
        debut=noise_member(w, DEBUT, seed + 2, keep=debut_race),
    )


def write_inputs(
    world: World,
    folder: Path,
    *,
    jrdb_checkpoints=(11, 6),
    with_debut: bool = True,
    stray: bool = False,
) -> list[Path]:
    """Board per checkpoint and form in one file (as #810/#811 file them); jrdb_v2 in one file
    for its checkpoints, rows shuffled (and with `stray`, rows of horses the frame lacks); debut_v1
    one file per checkpoint."""
    files = S.write_members(world.base, folder)
    jrdb = world.jrdb.loc[world.jrdb["member"].isin([f"{JRDB2}-t{cp}" for cp in jrdb_checkpoints])]
    if stray:
        extra = jrdb.groupby("member").head(5).copy()
        extra["horse_id"] = extra["horse_id"].astype(str) + "-STRAY"
        jrdb = pd.concat([jrdb, extra], ignore_index=True)
    jrdb = jrdb.sample(frac=1.0, random_state=11).reset_index(drop=True)
    path = folder / f"{JRDB2}.parquet"
    jrdb.to_parquet(path, index=False)
    files.append(path)
    if with_debut:
        for cp in S.CHECKPOINTS:
            path = folder / f"{DEBUT}-t{cp}.parquet"
            rows = world.debut.loc[world.debut["member"] == f"{DEBUT}-t{cp}"]
            rows.sample(frac=1.0, random_state=cp).to_parquet(path, index=False)
            files.append(path)
    return files


def small_spec(members=MEMBERS):
    """v3's spec on the synthetic members, one grid point, the checkpoints T-11 and T-6."""
    module = stack_v3()
    the_stack = E.ensemble_spec(
        **{
            **module.V3,
            "members": tuple(members),
            "ridge": (1.0,),
            "quadratic": (False,),
            "checkpoints": S.CHECKPOINTS,
        }
    )
    return module.v3_spec(stack=the_stack)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


@dataclass(frozen=True)
class Run:
    root: Path
    data_dir: Path
    registry: Registry
    spec: object
    result: object


def run_v3(root: Path, frame: pd.DataFrame, files: list[Path], spec) -> Run:
    data_dir = root / "data"
    registry = new_registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        result = stack_v3().run(
            files, frame=frame, spec=spec, registry=registry, out_dir=data_dir / "reports"
        )
    return Run(root, data_dir, registry, spec, result)


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


def attempt(make):
    """`make()`, or the exception that stopped it: each test reading the run re-raises it
    (`done`), so a run that cannot start fails every test on its own rather than erroring."""
    try:
        return make()
    except Exception as exc:
        return exc


def done(run):
    if isinstance(run, BaseException):
        raise run
    return run


@pytest.fixture(scope="module")
def run_main(tmp_path_factory, world) -> Run:
    root = tmp_path_factory.mktemp("t1160-main")
    files = write_inputs(world, root / "inputs")
    return attempt(lambda: run_v3(root, world.frame, files, small_spec()))


@pytest.fixture(scope="module")
def run_missing(tmp_path_factory, world) -> Run:
    """jrdb_v2 exported at T-11 only, debut_v1 not at all."""
    root = tmp_path_factory.mktemp("t1160-missing")
    files = write_inputs(world, root / "inputs", jrdb_checkpoints=(11,), with_debut=False)
    return attempt(lambda: run_v3(root, world.frame, files, small_spec()))


# --------------------------------------------------------------------------- readers


def family_records(registry: Registry) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id.startswith(FAMILY)]


MEMBER_NAME = re.compile(r"^(?P<stem>.+)-t(?P<k>\d+)$")


def rule_records(registry: Registry) -> list[RunRecord]:
    """The family's records of a policy at a margin (params "margin")."""
    return [r for r in family_records(registry) if "margin" in r.params]


def stack_rule_records(registry: Registry) -> list[RunRecord]:
    """The stack's own rule records (params member stack_c4_v3-t<k>), on any board."""
    return [
        r
        for r in rule_records(registry)
        if str(r.params.get("member", "")).startswith(f"{STACK}-t")
    ]


def board_records(registry: Registry) -> list[RunRecord]:
    """The stack's rule records on the T-11 and T-6 boards: params checkpoint k (the decision
    board's minutes) reading the export stack_c4_v3-t<k>. A later-board variant (#1141's T-3/T-2
    selector on Team-Nave's boards) carries its own checkpoint and is not among them."""
    return [
        r
        for r in stack_rule_records(registry)
        if int(r.params["checkpoint"]) in S.CHECKPOINTS
        and r.params["member"] == f"{STACK}-t{int(r.params['checkpoint'])}"
    ]


def metric(record: RunRecord, name: str) -> float | None:
    found = [m for m in record.metrics if m.metric == name]
    if len(found) > 1:  # per-fold figures beside the pooled one
        found = [m for m in found if m.fold == "walk_forward"]
    assert len(found) <= 1, f"{record.variant}: {len(found)} pooled {name} metrics"
    return found[0].value if found else None


def record_text(record: RunRecord) -> str:
    return json.dumps(
        {"v": record.variant, "p": record.params, "n": record.notes}, default=str, sort_keys=True
    )


def registry_lines(registry: Registry) -> list[dict]:
    if not registry.path.exists():
        return []
    return [json.loads(x) for x in registry.path.read_text().splitlines() if x.strip()]


def line_family(entry: dict) -> str:
    return str(entry.get("family_id") or (entry.get("record") or {}).get("family_id") or "")


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


# --------------------------------------------------------------------------- the rule, by hand


def floored(ln_q_proj, payout_rate, *, eps: float = EPS) -> tuple[np.ndarray, np.ndarray]:
    """(Ô_final, the unrounded 100 a / q̂) from first principles: jra.yaml WIN's 10-yen step and
    110-yen minimum."""
    raw = 100.0 * np.asarray(payout_rate, float) / np.exp(np.asarray(ln_q_proj, float))
    return np.maximum(MIN_DIVIDEND, np.floor(raw / STEP + eps) * STEP), raw


def expected_rule(rows: pd.DataFrame, margin: float) -> dict:
    """The rule's bets on `rows` (p, ln_q_proj, payout_rate, won, win_dividend, race_date), by
    hand, with the premises the comparison needs."""
    p = rows["p"].to_numpy(float)
    ln_q = rows["ln_q_proj"].to_numpy(float)
    rate = rows["payout_rate"].to_numpy(float)
    div, raw = floored(ln_q, rate)
    bet = p * div / 100.0 >= 1.0 + margin
    # premises: no decision rides on float noise in the floor or at the threshold
    hi, _ = floored(ln_q, rate, eps=1e-6)
    lo, _ = floored(ln_q, rate, eps=-1e-6)
    assert np.array_equal(p * hi / 100.0 >= 1.0 + margin, p * lo / 100.0 >= 1.0 + margin)
    assert np.min(np.abs(p * div / 100.0 - (1.0 + margin))) > 1e-9
    flat_rate, _ = floored(ln_q, np.full(len(rows), BASE_RATE))
    won = rows["won"].to_numpy(bool) & bet
    returned = float(np.nansum(rows["win_dividend"].to_numpy(float)[won]))
    per_bet = np.where(rows["won"].to_numpy(bool), rows["win_dividend"].to_numpy(float), 0.0)[bet]
    days = pd.Series(np.ones(int(bet.sum()))).groupby(rows["race_date"].to_numpy()[bet]).sum()
    return {
        "n_bets": int(bet.sum()),
        "return_per_100": 100.0 * returned / (100.0 * bet.sum()) if bet.any() else math.nan,
        "per_bet": per_bet,
        "max_day_stake": float(days.max()) * STAKE_YEN if len(days) else 0.0,
        "boost_matters": bool((bet != (p * flat_rate / 100.0 >= 1.0 + margin)).any()),
        "breakage_matters": bool((bet != (p * raw / 100.0 >= 1.0 + margin)).any()),
    }


def scored_at(run: Run, world: World, checkpoint: int) -> pd.DataFrame:
    """The frame's rows at T-k with the exported stack_c4_v3 p."""
    export = S.read_export(members_dir(run.data_dir), f"{STACK}-t{checkpoint}")
    assert len(export), f"no {STACK}-t{checkpoint} export under {members_dir(run.data_dir)}"
    return S.at_checkpoint(world.frame, checkpoint, export)


# --------------------------------------------------------------------------- the spec


def test_the_v3_spec_adds_jrdb_v2_and_debut_v1_to_v2s_members():
    """v3 is v2's members plus jrdb_v2 (jrdb) and debut_v1 (form), in its own family exporting
    stack_c4_v3; the rule's margins are 5% and 0, its stake ¥1,000 flat, its nulls over at least
    20 seeds; v2 is unchanged (it is frozen)."""
    module = stack_v3()
    spec = module.v3_spec()
    the_stack = spec.stack
    assert the_stack == E.ensemble_spec(**module.V3), "the default stack is V3's"
    assert the_stack.family_id == FAMILY
    assert the_stack.stack == STACK
    v2 = E.ensemble_spec(**E.V2)
    assert v2.family_id == "japan-ensemble-c4-v2" and v2.stack == "stack_c4_v2"
    assert "jrdb_v1" in v2.members and JRDB2 not in v2.members, "v2's frozen members changed"
    members = set(the_stack.members)
    assert {JRDB2, DEBUT} <= members, sorted(members)
    assert set(v2.members) - {"jrdb_v1"} <= members, sorted(set(v2.members) - members)
    groups = dict(the_stack.groups)
    assert groups[JRDB2] == "jrdb" and groups[DEBUT] == "form", (groups.get(JRDB2), groups[DEBUT])
    assert the_stack.provisional() is False, "v3 covers the four input groups"
    assert 6 in the_stack.checkpoints
    assert sorted(float(m) for m in spec.margins) == [0.0, 0.05]
    assert spec.stake_yen == STAKE_YEN
    seeds = [int(s) for s in spec.null_seeds]
    assert len(seeds) >= nulls.MIN_SEEDS and len(set(seeds)) == len(seeds)


# --------------------------------------------------------------------------- Ô_final and the rule

# (payout rate, projected share q̂, Ô_final yen per 100): by hand, 100 a / q̂ floored to 10, >= 110
DIVIDEND_CASES = [
    (0.8, 0.2, 400),  # the ticket's case: ratio 4.0 x p
    (0.8, 0.1, 800),  # exp(log 0.1) is 0.1 + 2e-17: 799.99... is 800, not 790
    (0.8, 0.05, 1600),
    (0.8, 0.08, 1000),
    (0.8, 0.25, 320),
    (0.8, 0.4, 200),
    (0.8, 0.5, 160),
    (0.8, 0.2015, 390),  # 397.02 floored
    (0.8, 0.03, 2660),  # 2666.67 floored
    (0.8, 0.6, 130),  # 133.3
    (0.8, 0.7, 110),  # 114.3 floored to the minimum itself
    (0.8, 0.9, 110),  # 88.9: never under the minimum dividend
    (0.85, 0.2, 420),  # a boosted race: 425 floored, not 400
    (0.85, 0.1, 850),
    (0.85, 0.4, 210),  # 212.5
    (0.85, 0.5, 170),
    (0.775, 0.25, 310),
]


def test_projected_dividend_is_the_payout_rate_over_the_share_with_breakage():
    """Ô_final = 100 a / q̂ floored to the 10-yen step, never under 110, per row; the payout rate
    moves it (a boosted race pays more), the share is read as exp(ln_q_proj)."""
    a = np.array([c[0] for c in DIVIDEND_CASES])
    q = np.array([c[1] for c in DIVIDEND_CASES])
    want = np.array([c[2] for c in DIVIDEND_CASES], dtype=float)
    got = np.asarray(stack_v3().projected_dividend(np.log(q), a), dtype=float)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_projected_dividend_over_a_varied_table():
    """Any rate and share: the hand formula, row by row (no table lookup can pass)."""
    rng = np.random.default_rng(1160)
    n = 400
    a = rng.choice([0.7, 0.75, 0.775, 0.8, 0.85], n)
    q = rng.uniform(0.004, 0.9, n)
    want, raw = floored(np.log(q), a)
    clear = np.abs(raw / STEP - np.round(raw / STEP)) > 1e-6  # no row sits on a step
    got = np.asarray(stack_v3().projected_dividend(np.log(q[clear]), a[clear]), dtype=float)
    np.testing.assert_array_equal(got, want[clear])
    assert len(set(got.tolist())) > 50, "premise: a varied table"
    assert (want == MIN_DIVIDEND).any() and (want > 1000).any(), "premise: both ends"


# (case, payout rate, q̂, p, won, win_dividend, starter, bet at margin 0, bet at margin 0.05)
RULE_CASES = [
    ("ratio 1.0 exactly: >= at margin 0", 0.8, 0.2, 0.25, True, 400.0, True, True, False),
    ("p / q̂ 1.30: between 1.25 and 1.3125", 0.8, 0.2, 0.26, False, math.nan, True, True, False),
    ("p / q̂ 1.35: over both", 0.8, 0.2, 0.27, True, 390.0, True, True, True),
    ("p / q̂ 1.20: under both", 0.8, 0.2, 0.24, True, 400.0, True, False, False),
    ("p / q̂ 1.26 at 800 (790 would miss)", 0.8, 0.1, 0.126, False, math.nan, True, True, False),
    ("p / q̂ 1.314 at 1600 (1590 would miss)", 0.8, 0.05, 0.0657, True, 1500.0, True, True, True),
    ("breakage: 1.060 unrounded, 1.041 at 390", 0.8, 0.2015, 0.267, True, 380.0, True, True, False),
    ("minimum dividend: 0.95 x 1.10 = 1.045", 0.8, 0.9, 0.95, False, math.nan, True, True, False),
    ("minimum dividend: 0.96 x 1.10 = 1.056", 0.8, 0.9, 0.96, True, 110.0, True, True, True),
    ("boosted race: 0.255 x 4.20 = 1.071", 0.85, 0.2, 0.255, True, 420.0, True, True, True),
    ("same at 80%: 0.255 x 4.00 = 1.02", 0.8, 0.2, 0.255, False, math.nan, True, True, False),
    ("long shot: 0.012 x 80 = 0.96", 0.8, 0.01, 0.012, False, math.nan, True, False, False),
    ("long shot: 0.0135 x 80 = 1.08", 0.8, 0.01, 0.0135, False, math.nan, True, True, True),
    ("scratched after the decision: refund", 0.8, 0.2, 0.3, False, math.nan, False, True, True),
    ("no projected share", 0.8, math.nan, 0.5, False, math.nan, True, False, False),
    ("no p", 0.8, 0.2, math.nan, False, math.nan, True, False, False),
]


def rule_rows() -> pd.DataFrame:
    """One runner a race (p as given, never renormalised), one race a case."""
    rows = []
    for i, (_, a, q, p, won, dividend, starter, _, _) in enumerate(RULE_CASES):
        rows.append(
            {
                "race_id": f"R{i:02d}",
                "horse_id": f"R{i:02d}-H01",
                "meeting_id": f"M{i % 3}",
                "race_date": date(2020, 1, 5),
                "checkpoint": 6,
                "p": p,
                "ln_q_proj": math.log(q) if math.isfinite(q) else math.nan,
                "payout_rate": a,
                "won": won,
                "win_dividend": dividend,
                "starter": starter,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("stake_yen", [STAKE_YEN, 100])
@pytest.mark.parametrize("margin", [0.0, 0.05])
def test_the_rule_bets_p_times_the_projected_dividend_over_one_plus_margin(margin, stake_yen):
    """Win when p x Ô_final / 100 >= 1 + margin: at 80% the break-even p / q̂ is 1.25, 1.3125 at
    the 5% margin; breakage, the 110-yen minimum and the race's payout rate each flip a bet; a
    bet stakes stake_yen and is paid at the final dividend (a late scratch refunded)."""
    rows = rule_rows()
    bets = stack_v3().rule_bets(rows, margin=margin, stake_yen=stake_yen)
    column = 7 if margin == 0.0 else 8
    want = {f"R{i:02d}" for i, case in enumerate(RULE_CASES) if case[column]}
    got = set(bets["race_id"].astype(str))
    names = {f"R{i:02d}": case[0] for i, case in enumerate(RULE_CASES)}
    assert got == want, {
        "bet but should not": sorted(names[r] for r in got - want),
        "missed": sorted(names[r] for r in want - got),
    }
    assert len(bets) == len(want), "a runner bet twice"
    by_race = bets.set_index(bets["race_id"].astype(str))
    for race in want:
        case = RULE_CASES[int(race[1:])]
        won, dividend, starter = case[4], case[5], case[6]
        paid = stake_yen if not starter else (stake_yen * dividend / 100.0 if won else 0.0)
        assert float(by_race.loc[race, "stake"]) == stake_yen, case[0]
        assert float(by_race.loc[race, "payout"]) == pytest.approx(paid, abs=1e-9), case[0]


def test_break_even_ratio_is_1_25_and_1_3125_at_80_percent_without_breakage():
    """Shares whose 80 / q̂ is a whole step (no breakage): a bet exactly when p / q̂ >= 1.25 at
    margin 0 and >= 1.3125 at margin 0.05, over a grid of shares and ratios."""
    shares = [0.08, 0.1, 0.2, 0.25, 0.4, 0.5]
    ratios = [1.1, 1.2, 1.24, 1.26, 1.3, 1.31, 1.32, 1.4, 1.6]
    rows = []
    for i, q in enumerate(shares):
        for j, r in enumerate(ratios):
            rows.append(
                {
                    "race_id": f"Q{i}R{j}",
                    "horse_id": f"Q{i}R{j}-H",
                    "meeting_id": "M0",
                    "race_date": date(2020, 1, 5),
                    "checkpoint": 6,
                    "p": r * q,
                    "ln_q_proj": math.log(q),
                    "payout_rate": BASE_RATE,
                    "won": False,
                    "win_dividend": math.nan,
                    "starter": True,
                    "ratio": r,
                }
            )
    frame = pd.DataFrame(rows)
    for margin, even in ((0.0, 1.25), (0.05, 1.3125)):
        bets = stack_v3().rule_bets(frame, margin=margin, stake_yen=STAKE_YEN)
        want = set(frame.loc[frame["ratio"] >= even, "race_id"])
        assert set(bets["race_id"].astype(str)) == want, (margin, even)


# --------------------------------------------------------------------------- the join


def test_jrdb_and_debut_rows_join_by_race_horse_and_checkpoint(tmp_path, world):
    """Each member's <stem>-t<k> logp lands on the frame's row of the same race_id x horse_id
    at T-k: never the other checkpoint's (the T-11 and T-6 values differ on every row), never
    another horse's (the files are shuffled, values differ per horse, stray horses are ignored);
    every race stays, a race debut_v1 does not cover with debut_v1 at 0.0."""
    files = write_inputs(world, tmp_path / "inputs", stray=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
        _forbid_holdout(mp)
        joined = stack_v3().joined(files, frame=world.frame, spec=small_spec())
    assert sorted(joined) == sorted(S.CHECKPOINTS)
    long = pd.concat([world.base, world.jrdb, world.debut], ignore_index=True)
    long = long.astype({"race_id": str, "horse_id": str})
    keys = ["race_id", "horse_id"]
    t11 = world.jrdb.loc[world.jrdb["member"] == f"{JRDB2}-t11", [*keys, "logp"]]
    t6 = world.jrdb.loc[world.jrdb["member"] == f"{JRDB2}-t6", [*keys, "logp"]]
    both = t11.merge(t6, on=keys, suffixes=("_11", "_6"), validate="1:1")
    assert (both["logp_11"] != both["logp_6"]).all(), "premise: the checkpoints differ"
    for cp in S.CHECKPOINTS:
        got = joined[cp].astype({"race_id": str, "horse_id": str})
        rows = world.frame.loc[world.frame["checkpoint"].to_numpy() == cp]
        want_keys = set(zip(rows["race_id"].astype(str), rows["horse_id"].astype(str), strict=True))
        got_keys = list(zip(got["race_id"], got["horse_id"], strict=True))
        assert len(got_keys) == len(set(got_keys)), f"T-{cp}: a row repeats"
        assert set(got_keys) == want_keys, f"T-{cp}: rows lost or added (stray or dropped races)"
        for stem in MEMBERS:
            assert stem in got.columns, f"T-{cp}: no column {stem}"
            preds = long.loc[long["member"] == f"{stem}-t{cp}", [*keys, "logp"]]
            merged = got[[*keys, stem]].merge(preds, on=keys, how="left", validate="1:1")
            covered = merged["logp"].notna().to_numpy()
            np.testing.assert_allclose(
                merged[stem].to_numpy(float)[covered],
                merged["logp"].to_numpy(float)[covered],
                rtol=0.0,
                atol=1e-12,
                err_msg=f"T-{cp} {stem}: a value from another row or checkpoint",
            )
            if stem == DEBUT:
                assert (~covered).any() and covered.any(), "premise: debut covers some races"
                assert (merged[stem].to_numpy(float)[~covered] == 0.0).all(), (
                    f"T-{cp}: a race debut_v1 lacks is not kept with debut_v1 inert (0.0)"
                )
            else:
                assert covered.all(), f"T-{cp} {stem}: a row without its prediction"


# --------------------------------------------------------------------------- refusals


def first_holdout_day() -> date:
    day = date(2026, 11, 28)
    while not is_holdout_day("japan", day):
        day += timedelta(days=1)
    return day


def with_holdout_day(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame plus its first race day's rows copied onto the first holdout day."""
    first = min(frame["race_date"])
    src = frame.loc[(frame["race_date"] == first).to_numpy()]
    tag = "H-"
    copy = src.assign(
        race_id=tag + src["race_id"].astype(str),
        horse_id=tag + src["horse_id"].astype(str),
        meeting_id=tag + src["meeting_id"].astype(str),
        race_date=first_holdout_day(),
    )
    return pd.concat([frame, copy], ignore_index=True)


REFUSALS = {
    "a race day of the holdout": (with_holdout_day, "holdout"),
    "no payout_rate": (lambda f: f.drop(columns=["payout_rate"]), "payout_rate"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_the_run_refuses_before_any_freeze_record_or_file(tmp_path, world, case):
    """A holdout day in the frame (or a frame without the payout rate) is a ValueError before
    anything is frozen, recorded or written; the holdout is never opened."""
    change, words = REFUSALS[case]
    files = write_inputs(world, tmp_path / "inputs")
    data_dir = tmp_path / "data"
    registry = new_registry(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(ValueError, match=words):
            stack_v3().run(
                files,
                frame=change(world.frame),
                spec=small_spec(),
                registry=registry,
                out_dir=data_dir / "reports",
            )
    assert registry_lines(registry) == [], "a freeze or a record before the refusal"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"files written before the refusal: {written}"


# --------------------------------------------------------------------------- the run


def test_the_spec_is_frozen_before_any_record_and_freezes_the_rule(run_main):
    """freeze_family first; the body holds the declared members, both margins, the nulls'
    seeds and no race-day cap (D19 as amended 2026-12-05)."""
    run_main = done(run_main)
    records = stack_rule_records(run_main.registry)
    assert records, "no rule record of stack_c4_v3"
    families = {r.family_id for r in records}
    assert len(families) == 1, families
    family = families.pop()
    lines = registry_lines(run_main.registry)
    kinds = [(e.get("kind"), line_family(e)) for e in lines]
    freezes = [i for i, (kind, fam) in enumerate(kinds) if kind == "freeze" and fam == family]
    runs = [i for i, (kind, fam) in enumerate(kinds) if kind == "run" and fam.startswith(FAMILY)]
    assert freezes, f"{family} is not frozen"
    assert runs and freezes[0] < runs[0], "a record before the freeze"
    body = run_main.registry.frozen_spec(family)
    assert {JRDB2, DEBUT} <= set(body["members"]), body.get("members")
    assert sorted(float(m) for m in body["margins"]) == sorted(
        float(m) for m in run_main.spec.margins
    )
    assert body["nulls"]["seeds"] == [int(s) for s in run_main.spec.null_seeds]
    assert day_cap.frozen_cap(body) is None, "the frozen spec must record no race-day cap"


def test_the_rule_is_scored_on_every_bet_uncapped_at_the_projected_dividend(run_main, world):
    """Per margin on the T-6 board (and any other checkpoint recorded): n_bets and the return
    per ¥100 are those of every runner with p x Ô_final / 100 >= 1 + margin, Ô_final from the
    race's own payout rate with breakage, settled at the final dividend at ¥1,000 a bet; race
    days with far more than ¥30,000 staked keep every bet (no race-day cap)."""
    run_main = done(run_main)
    records = board_records(run_main.registry)
    keys = {(int(r.params["checkpoint"]), float(r.params["margin"])) for r in records}
    for margin in run_main.spec.margins:
        assert (6, float(margin)) in keys, f"no stack_c4_v3 record at T-6, margin {margin}"
    assert len(keys) == len(records), "a (checkpoint, margin) recorded twice"
    seen = {"boost": False, "breakage": False}
    for r in records:
        cp, margin = int(r.params["checkpoint"]), float(r.params["margin"])
        assert r.status == "scored", (r.variant, r.notes)
        assert int(r.params["stake_yen"]) == STAKE_YEN, r.variant
        want = expected_rule(scored_at(run_main, world, cp), margin)
        assert want["max_day_stake"] > day_cap.CAP_YEN, "premise: a day well past ¥30,000"
        assert metric(r, "n_bets") == want["n_bets"], (r.variant, "a cap or another rule")
        assert metric(r, "return_per_100") == pytest.approx(want["return_per_100"], rel=1e-9)
        seen["boost"] |= want["boost_matters"]
        seen["breakage"] |= want["breakage_matters"]
    assert seen["boost"], "premise: the boosted races' payout rate changes a bet"
    assert seen["breakage"], "premise: breakage changes a bet"


def test_the_rule_is_scored_against_both_nulls_cash_and_the_power_for_5_percent(run_main, world):
    """Each stack_c4_v3 rule record carries both nulls over the spec's seeds, its p against cash
    and the bets a +5% edge needs at its own per-bet SD."""
    run_main = done(run_main)
    seeds = [int(s) for s in run_main.spec.null_seeds]
    records = board_records(run_main.registry)
    assert records
    for r in records:
        cp, margin = int(r.params["checkpoint"]), float(r.params["margin"])
        held = r.params.get("nulls")
        assert isinstance(held, dict), f"{r.variant}: no nulls"
        for name in ("placebo_full", "odds_matched"):
            entry = held.get(name)
            assert isinstance(entry, dict), f"{r.variant}: no {name} null"
            assert not entry.get("error"), f"{r.variant} {name}: {entry.get('error')}"
            assert entry["seeds"] == seeds, (r.variant, name)
            assert len(entry["return_per_100"]) == len(seeds) == len(entry["n_bets"])
        p_cash = r.params.get("p_against_cash")
        assert p_cash is not None and 0.0 <= float(p_cash) <= 1.0, (r.variant, p_cash)
        want = expected_rule(scored_at(run_main, world, cp), margin)
        sd = float(np.std(want["per_bet"], ddof=1))
        exact = nulls.bets_for_edge(sd, edge=5.0, alpha=0.05, power=0.8)
        assert r.params.get("bets_needed") in {exact - 1, exact, exact + 1}, (
            r.variant,
            r.params.get("bets_needed"),
            exact,
        )


def test_every_variant_is_a_record_and_there_are_at_most_six(run_main):
    """A variant is a policy x margin (a record's member stem with its margin; the checkpoints
    are its boards): the stack's own at every margin, at most six in all; every record of the
    family is licensed, and the stack's own name JRDB among their sources (D21)."""
    run_main = done(run_main)
    records = rule_records(run_main.registry)
    variants = set()
    for r in records:
        match = MEMBER_NAME.match(str(r.params.get("member", "")))
        assert match, f"{r.variant}: params member is not <stem>-t<k>"
        variants.add((match["stem"], float(r.params["margin"])))
    for margin in run_main.spec.margins:
        assert (STACK, float(margin)) in variants, (margin, sorted(variants))
    assert len(variants) <= 6, sorted(variants)
    for r in family_records(run_main.registry):
        assert is_licensed_record(r), r.variant
    for r in stack_rule_records(run_main.registry):
        assert "jrdb" in r.sources, f"{r.variant}: jrdb_v2 is stacked, sources {r.sources}"


def test_stack_c4_v3_is_exported_out_of_fold(run_main, world):
    """stack_c4_v3-t<k> at each checkpoint: the frame's rows at T-k only, a probability per race,
    every row's member_train_end before its race day."""
    run_main = done(run_main)
    day = dict(zip(world.frame["race_id"].astype(str), world.frame["race_date"], strict=True))
    for cp in S.CHECKPOINTS:
        export = S.read_export(members_dir(run_main.data_dir), f"{STACK}-t{cp}")
        assert len(export), f"no {STACK}-t{cp} export"
        rows = world.frame.loc[world.frame["checkpoint"].to_numpy() == cp]
        frame_keys = set(
            zip(rows["race_id"].astype(str), rows["horse_id"].astype(str), strict=True)
        )
        keys = list(zip(export["race_id"].astype(str), export["horse_id"].astype(str), strict=True))
        assert len(keys) == len(set(keys)) and set(keys) <= frame_keys, f"T-{cp}: foreign rows"
        sums = export.groupby(export["race_id"].astype(str))["p"].sum()
        np.testing.assert_allclose(sums.to_numpy(float), 1.0, atol=1e-9)
        assert export["member_fold"].notna().all()
        ends = pd.to_datetime(export["member_train_end"])
        race_days = pd.to_datetime(export["race_id"].astype(str).map(day))
        assert (ends < race_days).all(), f"T-{cp}: a prediction trained on or after its race day"


def test_a_member_missing_at_a_checkpoint_is_a_failed_record_never_dropped(run_missing):
    """jrdb_v2 exported at T-11 but not T-6, debut_v1 not at all: each is on the result's missing
    with a reason naming the <stem>-t<k> it lacks, and a failed record of the family with that
    reason; the declared spec (both members in it) is frozen, and the rule is still scored on the
    members present."""
    run_missing = done(run_missing)
    missing = dict(run_missing.result.missing)
    assert set(missing) == {JRDB2, DEBUT}, missing
    assert f"{JRDB2}-t6" in missing[JRDB2], missing[JRDB2]
    assert f"{JRDB2}-t11" not in missing[JRDB2], "jrdb_v2-t11 is there; only t6 is missing"
    assert f"{DEBUT}-t6" in missing[DEBUT] or f"{DEBUT}-t11" in missing[DEBUT], missing[DEBUT]
    records = family_records(run_missing.registry)
    for stem, reason in missing.items():
        assert isinstance(reason, str) and reason.strip()
        named = [r for r in records if r.status == "failed" and stem in record_text(r)]
        assert named, f"no failed record names the missing {stem}"
        assert any(reason in record_text(r) for r in named), f"{stem}'s reason is not recorded"
    stack_records = stack_rule_records(run_missing.registry)
    family = {r.family_id for r in stack_records}
    assert len(family) == 1, family
    body = run_missing.registry.frozen_spec(family.pop())
    assert {JRDB2, DEBUT} <= set(body["members"]), "the declared members were not frozen"
    for margin in run_missing.spec.margins:
        scored = [
            r
            for r in board_records(run_missing.registry)
            if int(r.params["checkpoint"]) == 6
            and float(r.params["margin"]) == float(margin)
            and r.status == "scored"
        ]
        assert scored, f"the rule at margin {margin} was not scored on the members present"


# --------------------------------------------------------------------------- the real inputs

# The cached mining frame carries the form history's rows long before any projected price (from
# 1987 in the store); here two races a meeting every 28 days from 2012, no ln_q_proj and no member
# prediction, before the world's projected and member-covered days from 2014-06-08.
EARLY_FROM = date(2012, 1, 8)


@pytest.fixture(scope="module")
def cached_frame(world) -> pd.DataFrame:
    """What `ensemble._real_inputs` gives: the harness columns and the card surface, no
    payout_rate or win_odds; the early rows without ln_q_proj first."""
    days = S.race_days(EARLY_FROM, S.FIRST_DAY - timedelta(days=1))
    early = S.make_world(
        seed=1161, beta_board=1.2, beta_form=0.0, days=days, races_per_meeting=2
    ).frame.assign(ln_q_proj=np.nan, surface="turf")
    later = world.frame.drop(columns=["payout_rate", "win_odds"])
    return pd.concat([early, later], ignore_index=True)


def _fake_rate(race_id, pool, **_):
    """takeout.payout_rate on the synthetic races: every fourth race boosted."""
    return BOOSTED_RATE if boosted_race(race_id) else BASE_RATE


def _fake_card(name, *, columns, **_):
    """The store's card: no race_class_raw for any race (no age-restricted label)."""
    return pa.table({c: pa.array([], type=pa.string()) for c in columns})


def _fake_board_odds(frame: pd.DataFrame) -> pd.DataFrame:
    """watch_confirm.with_board_odds: a decision row's board price, NaN without ln_q_proj."""
    ln = frame["ln_q_proj"].to_numpy(dtype=float)
    frame["win_odds"] = np.where(np.isfinite(ln), BASE_RATE / np.exp(ln), np.nan)
    return frame


@dataclass(frozen=True)
class Inputs:
    root: Path
    data_dir: Path
    frame: pd.DataFrame
    files: list[Path]


def real_inputs_on(root: Path, cached: pd.DataFrame, world: World) -> Inputs:
    """`stack_v3.real_inputs()` with the cached frame, the board, the card and the takeout
    faked, the member files written under a temporary data directory's members folder."""
    from horsetrack.countries.japan import takeout
    from horsetrack.countries.japan.models.v0 import store
    from horsetrack.countries.japan.research import watch_confirm

    data_dir = root / "data"
    write_inputs(world, members_dir(data_dir))
    module = stack_v3()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        mp.setattr(
            E,
            "_real_inputs",
            lambda end=None, v2=False, segment="": (cached.copy(), [], E.ensemble_spec(**E.V2)),
        )
        mp.setattr(watch_confirm, "with_board_odds", _fake_board_odds)
        mp.setattr(store, "read_store_table", _fake_card)
        mp.setattr(module, "read_store_table", _fake_card, raising=False)
        mp.setattr(takeout, "payout_rate", _fake_rate)
        frame, files, _ = module.real_inputs()
    return Inputs(root, data_dir, frame, list(files))


@pytest.fixture(scope="module")
def early_inputs(tmp_path_factory, cached_frame, world):
    root = tmp_path_factory.mktemp("t1160-early")
    return attempt(lambda: real_inputs_on(root, cached_frame, world))


@pytest.fixture(scope="module")
def run_early(early_inputs):
    def make():
        got = done(early_inputs)
        return run_v3(got.root, got.frame.copy(), got.files, small_spec())

    return attempt(make)


def _keys(frame: pd.DataFrame) -> set:
    return set(
        zip(
            frame["race_id"].astype(str),
            frame["horse_id"].astype(str),
            frame["checkpoint"].astype(int),
            strict=True,
        )
    )


def _day(value) -> date:
    return pd.Timestamp(value).date()


def eligible_folds(days, member_days: set[date]) -> list[date]:
    """By hand: the walk-forward folds of config/folds.yaml over the calendar `days` (its first
    fold min_train quarters after the earliest day) whose training days with a member prediction
    span D9's five seasons, both ends counted, and whose test days hold one."""
    days = sorted(set(days))
    out = []
    for fold in walk_forward(pd.Series(days), scheme=load_country_scheme("japan")):
        trained = [days[i] for i in fold.train_idx if days[i] in member_days]
        tested = [days[i] for i in fold.test_idx if days[i] in member_days]
        if trained and tested and ((max(trained) - min(trained)).days + 1) / 365.25 >= 5.0:
            out.append(fold.test_start)
    return out


def test_real_inputs_keep_the_rows_without_a_projected_price_and_rate_only_the_projected(
    early_inputs, cached_frame
):
    """Every row of the cached frame stays, the early ones without ln_q_proj among them (none is
    dropped before the stack, so the calendar starts at the frame's first day); payout_rate is
    the race's Win rate (80%, a boosted race 85%) on each row with a finite ln_q_proj and NaN on
    every row without one."""
    got = done(early_inputs).frame
    projected = np.isfinite(cached_frame["ln_q_proj"].to_numpy(dtype=float))
    assert (~projected).any() and projected.any(), "premise: rows with and without ln_q_proj"
    lost = _keys(cached_frame) - _keys(got)
    lost_early = _keys(cached_frame.loc[~projected]) & lost
    assert not lost, f"{len(lost)} rows dropped, {len(lost_early)} of them without ln_q_proj"
    assert len(got) == len(cached_frame), "a row repeated"
    assert min(_day(v) for v in got["race_date"]) == EARLY_FROM, "the calendar's first day moved"
    ln = got["ln_q_proj"].to_numpy(dtype=float)
    rate = got["payout_rate"].to_numpy(dtype=float)
    finite = np.isfinite(ln)
    assert np.isnan(rate[~finite]).all(), (
        f"{int(np.isfinite(rate[~finite]).sum())} rows without ln_q_proj given a payout rate"
    )
    boosted = got["race_id"].astype(str).map(boosted_race).to_numpy(dtype=bool)
    want = np.where(boosted, BOOSTED_RATE, BASE_RATE)
    assert boosted[finite].any() and (~boosted[finite]).any(), "premise: both rates occur"
    np.testing.assert_array_equal(rate[finite], want[finite])


def test_the_run_scores_every_fold_the_full_calendar_makes_eligible(run_early, cached_frame, world):
    """On the real inputs with the early rows kept (no ln_q_proj, NaN payout_rate, no member
    prediction) the run is not refused and exports stack_c4_v3-t<k> on every fold the frame's
    whole calendar makes D9-eligible, from the first quarter whose training holds five seasons of
    member predictions: two quarters earlier than a frame cut to its projected rows would give.
    Every projected runner from that quarter on is exported, and the T-6 rule is scored on all
    of them (the bets of the earlier quarters included)."""
    run = done(run_early)
    member_days = {_day(v) for v in world.frame["race_date"]}
    projected = np.isfinite(cached_frame["ln_q_proj"].to_numpy(dtype=float))
    all_days = [_day(v) for v in cached_frame["race_date"]]
    full = eligible_folds(all_days, member_days)
    cut = eligible_folds([d for d, ok in zip(all_days, projected, strict=True) if ok], member_days)
    assert len(full) >= 2 and cut and full[0] < cut[0], ("premise: the cut loses folds", full, cut)
    first = full[0]
    for cp in S.CHECKPOINTS:
        export = S.read_export(members_dir(run.data_dir), f"{STACK}-t{cp}")
        assert len(export), f"no {STACK}-t{cp} export"
        folds = sorted(set(export["member_fold"].astype(str)))
        assert folds == [d.isoformat() for d in full], (
            f"T-{cp}: exported folds {folds[:3]}..., want from {first} (a frame cut to its "
            f"projected rows starts at {cut[0]})"
        )
        rows = cached_frame.loc[
            (cached_frame["checkpoint"].to_numpy() == cp)
            & projected
            & np.array([_day(v) >= first for v in cached_frame["race_date"]])
        ]
        want = set(zip(rows["race_id"].astype(str), rows["horse_id"].astype(str), strict=True))
        got = set(zip(export["race_id"].astype(str), export["horse_id"].astype(str), strict=True))
        assert got == want, f"T-{cp}: {len(want - got)} runners missing, {len(got - want)} extra"
    export6 = S.read_export(members_dir(run.data_dir), f"{STACK}-t6")
    at6 = S.at_checkpoint(world.frame, 6, export6)
    before_cut = at6.loc[np.array([_day(v) < cut[0] for v in at6["race_date"]])]
    assert expected_rule(before_cut, 0.0)["n_bets"] > 0, "premise: the early quarters hold bets"
    records = [r for r in board_records(run.registry) if int(r.params["checkpoint"]) == 6]
    for margin in run.spec.margins:
        found = [r for r in records if float(r.params["margin"]) == float(margin)]
        assert len(found) == 1, f"margin {margin}: {len(found)} T-6 records"
        r = found[0]
        assert r.status == "scored", (r.variant, r.notes)
        want = expected_rule(at6, margin)
        assert metric(r, "n_bets") == want["n_bets"], (r.variant, "not every eligible fold scored")
        assert metric(r, "return_per_100") == pytest.approx(want["return_per_100"], rel=1e-9)
