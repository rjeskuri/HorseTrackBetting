"""Ticket #1045: the stack's Win watch list, pre-registered (`research/watch_confirm.py`).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.watch_confirm``:

Constants and the spec
- ``FAMILY == "japan-watch-confirm-v1"``, ``N_MIN == 150``, an exception class ``FamilyNotFrozen``
  and ``LEDGER_COLUMNS == ("family_id", "option_id", "race_id", "race_date", "meeting_id",
  "checkpoint", "pool", "combination", "stake", "paid", "placebo")`` (#1023's list; stake and paid
  in yen).
- ``watch_spec(**overrides) -> WatchConfirmSpec``, a frozen dataclass with (at least) the fields
  ``family_id`` (default ``FAMILY``), ``stack`` (an ``ensemble.EnsembleSpec``, default
  ``ensemble.ensemble_spec(**ensemble.V2)``, the family ``japan-ensemble-c4-v2``), ``points`` (the
  (ridge, quadratic) grid points, default ``stack.grid()``), ``k_grid`` (the fixed-k curve,
  default 1.00 to 1.30 in steps of 0.01), ``n_min`` (default ``N_MIN``), ``watch_k`` (default
  (1.04, 1.06, 1.08, 1.10)), ``move_c`` (default (0.0, 0.02, 0.05)), ``seed`` and ``n_boot``. The
  tests override ``stack`` (the v2 spec on the synthetic board and form members), ``points``,
  ``k_grid``, ``n_min``, ``watch_k``, ``move_c``, ``seed`` and ``n_boot``.
- ``family_spec(spec) -> dict``: the plain-JSON spec frozen on ``spec.family_id``; it names the
  stack family and holds ``"exploratory_reads"``: a non-empty list of mappings, each with an int
  ``"variants"`` >= 1 (the searched variants of the 2026-12-01 exploratory read; the same list
  whatever the overrides).
- ``freeze(registry, spec) -> str``: freezes ``family_spec(spec)`` on ``spec.family_id``.

The rules' input ("rows"): a long DataFrame, one row per race x horse x checkpoint, with race_id,
horse_id, meeting_id, race_date, checkpoint (11 the watch, 6 the confirmation), p (the stack's
out-of-fold p there), ln_q_proj (the crowd's projected share there), won and win_dividend (yen per
100, NaN for a loser). The ratio is p / exp(ln_q_proj); the move of a runner is
m = ln_q_proj(T-6) - ln_q_proj(T-11). Rows of other checkpoints and other columns (ln_q_final
included) may be present; a rule never reads them, and ln_q_final may be absent.

A rule returns its bets: a DataFrame, one row per Win bet, with race_id, horse_id, stake (100 yen)
and payout (yen: win_dividend * stake / 100 when the horse won, else 0).

- ``watch_confirm_bets(rows, *, k_w, c=None, still_flagged=False)``: the runners watched at T-11
  (ratio >= k_w) that, at T-6, moved m > c (when ``c`` is not None) and are still flagged (T-6
  ratio >= k_w, when ``still_flagged``); with neither condition, the watch alone (watch-only).
- ``crowd_move_bets(rows, *, c)``: every runner with m > c, whatever its p (the interaction
  comparator).
- ``shuffled_p(rows, *, seed)``: the rows with p at T-11 permuted among the runners of each race
  (seeded, deterministic); every key, row and other column unchanged (the placebo's input).
- ``walk_forward_k(rows, *, ks, n_min=N_MIN, objective="mean", n_boot=..., seed=...)``: ``rows`` at
  one checkpoint with ``member_fold`` (the stack fold's label, the ISO date of its test start, so
  folds sort as strings). Returns a DataFrame, one row per fold: ``member_fold`` and ``k``, the k
  of ``ks`` with the highest return per 100 yen (objective "mean") or one-sided meeting-bootstrap
  lower bound (objective "lower") over the earlier folds' bets (ratio >= k), among the ks with at
  least ``n_min`` bets there; NaN (no bet) when none qualifies, the first fold always.
- ``why_t6(rows, *, k) -> dict``: "falling_share_t11_flags" (the share of runners with T-11 ratio
  >= k whose m < 0), "falling_share_t6_flags" (the same of T-6 ratio >= k), "falling_share_all"
  (the share of every runner with m < 0), "t6_flags_rising" and "t6_flags_falling" (the T-6 flags
  with m > 0 and m < 0, counts) and "ratio_corr" (Pearson correlation of the T-11 and T-6 ratios
  over the runners at both).
- ``oof_grid(member_files, *, frame, spec, points) -> DataFrame``: ``spec`` the stack's
  ``EnsembleSpec``, ``points`` (ridge, quadratic) pairs, ``frame`` the mining harness frame
  (ensemble.py's). Through ``ensemble._levels`` and ``ensemble._oof``, per point and checkpoint
  the stack's out-of-fold p on the D9-eligible folds: one row per scored race x horse x checkpoint
  x point with race_id, horse_id, checkpoint, ridge, quadratic, member (the point's member name
  ``<stack>_r<ridge>q<0|1>-t<k>``), p, member_fold and member_train_end. Each member is written in
  the member format to ``$HORSETRACK_DATA_DIR/features/japan/members/<member>.parquet``; the
  stack's own member (``<stack>-t<k>``) is not written.
- ``run(member_files, *, frame, spec, registry, out_dir)``: refuses with ``FamilyNotFrozen``,
  before it reads a member file and with nothing recorded or written, unless ``spec.family_id``
  is frozen with exactly ``family_spec(spec)``; drops every holdout day's rows (never opens the
  holdout); runs ``oof_grid`` on ``spec.points`` and every rule; appends one licensed record per
  variant to ``spec.family_id``; writes the private report through ``write_report`` under
  ``out_dir`` and the bet ledger. Returns a result with ``report`` and ``ledger`` (paths).
- ``write_ledger(ledger, path) -> Path``: writes the ledger parquet; ``LicensedOutputInRepo`` for
  a path inside the repository. The run's ledger is
  ``$HORSETRACK_DATA_DIR/reports/ledgers/<family_id>-<spec_hash[:12]>.parquet`` (spec_hash the
  family's frozen hash), one row per bet of every variant: option_id the variant's leaderboard
  option ``<family_id>/<variant>``, checkpoint its decision checkpoint, pool "WIN", combination the
  horse_id bet, stake 100, paid the payout, placebo True on the placebo's bets only.

Records (one per variant, ``(family_id, variant)`` unique), their params:
- "rule", one of ``RULE_KINDS`` below; "checkpoint", the decision checkpoint (11 or 6; always 6
  for "watch_confirm", "crowd_move", "placebo" and "t6_flags", both for the others);
- "fixed_k": also "ridge", "quadratic", "k" and "member" (the grid member read);
- "walk_forward_mean" and "walk_forward_lower": also "ridge", "quadratic", "member" and "picks"
  (a mapping from each fold's member_fold to the k picked, None for no bet).
Other records of the family (one per exploratory variant, say, if that is how the count is kept)
carry another "rule" or none; the tests read only the rules above.
Each record gives one leaderboard row ``<family_id>/<variant>`` (``leaderboard_backfill.
legacy_rows``: through ``params['leaderboard']``'s convention or an adapter): kind per
``RULE_KINDS``, licensed; a variant with bets is measured, pool "WIN", n in bets, selection
``predicted_final@T-<its decision checkpoint>``; every row's variants_searched counts the rule
variants run plus the exploratory reads.

All data is synthetic (watch_confirm_support, ensemble_support); registries are temp files and
the data directory a temp directory.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import watch_confirm_support as W
from day_cap_support import KEY, legacy_hash
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, is_licensed_record
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

REPO_ROOT = Path(__file__).resolve().parents[4]
RULE_KINDS = {
    "fixed_k": "rule",
    "walk_forward_mean": "rule",
    "walk_forward_lower": "rule",
    "rank": "rule",
    "watch_confirm": "rule",
    "crowd_move": "comparator",
    "placebo": "comparator",
    "t6_flags": "comparator",
}
T6_RULES = ("watch_confirm", "crowd_move", "placebo", "t6_flags")
BOTH_CHECKPOINTS = ("fixed_k", "walk_forward_mean", "walk_forward_lower", "rank")
# the synthetic run's grids: two points, a short curve with a k no runner reaches
POINTS = ((1.0, False), (100.0, False))
K_GRID = (1.0, 1.1, 1.25, 1.5, 50.0)
N_MIN = 10


def wc():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import watch_confirm as module

    return module


def v2_stack():
    """The v2 stack spec on the synthetic world's two members."""
    return E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)})


def small_spec(**overrides):
    fields = dict(
        stack=v2_stack(),
        points=POINTS,
        k_grid=K_GRID,
        n_min=N_MIN,
        watch_k=(1.05, 1.1),
        move_c=(0.0, 0.02),
        n_boot=50,
        seed=1045,
    )
    return wc().watch_spec(**(fields | overrides))


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def family_records(registry: Registry) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id == W.FAMILY]


def by_rule(registry: Registry, rule: str) -> list[RunRecord]:
    return [r for r in family_records(registry) if r.params.get("rule") == rule]


def family_rows(registry: Registry) -> dict:
    return {row.option_id: row for row in legacy_rows(registry) if row.family_id == W.FAMILY}


def option(record: RunRecord) -> str:
    return f"{record.family_id}/{record.variant}"


def keys(bets: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(bets["race_id"].astype(str), bets["horse_id"].astype(str), strict=True))


def grid_rows(data_dir: Path, frame: pd.DataFrame, member: str, checkpoint: int) -> pd.DataFrame:
    """The frame's rows at `checkpoint` with the grid member's p and member_fold."""
    export = S.read_export(members_dir(data_dir), member)
    assert len(export), f"no rows of the grid member {member} under {members_dir(data_dir)}"
    rows = S.at_checkpoint(frame, checkpoint, export)
    folds = export[["race_id", "horse_id", "member_fold"]].astype(str)
    return rows.merge(folds, on=["race_id", "horse_id"], how="left", validate="one_to_one")


@dataclass(frozen=True)
class Run:
    world: S.World
    data_dir: Path
    registry: Registry
    spec: object
    result: object


@pytest.fixture(scope="module")
def world_plain() -> S.World:
    return W.make_world(seed=2045, late=False)


@pytest.fixture(scope="module")
def world_late() -> S.World:
    return W.make_world(seed=1045)


@pytest.fixture(scope="module")
def run_root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("t1045-run")


_RUNS: dict[Path, Run] = {}


def shared_run(root: Path, world: S.World) -> Run:
    """The synthetic run (frozen, then run on the late world), made once per module inside the
    first test that needs it, so a missing module fails that test rather than a fixture; a run
    that raised is tried afresh in its own folder by the next test."""
    if root in _RUNS:
        return _RUNS[root]
    attempt = root / f"attempt-{sum(1 for _ in root.iterdir())}"
    data_dir = attempt / "data"
    files = S.write_members(world.members, attempt / "inputs")
    registry = new_registry(attempt)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module = wc()
        the_spec = small_spec()
        module.freeze(registry, the_spec)
        result = module.run(
            files,
            frame=world.frame,
            spec=the_spec,
            registry=registry,
            out_dir=data_dir / "reports",
        )
    _RUNS[root] = Run(world, data_dir, registry, the_spec, result)
    return _RUNS[root]


# --------------------------------------------------------------------------- the grid of stacks


def _grid(root: Path, files: list[Path], frame: pd.DataFrame, points) -> pd.DataFrame:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        _forbid_holdout(mp)
        out = wc().oof_grid(files, frame=frame, spec=v2_stack(), points=points)
    return out.assign(race_id=out["race_id"].astype(str), horse_id=out["horse_id"].astype(str))


def _point(table: pd.DataFrame, ridge: float, quadratic: bool, checkpoint: int) -> pd.DataFrame:
    hit = (
        np.isclose(table["ridge"].to_numpy(dtype=float), ridge)
        & (table["quadratic"].to_numpy(dtype=bool) == quadratic)
        & (table["checkpoint"].to_numpy(dtype=np.int64) == checkpoint)
    )
    return table.loc[hit].sort_values(["race_id", "horse_id"]).reset_index(drop=True)


def test_grid_points_are_refit_out_of_fold(tmp_path, world_plain):
    """Each (ridge, quadratic) point is the stack refitted walk-forward: on fold f its p does not
    change when every outcome after f's training window (won, ln_q_final, win_dividend, fold f's
    own test rows included) and the projections after the next fold change, while the next fold,
    trained on the changed outcomes, moves. Every point is its own fit, covers every race of the
    D9-eligible folds (2020-Q1 on) with a distribution per race, and is written privately as its
    own member; the stack's member itself is not."""
    frame = world_plain.frame
    files = S.write_members(world_plain.members, tmp_path / "inputs")
    t11 = frame.loc[frame["checkpoint"] == 11].drop_duplicates("race_id")
    folds = [
        f
        for f in walk_forward(t11["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start >= S.SCORED_FROM
    ]
    assert len(folds) >= 4, "premise: the world has the scored quarters 2020-Q1 on"
    fold, after = folds[2], folds[3]
    changed = W.redraw_outcomes(frame, after=fold.train_end, proj_after=after.test_end)
    early = np.array([d <= fold.train_end for d in frame["race_date"]])
    pd.testing.assert_frame_equal(frame.loc[early], changed.loc[early])
    assert (frame.loc[~early, "won"].to_numpy() != changed.loc[~early, "won"].to_numpy()).any()

    points = [(1.0, False), (10.0, True)]
    base = _grid(tmp_path / "a", files, frame, points)
    moved = _grid(tmp_path / "b", files, changed, points)
    days = W.race_dates(frame)
    scored = {r for r, d in days.items() if d >= S.SCORED_FROM}
    for ridge, quadratic in points:
        for cp in S.CHECKPOINTS:
            a, b = _point(base, ridge, quadratic, cp), _point(moved, ridge, quadratic, cp)
            where = f"ridge {ridge}, quadratic {quadratic}, T-{cp}"
            assert len(a) and set(a["race_id"]) == scored, f"{where}: coverage"
            assert keys(a) == keys(b), where
            p = a["p"].to_numpy(dtype=float)
            assert np.all(np.isfinite(p) & (p > 0) & (p < 1)), where
            np.testing.assert_allclose(a.groupby("race_id")["p"].sum(), 1.0, atol=1e-9)
            day = a["race_id"].map(days)
            upto = np.array([d <= fold.test_end for d in day])
            nxt = np.array([after.test_start <= d <= after.test_end for d in day])
            assert upto.any() and nxt.any(), "premise: rows on fold f and the next fold"
            np.testing.assert_allclose(
                a.loc[upto, "p"].to_numpy(float),
                b.loc[upto, "p"].to_numpy(float),
                rtol=0,
                atol=1e-12,
                err_msg=f"{where}: fold {fold.test_start} read rows after its training window",
            )
            gap = np.abs(a.loc[nxt, "p"].to_numpy(float) - b.loc[nxt, "p"].to_numpy(float))
            assert gap.max() > 1e-6, f"{where}: the next fold is not refitted on its training rows"

            # written privately as its own member, out of fold
            names = set(a["member"].astype(str))
            assert len(names) == 1, f"{where}: one member per point and checkpoint"
            name = names.pop()
            assert name.startswith(f"{E.V2['stack']}_r") and name.endswith(
                f"q{int(quadratic)}-t{cp}"
            )
            export = S.read_export(members_dir(tmp_path / "a"), name)
            assert set(S.EXPORT) <= set(export.columns)
            mine = export.assign(race_id=export["race_id"].astype(str)).sort_values(
                ["race_id", "horse_id"]
            )
            assert keys(mine) == keys(a), f"{where}: the file holds other rows"
            np.testing.assert_allclose(mine["p"].to_numpy(float), p, atol=1e-12)
            trained = pd.to_datetime(mine["member_train_end"]).dt.normalize().to_numpy()
            race_day = pd.to_datetime(mine["race_id"].map(days).map(pd.Timestamp)).to_numpy()
            assert (trained < race_day).all(), f"{where}: an exported row is in-sample"
    names = set(base["member"].astype(str))
    assert len(names) == len(points) * len(S.CHECKPOINTS), "a member per point and checkpoint"
    for cp in S.CHECKPOINTS:
        assert not len(S.read_export(members_dir(tmp_path / "a"), f"{E.V2['stack']}-t{cp}")), (
            "the grid rewrote the stack's own member"
        )
        one, two = _point(base, *points[0], cp), _point(base, *points[1], cp)
        assert keys(one) == keys(two)
        diff = np.abs(one["p"].to_numpy(float) - two["p"].to_numpy(float))
        assert diff.max() > 1e-4, f"T-{cp}: the two grid points gave the same p"


# --------------------------------------------------------------------------- (a) the k curve


def test_the_k_curve_has_one_row_per_grid_k(run_root, world_late):
    """The fixed-k curve is on the record: the pre-registered grid is k = 1.00 to 1.30 in steps
    of 0.01 at every (ridge, quadratic) point of the v2 stack, and a run records one variant per
    (point, checkpoint, k) of its grid, each a leaderboard row whose return per 100 yen and bets
    are the Win bets at p / exp(ln_q_proj) >= k on that point's out-of-fold p, settled at
    win_dividend (a k no runner reaches is an unmeasured row)."""
    module = wc()
    default = module.watch_spec()
    np.testing.assert_allclose(
        [float(k) for k in default.k_grid], [1.0 + i / 100 for i in range(31)], atol=1e-9
    )
    assert default.stack.family_id == W.STACK_FAMILY
    assert [(float(r), bool(q)) for r, q in default.points] == E.ensemble_spec(**E.V2).grid()

    run = shared_run(run_root, world_late)
    records = by_rule(run.registry, "fixed_k")
    got = sorted(
        (
            float(r.params["ridge"]),
            bool(r.params["quadratic"]),
            int(r.params["checkpoint"]),
            float(r.params["k"]),
        )
        for r in records
    )
    want = sorted((r, q, cp, float(k)) for r, q in POINTS for cp in S.CHECKPOINTS for k in K_GRID)
    assert got == want, "one fixed-k variant per (point, checkpoint, k)"
    assert len({r.variant for r in records}) == len(records)

    rows = family_rows(run.registry)
    with_bets = set()
    for r in records:
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        row = rows.get(option(r))
        assert row is not None, f"{r.variant} is not a leaderboard row"
        scored = grid_rows(run.data_dir, run.world.frame, str(r.params["member"]), cp)
        assert S.closest_ratio_gap(scored, k) > 1e-9, "premise: no ratio sits on k"
        n, ret = W.own_return(scored, k)
        if n == 0:
            assert row.return_per_100 is None, f"{r.variant}: a k without a bet is unmeasured"
            continue
        with_bets.add(k)
        assert row.return_per_100 == pytest.approx(ret, rel=1e-9), r.variant
        assert row.n == n and row.n_unit == "bets", r.variant
        assert row.selection == f"predicted_final@T-{cp}", r.variant
    assert len(with_bets) >= 3, "premise: the curve bets at three ks or more"
    assert 50.0 not in with_bets


# --------------------------------------------------------------------------- (b) walk-forward k


def _picks(table: pd.DataFrame) -> dict[str, float | None]:
    out = {}
    for fold, k in zip(table["member_fold"].astype(str), table["k"], strict=True):
        out[fold] = None if k is None or pd.isna(k) else float(k)
    return out


def test_walk_forward_k_uses_only_earlier_folds(run_root, world_late):
    """Each fold's k is the k with the best return per 100 yen over the earlier folds' bets,
    among the ks with at least n_min bets there; the first fold has none (no bet). Drawing the
    outcomes of the third fold on again leaves the first three picks unchanged (both objectives)
    and moves a later one. A run records each walk-forward variant's picks per fold and settles
    each fold at its own pick."""
    module = wc()
    assert module.N_MIN == 150
    base = W.wf_rows(seed=W.WF_SEED)
    redrawn = W.wf_rows(seed=W.WF_SEED, bands=W.WF_PERTURBED_BANDS, redraw_from=2, redraw_seed=99)
    first_three = list(W.WF_FOLDS[:3])
    pd.testing.assert_frame_equal(
        base.loc[base["member_fold"].isin(W.WF_FOLDS[:2])],
        redrawn.loc[redrawn["member_fold"].isin(W.WF_FOLDS[:2])],
    )

    for name, rows in (("base", base), ("redrawn", redrawn)):
        for n_min in (W.WF_N_MIN, 1):
            want = W.own_picks(rows, W.WF_KS, n_min)
            assert W.own_pick_margin(rows, W.WF_KS, n_min) > 1e-6, "premise: no tie"
            got = _picks(module.walk_forward_k(rows, ks=W.WF_KS, n_min=n_min, objective="mean"))
            assert set(got) == set(W.WF_FOLDS), name
            for fold in W.WF_FOLDS:
                assert (got[fold] is None) == (want[fold] is None), (name, n_min, fold)
                if want[fold] is not None:
                    assert got[fold] == pytest.approx(want[fold]), (name, n_min, fold)
        none = _picks(module.walk_forward_k(rows, ks=W.WF_KS, n_min=10**6, objective="mean"))
        assert all(k is None for k in none.values()), "no k qualifies: no bet in any fold"

    # premises: the picks follow the data, n_min binds, and a leaky pick would be caught
    honest = W.own_picks(base, W.WF_KS, W.WF_N_MIN)
    assert len({k for k in honest.values() if k is not None}) >= 2
    assert honest != W.own_picks(base, W.WF_KS, W.WF_N_MIN, unconstrained=True)
    assert honest != W.own_picks(redrawn, W.WF_KS, W.WF_N_MIN), "the redraw moves a later pick"

    for objective in ("mean", "lower"):
        a = _picks(
            module.walk_forward_k(
                base, ks=W.WF_KS, n_min=W.WF_N_MIN, objective=objective, n_boot=200, seed=5
            )
        )
        b = _picks(
            module.walk_forward_k(
                redrawn, ks=W.WF_KS, n_min=W.WF_N_MIN, objective=objective, n_boot=200, seed=5
            )
        )
        assert a[W.WF_FOLDS[0]] is None and b[W.WF_FOLDS[0]] is None, objective
        for fold in first_three:
            assert a[fold] == b[fold], f"{objective}: fold {fold} read its own or a later fold"
        for fold, k in a.items():
            if k is not None:
                earlier = base.loc[base["member_fold"].astype(str).to_numpy() < fold]
                assert k in W.WF_KS and W.own_return(earlier, k)[0] >= W.WF_N_MIN, objective

    # the run: each walk-forward variant records its picks and settles each fold at its pick
    run = shared_run(run_root, world_late)
    rows = family_rows(run.registry)
    for rule in ("walk_forward_mean", "walk_forward_lower"):
        assert by_rule(run.registry, rule), f"no {rule} record"
    measured = 0
    for r in by_rule(run.registry, "walk_forward_mean"):
        cp = int(r.params["checkpoint"])
        scored = grid_rows(run.data_dir, run.world.frame, str(r.params["member"]), cp)
        want = W.own_picks(scored, K_GRID, N_MIN)
        assert W.own_pick_margin(scored, K_GRID, N_MIN) > 1e-9, "premise: no tie"
        got = {str(f): (None if k is None else float(k)) for f, k in r.params["picks"].items()}
        assert set(got) == set(want), r.variant
        first = min(want)
        assert got[first] is None, f"{r.variant}: the first fold has no earlier fold to pick on"
        for fold in want:
            assert (got[fold] is None) == (want[fold] is None), (r.variant, fold)
            if want[fold] is not None:
                assert got[fold] == pytest.approx(want[fold]), (r.variant, fold)
        n, ret = W.own_walk_forward(scored, want)
        row = rows[option(r)]
        if n:
            measured += 1
            assert row.return_per_100 == pytest.approx(ret, rel=1e-9), r.variant
            assert row.n == n, r.variant
        else:
            assert row.return_per_100 is None, r.variant
    assert measured >= 2, "premise: walk-forward k bets in the synthetic run"


# --------------------------------------------------------------------------- (d) watch and confirm

# (k_w, c, still_flagged) -> the runners bet in the hand-built races (see watch_confirm_support)
HAND_VARIANTS = {
    "k_w 1.10, m > 0": (1.10, 0.0, False, {"A", "F", "H"}),
    "k_w 1.04, m > 0": (1.04, 0.0, False, {"A", "F", "H"}),
    "k_w 1.10, m > 0.02": (1.10, 0.02, False, {"A", "F", "H"}),
    "k_w 1.10, m > 0.035": (1.10, 0.035, False, {"A", "F"}),
    "k_w 1.10, m > 0.06": (1.10, 0.06, False, set()),
    "k_w 1.00 watches C": (1.00, 0.0, False, {"A", "C", "F", "H"}),
    "k_w 1.13": (1.13, 0.0, False, {"F"}),
    "still flagged": (1.10, None, True, {"A", "B", "H"}),
    "still flagged and m > 0": (1.10, 0.0, True, {"A", "H"}),
    "watch only": (1.10, None, False, {"A", "B", "F", "G", "H"}),
}
PAYOUTS = {"A": 480.0, "H": 350.0}  # the winners' dividends per 100 yen


def _check_bets(bets: pd.DataFrame, want: set[str], where: str) -> None:
    assert W.letters(keys(bets)) == want, where
    assert len(bets) == len(want), f"{where}: a runner bet twice"
    assert (bets["stake"].to_numpy(dtype=float) == 100.0).all(), where
    for horse, paid in zip(
        bets["horse_id"].astype(str), bets["payout"].to_numpy(dtype=float), strict=True
    ):
        letter = horse.rsplit("-", 1)[1]
        assert paid == pytest.approx(PAYOUTS.get(letter, 0.0)), f"{where}: {letter} paid {paid}"


def test_watch_confirm_bets_only_watched_runners_whose_share_rose(world_plain):
    """The ticket's race: A (ratio 1.12 at T-11, m +0.05) is bet, B (1.12, m -0.03) is not, C
    (1.02, m +0.10) is not, at every pre-registered watch threshold; with a second race F/G/H,
    each (k_w, c, still flagged) variant bets exactly the runners worked out by hand, at 100 yen,
    paid at win_dividend. Over the synthetic world, every variant of a grid bets exactly the
    runners the definition gives."""
    module = wc()
    hand = W.hand_built()
    for name, (k_w, c, still, want) in HAND_VARIANTS.items():
        bets = module.watch_confirm_bets(hand, k_w=k_w, c=c, still_flagged=still)
        _check_bets(bets, want, name)

    default = module.watch_spec()
    np.testing.assert_allclose([float(k) for k in default.watch_k], [1.04, 1.06, 1.08, 1.10])
    np.testing.assert_allclose([float(x) for x in default.move_c], [0.0, 0.02, 0.05])
    race_one = hand.loc[hand["race_id"] == "HB-R1"]
    for watch in default.watch_k:  # the ticket's A/B/C at every pre-registered watch threshold
        one = module.watch_confirm_bets(race_one, k_w=float(watch), c=0.0)
        assert W.letters(keys(one)) == {"A"}, f"k_w {watch}"

    # broad: the synthetic world's runners with the board member's p
    races = sorted(set(world_plain.frame["race_id"].astype(str)))[:400]
    rows = W.rows_with_p(world_plain, S.BOARD, races=races)
    sizes = set()
    for grid_k in (1.0, 1.1, 1.5):
        for grid_c in (None, -0.05, 0.0, 0.05):
            for flag in (False, True):
                expect = W.own_watch_confirm(rows, k_w=grid_k, c=grid_c, still_flagged=flag)
                got = module.watch_confirm_bets(rows, k_w=grid_k, c=grid_c, still_flagged=flag)
                where = f"world: k_w {grid_k}, c {grid_c}, still flagged {flag}"
                assert keys(got) == expect, where
                assert len(got) == len(expect), where
                paid = float(got["payout"].to_numpy(dtype=float).sum())
                assert paid == pytest.approx(W.own_payout(rows, expect)), where
                sizes.add(len(expect))
    assert len(sizes) >= 10 and min(sizes) > 0, "premise: the grid's variants bet different sets"


def _late_swapped(full: pd.DataFrame, *, use_final: bool) -> pd.DataFrame:
    """The hand-built rows with the T-6 board replaced by the T-2 board (or by the final odds):
    what a rule reading after T-6 would see as its confirmation."""
    t11 = full.loc[full["checkpoint"] == 11]
    if use_final:
        late = full.loc[full["checkpoint"] == 6].assign(ln_q_proj=lambda t: t["ln_q_final"])
    else:
        late = full.loc[full["checkpoint"] == 2].assign(checkpoint=6)
    return pd.concat([t11, late], ignore_index=True)


CROWD_CASES = {0.0: {"A", "C", "F", "H"}, 0.035: {"A", "C", "F"}, 0.06: {"C"}, 0.2: set()}


def test_the_confirmation_never_reads_after_t6():
    """The bet is decided at T-6: with a board after T-6 (T-2) and the final odds (ln_q_final)
    that move every runner the other way, every watch-and-confirm variant and the crowd-move rule
    bet exactly what they bet with neither present (no T-2 rows, no ln_q_final column). The
    settlement still reads the dividends: a richer win_dividend pays more."""
    module = wc()
    full = W.hand_built(with_late=True)
    cut = W.hand_built()
    assert set(full["checkpoint"]) == {11, 6, 2} and "ln_q_final" in full.columns
    assert set(cut["checkpoint"]) == {11, 6} and "ln_q_final" not in cut.columns
    for use_final in (False, True):  # premise: reading after T-6 would change the bets
        swapped = _late_swapped(full, use_final=use_final)
        assert W.own_watch_confirm(swapped, k_w=1.10, c=0.0, still_flagged=False) != (
            W.own_watch_confirm(cut, k_w=1.10, c=0.0, still_flagged=False)
        )
        assert W.own_crowd_move(swapped, c=0.0) != W.own_crowd_move(cut, c=0.0)

    for name, (k_w, c, still, want) in HAND_VARIANTS.items():
        with_late = module.watch_confirm_bets(full, k_w=k_w, c=c, still_flagged=still)
        without = module.watch_confirm_bets(cut, k_w=k_w, c=c, still_flagged=still)
        _check_bets(with_late, want, f"{name}, with the T-2 board and final odds")
        _check_bets(without, want, f"{name}, without them")
    for c, want in CROWD_CASES.items():
        _check_bets(module.crowd_move_bets(full, c=c), want, f"crowd move {c}, with late boards")
        _check_bets(module.crowd_move_bets(cut, c=c), want, f"crowd move {c}, without")

    richer = cut.copy()
    a_rows = richer["horse_id"] == W.horse_id("HB-R1", "A")
    richer.loc[a_rows, "win_dividend"] = 960.0
    bets = module.watch_confirm_bets(richer, k_w=1.10, c=0.0)
    paid = dict(
        zip(bets["horse_id"].astype(str), bets["payout"].to_numpy(dtype=float), strict=True)
    )
    assert paid[W.horse_id("HB-R1", "A")] == pytest.approx(960.0)
    assert paid[W.horse_id("HB-R2", "H")] == pytest.approx(350.0)


# --------------------------------------------------------------------------- (e) comparators


def test_crowd_move_comparator_bets_every_runner_whose_share_rose(world_plain):
    """The interaction comparator bets every runner whose projected share rose by more than c
    from T-11 to T-6, with no watch flag: C (ratio 1.02, never watched) is bet, and reshuffling p
    within each race changes nothing. Over the synthetic world it bets exactly the runners with
    m > c at every c."""
    module = wc()
    hand = W.hand_built()
    reversed_p = hand.assign(
        p=hand.groupby(["race_id", "checkpoint"])["p"].transform(lambda s: s.to_numpy()[::-1])
    )
    assert not np.allclose(reversed_p["p"], hand["p"]), "premise: p reordered"
    for c, want in CROWD_CASES.items():
        _check_bets(module.crowd_move_bets(hand, c=c), want, f"c {c}")
        _check_bets(module.crowd_move_bets(reversed_p, c=c), want, f"c {c}, p reordered")

    races = sorted(set(world_plain.frame["race_id"].astype(str)))[:400]
    rows = W.rows_with_p(world_plain, S.BOARD, races=races)
    runners = len(W.paired_boards(rows))
    for c in (-0.1, 0.0, 0.02, 0.05, 0.2):
        expect = W.own_crowd_move(rows, c=c)
        assert 0 < len(expect) < runners, f"premise: c {c} splits the runners"
        got = module.crowd_move_bets(rows, c=c)
        assert keys(got) == expect and len(got) == len(expect), f"c {c}"
        paid = float(got["payout"].to_numpy(dtype=float).sum())
        assert paid == pytest.approx(W.own_payout(rows, expect)), f"c {c}"


def test_placebo_shuffles_p_within_race_at_t11(world_plain):
    """The placebo's p: at T-11 each race's p values are permuted among its own runners (the same
    values, other horses), seeded and deterministic, with every key and every other column
    unchanged; the shuffled rows then go through the same confirmation."""
    module = wc()
    races = sorted(set(world_plain.frame["race_id"].astype(str)))[:300]
    rows = W.rows_with_p(world_plain, S.BOARD, races=races)
    key = ["race_id", "horse_id", "checkpoint"]
    out = module.shuffled_p(rows, seed=7)
    again = module.shuffled_p(rows, seed=7)
    other = module.shuffled_p(rows, seed=8)
    for table in (out, again, other):
        assert len(table) == len(rows)
        assert set(map(tuple, table[key].astype(str).to_numpy())) == set(
            map(tuple, rows[key].astype(str).to_numpy())
        )

    both = rows.merge(out, on=key, suffixes=("", "_s"), validate="one_to_one")
    for column in ("ln_q_proj", "won", "win_dividend", "meeting_id"):
        np.testing.assert_array_equal(
            both[column].to_numpy(), both[f"{column}_s"].to_numpy(), err_msg=column
        )
    t11 = both.loc[both["checkpoint"] == 11]
    moved = 0
    for race, group in t11.groupby("race_id"):
        np.testing.assert_allclose(
            np.sort(group["p"].to_numpy(float)),
            np.sort(group["p_s"].to_numpy(float)),
            err_msg=f"{race}: the shuffle is not within the race",
        )
        moved += int(not np.allclose(group["p"].to_numpy(float), group["p_s"].to_numpy(float)))
    assert moved >= 0.9 * len(races), f"only {moved} of {len(races)} races shuffled"

    def t11_p(table: pd.DataFrame) -> pd.Series:
        at = table.loc[table["checkpoint"] == 11]
        return at.set_index(["race_id", "horse_id"])["p"].sort_index()

    np.testing.assert_array_equal(t11_p(out).to_numpy(), t11_p(again).to_numpy())
    differ = (t11_p(out) - t11_p(other)).abs().groupby(level=0).max()
    assert (differ > 1e-12).sum() >= 0.5 * len(races), "the seed does not change the shuffle"

    bets = module.watch_confirm_bets(out, k_w=1.1, c=0.0)
    assert keys(bets) == W.own_watch_confirm(out, k_w=1.1, c=0.0, still_flagged=False)
    assert keys(bets) != W.own_watch_confirm(rows, k_w=1.1, c=0.0, still_flagged=False)


# --------------------------------------------------------------------------- why T-6 is not better

WHY_T6 = {
    1.10: {
        "falling_share_t11_flags": 2 / 5,
        "falling_share_t6_flags": 1 / 4,
        "falling_share_all": 4 / 8,
        "t6_flags_rising": 3,
        "t6_flags_falling": 1,
    },
    1.14: {
        "falling_share_t11_flags": 1 / 2,
        "falling_share_t6_flags": 0.0,
        "falling_share_all": 4 / 8,
        "t6_flags_rising": 1,
        "t6_flags_falling": 0,
    },
}


def test_the_why_t6_table_splits_flags_by_the_move(world_plain):
    """The descriptive table behind 'why T-6 is not better': the share of the T-11 flags, of the
    T-6 flags and of every runner whose projected share fell, the T-6 flags split by the sign of
    the move, and the correlation of the T-11 and T-6 ratios (hand-built races, then the world)."""
    module = wc()
    hand = W.hand_built()
    paired = W.paired_boards(hand)
    corr = float(np.corrcoef(paired["ratio_11"], paired["ratio_6"])[0, 1])
    for k, figures in WHY_T6.items():
        table = module.why_t6(hand, k=k)
        for name, value in figures.items():
            assert table[name] == pytest.approx(value), (k, name)
        assert table["ratio_corr"] == pytest.approx(corr, rel=1e-9), k

    races = sorted(set(world_plain.frame["race_id"].astype(str)))[:400]
    rows = W.rows_with_p(world_plain, S.BOARD, races=races)
    both = W.paired_boards(rows)
    world = module.why_t6(rows, k=1.2)
    t11, t6 = both["ratio_11"] >= 1.2, both["ratio_6"] >= 1.2
    falling = both["m"] < 0
    assert world["falling_share_t11_flags"] == pytest.approx(falling[t11].mean())
    assert world["falling_share_t6_flags"] == pytest.approx(falling[t6].mean())
    assert world["falling_share_all"] == pytest.approx(falling.mean())
    assert world["t6_flags_rising"] == int((t6 & (both["m"] > 0)).sum())
    assert world["t6_flags_falling"] == int((t6 & falling).sum())
    corr = float(np.corrcoef(both["ratio_11"], both["ratio_6"])[0, 1])
    assert world["ratio_corr"] == pytest.approx(corr, rel=1e-9)


# --------------------------------------------------------------------------- records and rows


def test_every_rule_comparator_and_placebo_is_a_leaderboard_row(run_root, world_late):
    """Every rule (fixed k, both walk-forward objectives, rank, watch and confirm), comparator
    (crowd move, T-6 flags alone) and the placebo is a licensed record and a leaderboard row
    '<family>/<variant>' of its kind; a variant with bets is a Win row in bets labelled with its
    decision time: T-11 or T-6 for the rules read at one checkpoint, T-6 for the confirmation and
    its comparators. A report is written privately."""
    run = shared_run(run_root, world_late)
    records = family_records(run.registry)
    assert records, "nothing recorded"
    assert len({r.variant for r in records}) == len(records), "a variant recorded twice"
    by_name = {rule: by_rule(run.registry, rule) for rule in RULE_KINDS}
    for rule, recs in by_name.items():
        assert recs, f"no {rule} record"
    for rule in BOTH_CHECKPOINTS:
        assert {int(r.params["checkpoint"]) for r in by_name[rule]} == {11, 6}, rule
    rows = family_rows(run.registry)
    for rule, recs in by_name.items():
        measured = 0
        for r in recs:
            cp = int(r.params["checkpoint"])
            if rule in T6_RULES:
                assert cp == 6, f"{r.variant}: decided at T-6"
            assert is_licensed_record(r), r.variant
            row = rows.get(option(r))
            assert row is not None, f"{r.variant} is not a leaderboard row"
            assert row.kind == RULE_KINDS[rule], r.variant
            assert row.licensed, r.variant
            if row.return_per_100 is not None:
                measured += 1
                assert row.selection == f"predicted_final@T-{cp}", r.variant
                assert row.pool == "WIN" and row.n_unit == "bets", r.variant
        assert measured, f"premise: some {rule} variant bets in the synthetic run"

    report = Path(run.result.report)
    assert report.is_file()
    assert report.resolve().is_relative_to((run.data_dir / "reports").resolve())


def test_exploratory_reads_count_in_the_variant_count(run_root, world_late):
    """Honest search accounting: the frozen spec names the v2 stack and lists the exploratory
    read's variants (at least ridge 1, 10 and 100 x T-11 and T-6 x k 1.00 to 1.30 by 0.01), and
    every leaderboard row of the family counts the rule variants run plus those reads."""
    module = wc()
    default = module.family_spec(module.watch_spec())
    reads = default["exploratory_reads"]
    assert isinstance(reads, list) and reads, "no exploratory read on the spec"
    counts = []
    for read in reads:
        assert isinstance(read, dict), read
        n = read["variants"]
        assert isinstance(n, int) and not isinstance(n, bool) and n >= 1, read
        counts.append(n)
    explored = sum(counts)
    assert explored >= 3 * 2 * 31, f"{explored} variants: the read covered 3 x 2 x 31 at least"
    assert W.STACK_FAMILY in json.dumps(default)

    run = shared_run(run_root, world_late)
    frozen = run.registry.frozen_spec(W.FAMILY)
    assert frozen is not None, f"{W.FAMILY} is not frozen"
    assert frozen["exploratory_reads"] == reads == module.family_spec(run.spec)["exploratory_reads"]

    ran = len(
        {r.variant for r in family_records(run.registry) if r.params.get("rule") in RULE_KINDS}
    )
    rows = family_rows(run.registry)
    assert ran and rows
    for row in rows.values():
        assert row.variants_searched >= ran + explored, (
            f"{row.option_id}: {row.variants_searched} searched, not {ran} run + {explored} read"
        )


# --------------------------------------------------------------------------- pre-registration, D14


REFUSALS = ("never frozen", "frozen with another spec", "no member file read before the check")


@pytest.mark.parametrize("case", REFUSALS)
def test_run_refuses_before_the_family_is_frozen(case, tmp_path, world_plain):
    """Pre-registration: `run` refuses with FamilyNotFrozen unless the family is frozen with
    exactly this spec, before it opens a member file, with no record appended and no file written
    (no grid member, ledger or report)."""
    module = wc()
    files = S.write_members(world_plain.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        registry.freeze_family(W.FAMILY, module.family_spec(small_spec(k_grid=(1.0, 1.2))))
    if case == "no member file read before the check":
        files = [tmp_path / "absent" / f"{S.BOARD}-t11.parquet"]
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                files,
                frame=world_plain.frame,
                spec=small_spec(),
                registry=registry,
                out_dir=data_dir / "reports",
            )
    assert registry.records() == [], "a refused run appended a record"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def test_holdout_days_are_dropped(run_root, world_late):
    """D14: the frame holds two days Japan's holdout marks (and three development days around
    them, from the holdout's start on); the run reads the development days and drops the holdout
    days, so no grid member, ledger row or report names a holdout race, and the holdout is never
    opened (LockedHoldout.open raises in the run)."""
    for day in W.LATE_HOLDOUT:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in W.LATE_DEV:
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    run = shared_run(run_root, world_late)
    days = W.race_dates(run.world.frame)
    held = {r for r, d in days.items() if d in W.LATE_HOLDOUT}
    late = {r for r, d in days.items() if d in W.LATE_DEV}
    assert held and late, "premise: the frame holds holdout and late development races"

    exported: set[str] = set()
    folder = members_dir(run.data_dir)
    files = sorted(folder.rglob("*.parquet")) if folder.exists() else []
    assert files, "the run wrote no grid member"
    for path in files:
        exported |= set(pd.read_parquet(path, columns=["race_id"])["race_id"].astype(str))
    assert not exported & held, "a grid member holds a holdout race"
    assert exported & late, "premise: the late development races are read"

    ledger = pd.read_parquet(run.result.ledger)
    assert not set(ledger["race_id"].astype(str)) & held, "the ledger bets a holdout race"
    report = Path(run.result.report).read_text(encoding="utf-8")
    assert not [r for r in held if r in report], "the report names a holdout race"


# --------------------------------------------------------------------------- the bet ledger


def test_the_bet_ledger_totals_equal_the_recorded_returns(run_root, world_late, tmp_path):
    """The ledger (#1023's columns) holds every bet of every variant, privately at
    reports/ledgers/<family>-<spec_hash[:12]>.parquet: per leaderboard row, its bets are the row's
    n and their paid over stake is its return per 100 yen; a fixed-k variant's bets are the test's
    own; the placebo's bets alone are marked. Its writer refuses a path inside the repository."""
    module = wc()
    assert tuple(module.LEDGER_COLUMNS) == W.LEDGER
    run = shared_run(run_root, world_late)
    spec_hash = run.registry.frozen_spec_hash(W.FAMILY)
    assert spec_hash
    expected = run.data_dir / "reports" / "ledgers" / f"{W.FAMILY}-{spec_hash[:12]}.parquet"
    assert Path(run.result.ledger).resolve() == expected.resolve()
    ledger = pd.read_parquet(expected)
    assert list(ledger.columns) == list(W.LEDGER)
    assert len(ledger) and (ledger["family_id"].astype(str) == W.FAMILY).all()

    rows = family_rows(run.registry)
    options = ledger["option_id"].astype(str)
    assert set(options) <= set(rows), "a ledger bet under an option with no leaderboard row"
    checked = 0
    for r in family_records(run.registry):
        rule = r.params.get("rule")
        if rule not in RULE_KINDS:
            continue
        row = rows[option(r)]
        sub = ledger.loc[(options == option(r)).to_numpy()]
        if row.return_per_100 is None:
            assert sub.empty, f"{r.variant}: bets in the ledger, none on the row"
            continue
        checked += 1
        assert len(sub) == row.n, r.variant
        stake = sub["stake"].to_numpy(dtype=float)
        paid = sub["paid"].to_numpy(dtype=float)
        assert (stake == 100.0).all(), r.variant
        assert 100.0 * paid.sum() / stake.sum() == pytest.approx(row.return_per_100, rel=1e-9)
        assert (sub["pool"].astype(str) == "WIN").all(), r.variant
        assert (sub["checkpoint"].astype(int) == int(r.params["checkpoint"])).all(), r.variant
        assert (sub["placebo"].astype(bool) == (rule == "placebo")).all(), r.variant
        if rule == "fixed_k":
            cp, k = int(r.params["checkpoint"]), float(r.params["k"])
            scored = grid_rows(run.data_dir, run.world.frame, str(r.params["member"]), cp)
            mine = scored.loc[W.ratio(scored) >= k]
            assert set(
                zip(sub["race_id"].astype(str), sub["combination"].astype(str), strict=True)
            ) == keys(mine), r.variant
    assert checked >= len(RULE_KINDS), "premise: every rule bets somewhere"

    target = REPO_ROOT / "reports-must-not-exist" / "ledger.parquet"
    try:
        with pytest.raises(LicensedOutputInRepo):
            module.write_ledger(ledger.head(3), target)
        assert not target.exists()
    finally:
        if target.parent.exists():
            shutil.rmtree(target.parent)
    elsewhere = module.write_ledger(ledger.head(3), tmp_path / "ledgers" / "copy.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(elsewhere), ledger.head(3).reset_index(drop=True))


# --------------------------------------------------------------------------- #1065: flat only
#
# Contract pinned below (ticket #1065; owner 2026-12-01, "get jumps out of the ensemble"):
# #1045's family stays as frozen (``family_spec(watch_spec())`` byte for byte, the hash the
# japan registry holds), and ``horsetrack japan watch-confirm freeze`` and ``run`` are flat only
# by default: they freeze and run ``japan-watch-confirm-v1-flat`` (its frozen spec
# ``"flat_only": true``) on ``ensemble._real_inputs(v2=True)``'s frame, which carries the card's
# surface (the store's ``races`` table, as in test_ensemble.py). No jump race enters a grid
# member, a scored variant or the bet ledger; a record of the run carries the number excluded
# under a key naming jumps (the jump races, or their rows); #1045's family gets no record.

FLAT_FAMILY = f"{W.FAMILY}-flat"
GOLDEN_1045_HASH = "9c63938def5efee299755cb78c54820b3a514e060acc748e0c916c11cdad42eb"


def test_watch_confirm_scores_flat_races_only(tmp_path):
    from typer.testing import CliRunner

    from horsetrack.core.eval.registry import default_registry
    from horsetrack.countries.japan.research import market_form_run

    module = wc()
    # #1045's frozen body, less the research cap a family frozen now records (#1162)
    assert legacy_hash(module.family_spec(module.watch_spec())) == GOLDEN_1045_HASH

    world = W.make_world(seed=1065, late=False)
    data_dir = tmp_path / "data"
    surfaces = S.write_card(data_dir, world.frame)
    S.write_members(world.members, members_dir(data_dir))
    jumps = {r for r, s in surfaces.items() if s == "jump"}
    flats = {r for r, s in surfaces.items() if s != "jump"}
    assert len(jumps) >= 40 and len(flats) > 3 * len(jumps), "premise: mostly flat, many jumps"
    excluded = S.jump_counts(world.frame, surfaces)
    frame = world.frame.copy()  # #811's cached frame: no surface

    def load_frame(*, end, rebuild=False):
        return frame.copy(), {}

    runner = CliRunner()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        mp.setattr(market_form_run, "load_frame", load_frame)
        for args in (["freeze"], ["run"]):
            out = runner.invoke(module.watch_confirm_app, args)
            assert out.exit_code == 0, f"{args}: {out.output}\n{out.exception!r}"
        registry = default_registry("japan")

    frozen = registry.frozen_spec(FLAT_FAMILY)
    assert frozen is not None, f"{FLAT_FAMILY} is not frozen by the default freeze"
    assert frozen.get("flat_only") is True
    assert KEY in frozen and frozen[KEY] is None, "#1162: the default freeze, no research cap"
    assert registry.frozen_spec_hash(W.FAMILY) is None, "the flat run froze #1045's family"
    assert not [r for r in registry.records() if r.family_id == W.FAMILY]
    records = [r for r in registry.records() if r.family_id == FLAT_FAMILY]
    assert any(r.params.get("rule") == "fixed_k" for r in records), "no variant recorded"
    for r in records:
        assert "day_cap" in r.params and r.params["day_cap"] is None, r.variant
    assert S.recorded_jump_counts(records) & excluded, (
        f"no record carries the jump races excluded ({sorted(excluded)})"
    )

    grid = [p for p in members_dir(data_dir).glob("*.parquet") if p.name.startswith(W.STACK)]
    assert grid, "the run wrote no grid member"
    exported: set[str] = set()
    for path in grid:
        exported |= set(pd.read_parquet(path, columns=["race_id"])["race_id"].astype(str))
    assert not exported & jumps, f"{len(exported & jumps)} jump races in the grid members"
    assert exported & flats, "premise: the grid members score flat races"

    ledgers = sorted((data_dir / "reports" / "ledgers").glob("*.parquet"))
    assert ledgers, "the run wrote no bet ledger"
    bets = pd.concat([pd.read_parquet(p) for p in ledgers], ignore_index=True)
    assert set(bets["family_id"].astype(str)) == {FLAT_FAMILY}
    bet_races = set(bets["race_id"].astype(str))
    assert not bet_races & jumps, f"{len(bet_races & jumps)} jump races bet in the ledger"
    assert bet_races & flats, "premise: the ledger bets flat races"


# --------------------------------------------------------------------------- #1064: the placebo
#
# Ticket #1064 (epic #1022) repairs #1045's placebo. `shuffled_p` permutes only the T-11 p, so the
# v1 placebo's "still" variants select on the real model's T-6 ratio: their estimand is "a
# randomised T-11 watch, then the real T-6 selection", not a null. Contract pinned here, in
# ``horsetrack.countries.japan.research.watch_confirm``:
#
# - ``PLACEBO_FAMILY == "japan-watch-confirm-placebo-v1"``.
# - ``placebo_full(rows, *, seed) -> DataFrame``: ``rows`` the rules' input (T-11 and T-6 rows with
#   p and ln_q_proj, other columns allowed). Per race one permutation of its runners (numpy
#   default_rng(seed), the races and runners taken in sorted order, so the result depends on the
#   rows' values and never on their order) moves the model's residual against the market,
#   ln(p / q_proj), across the runners; the same permutation at T-11 and at T-6; each
#   checkpoint's new p is exp(ln_q_proj + the permuted residual), renormalised to sum to 1 per
#   race x checkpoint. Every key, row and other column is unchanged.
# - ``placebo_family_spec(spec) -> dict``: the plain-JSON spec of ``PLACEBO_FAMILY`` for a #1045
#   ``WatchConfirmSpec`` (the same stack, points and grids); it names the stack family, and its
#   ``["variants"]["run"]`` is #1045's watch-and-confirm variant count, points x (watch_k + the
#   walk-forward k_w) x the confirmations (each m > c, still, each still & m > c).
# - ``freeze_placebo(registry, spec) -> str``: freezes ``placebo_family_spec(spec)`` on
#   ``PLACEBO_FAMILY``; returns the spec hash.
# - ``run_placebo(member_files, *, frame, spec, registry, out_dir)``: refuses with
#   ``FamilyNotFrozen``, before it reads a member file and with nothing recorded or written,
#   unless ``PLACEBO_FAMILY`` is frozen with exactly ``placebo_family_spec(spec)``; drops the
#   holdout days; on each grid point's out-of-fold p (the stack export of #1045's grid) applies
#   ``placebo_full(<the point's T-11 and T-6 rows>, seed=spec.seed)`` and then every #1045
#   watch-and-confirm variant (k_w each of watch_k or the walk-forward k picked on the placebo's
#   T-11 rows) to the placebo's rows only; appends one licensed record per variant to
#   ``PLACEBO_FAMILY`` with params "rule" "placebo_full", "checkpoint" 6, "ridge", "quadratic",
#   "k_w" (a float, or "walk_forward"), "c" (a float or None) and "still_flagged", as #1045's
#   watch_confirm records carry them. ``RULE_KINDS["placebo_full"] == "comparator"``: each record
#   is a comparator Win row '<PLACEBO_FAMILY>/<variant>' at ``predicted_final@T-6``.
# - The v1 placebo rows are relabelled, never deleted: every ``japan-watch-confirm-v1`` placebo
#   record with ``still_flagged`` (records already in the registry, with their old description,
#   included) gives its leaderboard row with a rule text naming the estimand "randomised T-11
#   watch, then the real T-6 selection", its figures unchanged.

PLACEBO = "japan-watch-confirm-placebo-v1"
ESTIMAND = "randomised t-11 watch, then the real t-6 selection"


def _placebo_rows(world: S.World, n_races: int) -> pd.DataFrame:
    """The board member's rows at T-11 and T-6 on the first races, the T-6 rows in reverse order
    and the T-11 rows shuffled, so a positional permutation would not line up."""
    races = sorted(set(world.frame["race_id"].astype(str)))[:n_races]
    rows = W.rows_with_p(world, S.BOARD, races=races)
    t11 = rows.loc[rows["checkpoint"] == 11].sample(frac=1.0, random_state=3)
    t6 = rows.loc[rows["checkpoint"] == 6].iloc[::-1]
    return pd.concat([t6, t11], ignore_index=True)


def _centred_residuals(rows: pd.DataFrame, checkpoint: int) -> dict[str, dict[str, float]]:
    """Per race, each runner's ln(p / q_proj) at `checkpoint` less the race's mean of it (a
    renormalisation shifts every runner by the same constant, so the centred values survive it)."""
    at = rows.loc[rows["checkpoint"].to_numpy() == checkpoint]
    res = np.log(at["p"].to_numpy(dtype=float)) - at["ln_q_proj"].to_numpy(dtype=float)
    table = pd.DataFrame(
        {"race_id": at["race_id"].astype(str), "horse_id": at["horse_id"].astype(str), "r": res}
    )
    table["r"] = table["r"] - table.groupby("race_id")["r"].transform("mean")
    out: dict[str, dict[str, float]] = {}
    for race, group in table.groupby("race_id"):
        out[str(race)] = dict(zip(group["horse_id"], group["r"].astype(float), strict=True))
    return out


def _recover(orig: dict[str, float], new: dict[str, float], where: str) -> dict[str, str]:
    """The permutation h -> j with new[h] == orig[j] (centred residuals of one race)."""
    horses = sorted(orig)
    values = np.array([orig[h] for h in horses])
    gaps = np.diff(np.sort(values))
    assert set(new) == set(orig), f"{where}: the runners changed"
    assert gaps.min() > 1e-7, f"premise, {where}: the residuals are distinct"
    perm = {}
    for h, v in new.items():
        j = int(np.argmin(np.abs(values - v)))
        assert abs(values[j] - v) < 1e-9, (
            f"{where}: {h}'s new residual {v} is none of the race's residuals"
        )
        perm[h] = horses[j]
    assert sorted(perm.values()) == horses, f"{where}: not a permutation"
    return perm


def _keyed_p(rows: pd.DataFrame) -> pd.Series:
    table = rows.assign(race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str))
    return table.set_index(["race_id", "horse_id", "checkpoint"])["p"].astype(float).sort_index()


def test_full_placebo_permutes_residuals_identically_at_both_checkpoints(world_plain):
    """`placebo_full` moves the model's residual ln(p / q_proj) across each race's runners with one
    permutation applied at T-11 and at T-6 alike (recovered at each checkpoint independently, they
    are the same map), so each race keeps its residuals as a multiset at each checkpoint and its
    market structure (ln_q_proj untouched); p sums to 1 per race x checkpoint; every key and other
    column is unchanged; the result is seeded, depends on the seed and never on the rows' order."""
    module = wc()
    rows = _placebo_rows(world_plain, 300)
    sums = rows.groupby(["race_id", "checkpoint"])["p"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(sums, 1.0, atol=1e-9, err_msg="premise: p a distribution")
    out = module.placebo_full(rows, seed=1064)

    key = ["race_id", "horse_id", "checkpoint"]
    assert len(out) == len(rows)
    both = rows.merge(out, on=key, suffixes=("", "_f"), validate="one_to_one")
    assert len(both) == len(rows), "the placebo changed the keys"
    for column in ("ln_q_proj", "won", "win_dividend", "meeting_id", "race_date", "ln_q_final"):
        if column in rows.columns:
            np.testing.assert_array_equal(
                both[column].to_numpy(), both[f"{column}_f"].to_numpy(), err_msg=column
            )
    p = out["p"].to_numpy(dtype=float)
    assert np.all(np.isfinite(p) & (p > 0) & (p < 1))
    renorm = out.groupby(["race_id", "checkpoint"])["p"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(renorm, 1.0, atol=1e-9, err_msg="not renormalised per race")

    before = {cp: _centred_residuals(rows, cp) for cp in (11, 6)}
    after = {cp: _centred_residuals(out, cp) for cp in (11, 6)}
    moved = 0
    for race in before[11]:
        perms = {
            cp: _recover(before[cp][race], after[cp][race], f"{race} T-{cp}") for cp in (11, 6)
        }
        assert perms[11] == perms[6], f"{race}: T-11 and T-6 permuted differently"
        moved += int(any(h != j for h, j in perms[11].items()))
    assert moved >= 0.9 * len(before[11]), f"only {moved} of {len(before[11])} races permuted"

    # seeded, seed-dependent and free of the rows' order
    again = module.placebo_full(rows.iloc[::-1].reset_index(drop=True), seed=1064)
    np.testing.assert_allclose(_keyed_p(again).to_numpy(), _keyed_p(out).to_numpy(), atol=1e-12)
    other = module.placebo_full(rows, seed=1065)
    differ = (_keyed_p(other) - _keyed_p(out)).abs().groupby(level=0).max()
    assert (differ > 1e-9).sum() >= 0.5 * len(before[11]), "the seed does not change the placebo"


def test_full_placebo_never_reads_the_real_t6_ratio(world_plain):
    """The repaired placebo's T-6 flag is another runner's: per race, each runner's placebo T-6
    ratio is the real T-6 ratio of the runner its T-11 residual came from (the same permutation,
    up to the race's renormalising constant), never its own unless the permutation fixes it. So
    across the watch thresholds the placebo's still-flagged bets (placebo T-11 watch, placebo T-6
    flag) are not the bets a placebo reading the unperturbed T-6 ratio would make (v1's bug)."""
    module = wc()
    rows = _placebo_rows(world_plain, 300)
    out = module.placebo_full(rows, seed=1064)
    real, fake = W.paired_boards(rows), W.paired_boards(out)
    on = ["race_id", "horse_id"]
    both = fake.merge(real[[*on, "ratio_6"]], on=on, suffixes=("", "_real"), validate="one_to_one")
    assert len(both) == len(real) == len(fake)

    orig_11 = _centred_residuals(rows, 11)
    perms = {
        race: _recover(orig_11[race], new, f"{race} T-11")
        for race, new in _centred_residuals(out, 11).items()
    }
    real_6 = dict(zip(real["horse_id"].astype(str), real["ratio_6"].astype(float), strict=True))
    own_kept, checked = 0, 0
    for race, group in both.groupby("race_id"):
        perm = perms[str(race)]
        horses = group["horse_id"].astype(str).tolist()
        fake_6 = group["ratio_6"].to_numpy(dtype=float)
        source = np.array([real_6[perm[h]] for h in horses])
        scale = fake_6 / source
        np.testing.assert_allclose(
            scale, scale[0], rtol=1e-9, err_msg=f"{race}: T-6 flag not the permuted runner's"
        )
        if any(perm[h] != h for h in horses):
            checked += 1
            own = fake_6 / group["ratio_6_real"].to_numpy(dtype=float)
            own_kept += int(np.allclose(own, own[0], rtol=1e-6))
    assert checked >= 0.9 * len(perms), "premise: the races are permuted"
    assert own_kept == 0, f"{own_kept} permuted races kept their own T-6 ratio"

    compared = 0
    for k in (1.0, 1.1, 1.25, 1.5, 2.0):
        for c in (None, 0.0):
            placebo = W.own_watch_confirm(out, k_w=k, c=c, still_flagged=True)
            got = keys(module.watch_confirm_bets(out, k_w=k, c=c, still_flagged=True))
            assert got == placebo, f"k_w {k}, c {c}"
            leak = both["ratio_11"].to_numpy() >= k
            leak &= both["ratio_6_real"].to_numpy() >= k
            if c is not None:
                leak &= both["m"].to_numpy() > c
            leaky = set(zip(both.loc[leak, "race_id"], both.loc[leak, "horse_id"], strict=True))
            if placebo or leaky:
                compared += 1
                assert placebo != leaky, f"k_w {k}, c {c}: the placebo reads the real T-6 flag"
    assert compared >= 6, "premise: the thresholds flag runners"


# --------------------------------------------------------------------------- #1064: the v1 relabel


def _v1_record(variant: str, rule: str, *, still: bool, c: float | None, value: float) -> RunRecord:
    """A v1 record as #1045's run wrote it (the shape already in the registry, old description)."""
    prefix = "placebo: p shuffled within race at T-11; " if rule == "placebo" else ""
    confirm = " and ".join(
        [*(["still at T-6 ratio >= k_w"] if still else []), *([f"rose by > {c:g}"] if c else [])]
    )
    params = {
        "rule": rule,
        "checkpoint": 6,
        "kind": RULE_KINDS[rule],
        "selection": "predicted_final@T-6",
        "pool": "WIN",
        "stake_yen": 100,
        "ci_level": 0.95,
        "stack": W.STACK,
        "exploratory_variants": 400,
        "spec_hash": "0" * 64,
        "ridge": 1.0,
        "quadratic": False,
        "members": [f"{W.STACK}_r1q0-t11", f"{W.STACK}_r1q0-t6"],
        "k_w": 1.04,
        "c": c,
        "still_flagged": still,
        "description": f"{prefix}watch {W.STACK}_r1q0-t11 p / q_proj >= 1.04 at T-11; at T-6 "
        f"Win ¥100 on the watched runners {confirm or 'watched'}",
        "pairing": {
            "against": "watch-only, k_w 1.04",
            "rule": f"{prefix}the confirmation less watch-only (k_w 1.04) on the races the "
            "watch bet, per ¥100",
        },
    }
    metrics = (
        FoldMetric("walk_forward", "n_bets", 40.0, None, None, 40),
        FoldMetric("walk_forward", "return_per_100", value, value - 20.0, value + 20.0, 40),
        FoldMetric("walk_forward", "n_meetings", 12.0, None, None, 40),
        FoldMetric("walk_forward", "gain_per_100", 3.5, -10.0, 15.0, 30),
    )
    return RunRecord(
        hypothesis_id="P1045",
        family_id=W.FAMILY,
        variant=variant,
        ticket=1045,
        git_sha="abc1234",
        data_builds={},
        sources=("jravan",),
        fold_scheme="walk_forward:d9-eligible",
        components={"harness": "research/watch_confirm.py"},
        params=params,
        metrics=metrics,
        status="scored",
    )


V1_RECORDS = {
    # variant -> (rule, still, c, return per 100)
    "placebo@T-6|r1q0|kw1.04|still": ("placebo", True, None, 91.5),
    "placebo@T-6|r1q0|kw1.04|still&m>0": ("placebo", True, 0.0, 104.25),
    "placebo@T-6|r1q0|kw1.04|still&m>0.02": ("placebo", True, 0.02, 77.0),
    "placebo@T-6|r1q0|kw1.04|m>0": ("placebo", False, 0.0, 83.0),
    "watch_confirm@T-6|r1q0|kw1.04|still": ("watch_confirm", True, None, 96.0),
    "watch_confirm@T-6|r1q0|kw1.04|still&m>0": ("watch_confirm", True, 0.0, 99.5),
}


def test_v1_placebo_rows_are_relabelled_not_deleted(tmp_path, run_root, world_late):
    """The v1 placebo's still-flagged rows stay on the leaderboard, their figures unchanged, with
    their estimand relabelled 'randomised T-11 watch, then the real T-6 selection': both for the
    records already in the registry (their old description) and for a v1 run's. The real model's
    rows are not relabelled, and reading the rows writes nothing to the registry."""
    registry = new_registry(tmp_path)
    for variant, (rule, still, c, value) in V1_RECORDS.items():
        registry.append(_v1_record(variant, rule, still=still, c=c, value=value))
    before = registry.records()
    rows = family_rows(registry)
    assert registry.records() == before, "reading the leaderboard changed the registry"
    for variant, (rule, still, _, value) in V1_RECORDS.items():
        option_id = f"{W.FAMILY}/{variant}"
        row = rows.get(option_id)
        assert row is not None, f"{variant}: the row was deleted"
        assert row.return_per_100 == pytest.approx(value), f"{variant}: the figure changed"
        assert row.n == 40 and row.kind == RULE_KINDS[rule], variant
        assert f"{option_id}/vs-watch-only" in rows, f"{variant}: its pairing row was deleted"
        named = ESTIMAND in row.rule.casefold()
        if rule == "placebo" and still:
            assert named, f"{variant}: not relabelled ({row.rule!r})"
        if rule == "watch_confirm":
            assert not named, f"{variant}: the real model's row relabelled"

    run = shared_run(run_root, world_late)
    run_rows = family_rows(run.registry)
    stills = [r for r in by_rule(run.registry, "placebo") if r.params.get("still_flagged")]
    assert stills, "premise: the v1 run has still-flagged placebo variants"
    for r in stills:
        row = run_rows.get(option(r))
        assert row is not None, f"{r.variant}: the row was deleted"
        assert ESTIMAND in row.rule.casefold(), f"{r.variant}: not relabelled ({row.rule!r})"
    for r in by_rule(run.registry, "watch_confirm"):
        assert ESTIMAND not in run_rows[option(r)].rule.casefold(), r.variant


# --------------------------------------------------------------------------- #1064: the new family


def _variant_key(params: dict) -> tuple:
    k_w = params["k_w"]
    k_w = "walk_forward" if k_w == "walk_forward" else round(float(k_w), 9)
    c = params["c"]
    return (
        round(float(params["ridge"]), 9),
        bool(params["quadratic"]),
        k_w,
        None if c is None else round(float(c), 9),
        bool(params["still_flagged"]),
    )


def placebo_records(registry: Registry) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id == PLACEBO]


def test_placebo_family_spec_is_its_own_and_counts_1045s_variants(tmp_path):
    """`japan-watch-confirm-placebo-v1` is a family of its own: its spec names the v2 stack, is
    not #1045's, counts #1045's watch-and-confirm variants (points x watch thresholds and the
    walk-forward k_w x the confirmations, worked out here from the grids), and `freeze_placebo`
    freezes exactly it on that family, leaving #1045's untouched."""
    module = wc()
    assert module.PLACEBO_FAMILY == PLACEBO
    assert module.RULE_KINDS["placebo_full"] == "comparator"
    cases = (
        (module.watch_spec(), 6 * (4 + 1) * (3 + 1 + 3)),
        (small_spec(), len(POINTS) * (2 + 1) * (2 + 1 + 2)),
        (small_spec(watch_k=(1.05,), move_c=(0.0, 0.02, 0.05, 0.1)), 2 * (1 + 1) * (4 + 1 + 4)),
    )
    hashes = set()
    for spec, want in cases:
        assert len(spec.points) * (len(spec.watch_k) + 1) * (2 * len(spec.move_c) + 1) == want
        body = module.placebo_family_spec(spec)
        assert body["family_id"] == PLACEBO
        assert body["variants"]["run"] == want, (spec.watch_k, spec.move_c)
        assert W.STACK_FAMILY in json.dumps(body)
        assert body != module.family_spec(spec)
        hashes.add(json.dumps(body, sort_keys=True))
    assert len(hashes) == len(cases), "the spec does not follow the grids"

    registry = new_registry(tmp_path)
    spec = small_spec()
    held = module.freeze_placebo(registry, spec)
    assert held == registry.frozen_spec_hash(PLACEBO)
    assert registry.frozen_spec(PLACEBO) == module.placebo_family_spec(spec)
    assert registry.frozen_spec_hash(W.FAMILY) is None, "freezing the placebo froze #1045's"


PLACEBO_REFUSALS = (
    "never frozen",
    "only #1045's family frozen",
    "frozen with another spec",
    "no member file read before the check",
)


@pytest.mark.parametrize("case", PLACEBO_REFUSALS)
def test_placebo_run_refuses_before_its_family_is_frozen(case, tmp_path, world_plain):
    """Pre-registration: `run_placebo` refuses with FamilyNotFrozen unless the placebo family is
    frozen with exactly this spec (#1045's freeze does not count), before it opens a member file,
    with no record appended and no file written."""
    module = wc()
    files = S.write_members(world_plain.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    if case == "only #1045's family frozen":
        module.freeze(registry, small_spec())
    if case == "frozen with another spec":
        registry.freeze_family(PLACEBO, module.placebo_family_spec(small_spec(k_grid=(1.0, 1.2))))
    if case == "no member file read before the check":
        files = [tmp_path / "absent" / f"{S.BOARD}-t11.parquet"]
    before = registry.records()
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run_placebo(
                files,
                frame=world_plain.frame,
                spec=small_spec(),
                registry=registry,
                out_dir=data_dir / "reports",
            )
    assert registry.records() == before, "a refused run appended a record"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


_PLACEBO_RUNS: dict[Path, Run] = {}


def shared_placebo_run(root: Path, world: S.World) -> Run:
    """The placebo family frozen and run on the same stack export as the shared #1045 run (its
    data directory and registry), once per module."""
    if root in _PLACEBO_RUNS:
        return _PLACEBO_RUNS[root]
    base = shared_run(root, world)
    files = S.write_members(world.members, base.data_dir.parent / "placebo-inputs")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base.data_dir))
        _forbid_holdout(mp)
        module = wc()
        module.freeze_placebo(base.registry, base.spec)
        result = module.run_placebo(
            files,
            frame=world.frame,
            spec=base.spec,
            registry=base.registry,
            out_dir=base.data_dir / "reports",
        )
    _PLACEBO_RUNS[root] = Run(world, base.data_dir, base.registry, base.spec, result)
    return _PLACEBO_RUNS[root]


def test_placebo_family_records_every_watch_confirm_variant_on_the_full_placebo(
    run_root, world_late
):
    """The new family's run, after its freeze: one scored, licensed record per #1045
    watch-and-confirm variant (the same points, k_w, c and still flag, nothing else), each a
    comparator Win row decided at T-6. Each fixed-k_w variant's bets and return are the test's own
    selection on `placebo_full` of that point's T-11 and T-6 rows (seed the spec's) — the placebo
    T-11 watch and the placebo T-6 flag — and not the selection that reads the real T-6 ratio."""
    module = wc()
    run = shared_placebo_run(run_root, world_late)
    records = placebo_records(run.registry)
    assert records, "the placebo family recorded nothing"
    assert len({r.variant for r in records}) == len(records), "a variant recorded twice"
    assert {r.params.get("rule") for r in records} == {"placebo_full"}
    real = by_rule(run.registry, "watch_confirm")
    # Counter, not sorted: c mixes None and floats and k_w mixes a string and floats.
    want = Counter(_variant_key(r.params) for r in real)
    got = Counter(_variant_key(r.params) for r in records)
    assert got == want, "not one placebo variant per #1045 watch-and-confirm variant"
    assert len(records) == module.placebo_family_spec(run.spec)["variants"]["run"]
    assert {k[2] for k in got} >= {"walk_forward", 1.05, 1.1}

    rows = {row.option_id: row for row in legacy_rows(run.registry) if row.family_id == PLACEBO}
    members = {_variant_key(r.params)[:2]: r.params["members"] for r in real}
    boards: dict[tuple, tuple[pd.DataFrame, pd.DataFrame]] = {}
    compared, differs, measured = 0, 0, 0
    for r in records:
        assert r.status == "scored", f"{r.variant}: {r.notes}"
        assert is_licensed_record(r), r.variant
        assert int(r.params["checkpoint"]) == 6, r.variant
        row = rows.get(option(r))
        assert row is not None, f"{r.variant} is not a leaderboard row"
        assert row.kind == "comparator" and row.licensed, r.variant
        if row.return_per_100 is not None:
            measured += 1
            assert row.selection == "predicted_final@T-6", r.variant
            assert row.pool == "WIN" and row.n_unit == "bets", r.variant
        ridge, quadratic, k_w, c, still = _variant_key(r.params)
        if k_w == "walk_forward":
            continue
        point = (ridge, quadratic)
        if point not in boards:
            t11, t6 = members[point]
            frame = run.world.frame
            rows_pt = pd.concat(
                [grid_rows(run.data_dir, frame, t11, 11), grid_rows(run.data_dir, frame, t6, 6)],
                ignore_index=True,
            )
            boards[point] = (rows_pt, module.placebo_full(rows_pt, seed=run.spec.seed))
        rows_pt, fake = boards[point]
        mine = W.own_watch_confirm(fake, k_w=k_w, c=c, still_flagged=still)
        compared += 1
        if not mine:
            assert row.return_per_100 is None, f"{r.variant}: no placebo bet, yet measured"
        else:
            assert row.n == len(mine), r.variant
            ret = W.own_payout(fake, mine) / len(mine)
            assert row.return_per_100 == pytest.approx(ret, rel=1e-9), r.variant
        if still:
            paired = W.paired_boards(fake).merge(
                W.paired_boards(rows_pt)[["race_id", "horse_id", "ratio_6"]],
                on=["race_id", "horse_id"],
                suffixes=("", "_real"),
                validate="one_to_one",
            )
            leak = (paired["ratio_11"].to_numpy() >= k_w) & (
                paired["ratio_6_real"].to_numpy() >= k_w
            )
            if c is not None:
                leak &= paired["m"].to_numpy() > c
            leaky = set(zip(paired.loc[leak, "race_id"], paired.loc[leak, "horse_id"], strict=True))
            differs += int(leaky != mine)
    assert compared >= 2 * 2 * 5, "premise: the fixed k_w variants were checked"
    assert differs >= 1, "premise: reading the real T-6 ratio would have bet differently"
    assert measured >= 4, "premise: the placebo bets in the synthetic run"
