"""Ticket #812: the first members stacked in the C4 meta-model, `research/ensemble.py`.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.ensemble``:

- ``ensemble_spec(**overrides) -> EnsembleSpec``: the default spec of the family
  ``japan-ensemble-c4-v1`` (``family_id``), members ``board_flow_v1`` and ``form_ae_v1``
  (``members``, the stems of the harness's member names ``<stem>-t<k>``), ``checkpoints`` (11, 6),
  the Win ``k_grid`` and the frozen grid: ``ridge`` (a tuple of ridge precisions) and
  ``quadratic`` (a tuple of bools). The tests override ``ridge`` and ``quadratic`` with one point
  each, so how a grid of several points is searched is the coder's (and the frozen spec's).
- ``stack(member_files, *, frame, spec, registry, out_dir) -> StackResult``. ``member_files`` are
  parquet files in the harness's member format (``models.stacking.join_members``'s long format,
  as `research/mining.py` writes them); ``frame`` is the mining harness's frame (one row per
  race x horse x checkpoint: race_id, horse_id, race_date, meeting_id, checkpoint, won,
  ln_q_final, ln_q_proj, win_dividend, era_pre_reform). Per checkpoint it joins the members
  ``<stem>-t<k>`` to the frame's rows at T-k, checks provenance and D9 (``stacking.check_level2``),
  fits the offset C4 meta-model (era_pre_reform segment) per walk-forward fold of
  config/folds.yaml on the training rows and predicts each test row at its projected price
  ln_q_proj (the final price is not known at T-k; the fit reads ln_q_final).
  - Refusals, before any run record or member file: a member prediction without provenance or
    in-sample for its row, or trained past the train_end of the stack fold that scores it, is
    ``stacking.InvalidProvenance``; a history where no fold's joined training window meets D9's
    minimum is ``stacking.IneligibleFold``.
  - It freezes ``spec.family_id`` (members and grid in the frozen spec) before the first record.
  - It writes the out-of-fold stacked p as the member ``stack_c4_v1``, members
    ``stack_c4_v1-t11`` and ``stack_c4_v1-t6``, in the harness's format under
    ``$HORSETRACK_DATA_DIR/features/japan/members/``.
  - Rows, scored as the harness scores a member: one registry record per (checkpoint, k) with
    ``params`` "checkpoint" and "k" and metrics "n_bets", "return_per_100" (when there is a bet;
    Win 100 yen on p / exp(ln_q_proj) >= k at win_dividend) and "log_loss_gain" (the mean
    per-race log-loss gain over the final price).
  - D16's diagnostic: one registry record per (checkpoint, member left out) with ``params``
    "checkpoint" and "left_out" (the member's stem) and the metric "gain_delta": the full
    stack's gain minus the gain of the stack without that member.
  - Every record is licensed (the members are built on JRA-VAN).
- ``fit_live(member_files, *, frame, spec, registry)``: the stack fitted on every development row,
  written to ``$HORSETRACK_DATA_DIR/models/japan/v0/ensemble-<id>.json``; the pointer
  ``current.json`` beside it gains (or is created with) an "ensemble" entry
  {"members": [...], "fit": "<file name>", "provisional": true while fewer than the four input
  groups are in}, its other entries untouched.

All data is synthetic (``ensemble_support``); registries are temp files and the data directory a
temp directory.
"""

from __future__ import annotations  # noqa: I001 (ensemble_support sorts as third-party)

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import FoldScheme, walk_forward
from horsetrack.core.eval.registry import Registry, RunRecord, is_licensed_record
from horsetrack.countries.japan.models import stacking

BOARD_STRONG = dict(seed=812, beta_board=1.2, beta_form=0.0)
FORM_STRONG = dict(seed=1812, beta_board=0.0, beta_form=1.2)


def ensemble():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import ensemble as module

    return module


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the stack never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def spec(**overrides):
    return ensemble().ensemble_spec(ridge=(1.0,), quadratic=(False,), **overrides)


def family_records(registry: Registry) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id.startswith(S.FAMILY)]


def row_records(registry: Registry) -> list[RunRecord]:
    return [r for r in family_records(registry) if "k" in r.params and "left_out" not in r.params]


def loo_records(registry: Registry) -> list[RunRecord]:
    return [r for r in family_records(registry) if "left_out" in r.params]


def metric(record: RunRecord, name: str) -> float | None:
    values = [m.value for m in record.metrics if m.metric == name]
    assert len(values) <= 1, f"{record.variant} has {len(values)} {name} metrics"
    return values[0] if values else None


def stack_files(data_dir: Path) -> list[Path]:
    """Files under the data directory that the stack wrote (members, fits)."""
    if not data_dir.exists():
        return []
    return [p for p in data_dir.rglob("*") if p.is_file() and "stack_c4" in p.name]


def written_export(data_dir: Path) -> list[str]:
    names = []
    for cp in S.CHECKPOINTS:
        if len(S.read_export(members_dir(data_dir), f"{S.STACK}-t{cp}")):
            names.append(f"{S.STACK}-t{cp}")
    return names


@dataclass(frozen=True)
class Run:
    world: S.World
    data_dir: Path
    registry: Registry
    result: object
    spec: object


def run_stack(root: Path, world: S.World, the_spec=None) -> Run:
    data_dir = root / "data"
    files = S.write_members(world.members, root / "inputs")
    registry = new_registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        the_spec = the_spec if the_spec is not None else spec()
        result = ensemble().stack(
            files,
            frame=world.frame,
            spec=the_spec,
            registry=registry,
            out_dir=data_dir / "reports",
        )
    return Run(world, data_dir, registry, result, the_spec)


@pytest.fixture(scope="module")
def world_board() -> S.World:
    return S.make_world(**BOARD_STRONG)


@pytest.fixture(scope="module")
def world_form() -> S.World:
    return S.make_world(**FORM_STRONG)


@pytest.fixture(scope="module")
def run_board(tmp_path_factory, world_board) -> Run:
    return run_stack(tmp_path_factory.mktemp("t812-board"), world_board)


@pytest.fixture(scope="module")
def run_form(tmp_path_factory, world_form) -> Run:
    return run_stack(tmp_path_factory.mktemp("t812-form"), world_form)


def exported(run: Run, checkpoint: int) -> pd.DataFrame:
    export = S.read_export(members_dir(run.data_dir), f"{S.STACK}-t{checkpoint}")
    assert len(export), f"no {S.STACK}-t{checkpoint} rows under {members_dir(run.data_dir)}"
    return export


def assert_refused(root: Path, registry: Registry) -> None:
    """Nothing recorded, no member file or fit written."""
    assert family_records(registry) == [] and registry.records() == []
    assert written_export(root / "data") == []
    assert stack_files(root / "data") == []
    fits = root / "data" / "models" / "japan" / "v0"
    assert not fits.exists() or not list(fits.glob("ensemble-*.json"))


# --------------------------------------------------------------------------- refusals


def _rewrite(path: Path, change) -> None:
    table = pd.read_parquet(path)
    change(table).to_parquet(path, index=False)


def _rows_on(table: pd.DataFrame, world: S.World, pick) -> np.ndarray:
    days = world.members.drop_duplicates("race_id").set_index("race_id")["race_date"]
    race_days = table["race_id"].map(days)
    return np.array([bool(pick(d)) for d in race_days])


def _no_train_end(table, world):
    return table.drop(columns=["member_train_end"])


def _blank_fold(table, world):
    out = table.copy()
    hit = _rows_on(out, world, lambda d: date(2016, 3, 1) <= d <= date(2016, 4, 30))
    assert hit.any()
    out["member_fold"] = np.where(hit, None, out["member_fold"].astype(object))
    return out


def _in_sample(table, world):
    out = table.copy()
    hit = _rows_on(out, world, lambda d: date(2017, 5, 1) <= d <= date(2017, 6, 30))
    assert hit.any()
    days = table["race_id"].map(
        world.members.drop_duplicates("race_id").set_index("race_id")["race_date"]
    )
    ends = pd.to_datetime(out["member_train_end"]).to_numpy().copy()
    ends[hit] = pd.to_datetime(pd.Series(days[hit].to_list())).to_numpy()  # trained on its day
    out["member_train_end"] = ends
    return out


def _refitted_in_test_window(table, world):
    """The member refitted a day before each race of 2021-Q2, the last scored quarter: out of
    sample for its row, but past the train_end of the stack fold that scores it."""
    out = table.copy()
    hit = _rows_on(out, world, lambda d: d >= date(2021, 4, 1))
    assert hit.any()
    days = table["race_id"].map(
        world.members.drop_duplicates("race_id").set_index("race_id")["race_date"]
    )
    ends = pd.to_datetime(out["member_train_end"]).to_numpy().copy()
    ends[hit] = pd.to_datetime(
        pd.Series([d - timedelta(days=1) for d in days[hit].to_list()])
    ).to_numpy()
    out["member_train_end"] = ends
    return out


PROVENANCE_CASES = {
    "a member file without member_train_end": (f"{S.FORM}.parquet", _no_train_end),
    "member_fold missing on a meeting's rows": (f"{S.BOARD}-t11.parquet", _blank_fold),
    "trained on its own race day (in-sample)": (f"{S.BOARD}-t6.parquet", _in_sample),
    "refitted inside the stack fold's test window": (f"{S.FORM}.parquet", _refitted_in_test_window),
}


@pytest.mark.parametrize("case", list(PROVENANCE_CASES.values()), ids=list(PROVENANCE_CASES))
def test_stack_refuses_a_member_without_provenance(tmp_path, world_board, case):
    """D9 nesting: a member prediction the stack would use without provenance, made by a model
    trained on its row, or by one trained past the train_end of the stack fold scoring it is
    refused (`stacking.InvalidProvenance`) before any record or file."""
    name, change = case
    files = S.write_members(world_board.members, tmp_path / "inputs")
    _rewrite(tmp_path / "inputs" / name, lambda t: change(t, world_board))
    registry = new_registry(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
        _forbid_holdout(mp)
        with pytest.raises(stacking.InvalidProvenance):
            ensemble().stack(
                files,
                frame=world_board.frame,
                spec=spec(),
                registry=registry,
                out_dir=tmp_path / "data" / "reports",
            )
    assert_refused(tmp_path, registry)


D9_CASES = {
    # the store meets D9 but the joins do not (#87's documented failure)
    "frame from 2014-06, members from 2017-07": (S.FIRST_DAY, date(2017, 7, 1)),
    "frame and members from 2017-07": (date(2017, 7, 1), date(2017, 7, 1)),
}


@pytest.mark.parametrize("case", list(D9_CASES.values()), ids=list(D9_CASES))
def test_stack_refuses_a_fold_under_d9s_window(tmp_path, world_board, case):
    """The minimum history: when no fold's joined training window can reach D9's five seasons
    (members from 2017-07, scored to 2021-06), the stack is `stacking.IneligibleFold` before any
    record or file."""
    frame_from, members_from = case
    frame = world_board.frame
    frame = frame.loc[[d >= frame_from for d in frame["race_date"]]].reset_index(drop=True)
    members = world_board.members
    members = members.loc[[d >= members_from for d in members["race_date"]]]
    files = S.write_members(members.reset_index(drop=True), tmp_path / "inputs")
    registry = new_registry(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
        _forbid_holdout(mp)
        with pytest.raises(stacking.IneligibleFold):
            ensemble().stack(
                files,
                frame=frame,
                spec=spec(),
                registry=registry,
                out_dir=tmp_path / "data" / "reports",
            )
    assert_refused(tmp_path, registry)


# --------------------------------------------------------------------------- the crowd


def test_offset_stack_with_zero_weights_is_the_crowd(tmp_path, world_board, run_board):
    """A huge ridge shrinks every member weight to 0: the offset stack's p is the crowd's
    projected chance exp(ln_q_proj), at both checkpoints, and bets at no k above 1. The same
    members under a small ridge move p well away from it (the premise)."""
    huge = run_stack(
        tmp_path, world_board, ensemble().ensemble_spec(ridge=(1e12,), quadratic=(False,))
    )
    for cp in S.CHECKPOINTS:
        rows = S.at_checkpoint(world_board.frame, cp, exported(huge, cp))
        assert len(rows) == len(exported(huge, cp))
        q_proj = np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
        q_final = np.exp(rows["ln_q_final"].to_numpy(dtype=float))
        p = rows["p"].to_numpy(dtype=float)
        np.testing.assert_allclose(p, q_proj, rtol=1e-6, atol=1e-9, err_msg=f"T-{cp}")
        assert np.max(np.abs(q_final - q_proj) / q_proj) > 1e-2  # premise: proj is not final
        learnt = S.at_checkpoint(world_board.frame, cp, exported(run_board, cp))
        moved = learnt["p"].to_numpy(float) / np.exp(learnt["ln_q_proj"].to_numpy(float))
        assert np.max(np.abs(moved - 1.0)) > 0.25, f"premise: the members move p at T-{cp}"

    rows = row_records(huge.registry)
    assert {(int(r.params["checkpoint"]), float(r.params["k"])) for r in rows} == {
        (cp, float(k)) for cp in S.CHECKPOINTS for k in huge.spec.k_grid
    }
    for r in rows:
        if float(r.params["k"]) > 1.0 + 1e-6:
            assert metric(r, "n_bets") == 0, r.variant
            assert metric(r, "return_per_100") is None, r.variant


# --------------------------------------------------------------------------- the export


def test_the_stack_export_is_itself_a_valid_member(run_board):
    """The export feeds the plans and later stacks: members stack_c4_v1-t11 and -t6 in the
    harness's member format under features/japan/members, p a distribution over each race with
    logp = ln p, out-of-fold provenance on every row, every race of the scored quarters
    (2020-Q1 on) covered, and `stacking.join_members` + `check_level2` accept it as a member."""
    assert isinstance(run_board.result, ensemble().StackResult)
    frame = run_board.world.frame
    for cp in S.CHECKPOINTS:
        export = exported(run_board, cp)
        assert set(S.EXPORT) <= set(export.columns)
        assert not export.duplicated(["race_id", "horse_id"]).any()
        p = export["p"].to_numpy(dtype=float)
        assert np.all(np.isfinite(p) & (p > 0) & (p < 1))
        np.testing.assert_allclose(export["logp"].to_numpy(float), np.log(p), atol=1e-9)
        sums = export.groupby("race_id")["p"].sum().to_numpy()
        np.testing.assert_allclose(sums, 1.0, atol=1e-9)

        at_cp = frame.loc[frame["checkpoint"] == cp]
        days = at_cp.drop_duplicates("race_id").set_index("race_id")["race_date"]
        scored = {r for r, d in days.items() if d >= S.SCORED_FROM}
        assert set(export["race_id"].astype(str)) == scored, f"T-{cp} coverage"
        rows = S.at_checkpoint(frame, cp, export)
        assert len(rows) == len(export) == len(at_cp.loc[at_cp["race_id"].isin(scored)])

        folds = export["member_fold"]
        assert not (folds.isna() | folds.astype(str).str.strip().eq("")).any()
        trained = pd.to_datetime(export["member_train_end"]).dt.normalize()
        race_day = pd.to_datetime(export["race_id"].map(days).map(pd.Timestamp))
        assert (trained < race_day.to_numpy()).all(), "an exported row is in-sample"

        # the export as a member of a further stack: joined and checked by models.stacking
        level1 = at_cp.loc[at_cp["race_id"].isin(scored), ["race_id", "horse_id", "race_date"]]
        level1 = level1.reset_index(drop=True)
        scheme = FoldScheme("quarter", 1, 1, 1, "expanding", 7, 1)
        level2 = stacking.join_members(
            level1,
            walk_forward(level1["race_date"], scheme=scheme),
            export,
            members=[f"{S.STACK}-t{cp}"],
        )
        assert len(level2.frame) == len(level1)
        windows = stacking.check_level2(level2, min_seasons=0.0)
        assert len(windows) >= 4


# --------------------------------------------------------------------------- rows and D16


def _row_checks(run: Run) -> int:
    """Every (checkpoint, k) row record against the test's own settlement of the export; the
    number of rows with a bet."""
    rows = row_records(run.registry)
    keys = [(int(r.params["checkpoint"]), float(r.params["k"])) for r in rows]
    want = {(cp, float(k)) for cp in S.CHECKPOINTS for k in run.spec.k_grid}
    assert sorted(keys) == sorted(want), "one row record per (checkpoint, k)"
    with_bets = 0
    for r in rows:
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        scored = S.at_checkpoint(run.world.frame, cp, exported(run, cp))
        assert S.closest_ratio_gap(scored, k) > 1e-9, "premise: no ratio sits on k"
        n_bets, ret = S.settle(scored, k)
        assert metric(r, "n_bets") == n_bets, r.variant
        if n_bets:
            with_bets += 1
            assert metric(r, "return_per_100") == pytest.approx(ret, rel=1e-9), r.variant
        gain = metric(r, "log_loss_gain")
        assert gain is not None and gain == pytest.approx(S.mean_gain(scored), abs=1e-9)
        assert is_licensed_record(r), f"{r.variant}: the members are JRA-VAN, so is the row"
    return with_bets


def _frozen_first(run: Run) -> None:
    frozen = run.registry.frozen_spec(run.spec.family_id)
    assert run.spec.family_id == S.FAMILY
    assert frozen is not None, f"{S.FAMILY} is not frozen"
    text = json.dumps(frozen)
    assert S.BOARD in text and S.FORM in text, "the frozen spec names the members"
    lines = [json.loads(x) for x in run.registry.path.read_text().splitlines() if x.strip()]
    kinds = [
        (e.get("kind"), e.get("family_id") or (e.get("record") or {}).get("family_id"))
        for e in lines
    ]
    freeze_at = kinds.index(("freeze", S.FAMILY))
    first_run = min(i for i, (kind, fam) in enumerate(kinds) if kind == "run")
    assert freeze_at < first_run, "the family is frozen before the first record"


def test_the_stack_rows_are_recorded_as_the_harness_scores_a_member(run_board, run_form):
    """Rows: per checkpoint and k, Win 100 yen on p / exp(ln_q_proj) >= k at win_dividend, with
    the member's log-loss gain over the final price, recorded (licensed) after the family is
    frozen with its members and grid."""
    for run in (run_board, run_form):
        assert _row_checks(run) >= 2, "premise: the stack bets at two (checkpoint, k) or more"
        _frozen_first(run)


@pytest.mark.parametrize(
    "which,strong,null",
    [("board", S.BOARD, S.FORM), ("form", S.FORM, S.BOARD)],
    ids=["board member strong", "form member strong"],
)
def test_leave_one_member_out_diagnostic_is_recorded(run_board, run_form, which, strong, null):
    """D16: per checkpoint and member, the full stack's gain minus the gain of the stack without
    that member, recorded. The member carrying the planted signal costs the stack most of its
    gain when left out; the pure-noise member costs nothing."""
    run = run_board if which == "board" else run_form
    loo = loo_records(run.registry)
    keys = sorted((int(r.params["checkpoint"]), str(r.params["left_out"])) for r in loo)
    assert keys == sorted((cp, m) for cp in S.CHECKPOINTS for m in S.MEMBERS)
    for r in loo:
        cp, left_out = int(r.params["checkpoint"]), str(r.params["left_out"])
        full = S.mean_gain(S.at_checkpoint(run.world.frame, cp, exported(run, cp)))
        assert full > 0.2, f"premise: the stack gains over the final price at T-{cp}"
        delta = metric(r, "gain_delta")
        assert delta is not None and math.isfinite(delta), r.variant
        if left_out == strong:
            assert delta > 0.2, f"T-{cp} without {strong}: delta {delta}"
            assert delta <= full + 0.05, "the stack without it still has the crowd"
        else:
            assert left_out == null
            assert abs(delta) < 0.05, f"T-{cp} without the noise member {null}: delta {delta}"
        assert is_licensed_record(r), r.variant


# --------------------------------------------------------------------------- live fit


POINTER_CASES = {
    "existing pointer": {
        "win": "win_calibration-abc.json",
        "ordering": "ordering-abc.json",
        "nowcast": "nowcast-abc.json",
        "member": {"DEBUT": {"fit": "member-debut.json", "k": 1.5}},
    },
    "no pointer yet": None,
}


@pytest.mark.parametrize("case", list(POINTER_CASES.values()), ids=list(POINTER_CASES))
def test_live_fit_pointer_says_provisional_with_two_groups(tmp_path, world_board, case):
    """The live fit: the stack on every development row in models/japan/v0/ensemble-<id>.json,
    and current.json's "ensemble" entry naming its members and that file, provisional with two
    of the four input groups (board, form) in. The pointer's other entries are untouched."""
    data_dir = tmp_path / "data"
    folder = data_dir / "models" / "japan" / "v0"
    pointer = folder / "current.json"
    if case is not None:
        folder.mkdir(parents=True)
        pointer.write_text(json.dumps(case), encoding="utf-8")
    files = S.write_members(world_board.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        ensemble().fit_live(files, frame=world_board.frame, spec=spec(), registry=registry)

    names = json.loads(pointer.read_text(encoding="utf-8"))
    entry = names["ensemble"]
    assert entry["provisional"] is True
    assert sorted(entry["members"]) == sorted(S.MEMBERS)
    fit = Path(entry["fit"])
    fit = fit if fit.is_absolute() else pointer.parent / fit
    assert fit.is_file() and fit.resolve().parent == folder.resolve()
    assert fit.name.startswith("ensemble-") and fit.suffix == ".json"
    json.loads(fit.read_text(encoding="utf-8"))  # a JSON fit file
    assert {k: v for k, v in names.items() if k != "ensemble"} == (case or {})
    assert family_records(registry), "the live fit is a registry record"


# =========================================================================== #835: the v2 restack
#
# Contract pinned below (ticket #835), in ``horsetrack.countries.japan.research.ensemble``:
#
# - ``V2``: a mapping of ``ensemble_spec`` keyword overrides for the full stack:
#   ``ensemble_spec(**V2)`` is family ``japan-ensemble-c4-v2``, exporting the member
#   ``stack_c4_v2`` (``stack_c4_v2-t11``, ``stack_c4_v2-t6``), its members every mining member
#   stem (board_flow_v1, board_crosspool_v1, board_absorption_v1, draw_v1; form_ae_v1, debut_v1,
#   layoff_v1; jrdb_v1; same_day_v1) and every #813 gradient-boosting variant
#   ``gbm_<variant>_v1`` (no placebo twin), each with an input group. The tests override
#   ``members``, ``ridge`` and ``quadratic`` on top of ``V2``. ``ensemble_spec()`` stays v1.
# - ``stack`` with a spec member that has no rows in ``member_files``: the stack runs on the
#   members present, and ``StackResult.missing`` maps each absent member stem to its reason (a
#   non-empty text); the reason and the stem are in the private report and on a failed registry
#   record of the family. Only the present members are stacked (rows, LOO).
# - ``fit_live``: the pointer's "ensemble" entry lists the members actually fitted and is
#   provisional unless they cover all four input groups (a group whose only member is missing
#   keeps it provisional); the fit file ``ensemble-<id>.json`` carries ``previous_ensemble``, the
#   pointer's "ensemble" entry before the move (null when there was none): the rollback entry.

V2_FAMILY = "japan-ensemble-c4-v2"
V2_STACK = "stack_c4_v2"
JRDB, SAME_DAY = "jrdb_v1", "same_day_v1"
GROUP_OF = {S.BOARD: "board", S.FORM: "form", JRDB: "jrdb", SAME_DAY: "same-day"}
V2_MINING_GROUPS = {
    "board_flow_v1": "board",
    "board_crosspool_v1": "board",
    "board_absorption_v1": "board",
    "draw_v1": "board",
    "form_ae_v1": "form",
    "debut_v1": "form",
    "layoff_v1": "form",
    "jrdb_v1": "jrdb",
    "same_day_v1": "same-day",
}


def v2_spec(members, **overrides):
    module = ensemble()
    return module.ensemble_spec(
        **{**module.V2, "members": tuple(members), "ridge": (1.0,), "quadratic": (False,)}
        | overrides
    )


def v2_records(registry: Registry) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id.startswith(V2_FAMILY)]


def record_text(record: RunRecord) -> str:
    return json.dumps(
        {"v": record.variant, "p": record.params, "n": record.notes}, default=str, sort_keys=True
    )


def extra_member(world: S.World, stem: str, seed: int) -> pd.DataFrame:
    """A noise member `stem` on the same rows and provenance as the form member: per race and
    checkpoint a softmax of fresh draws (the planted signals stay with board and form)."""
    base = world.members.loc[world.members["member"].str.startswith(f"{S.FORM}-")]
    out = base.loc[:, list(S.EXPORT)].copy()
    out["member"] = out["member"].str.replace(S.FORM, stem, regex=False)
    v = np.random.default_rng(seed).normal(0.0, 1.0, len(out))
    weight = pd.Series(np.exp(v), index=out.index)
    total = weight.groupby([out["race_id"], out["member"]]).transform("sum")
    out["p"] = (weight / total).to_numpy()
    out["logp"] = np.log(out["p"].to_numpy())
    return out.reset_index(drop=True)


def write_four_groups(world: S.World, folder: Path, *, with_jrdb: bool = True) -> list[Path]:
    """Board and form as `write_members` files them, same_day_v1 one file per checkpoint and
    (unless `with_jrdb` is false) jrdb_v1 one file for both."""
    files = S.write_members(world.members, folder)
    same_day = extra_member(world, SAME_DAY, 8350)
    for cp in S.CHECKPOINTS:
        path = folder / f"{SAME_DAY}-t{cp}.parquet"
        same_day.loc[same_day["member"] == f"{SAME_DAY}-t{cp}"].to_parquet(path, index=False)
        files.append(path)
    if with_jrdb:
        path = folder / f"{JRDB}.parquet"
        extra_member(world, JRDB, 8351).to_parquet(path, index=False)
        files.append(path)
    return files


def gbm_stems() -> set[str]:
    from horsetrack.countries.japan.research import ensemble_gbm as G

    stems = set()
    for variant in G.variants(G.GbmSpec(features=("any",))):  # the grid, not the features
        name = G.member_name(variant, "real", 11)
        stems.add(name[: -len("-t11")])
    return stems


def test_the_v2_spec_stacks_every_member_and_gbm_variant():
    """`ensemble_spec(**V2)`: family japan-ensemble-c4-v2 with every mining member stem in its
    input group and every #813 gradient-boosting variant (no placebo twin); the v1 default is
    unchanged."""
    module = ensemble()
    the_spec = module.ensemble_spec(**module.V2)
    assert the_spec.family_id == V2_FAMILY
    assert module.ensemble_spec().family_id == S.FAMILY, "the v1 default is unchanged"
    groups = dict(the_spec.groups)
    for stem, group in V2_MINING_GROUPS.items():
        assert stem in the_spec.members, f"{stem} is not in the v2 stack"
        assert groups[stem] == group, (stem, groups.get(stem))
    gbm = gbm_stems()
    assert len(gbm) == 8, "premise: #813's grid has eight variants"
    assert gbm <= set(the_spec.members), sorted(gbm - set(the_spec.members))
    for stem in the_spec.members:
        assert "placebo" not in stem, f"{stem}: a placebo twin is a comparator, not a member"
        assert groups[stem] in module.INPUT_GROUPS, stem
    assert the_spec.provisional() is False, "every input group is among the v2 members"


def test_a_missing_member_export_is_recorded_not_silently_dropped(tmp_path, world_board, run_board):
    """Keep everything: a v2 spec naming jrdb_v1, whose export is not among the member files,
    still stacks board and form (the same out-of-fold p as the board + form stack), exports
    stack_c4_v2, and records jrdb_v1 as missing with its reason (on the result, a failed record
    of the family and the report); the rows and the LOO diagnostic cover only the members
    stacked."""
    the_spec = v2_spec((S.BOARD, S.FORM, JRDB))
    run = run_stack(tmp_path, world_board, the_spec)
    result = run.result

    missing = dict(result.missing)
    assert set(missing) == {JRDB}, missing
    reason = missing[JRDB]
    assert isinstance(reason, str) and reason.strip(), "the missing member needs a reason"

    # the stack itself: stack_c4_v2 at both checkpoints, equal to the board + form stack
    folder = members_dir(run.data_dir)
    for cp in S.CHECKPOINTS:
        v2 = S.read_export(folder, f"{V2_STACK}-t{cp}")
        assert len(v2), f"no {V2_STACK}-t{cp} export"
        assert not len(S.read_export(folder, f"{S.STACK}-t{cp}")), "v2 wrote the v1 member"
        v1 = exported(run_board, cp)
        both = v1.merge(v2, on=["race_id", "horse_id"], suffixes=("_v1", "_v2"), validate="1:1")
        assert len(both) == len(v1) == len(v2), f"T-{cp}: v2 covers other rows"
        np.testing.assert_allclose(
            both["p_v2"].to_numpy(float), both["p_v1"].to_numpy(float), rtol=1e-6, atol=1e-9
        )

    records = v2_records(run.registry)
    assert records, "nothing recorded in the v2 family"
    frozen = run.registry.frozen_spec(the_spec.family_id)
    assert frozen is not None, f"{V2_FAMILY} is not frozen"
    lines = [json.loads(x) for x in run.registry.path.read_text().splitlines() if x.strip()]
    kinds = [
        (e.get("kind"), e.get("family_id") or (e.get("record") or {}).get("family_id"))
        for e in lines
    ]
    first_run = min(i for i, (kind, _) in enumerate(kinds) if kind == "run")
    assert kinds.index(("freeze", V2_FAMILY)) < first_run, "frozen before the first record"

    # recorded as missing: a failed record naming the member and the reason
    named = [r for r in records if r.status == "failed" and JRDB in record_text(r)]
    assert named, "no failed record names the missing member"
    assert any(reason in record_text(r) for r in named), "the reason is not on the record"
    report = Path(result.report).read_text(encoding="utf-8")
    assert JRDB in report and reason in report, "the report does not record the missing member"

    # rows: one per (checkpoint, k) of stack_c4_v2, settled as the harness scores a member
    rows = [r for r in records if "k" in r.params and "left_out" not in r.params]
    keys = sorted((int(r.params["checkpoint"]), float(r.params["k"])) for r in rows)
    assert keys == sorted((cp, float(k)) for cp in S.CHECKPOINTS for k in the_spec.k_grid)
    for r in rows:
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        assert V2_STACK in record_text(r), r.variant
        scored = S.at_checkpoint(run.world.frame, cp, S.read_export(folder, f"{V2_STACK}-t{cp}"))
        n_bets, ret = S.settle(scored, k)
        assert metric(r, "n_bets") == n_bets, r.variant
        if n_bets:
            assert metric(r, "return_per_100") == pytest.approx(ret, rel=1e-9), r.variant
        assert is_licensed_record(r), r.variant

    # D16 on the members stacked, never on the missing one
    loo = [r for r in records if "left_out" in r.params]
    scored_loo = sorted(
        (int(r.params["checkpoint"]), str(r.params["left_out"]))
        for r in loo
        if r.status == "scored"
    )
    assert scored_loo == sorted((cp, m) for cp in S.CHECKPOINTS for m in (S.BOARD, S.FORM))
    for r in loo:
        if str(r.params["left_out"]) == S.BOARD:
            assert metric(r, "gain_delta") > 0.2, f"{r.variant}: the planted board signal"


PROVISIONAL_CASES = {
    "board, form, jrdb, same-day": ((S.BOARD, S.FORM, JRDB, SAME_DAY), False),
    "four groups and a second board member": (
        (S.BOARD, "board_crosspool_v1", S.FORM, JRDB, SAME_DAY),
        False,
    ),
    "no same-day": ((S.BOARD, S.FORM, JRDB), True),
    "no jrdb": ((S.BOARD, S.FORM, SAME_DAY), True),
    "no board": ((S.FORM, JRDB, SAME_DAY), True),
    "no form": ((S.BOARD, JRDB, SAME_DAY), True),
    "board and form": ((S.BOARD, S.FORM), True),
    "jrdb alone": ((JRDB,), True),
}


def _live(root: Path, world: S.World, files: list[Path], the_spec) -> dict:
    """fit_live into root/data; the pointer's "ensemble" entry and the fit file's JSON."""
    data_dir = root / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        ensemble().fit_live(
            files, frame=world.frame, spec=the_spec, registry=new_registry(root / "reg")
        )
    pointer = data_dir / "models" / "japan" / "v0" / "current.json"
    entry = json.loads(pointer.read_text(encoding="utf-8"))["ensemble"]
    fit = Path(entry["fit"])
    fit = fit if fit.is_absolute() else pointer.parent / fit
    return {"entry": entry, "fit": json.loads(fit.read_text(encoding="utf-8")), "file": fit}


def test_provisional_is_false_with_all_four_groups(tmp_path, world_board):
    """The label: a spec whose members cover board, form, jrdb and same-day is not provisional,
    any fewer groups is; the live pointer says the same of the members actually fitted, so a
    four-group spec whose jrdb export is missing stays provisional."""
    for name, (members, provisional) in PROVISIONAL_CASES.items():
        assert v2_spec(members).provisional() is provisional, name

    four = v2_spec((S.BOARD, S.FORM, JRDB, SAME_DAY))
    full = _live(
        tmp_path / "full", world_board, write_four_groups(world_board, tmp_path / "in4"), four
    )
    assert full["entry"]["provisional"] is False
    assert sorted(full["entry"]["members"]) == sorted(GROUP_OF)

    files = write_four_groups(world_board, tmp_path / "in3", with_jrdb=False)
    short = _live(tmp_path / "short", world_board, files, four)
    assert short["entry"]["provisional"] is True, "jrdb's only member is missing"
    assert sorted(short["entry"]["members"]) == sorted((S.BOARD, S.FORM, SAME_DAY))


ROLLBACK_CASES = {
    "a v1 entry before": {
        "win": "win_calibration-abc.json",
        "ensemble": {
            "members": [S.BOARD, S.FORM],
            "fit": "ensemble-0123456789ab.json",
            "provisional": True,
        },
    },
    "no ensemble entry before": {"win": "win_calibration-abc.json"},
}


@pytest.mark.parametrize("before", list(ROLLBACK_CASES.values()), ids=list(ROLLBACK_CASES))
def test_the_pointer_move_keeps_a_rollback_entry(tmp_path, world_board, before):
    """The pointer moves with a rollback entry: the v2 live fit's file keeps the pointer's
    previous "ensemble" entry as `previous_ensemble` (null when there was none), the previous
    fit file stays, and the pointer's other entries are untouched."""
    folder = tmp_path / "data" / "models" / "japan" / "v0"
    folder.mkdir(parents=True)
    (folder / "current.json").write_text(json.dumps(before), encoding="utf-8")
    old_fit = folder / "ensemble-0123456789ab.json"
    old_fit.write_text(json.dumps({"model": "ensemble_c4", "fit_id": "0123456789ab"}))

    files = write_four_groups(world_board, tmp_path / "in")
    live = _live(tmp_path, world_board, files, v2_spec((S.BOARD, S.FORM, JRDB, SAME_DAY)))

    assert live["file"].name != old_fit.name, "the pointer did not move"
    assert live["entry"]["fit"] != (before.get("ensemble") or {}).get("fit")
    assert "previous_ensemble" in live["fit"], "the fit file has no rollback entry"
    assert live["fit"]["previous_ensemble"] == before.get("ensemble")
    assert old_fit.is_file(), "the previous fit file was removed"
    names = json.loads((folder / "current.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in names.items() if k != "ensemble"} == {
        k: v for k, v in before.items() if k != "ensemble"
    }


# =========================================================================== #1051: flat only
#
# Contract pinned below (ticket #1051; owner 2026-12-01, "get jumps out of the ensemble"), in
# ``horsetrack.countries.japan.research.ensemble``:
#
# - ``stack(..., flat_only=False)`` and ``fit_live(..., flat_only=False)``: a keyword. False (the
#   default) is v1's and v2's behaviour and their frozen spec bodies, byte for byte: the body has
#   no ``flat_only`` key. True freezes the same body plus ``"flat_only": True`` and drops every
#   race whose frame ``surface`` is "jump" (the jravan races.surface code) from the fit, the
#   stack's rows, its exports and its records, as if the frame and the member files had never held
#   it. True with a frame that has no ``surface`` column is a ValueError before any record.
#
# The golden hashes below are sha256 of the sorted, compact JSON of ``spec_body`` on main before
# #1051 (the registry's own spec hash), so a change to a frozen body shows here.

GOLDEN_BODY_HASH = {
    "v1 default": "1f327e1cd3ca8c23ec938663b7e8e90d0237162260e0685663ff907b7c356f04",
    "v1, one grid point": "eb33dba43d9ea543f1886965a4ba816337d19449d21f526876ccbf95ca633263",
    "v2 default": "630130a24d87344446efe68e0b8be30c930893efdaf61b03a6fa632a7ec43a0d",
}


def body_hash(body: dict) -> str:
    import hashlib

    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def surface_of(race_id: str) -> str:
    """Two races of each meeting's six are jumps; the rest alternate turf and dirt."""
    number = int(race_id.rsplit("-R", 1)[1])
    return "jump" if number in (1, 4) else ("turf" if number % 2 == 0 else "dirt")


def with_surface(world: S.World) -> pd.DataFrame:
    return world.frame.assign(surface=world.frame["race_id"].map(surface_of).astype(object))


def flat_world(world: S.World) -> S.World:
    """The same world without its jump races: frame and member rows."""
    flat = {r for r in world.frame["race_id"].unique() if surface_of(r) != "jump"}
    return S.World(
        frame=world.frame.loc[world.frame["race_id"].isin(flat)].reset_index(drop=True),
        members=world.members.loc[world.members["race_id"].isin(flat)].reset_index(drop=True),
    )


def run_with_frame(root: Path, world: S.World, frame: pd.DataFrame, **options) -> Run:
    data_dir = root / "data"
    files = S.write_members(world.members, root / "inputs")
    registry = new_registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        result = ensemble().stack(
            files, frame=frame, spec=spec(), registry=registry, out_dir=data_dir / "reports",
            **options,
        )  # fmt: skip
    return Run(world, data_dir, registry, result, spec())


def row_figures(registry: Registry) -> dict:
    return {
        (int(r.params["checkpoint"]), float(r.params["k"])): (
            metric(r, "n_bets"),
            metric(r, "return_per_100"),
            metric(r, "log_loss_gain"),
        )
        for r in row_records(registry)
    }


def test_flat_only_drops_jump_races_and_enters_the_spec_only_when_true(
    tmp_path, world_board, run_board
):
    module = ensemble()

    # v1's and v2's frozen bodies are what they were
    assert body_hash(module.spec_body(module.ensemble_spec())) == GOLDEN_BODY_HASH["v1 default"]
    assert body_hash(module.spec_body(spec())) == GOLDEN_BODY_HASH["v1, one grid point"]
    assert (
        body_hash(module.spec_body(module.ensemble_spec(**module.V2)))
        == (GOLDEN_BODY_HASH["v2 default"])
    )
    default_body = run_board.registry.frozen_spec(S.FAMILY)
    assert default_body is not None and "flat_only" not in default_body
    assert body_hash(default_body) == GOLDEN_BODY_HASH["v1, one grid point"]

    full = with_surface(world_board)
    jumps = {r for r in full["race_id"].unique() if surface_of(r) == "jump"}
    flats = {r for r in full["race_id"].unique() if surface_of(r) != "jump"}
    assert jumps and len(flats) > len(jumps), "premise: both kinds of race, mostly flat"
    assert set(full["surface"]) == {"turf", "dirt", "jump"}

    # flat_only left False, spelled out, on a frame that carries surface: jumps stay, body as before
    kept = run_with_frame(tmp_path / "kept", world_board, full, flat_only=False)
    assert kept.registry.frozen_spec(S.FAMILY) == default_body
    kept_ids = set(exported(kept, 11)["race_id"])
    assert jumps & kept_ids, "premise: without flat_only the stack scores the jump races"
    assert kept_ids == set(exported(run_board, 11)["race_id"])

    # flat_only=True: the body gains the flag and nothing else; no jump race anywhere
    flat = run_with_frame(tmp_path / "flat", world_board, full, flat_only=True)
    frozen = flat.registry.frozen_spec(S.FAMILY)
    assert frozen is not None and frozen.get("flat_only") is True
    assert {k: v for k, v in frozen.items() if k != "flat_only"} == default_body
    assert body_hash(frozen) != GOLDEN_BODY_HASH["v1, one grid point"]

    # the same stack as one that never saw a jump race: the filter changes nothing else
    only = flat_world(world_board)
    ref = run_with_frame(tmp_path / "ref", only, only.frame)
    for cp in S.CHECKPOINTS:
        got, want = exported(flat, cp), exported(ref, cp)
        # the export holds the out-of-fold test rows only: the flat ones of the all-races export
        assert set(got["race_id"]) == flats & set(exported(run_board, cp)["race_id"]), cp
        assert set(got["race_id"]) == set(want["race_id"]), cp
        assert not (set(got["race_id"]) & jumps), cp
        both = got.merge(
            want, on=["race_id", "horse_id"], suffixes=("_got", "_want"), validate="1:1"
        )
        assert len(both) == len(got) == len(want), cp
        np.testing.assert_allclose(
            both["p_got"].to_numpy(float), both["p_want"].to_numpy(float), rtol=1e-6, atol=1e-9
        )
    got_rows, want_rows = row_figures(flat.registry), row_figures(ref.registry)
    assert got_rows.keys() == want_rows.keys() and got_rows
    for key, figures in got_rows.items():
        assert figures[0] == want_rows[key][0], key
        for a, b in zip(figures[1:], want_rows[key][1:], strict=True):
            assert (a is None and b is None) or a == pytest.approx(b, rel=1e-6, abs=1e-9), key
    # and it is not the all-races stack: the jump races move the scores
    assert got_rows != row_figures(run_board.registry)

    # flat_only on a frame with no surface: refused before any record
    bare = tmp_path / "bare"
    with pytest.raises(ValueError, match="surface"):
        run_with_frame(bare, world_board, world_board.frame, flat_only=True)
    assert (
        Registry(bare / "registry" / "japan.jsonl", holdout_log=bare / "holdout.jsonl").records()
        == []
    )

    # the live fit drops them too, and says so in what it freezes
    def live_fit(root: Path, the_world: S.World, frame: pd.DataFrame, **options) -> dict:
        files = S.write_members(the_world.members, root / "inputs")
        registry = new_registry(root)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
            _forbid_holdout(mp)
            module.fit_live(files, frame=frame, spec=spec(), registry=registry, **options)
        pointer = root / "data" / "models" / "japan" / "v0" / "current.json"
        entry = json.loads(pointer.read_text(encoding="utf-8"))["ensemble"]
        fit_file = pointer.parent / Path(entry["fit"]).name
        return {"fit": json.loads(fit_file.read_text(encoding="utf-8")), "registry": registry}

    live_flat = live_fit(tmp_path / "live-flat", world_board, full, flat_only=True)
    live_ref = live_fit(tmp_path / "live-ref", only, only.frame)
    live_all = live_fit(tmp_path / "live-all", world_board, full)
    assert live_flat["registry"].frozen_spec(S.FAMILY).get("flat_only") is True
    assert "flat_only" not in live_all["registry"].frozen_spec(S.FAMILY)
    for cp in map(str, S.CHECKPOINTS):
        got, want = live_flat["fit"]["checkpoints"][cp], live_ref["fit"]["checkpoints"][cp]
        assert got["n_races"] == want["n_races"] < live_all["fit"]["checkpoints"][cp]["n_races"]
        assert set(got["coef"]) == set(want["coef"])
        for name, value in want["coef"].items():
            assert got["coef"][name] == pytest.approx(value, rel=1e-6, abs=1e-9), (cp, name)


# --------------------------------------------------------------------------- #1067: late scratches
#
# The frame carries ``starter`` (bool, one of ``REQUIRED``): False for a runner on the T-k field
# (priced on the T-k board) that was scratched after T-k, with won False and ln_q_final and
# win_dividend NaN; the members predict it as one of the race's runners. The stack fits on the
# starters (won, ln_q_final), a race with a late scratch staying in the fit, and predicts over the
# decision rows at ln_q_proj; a bet on a late scratch is a refund (``mining.win_bets``), counted in
# ``StackResult.table``'s ``n_refunds`` and the records' metric ``n_refunds``.

Q_LATE = 0.08  # the late scratch's share of its race's projected board at T-k
P_LATE = {S.BOARD: 0.30, S.FORM: 0.10}  # each member's chance for it: the board member likes it


def late_world(world: S.World, every: int = 5) -> S.World:
    """The world with one runner ``<race>-HX`` added to every `every`-th race at each checkpoint,
    on the T-k field and scratched after it: starter False, won False, ln_q_final and
    win_dividend NaN, ln_q_proj ln 0.08 with the race's other rows scaled by 0.92; each member's p
    for it P_LATE, its other runners' p scaled to fill the rest."""
    frame, members = world.frame, world.members
    races = list(dict.fromkeys(frame["race_id"]))[::every]
    hit = frame["race_id"].isin(races).to_numpy()
    proj = frame["ln_q_proj"].to_numpy(dtype=float).copy()
    proj[hit] = proj[hit] + math.log1p(-Q_LATE)
    first = frame.loc[hit].drop_duplicates(["race_id", "checkpoint"])
    n = len(first)
    extra = first.assign(
        horse_id=(first["race_id"].astype(str) + "-HX").to_numpy(),
        won=np.zeros(n, dtype=bool),
        ln_q_final=np.full(n, np.nan),
        ln_q_proj=np.full(n, math.log(Q_LATE)),
        win_dividend=np.full(n, np.nan),
        starter=np.zeros(n, dtype=bool),
    )
    new_frame = pd.concat([frame.assign(ln_q_proj=proj), extra], ignore_index=True)

    m_hit = members["race_id"].isin(races).to_numpy()
    names = members["member"].astype(str)
    logp = members["logp"].to_numpy(dtype=float).copy()
    share = np.zeros(len(members))
    for stem, p in P_LATE.items():
        share[names.str.startswith(f"{stem}-t").to_numpy()] = p
    logp[m_hit] = logp[m_hit] + np.log1p(-share[m_hit])
    scaled = members.assign(logp=logp, p=np.exp(logp))
    first_m = members.loc[m_hit].drop_duplicates(["race_id", "member"])
    p_x = np.where(first_m["member"].astype(str).str.startswith(f"{S.BOARD}-t"), *P_LATE.values())
    extra_m = first_m.assign(
        horse_id=(first_m["race_id"].astype(str) + "-HX").to_numpy(), logp=np.log(p_x), p=p_x
    )
    return S.World(
        frame=new_frame.sort_values(
            ["race_id", "checkpoint", "horse_id"], kind="stable"
        ).reset_index(drop=True),
        members=pd.concat([scaled, extra_m], ignore_index=True),
    )


def late_race_ids(world: S.World) -> set[str]:
    return set(world.frame.loc[~world.frame["starter"].to_numpy(dtype=bool), "race_id"])


@pytest.fixture(scope="module")
def world_late(world_board) -> S.World:
    return late_world(world_board)


@pytest.fixture(scope="module")
def run_late(tmp_path_factory, world_late) -> Run:
    return run_stack(tmp_path_factory.mktemp("t1067-late"), world_late)


def _within_race(log_p: np.ndarray, race: pd.Series) -> np.ndarray:
    """ln p less its race's mean: the p ratios within each race."""
    return log_p - pd.Series(log_p).groupby(race.to_numpy()).transform("mean").to_numpy()


def test_predictions_are_normalised_over_the_decision_time_field(run_board, run_late, world_late):
    """A fifth of the races gain a runner scratched after T-k, in the training and the scored
    quarters. The stack's fit reads the starters, so it is the base world's fit: p is unchanged
    on every race without a late scratch. A scored race with one keeps it among its decision
    rows: it has a p, the race's p sums to 1 over them, and its starters' p ratios are the base
    world's."""
    touched = late_race_ids(world_late)
    days = world_late.frame.drop_duplicates("race_id").set_index("race_id")["race_date"]
    assert {r for r in touched if days[r] < S.SCORED_FROM}, "premise: late scratches train"
    scored_touched = {r for r in touched if days[r] >= S.SCORED_FROM}
    assert scored_touched, "premise: late scratches are scored"

    for cp in S.CHECKPOINTS:
        base, late = exported(run_board, cp), exported(run_late, cp)
        base = base.astype({"race_id": str, "horse_id": str})
        late = late.astype({"race_id": str, "horse_id": str})

        late_rows = late.loc[late["horse_id"].str.endswith("-HX")]
        assert set(late_rows["race_id"]) == scored_touched, f"T-{cp}: the late scratches' p"
        sums = late.groupby("race_id")["p"].sum().to_numpy(dtype=float)
        np.testing.assert_allclose(sums, 1.0, atol=1e-9, err_msg=f"T-{cp}")

        plain = base.loc[~base["race_id"].isin(touched)].merge(
            late.loc[~late["race_id"].isin(touched)],
            on=["race_id", "horse_id"],
            suffixes=("_base", "_late"),
            validate="1:1",
        )
        assert len(plain) == int((~base["race_id"].isin(touched)).sum()) > 0, cp
        np.testing.assert_allclose(
            plain["p_late"].to_numpy(float),
            plain["p_base"].to_numpy(float),
            rtol=1e-6,
            atol=1e-9,
            err_msg=f"T-{cp}: a late scratch elsewhere moved the fit",
        )

        starters = late.loc[late["race_id"].isin(touched) & ~late["horse_id"].str.endswith("-HX")]
        pair = starters.merge(
            base.loc[base["race_id"].isin(touched)],
            on=["race_id", "horse_id"],
            suffixes=("_late", "_base"),
            validate="1:1",
        )
        assert len(pair) == int(base["race_id"].isin(touched).sum()) > 0, cp
        np.testing.assert_allclose(
            _within_race(np.log(pair["p_late"].to_numpy(float)), pair["race_id"]),
            _within_race(np.log(pair["p_base"].to_numpy(float)), pair["race_id"]),
            rtol=0,
            atol=1e-6,
            err_msg=f"T-{cp}: the starters' p ratios",
        )


def own_settle(rows: pd.DataFrame, k: float) -> tuple[int, int, float]:
    """(bets, refunds, return per 100 yen) of Win 100 yen at p / exp(ln_q_proj) >= k: a winner
    pays win_dividend, a late scratch (starter False) its stake back, any other runner 0."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bet = ratio >= k
    n = int(bet.sum())
    if n == 0:
        return 0, 0, math.nan
    refund = bet & ~rows["starter"].to_numpy(dtype=bool)
    won = bet & rows["won"].to_numpy(dtype=bool)
    paid = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won]))
    return n, int(refund.sum()), 100.0 * (paid + 100.0 * int(refund.sum())) / (100.0 * n)


def test_a_stack_bet_on_a_late_scratch_is_a_refund(run_late, world_late):
    """Every (checkpoint, k) row of the stack settles its bets with a late scratch's stake
    returned: n_bets, n_refunds and the return per 100 yen are the test's own settlement of the
    export, in the table and in the records."""
    table = run_late.result.table
    assert "n_refunds" in table.columns, "the stack's table counts the refunds"
    refunds = dict.fromkeys(S.CHECKPOINTS, 0)
    for row in table.itertuples(index=False):
        cp, k = int(row.checkpoint), float(row.k)
        rows = S.at_checkpoint(world_late.frame, cp, exported(run_late, cp))
        assert S.closest_ratio_gap(rows, k) > 1e-7, "no horse sits on the threshold"
        n, refunded, per_100 = own_settle(rows, k)
        assert row.status == "scored", (cp, k, row.error)
        assert int(row.n_bets) == n and int(row.n_refunds) == refunded, (cp, k)
        if n:
            assert float(row.return_per_100) == pytest.approx(per_100, rel=1e-9), (cp, k)
        refunds[cp] += refunded
    assert all(v > 0 for v in refunds.values()), f"premise: late scratches are bet {refunds}"

    by_key = {(int(r.checkpoint), float(r.k)): r for r in table.itertuples(index=False)}
    for record in row_records(run_late.registry):
        row = by_key[(int(record.params["checkpoint"]), float(record.params["k"]))]
        if int(row.n_bets):
            assert metric(record, "n_refunds") == float(row.n_refunds), record.variant


def test_the_live_fit_keeps_the_races_of_late_scratches(tmp_path, world_board, world_late):
    """The live fit reads the starters too: with late scratches added it fits the same races and
    the same coefficients as the base world's."""

    def live(root: Path, world: S.World) -> dict:
        files = S.write_members(world.members, root / "inputs")
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
            _forbid_holdout(mp)
            path = ensemble().fit_live(
                files, frame=world.frame, spec=spec(), registry=new_registry(root)
            )
        return json.loads(Path(path).read_text(encoding="utf-8"))["checkpoints"]

    base, late = live(tmp_path / "base", world_board), live(tmp_path / "late", world_late)
    for cp in map(str, S.CHECKPOINTS):
        assert late[cp]["n_races"] == base[cp]["n_races"], cp
        assert set(late[cp]["coef"]) == set(base[cp]["coef"])
        for name, value in base[cp]["coef"].items():
            assert late[cp]["coef"][name] == pytest.approx(value, rel=1e-6, abs=1e-9), (cp, name)


def test_the_stack_refuses_a_frame_without_the_starter_column(tmp_path, world_board):
    """Without starter a frame cannot tell a late scratch from a loser: refused before any
    record, member file or fit."""
    frame = world_board.frame.drop(columns=["starter"])
    with pytest.raises(ValueError, match="starter"):
        run_with_frame(tmp_path, world_board, frame)
    assert_refused(tmp_path, new_registry(tmp_path))


# ======================================================================= #1065: the entry points
#
# Contract pinned below (ticket #1065; owner 2026-12-01, "get jumps out of the ensemble"):
#
# - ``_real_inputs(end, v2=False)`` (``horsetrack japan ensemble stack|fit-live``' inputs) returns
#   the frame with a ``surface`` column carried from the card, the store's ``races`` table
#   (``processed/jravan/races.parquet``, the table #811's runs read their surface from), by
#   race_id. Its other inputs are as before: #811's cached mining frame
#   (``market_form_run.load_frame``, faked here: it has no surface) and the member files under
#   ``features/japan/members``.
# - ``horsetrack japan ensemble stack`` and ``fit-live`` take ``--flat-only/--no-flat-only``, on by
#   default. On, they run the family ``<family_id>-flat`` (``japan-ensemble-c4-v1-flat``, with
#   ``--v2`` ``japan-ensemble-c4-v2-flat``), frozen with ``"flat_only": true`` and the members,
#   checkpoints and grids of its base family; no jump race (card surface "jump") enters a fit, an
#   export or a scored row; and a record of the run carries the number excluded under a key naming
#   jumps (the jump races, or their rows). The base families v1 and v2 are never frozen by a flat
#   run. ``--no-flat-only`` runs the base family with its frozen body byte for byte.

V1_FLAT = f"{S.FAMILY}-flat"
V2_BASE = "japan-ensemble-c4-v2"
V2_FLAT = f"{V2_BASE}-flat"


def _fake_cached_frame(frame: pd.DataFrame):
    """#811's cached mining frame as `market_form_run.load_frame` returns it: no surface."""
    assert "surface" not in frame.columns

    def load_frame(*, end, rebuild=False):
        return frame.copy(), {}

    return load_frame


def _cli(app, args: list[str]):
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, f"{args}: exit {result.exit_code}\n{result.output}\n" + repr(
        result.exception
    )
    return result


def _live_fit(data_dir: Path) -> dict:
    pointer = data_dir / "models" / "japan" / "v0" / "current.json"
    entry = json.loads(pointer.read_text(encoding="utf-8"))["ensemble"]
    return json.loads((pointer.parent / Path(entry["fit"]).name).read_text(encoding="utf-8"))


def test_real_inputs_carry_surface_and_flat_only_drops_jumps_in_fit_and_score(
    tmp_path, world_board
):
    module = ensemble()
    from horsetrack.core.eval.registry import default_registry
    from horsetrack.countries.japan.research import market_form_run

    # the frozen v1 and v2 bodies stay byte for byte what they were
    assert body_hash(module.spec_body(module.ensemble_spec())) == GOLDEN_BODY_HASH["v1 default"]
    assert (
        body_hash(module.spec_body(module.ensemble_spec(**module.V2)))
        == GOLDEN_BODY_HASH["v2 default"]
    )
    v1_body = module.spec_body(module.ensemble_spec())

    data_dir = tmp_path / "data"
    frame = world_board.frame
    surfaces = S.write_card(data_dir, frame)
    S.write_members(world_board.members, members_dir(data_dir))
    jumps = {r for r, s in surfaces.items() if s == "jump"}
    flats = {r for r, s in surfaces.items() if s != "jump"}
    assert len(jumps) >= 50 and len(flats) > 3 * len(jumps), "premise: mostly flat, many jumps"
    assert set(surfaces.values()) == {"turf", "dirt", "jump"}
    excluded = S.jump_counts(frame, surfaces)
    n_flat = len(flats)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        mp.setattr(market_form_run, "load_frame", _fake_cached_frame(frame))

        # _real_inputs carries the card's surface onto every row it keeps, every flat row kept
        for v2 in (False, True):
            got = module._real_inputs(None, v2=v2)[0]
            assert "surface" in got.columns, f"v2={v2}: _real_inputs drops surface"
            ids = got["race_id"].astype(str)
            assert (got["surface"].astype(str).to_numpy() == ids.map(surfaces).to_numpy()).all()
            kept = got.loc[ids.isin(flats).to_numpy()]
            assert len(kept) == int(frame["race_id"].isin(flats).sum()), f"v2={v2}: flat rows lost"

        # the stack command, flat only by default: the -flat family, no jump race anywhere
        _cli(module.ensemble_app, ["stack"])
        registry = default_registry("japan")
        frozen = registry.frozen_spec(V1_FLAT)
        assert frozen is not None, f"{V1_FLAT} is not frozen by the default stack run"
        assert frozen.get("flat_only") is True
        for key in ("members", "checkpoints", "k_grid", "grid", "input_groups"):
            assert frozen[key] == v1_body[key], key
        assert registry.frozen_spec_hash(S.FAMILY) is None, "a flat run froze the v1 family"
        exports = [p for p in members_dir(data_dir).glob("*.parquet") if "stack_c4" in p.name]
        assert exports, "the stack wrote no export"
        scored: set[str] = set()
        for path in exports:
            scored |= set(pd.read_parquet(path, columns=["race_id"])["race_id"].astype(str))
        assert not scored & jumps, f"{len(scored & jumps)} jump races in the stack's export"
        assert scored & flats, "premise: the stack scored flat races"
        stack_records = [r for r in registry.records() if r.family_id.startswith(V1_FLAT)]
        assert any("k" in r.params for r in stack_records), "no scored row recorded"
        assert not [r for r in registry.records() if r.family_id == S.FAMILY]
        assert S.recorded_jump_counts(stack_records) & excluded, (
            f"no stack record carries the jump races excluded ({sorted(excluded)})"
        )

        # fit-live, flat only by default: every flat race and no jump race in the fit
        _cli(module.ensemble_app, ["fit-live"])
        fit = _live_fit(data_dir)
        assert fit["family_id"] == V1_FLAT
        for cp in map(str, S.CHECKPOINTS):
            assert fit["checkpoints"][cp]["n_races"] == n_flat, cp
        registry = default_registry("japan")
        live = [r for r in registry.records() if r.family_id.startswith(V1_FLAT)]
        live = [r for r in live if r.family_id.endswith("-live")]
        assert live, "fit-live recorded nothing under the -flat family"
        assert S.recorded_jump_counts(live) & excluded, "no live record carries the count"

        # v2's commands too: the v2 -flat family, its base family untouched
        _cli(module.ensemble_app, ["fit-live", "--v2"])
        fit = _live_fit(data_dir)
        registry = default_registry("japan")
        assert fit["family_id"] == V2_FLAT
        assert registry.frozen_spec(V2_FLAT).get("flat_only") is True
        assert registry.frozen_spec_hash(V2_BASE) is None, "a flat run froze the v2 family"
        for cp in map(str, S.CHECKPOINTS):
            assert fit["checkpoints"][cp]["n_races"] == n_flat, cp

        # --no-flat-only: the historical v1 family, its body as frozen, every race
        _cli(module.ensemble_app, ["fit-live", "--no-flat-only"])
        fit = _live_fit(data_dir)
        registry = default_registry("japan")
        assert fit["family_id"] == S.FAMILY
        assert registry.frozen_spec_hash(S.FAMILY) == GOLDEN_BODY_HASH["v1 default"]
        for cp in map(str, S.CHECKPOINTS):
            assert fit["checkpoints"][cp]["n_races"] == len(surfaces), cp
