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
