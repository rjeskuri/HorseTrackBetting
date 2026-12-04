"""Ticket #1033: the debut and maiden segment stack and its plans, `research/ensemble.py` and
`research/plans_run.py`.

Contract pinned here (the coder implements what these tests call).

In ``horsetrack.countries.japan.research.ensemble``:

- ``EnsembleSpec.segment``: None (the default) or a tuple of (column, value) pairs of
  ``race_types.SEGMENT_COLUMNS``, e.g. (("debut_maiden", "yes"),). ``spec_body`` carries the key
  "segment" only when it is set, so v1's and v2's frozen bodies stay byte for byte what they froze
  (the golden hashes below are sha256 of the sorted, compact JSON of ``spec_body`` on main before
  #1033). The v3 restack (#1027) is not on main yet; its own ticket pins its body.
- ``SEGMENTS``: segment name -> ``ensemble_spec`` keyword overrides. ``SEGMENTS["debut_maiden"]``
  is the family ``japan-ensemble-c4-seg-debut-maiden-v1`` exporting ``stack_seg_debut_maiden_v1``
  (members ``stack_seg_debut_maiden_v1-t<k>``), segment (("debut_maiden", "yes"),), absent
  "zero" (#1026), its members the pointer stack's (``V2``'s) plus ``debut_v1`` (#827) and
  ``comparables_v1`` (#1013), each in an input group (the pointer's members keep theirs).
- ``stack(..., labels=None)`` and ``fit_live(..., labels=None, member_fits=None)``: ``labels`` is
  a table in ``race_types.history_labels``' format (race_id, race_date, checkpoint and every
  segment column, one row per race x checkpoint). With ``spec.segment`` set, the frame's rows at
  T-k are kept only when their race's labels at k match every pair (a race without a labels row
  at k is out) before the members are joined, so the fit, the exported rows, the table, the
  records and the leave-one-out diagnostic hold only those races; a labels table without a
  segment column is a ValueError before any record. Without ``labels`` the run reads
  ``race_types.history_labels`` itself, looked up on the module when it runs. It asks only for the
  years the master frame has, from ``frame.spec.FRAME_START``'s year on. The cached mining frame
  starts in 1987, and the real ``history_labels`` raises FileNotFoundError for a year before the
  master frame. A race with no labels row, such as any race before the master frame starts, is out
  of the segment (review round 1). The tests stand in for ``history_labels`` with a fake.
- ``fit_live(..., member_fits=None)``: ``member_fits`` maps a member stem to its live fit per
  checkpoint, {"11": {...}, "6": {...}} in the shape ``board.ensemble_live`` reads; the fit file's
  "member_fits" carries them. fit_live returns the fit file's path. For a segment spec it never
  touches current.json's "ensemble" entry or any other entry but "ensemble_segments", which gains
  {"debut_maiden": {"segment": [["debut_maiden", "yes"]], "members": [...], "fit": <file name>,
  "provisional": bool}} only when every member fitted has a live fit at every checkpoint;
  otherwise there is no such entry and the run's records name the members without one under the
  key "no_live_fit" (in params or notes: a list, or a comma-separated text).

In ``horsetrack.countries.japan.research.plans_run``:

- ``SEGMENTS["debut_maiden"]``: the ``PlanFamily`` keywords of ``japan-plans-seg-debut-maiden-v1``
  on ``stack_seg_debut_maiden_v1``, its key "against" the pointer's all-race stack
  (``ensemble.V2["stack"]``); ``family_spec(**SEGMENTS["debut_maiden"])`` is frozen before the run
  and names the segment and that stack; v1's and v2's plan specs are unchanged.
- ``run_study(..., **SEGMENTS["debut_maiden"])`` scores ``PLAN_GRID`` (and the placebo twins) at
  T-k only on the races ``race_types.segment_labels`` labels debut_maiden "yes" from their card
  (``RaceInput.race_class``, ``surface``) and T-k board, from the segment stack's p of member
  ``stack_seg_debut_maiden_v1-t<k>`` (a race without it at T-k is not scored there). Its result's
  ``against`` holds one dict per (variant, checkpoint) of the grid, placebo twins excepted:
  "pool", "cover_n", "k", "checkpoint_min", "stack" (the all-race stack), "against_return_per_100"
  (the same plan built from the all-race stack's p, member ``<against>-t<k>``, on exactly the
  races the segment family scored at T-k; None without a bet) and "gain" (the segment variant's
  return per 100 less that; None when either side has no bet). Each variant's record carries its
  gain as a metric. ``ledger`` gets the family's settled tickets as #1023 defines them, and
  ``write_family_ledger`` knows the family (refusing it unfrozen with ``FamilyNotFrozen``).

All data is synthetic (``ensemble_support``'s races and members, ``plans_run_support``'s races
and reference plan maths); registries are temp files and the data directory a temp directory.
The holdout is never opened.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import plans_run_support as P
from day_cap_support import legacy_hash
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash, is_licensed_record
from horsetrack.countries.japan.betting.plans import PLAN_GRID
from horsetrack.countries.japan.frame.spec import FRAME_START
from horsetrack.countries.japan.research import race_types

NAME = "debut_maiden"
SEG_FAMILY = "japan-ensemble-c4-seg-debut-maiden-v1"
SEG_STACK = "stack_seg_debut_maiden_v1"
SEG_PLANS = "japan-plans-seg-debut-maiden-v1"
SEGMENT = (("debut_maiden", "yes"),)
SEGMENT_PAIRS = [("debut_maiden", "yes")]
DEBUT, COMPARABLES = "debut_v1", "comparables_v1"
PRESENT = (S.BOARD, S.FORM, DEBUT)  # the members with an export in these tests
DECLARED = (*PRESENT, COMPARABLES)  # comparables_v1 (#1013) has no export yet

GOLDEN_BODY_HASH = {
    "v1 default": "1f327e1cd3ca8c23ec938663b7e8e90d0237162260e0685663ff907b7c356f04",
    "v1, one grid point": "eb33dba43d9ea543f1886965a4ba816337d19449d21f526876ccbf95ca633263",
    "v2 default": "630130a24d87344446efe68e0b8be30c930893efdaf61b03a6fa632a7ec43a0d",
}
V1_PLANS_HASH = "313e40a354cdb779a4643e68144c9c4cce1764fa081a7f0dc20fa9a566982f2e"
V2_PLANS_HASH = "1574d11c6532183a1c1a5a53822d45ed1991853ae6831c094888887e4cba9c62"


def ensemble():
    # imported here so each test fails on its own while the new names do not exist
    from horsetrack.countries.japan.research import ensemble as module

    return module


def plans_run():
    from horsetrack.countries.japan.research import plans_run as module

    return module


def spec_overrides() -> dict[str, dict]:
    return {
        "v1 default": {},
        "v1, one grid point": {"ridge": (1.0,), "quadratic": (False,)},
        "v2 default": dict(ensemble().V2),
    }


def body_hash(body: dict) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def as_pairs(value) -> list[tuple[str, str]]:
    """A segment as sorted (column, value) pairs, from a mapping or a sequence of pairs."""
    if isinstance(value, dict):
        return sorted((str(k), str(v)) for k, v in value.items())
    return sorted((str(a), str(b)) for a, b in value)


def record_text(record: RunRecord) -> str:
    return json.dumps(
        {"v": record.variant, "p": record.params, "n": record.notes}, default=str, sort_keys=True
    )


def metric(record: RunRecord, name: str) -> float | None:
    values = [m.value for m in record.metrics if m.metric == name]
    assert len(values) <= 1, f"{record.variant} has {len(values)} {name} metrics"
    return values[0] if values else None


def forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the segment stack never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


# =========================================================================== the segment world
#
# ensemble_support's races (one meeting every 28 days, six races a meeting, 2014-06 to 2021-06),
# each race's winner drawn from softmax(ln q + z_board + z_form). The labels: R00, R01 and R02 of
# every meeting are debut or maiden races at both checkpoints, R03 is labelled "unknown" at T-11
# (its class not known yet) and "yes" at T-6, R04 is a class race ("no") and R05 has no labels row.
#
# Members: board_flow_v1 carries the board signal on every race; form_ae_v1 is noise on every
# race; debut_v1 carries the form signal, on the segment's races at their checkpoint only, and
# skips R01 of every fourth meeting (the races it does not cover, kept at logp 0 under absent
# "zero"). So in the segment the debut member is worth about what the form signal is, and the
# all-race form member nothing.

LABEL_PLAN = {
    "R00": ("yes", "yes"),
    "R01": ("yes", "yes"),
    "R02": ("yes", "yes"),
    "R03": ("unknown", "yes"),
    "R04": ("no", "no"),
    "R05": (None, None),  # no labels row at either checkpoint
}
CLASS_GROUP = {"yes": "maiden", "no": "c1", "unknown": "unknown"}


def race_no(race_id: str) -> str:
    return race_id.rsplit("-", 1)[1]


def meeting_no(race_id: str) -> int:
    return int(race_id.split("-", 1)[0][1:])


def label_of(race_id: str, checkpoint: int) -> str | None:
    at11, at6 = LABEL_PLAN[race_no(race_id)]
    return at11 if checkpoint == 11 else at6


@dataclass(frozen=True)
class SegWorld:
    world: S.World
    labels: pd.DataFrame  # history_labels' format
    pairs: frozenset  # (race_id, checkpoint) labelled debut_maiden "yes"
    gap: frozenset  # segment races the debut member does not cover
    members: pd.DataFrame  # the member rows in the export's columns
    days: dict  # race_id -> race day


def seg_members(world: S.World, pairs: frozenset, gap: frozenset) -> pd.DataFrame:
    rows = world.members
    board = rows.loc[rows["member"].str.startswith(f"{S.BOARD}-")]
    form = rows.loc[rows["member"].str.startswith(f"{S.FORM}-")]
    debut = form.assign(member=form["member"].str.replace(S.FORM, DEBUT, regex=False))
    cps = debut["member"].str.rsplit("-t", n=1).str[1].astype(int)
    keep = [
        (race, int(cp)) in pairs and race not in gap
        for race, cp in zip(debut["race_id"].astype(str), cps, strict=True)
    ]
    debut = debut.loc[np.array(keep, dtype=bool)]
    noise = form.copy()
    weight = pd.Series(np.exp(np.random.default_rng(10331).normal(0.0, 1.0, len(noise))))
    weight.index = noise.index
    total = weight.groupby([noise["race_id"], noise["member"]]).transform("sum")
    noise["p"] = (weight / total).to_numpy()
    noise["logp"] = np.log(noise["p"].to_numpy())
    out = pd.concat([board, noise, debut], ignore_index=True)
    return out.loc[:, list(S.EXPORT)]


def make_seg_world() -> SegWorld:
    world = S.make_world(seed=1033, beta_board=1.0, beta_form=1.0)
    races = world.frame.drop_duplicates("race_id")
    days = dict(zip(races["race_id"].astype(str), races["race_date"], strict=True))
    rows = []
    for race_id, day in days.items():
        for cp in S.CHECKPOINTS:
            label = label_of(race_id, cp)
            if label is None:
                continue
            rows.append(
                {
                    "race_id": race_id,
                    "race_date": day,
                    "checkpoint": cp,
                    "class_group": CLASS_GROUP[label],
                    "surface": "turf",
                    "distance_band": "mile",
                    "field_band": "mid",
                    "fav_band": "gt5.0",
                    "going": "good",
                    "venue": "TOK",
                    "handicap": "no",
                    "debut_maiden": label,
                }
            )
    labels = pd.DataFrame(rows, columns=list(race_types.HISTORY_COLUMNS))
    labels = labels.astype({"checkpoint": "int64"})
    pairs = frozenset((r["race_id"], r["checkpoint"]) for r in rows if r["debut_maiden"] == "yes")
    gap = frozenset(r for r in days if race_no(r) == "R01" and meeting_no(r) % 4 == 0)
    return SegWorld(world, labels, pairs, gap, seg_members(world, pairs, gap), days)


@pytest.fixture(scope="module")
def sw() -> SegWorld:
    return make_seg_world()


def write_files(members: pd.DataFrame, folder: Path) -> list[Path]:
    """One file per member stem, both checkpoints in it."""
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for stem in PRESENT:
        rows = members.loc[members["member"].str.startswith(f"{stem}-")].reset_index(drop=True)
        path = folder / f"{stem}.parquet"
        rows.to_parquet(path, index=False)
        files.append(path)
    return files


def segment_races(sw: SegWorld, checkpoint: int, *, scored: bool = False) -> set[str]:
    """The races labelled debut_maiden "yes" at T-k; with `scored`, those of the scored folds."""
    races = {r for r, cp in sw.pairs if cp == checkpoint}
    if scored:
        races = {r for r in races if sw.days[r] >= S.SCORED_FROM}
    return races


def segment_frame(sw: SegWorld) -> pd.DataFrame:
    """The frame as if it had held only the segment's rows: each race at the checkpoints where
    it is labelled debut_maiden "yes"."""
    frame = sw.world.frame
    keep = [
        (race, int(cp)) in sw.pairs
        for race, cp in zip(frame["race_id"].astype(str), frame["checkpoint"], strict=True)
    ]
    return frame.loc[np.array(keep, dtype=bool)].reset_index(drop=True)


def seg_spec(members=PRESENT, **overrides):
    """The segment family's spec on `members`, one grid point, a short bootstrap."""
    module = ensemble()
    return module.ensemble_spec(
        **{
            **module.SEGMENTS[NAME],
            "members": tuple(members),
            "ridge": (1.0,),
            "quadratic": (False,),
            "n_boot": 50,
            **overrides,
        }
    )


@dataclass(frozen=True)
class Run:
    data_dir: Path
    registry: Registry
    result: object


def run_stack(root: Path, frame: pd.DataFrame, spec, files: list[Path], **options) -> Run:
    data_dir = root / "data"
    registry = new_registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        forbid_holdout(mp)
        result = ensemble().stack(
            files, frame=frame, spec=spec, registry=registry, out_dir=data_dir / "reports",
            **options,
        )  # fmt: skip
    return Run(data_dir, registry, result)


def live_fit(root: Path, frame: pd.DataFrame, spec, files: list[Path], **options) -> dict:
    """fit_live into root/data; the JSON of the fit file it returns."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
        forbid_holdout(mp)
        path = ensemble().fit_live(
            files, frame=frame, spec=spec, registry=new_registry(root), **options
        )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def members_dir(run: Run) -> Path:
    return run.data_dir / "features" / "japan" / "members"


def export(run: Run, checkpoint: int) -> pd.DataFrame:
    rows = S.read_export(members_dir(run), f"{SEG_STACK}-t{checkpoint}")
    assert len(rows), f"no {SEG_STACK}-t{checkpoint} rows under {members_dir(run)}"
    return rows.assign(race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str))


def family_records(registry: Registry, family: str = SEG_FAMILY) -> list[RunRecord]:
    return [r for r in registry.records() if r.family_id.startswith(family)]


def row_records(registry: Registry) -> list[RunRecord]:
    return [r for r in family_records(registry) if "k" in r.params and "left_out" not in r.params]


def loo_records(registry: Registry) -> list[RunRecord]:
    return [r for r in family_records(registry) if "left_out" in r.params]


def row_figures(registry: Registry) -> dict:
    return {
        (int(r.params["checkpoint"]), float(r.params["k"])): (
            metric(r, "n_bets"),
            metric(r, "return_per_100"),
            metric(r, "log_loss_gain"),
        )
        for r in row_records(registry)
    }


def close(a, b) -> bool:
    return (a is None and b is None) or (
        a is not None and b is not None and a == pytest.approx(b, rel=1e-6, abs=1e-9)
    )


# =========================================================================== the segment stack


def test_the_segment_stack_fits_and_scores_only_debut_and_maiden_races(tmp_path, sw):
    """The segment stack keeps a race at T-k only when it is labelled debut_maiden "yes" at k:
    its export, its rows, its table and its leave-one-out diagnostic are those of a stack that
    never saw another race (the frame cut to the segment's rows), settled on those rows alone,
    and its live fit is fitted on the segment's races only. A labels table without the segment's
    column is refused before any record."""
    frame = sw.world.frame
    seg11, seg6 = segment_races(sw, 11), segment_races(sw, 6)
    assert seg11 < seg6, "premise: R03 is in the segment at T-6 only"
    every = set(frame["race_id"].astype(str))
    assert len(every - seg6) >= len(every) // 3, "premise: many races are out of the segment"

    spec = seg_spec()
    assert as_pairs(spec.segment) == SEGMENT_PAIRS
    assert spec.family_id == SEG_FAMILY and spec.stack == SEG_STACK and spec.absent == "zero"
    files = write_files(sw.members, tmp_path / "inputs")
    seg = run_stack(tmp_path / "seg", frame, spec, files, labels=sw.labels)
    ref_spec = dataclasses.replace(spec, segment=None)
    ref = run_stack(tmp_path / "ref", segment_frame(sw), ref_spec, files)

    # the export: the segment's races of the scored folds at T-k, nothing else, as the reference
    for cp in S.CHECKPOINTS:
        want = segment_races(sw, cp, scored=True)
        assert len(want) >= 40, f"premise: T-{cp} scores enough segment races"
        got = export(seg, cp)
        assert set(got["race_id"]) == want, f"T-{cp}: the export's races"
        rows = S.at_checkpoint(frame, cp, got)
        at_cp = frame.loc[(frame["checkpoint"] == cp) & frame["race_id"].isin(sorted(want))]
        assert len(rows) == len(got) == len(at_cp), f"T-{cp}: every runner of the segment's races"
        sums = got.groupby("race_id")["p"].sum().to_numpy()
        np.testing.assert_allclose(sums, 1.0, atol=1e-9)
        both = got.merge(
            export(ref, cp), on=["race_id", "horse_id"], suffixes=("_seg", "_ref"), validate="1:1"
        )
        assert len(both) == len(got), f"T-{cp}: the reference covers other rows"
        np.testing.assert_allclose(
            both["p_seg"].to_numpy(float), both["p_ref"].to_numpy(float), rtol=1e-6, atol=1e-9
        )

    # the rows: settled on the segment's rows only, as the harness scores a member
    rows = row_records(seg.registry)
    keys = sorted((int(r.params["checkpoint"]), float(r.params["k"])) for r in rows)
    assert keys == sorted((cp, float(k)) for cp in S.CHECKPOINTS for k in spec.k_grid)
    for r in rows:
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        scored = S.at_checkpoint(frame, cp, export(seg, cp))
        assert S.closest_ratio_gap(scored, k) > 1e-9, "premise: no ratio sits on k"
        n_bets, ret = S.settle(scored, k)
        assert metric(r, "n_bets") == n_bets, r.variant
        if n_bets:
            assert metric(r, "return_per_100") == pytest.approx(ret, rel=1e-9), r.variant
        assert metric(r, "log_loss_gain") == pytest.approx(S.mean_gain(scored), abs=1e-9)
        assert is_licensed_record(r), r.variant
    got_rows, want_rows = row_figures(seg.registry), row_figures(ref.registry)
    assert got_rows.keys() == want_rows.keys() and got_rows
    for key, figures in got_rows.items():
        assert all(close(a, b) for a, b in zip(figures, want_rows[key], strict=True)), key

    # the table and D16's diagnostic count the segment's races only
    table, loo = seg.result.table, seg.result.loo
    for cp in S.CHECKPOINTS:
        n = len(segment_races(sw, cp, scored=True))
        assert set(table.loc[table["checkpoint"] == cp, "n_races"].astype(int)) == {n}, cp
        assert set(loo.loc[loo["checkpoint"] == cp, "n_races"].astype(int)) == {n}, cp
    pairs = sorted(zip(loo["checkpoint"].astype(int), loo["left_out"].astype(str), strict=True))
    assert pairs == sorted((cp, m) for cp in S.CHECKPOINTS for m in PRESENT)
    both = loo.merge(ref.result.loo, on=["checkpoint", "left_out"], suffixes=("_seg", "_ref"))
    assert len(both) == len(loo)
    np.testing.assert_allclose(
        both["gain_delta_seg"].to_numpy(float), both["gain_delta_ref"].to_numpy(float), atol=1e-9
    )
    recorded = sorted((int(r.params["checkpoint"]), str(r.params["left_out"])) for r in
                      loo_records(seg.registry))  # fmt: skip
    assert recorded == sorted((cp, m) for cp in S.CHECKPOINTS for m in PRESENT)

    # the live fit: every development race of the segment at T-k, no other
    seg_fit = live_fit(tmp_path / "live-seg", frame, spec, files, labels=sw.labels)
    ref_fit = live_fit(tmp_path / "live-ref", segment_frame(sw), ref_spec, files)
    for cp in map(str, S.CHECKPOINTS):
        got, want = seg_fit["checkpoints"][cp], ref_fit["checkpoints"][cp]
        assert got["n_races"] == want["n_races"] == len(segment_races(sw, int(cp))), cp
        assert set(got["coef"]) == set(want["coef"]), cp
        for name, value in want["coef"].items():
            assert got["coef"][name] == pytest.approx(value, rel=1e-6, abs=1e-9), (cp, name)

    # labels without the segment's column: refused before any record or export
    bare = tmp_path / "bare"
    with pytest.raises(ValueError):
        run_stack(bare, frame, spec, files, labels=sw.labels.drop(columns=["debut_maiden"]))
    assert new_registry(bare).records() == []
    assert not list((bare / "data").rglob(f"{SEG_STACK}*"))


# =========================================================================== labels not given
#
# Without `labels`, stack and fit_live read race_types.history_labels for the frame's years. The
# master frame starts on frame.spec.FRAME_START (2003-10-04): it has no year file before that year,
# and the real history_labels raises FileNotFoundError ("<frame dir>/runners/spine/1987.parquet is
# missing") for such a year. The command's frame is #811's cached mining frame, from 1987. So the
# frame here is the world's frame with one meeting copied onto days before the master frame
# starts (and onto 2003-06-01, a year the master frame has but a day before its first). `Master`
# stands in for history_labels: it gives the world's labels for the years asked, and raises as the
# real one does for a year before FRAME_START's.

EARLY_DAYS = (date(1987, 1, 4), date(1995, 6, 4), date(2002, 12, 1), date(2003, 6, 1))


class Master:
    """race_types.history_labels over a master frame holding `labels`' races, its first year
    FRAME_START's; `asked` the years asked for, in order."""

    def __init__(self, labels: pd.DataFrame) -> None:
        self.labels = labels
        self.asked: list[int] = []

    def __call__(self, years, *, checkpoints=(11, 6)) -> pd.DataFrame:
        wanted = sorted({int(y) for y in years})
        self.asked += wanted
        before = [y for y in wanted if y < FRAME_START.year]
        if before:
            raise FileNotFoundError(
                f"<frame dir>/runners/spine/{before[0]}.parquet is missing (master frame from "
                f"{FRAME_START.isoformat()})"
            )
        year = pd.to_datetime(self.labels["race_date"]).dt.year
        cps = {int(k) for k in checkpoints}
        keep = year.isin(wanted) & self.labels["checkpoint"].isin(sorted(cps))
        return self.labels.loc[keep.to_numpy()].reset_index(drop=True)


def early_frame(sw: SegWorld) -> pd.DataFrame:
    """The world's frame after copies of its first meeting's races on each of EARLY_DAYS (new
    meeting, race and horse ids, pre-reform era). No member and no labels row covers them."""
    frame = sw.world.frame
    meeting = str(frame["meeting_id"].iloc[0])
    first = frame.loc[frame["meeting_id"].astype(str) == meeting]
    copies = []
    for i, day in enumerate(EARLY_DAYS):
        name = f"E{i:02d}-{day.isoformat()}"
        copies.append(
            first.assign(
                race_id=first["race_id"].astype(str).str.replace(meeting, name, regex=False),
                horse_id=first["horse_id"].astype(str).str.replace(meeting, name, regex=False),
                meeting_id=name,
                race_date=[day] * len(first),
                era_pre_reform=np.ones(len(first), dtype=bool),
            )
        )
    return pd.concat([*copies, frame], ignore_index=True)


def test_without_labels_the_run_labels_only_the_years_the_master_frame_has(tmp_path, sw):
    """With labels None, stack and fit_live read history_labels only for years from
    FRAME_START's on. They never ask for a year the master frame lacks, which raises
    FileNotFoundError in the real reader. The races before the master frame starts have no labels
    row, so they are out of the segment, though R00 to R02 of their meeting would be labelled
    "yes". The export, the rows and the live fit are those of the same run given the world's
    labels on the world's frame."""
    frame = early_frame(sw)
    early = set(frame["race_id"].astype(str)) - set(sw.world.frame["race_id"].astype(str))
    assert len(early) == len(EARLY_DAYS) * S.RACES_PER_MEETING, "premise: the copied races"
    assert any(label_of(r, 11) == "yes" for r in early), "premise: labelled, they would be in"
    assert min(EARLY_DAYS) < FRAME_START, "premise: races before the master frame"
    spec = seg_spec()
    files = write_files(sw.members, tmp_path / "inputs")

    master = Master(sw.labels)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(race_types, "history_labels", master)
        seg = run_stack(tmp_path / "seg", frame, spec, files)
        seg_fit = live_fit(tmp_path / "live-seg", frame, spec, files)
    assert master.asked, "the run never read the labels"
    lacking = sorted({y for y in master.asked if y < FRAME_START.year})
    assert not lacking, f"asked for {lacking}, years before the master frame"

    ref = run_stack(tmp_path / "ref", sw.world.frame, spec, files, labels=sw.labels)
    ref_fit = live_fit(tmp_path / "live-ref", sw.world.frame, spec, files, labels=sw.labels)
    for cp in S.CHECKPOINTS:
        got = export(seg, cp)
        assert not set(got["race_id"]) & early, f"T-{cp}: a race before the master frame"
        assert set(got["race_id"]) == segment_races(sw, cp, scored=True), f"T-{cp}"
        both = got.merge(
            export(ref, cp), on=["race_id", "horse_id"], suffixes=("_seg", "_ref"), validate="1:1"
        )
        assert len(both) == len(got), f"T-{cp}"
        np.testing.assert_allclose(
            both["p_seg"].to_numpy(float), both["p_ref"].to_numpy(float), rtol=1e-6, atol=1e-9
        )
    got_rows, want_rows = row_figures(seg.registry), row_figures(ref.registry)
    assert got_rows.keys() == want_rows.keys() and got_rows
    for key, figures in got_rows.items():
        assert all(close(a, b) for a, b in zip(figures, want_rows[key], strict=True)), key
    for cp in map(str, S.CHECKPOINTS):
        got, want = seg_fit["checkpoints"][cp], ref_fit["checkpoints"][cp]
        assert got["n_races"] == want["n_races"] == len(segment_races(sw, int(cp))), cp
        assert set(got["coef"]) == set(want["coef"]), cp
        for name, value in want["coef"].items():
            assert got["coef"][name] == pytest.approx(value, rel=1e-6, abs=1e-9), (cp, name)


def test_spec_bodies_are_unchanged_without_a_segment(tmp_path):
    """The frozen families hold: v1's and v2's spec bodies (golden hashes) and v1's and v2's plan
    specs are unchanged, a spec has no segment by default and its body no "segment" key, with
    #1026's and #1051's keys too. A segment enters the body as its own key and moves nothing
    else; the segment family's body carries it and absent "zero"."""
    module = ensemble()
    for name, overrides in spec_overrides().items():
        default = module.ensemble_spec(**overrides)
        assert default.segment is None, name
        spelt = module.ensemble_spec(**overrides, segment=None)
        for spec in (default, spelt):
            body = module.spec_body(spec)
            assert "segment" not in body, name
            assert body_hash(body) == GOLDEN_BODY_HASH[name], name
            others = module.spec_body(dataclasses.replace(spec, absent="zero"), flat_only=True)
            assert "segment" not in others, name

    registry = new_registry(tmp_path)
    for name, overrides in spec_overrides().items():
        plain = module.spec_body(module.ensemble_spec(**overrides))
        with_segment = module.spec_body(module.ensemble_spec(**overrides, segment=SEGMENT))
        assert as_pairs(with_segment["segment"]) == SEGMENT_PAIRS, name
        assert {k: v for k, v in with_segment.items() if k != "segment"} == plain, name
        assert body_hash(with_segment) != GOLDEN_BODY_HASH[name], name
        family = f"test-1033-{name.replace(' ', '-').replace(',', '')}"
        assert registry.freeze_family(family, with_segment) == body_hash(with_segment)
        assert as_pairs(registry.frozen_spec(family)["segment"]) == SEGMENT_PAIRS

    seg = module.ensemble_spec(**module.SEGMENTS[NAME])
    body = module.spec_body(seg)
    assert as_pairs(body["segment"]) == SEGMENT_PAIRS
    assert body.get("absent") == "zero"
    without = module.spec_body(dataclasses.replace(seg, segment=None))
    assert {k: v for k, v in body.items() if k != "segment"} == without

    pr = plans_run()
    # the frozen bodies, less the research cap a family frozen now records (#1162)
    assert legacy_hash(pr.family_spec()) == V1_PLANS_HASH, "the frozen v1 plan spec changed"
    assert legacy_hash(pr.family_spec(**pr.V2)) == V2_PLANS_HASH, "the frozen v2 plan spec changed"
    seg_plans = pr.family_spec(**pr.SEGMENTS[NAME])
    assert seg_plans["family_id"] == SEG_PLANS
    text = json.dumps(seg_plans, default=str)
    assert SEG_STACK in text and module.V2["stack"] in text and "debut_maiden" in text
    assert _spec_hash(seg_plans) not in (V1_PLANS_HASH, V2_PLANS_HASH)


def test_segment_members_join_beside_the_all_race_members(tmp_path, sw):
    """The frozen segment spec stacks the pointer stack's members plus debut_v1 and
    comparables_v1 under absent "zero". Run on member files without comparables_v1: the debut
    member joins beside the all-race members (each in D16's diagnostic, the debut member carrying
    the planted signal), the races it does not cover are kept, and comparables_v1 is recorded
    missing with its reason (on the result, a failed record and the report), changing nothing
    else."""
    module = ensemble()
    full = module.ensemble_spec(**module.SEGMENTS[NAME])
    pointer = module.ensemble_spec(**module.V2)
    assert full.family_id == SEG_FAMILY and full.stack == SEG_STACK
    assert as_pairs(full.segment) == SEGMENT_PAIRS and full.absent == "zero"
    assert full.checkpoints == pointer.checkpoints
    assert len(full.members) == len(set(full.members))
    assert set(full.members) == set(pointer.members) | {DEBUT, COMPARABLES}
    groups, pointer_groups = dict(full.groups), dict(pointer.groups)
    for stem in pointer.members:
        assert groups[stem] == pointer_groups[stem], stem
    assert groups[COMPARABLES] in module.INPUT_GROUPS
    frozen_body = module.spec_body(full)
    assert frozen_body["members"] == list(full.members)

    files = write_files(sw.members, tmp_path / "inputs")
    run = run_stack(tmp_path / "declared", sw.world.frame, seg_spec(DECLARED), files,
                    labels=sw.labels)  # fmt: skip
    present = run_stack(tmp_path / "present", sw.world.frame, seg_spec(PRESENT), files,
                        labels=sw.labels)  # fmt: skip

    # comparables_v1: recorded missing, never silently dropped
    missing = dict(run.result.missing)
    assert set(missing) == {COMPARABLES}, missing
    reason = missing[COMPARABLES]
    assert isinstance(reason, str) and reason.strip()
    failed = [
        r
        for r in family_records(run.registry)
        if r.status == "failed" and COMPARABLES in record_text(r)
    ]
    assert failed, "no failed record names comparables_v1"
    assert any(reason in record_text(r) for r in failed)
    report = Path(run.result.report).read_text(encoding="utf-8")
    assert COMPARABLES in report and reason in report
    frozen = run.registry.frozen_spec(SEG_FAMILY)
    assert frozen is not None and frozen["members"] == list(DECLARED)
    assert as_pairs(frozen["segment"]) == SEGMENT_PAIRS and frozen.get("absent") == "zero"

    # the debut member beside the all-race members: each stacked, the debut one worth its signal
    loo = [r for r in loo_records(run.registry) if r.status == "scored"]
    keys = sorted((int(r.params["checkpoint"]), str(r.params["left_out"])) for r in loo)
    assert keys == sorted((cp, m) for cp in S.CHECKPOINTS for m in PRESENT)
    for r in loo:
        delta, left_out = metric(r, "gain_delta"), str(r.params["left_out"])
        assert delta is not None and math.isfinite(delta), r.variant
        if left_out in (DEBUT, S.BOARD):
            assert delta > 0.1, f"{r.variant}: the planted signal, delta {delta}"
        else:
            assert abs(delta) < 0.05, f"{r.variant}: the noise member, delta {delta}"

    # absent "zero": the races the debut member does not cover stay; the missing member is inert
    for cp in S.CHECKPOINTS:
        want = segment_races(sw, cp, scored=True)
        uncovered = set(sw.gap) & want
        assert uncovered, f"premise: T-{cp} scores races the debut member does not cover"
        got = export(run, cp)
        assert set(got["race_id"]) == want, f"T-{cp}"
        both = got.merge(
            export(present, cp), on=["race_id", "horse_id"], suffixes=("_d", "_p"), validate="1:1"
        )
        assert len(both) == len(got)
        np.testing.assert_allclose(
            both["p_d"].to_numpy(float), both["p_p"].to_numpy(float), rtol=1e-6, atol=1e-9
        )


# =========================================================================== the segment plans
#
# plans_run_support's races with their card's class: A1, B1 and B2 are maiden or debut races, A2
# and C1 class races; the unscored races (before every fold, without a fit, a holdout day) stay
# unscored. The segment stack's p (made of the reference's decoy numbers) is in the export for
# every race but C1, and for B2 at T-6 only; the all-race stack's (the reference's stack numbers)
# for every race at both checkpoints; v1's stack carries the decoy numbers too (never read).

SEG_CLASS = {
    "A1": "MAIDEN",
    "A2": "C1",
    "B1": "DEBUT",
    "B2": "MAIDEN",
    "C1": "G3",
    "PRE": "MAIDEN",
    "NOORD": "DEBUT",
    "NOFIT": "MAIDEN",
    "HELD": "MAIDEN",
}
PLAN_SEGMENT = ("A1", "B1", "B2")
NO_SEG_P = frozenset({("B2", 11)})
SCORED_PAIRS = frozenset(
    (n, ck) for n in PLAN_SEGMENT for ck in P.CHECKPOINTS if (n, ck) not in NO_SEG_P
)


def plan_races() -> list:
    order = ("PRE", "A1", "HELD", "A2", "NOORD", "B1", "B2", "NOFIT", "C1")
    return [dataclasses.replace(P.make_race(n), race_class=SEG_CLASS[n]) for n in order]


def plan_oof(against: str) -> pd.DataFrame:
    rows = []
    for name in P.CARD:
        for row in P.oof_rows(name):
            stem, ck = row["member"].rsplit("-t", 1)
            ck = int(ck)
            if stem == P.STACK:  # the reference's stack numbers: the all-race stack
                rows.append({**row, "member": f"{against}-t{ck}"})
            elif name != "C1" and (name, ck) not in NO_SEG_P:  # the decoy numbers
                rows.append({**row, "member": f"{SEG_STACK}-t{ck}"})
                rows.append({**row, "member": f"{P.STACK}-t{ck}"})
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = pd.to_datetime(frame["member_train_end"]).astype("datetime64[ns]")
    return frame


def seg_reading(extra: tuple[str, ...] = ()):
    names = set(PLAN_SEGMENT) | set(extra)
    return P.reading(
        p_on=lambda n, ck: (P.DECOY, n, ck) if n in names and (n, ck) not in NO_SEG_P else None
    )


def against_reading(pairs):
    return P.reading(p_on=lambda n, ck: (P.STACK, n, ck) if (n, ck) in pairs else None)


def per_100(staked: float, returned: float) -> float | None:
    return None if staked <= 0 else 100.0 * returned / staked


def plan_key(row) -> tuple:
    k = None if row["k"] is None else float(row["k"])
    return (row["pool"], row["cover_n"], k, int(row["checkpoint_min"]))


def test_segment_plans_are_paired_with_the_all_race_stacks_plans_on_the_same_races(tmp_path):
    """japan-plans-seg-debut-maiden-v1: every PLAN_GRID variant at T-11 and T-6 scored on the
    debut and maiden races only, from the segment stack's p; each paired with the same variant
    built from the pointer's all-race stack's p on exactly the races the segment family scored
    at that checkpoint (the reference's own plan maths on both sides); each gain on its variant's
    record; the family's tickets handed to its ledger, on those races only, totalling its rows."""
    seg_table = P.ref_table(seg_reading())
    against_table = P.ref_table(against_reading(SCORED_PAIRS))
    # premises: each wrong reading gives another table
    assert not P.same_table(seg_table, P.ref_table(seg_reading(extra=("A2",)))), "A2 scored"
    assert not P.same_table(
        against_table, P.ref_table(against_reading(SCORED_PAIRS | {("B2", 11)}))
    ), "the all-race stack on B2 at T-11, where the segment family scored nothing"
    every = {(n, ck) for n in P.SCORED for ck in P.CHECKPOINTS}
    assert not P.same_table(against_table, P.ref_table(against_reading(every))), "all races"
    assert not P.same_table(against_table, seg_table), "v1's stack read as the all-race one"
    gains = {}
    for key, seg_v in seg_table.items():
        s, a = per_100(seg_v[3], seg_v[4]), per_100(*against_table[key][3:5])
        gains[key] = None if s is None or a is None else s - a
    assert sum(1 for g in gains.values() if g is not None and abs(g) > 1e-6) >= 40

    pr = plans_run()
    names = pr.SEGMENTS[NAME]
    against = names["against"]
    assert names["family_id"] == SEG_PLANS and names["stack"] == SEG_STACK
    assert against == ensemble().V2["stack"], "the pointer's all-race stack"
    registry = P.temp_registry(tmp_path / "reg")
    registry.freeze_family(SEG_PLANS, pr.family_spec(**names))
    handed: list[pd.DataFrame] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(P.DATA_VAR, str(tmp_path / "data"))
        forbid_holdout(mp)
        result = pr.run_study(
            races=plan_races(),
            oof_p=plan_oof(against),
            nowcast_for=P.fold_nowcasts().nowcast_for,
            ordering_for=P.ordering_folds().for_date,
            registry=registry,
            out_dir=tmp_path / "data" / "reports",
            seed=P.SEED,
            n_boot=P.N_BOOT,
            ledger=handed.append,
            **names,
        )

    # the family's rows: every variant and its placebo twin, the plain ones the segment's table
    rows = {}
    for row in result.rows:
        key = (*plan_key(row), bool(row["placebo"]))
        assert key not in rows, f"{key} is two rows"
        assert row["family_id"] == SEG_PLANS
        rows[key] = row
    assert set(rows) == {(*P.key_of(s, ck), pl) for s in PLAN_GRID for ck in P.CHECKPOINTS
                         for pl in (False, True)}  # fmt: skip
    for key, want in seg_table.items():
        row = rows[(*key, False)]
        got = (row["n_bets"], row["n_tickets"], row["n_meetings"])
        assert got == want[:3], key
        assert P.same((row["staked_yen"], row["returned_yen"]), want[3:]), key

    # the pairing: the same variant on the all-race stack, on the same races
    paired = {}
    for entry in result.against:
        if entry.get("placebo"):
            continue
        key = plan_key(entry)
        assert key not in paired, f"{key} is paired twice"
        paired[key] = entry
    assert set(paired) == set(seg_table), "every variant x checkpoint is paired"
    for key, entry in paired.items():
        assert entry["stack"] == against, key
        want = per_100(*against_table[key][3:5])
        assert P.same((entry["against_return_per_100"],), (want,)), (key, entry, want)
        assert P.same((entry["gain"],), (gains[key],)), (key, entry, gains[key])

    # the records: one per variant x checkpoint, its gain over the all-race stack on it
    records = registry.records(SEG_PLANS)
    assert len(records) == 2 * len(PLAN_GRID) * len(P.CHECKPOINTS)
    for record in records:
        p = record.params
        if p["placebo"]:
            continue
        gain = gains[(p["pool"], p["cover_n"], None if p["k"] is None else float(p["k"]),
                      int(p["checkpoint_min"]))]  # fmt: skip
        if gain is not None:
            assert any(math.isclose(m.value, gain, rel_tol=1e-9, abs_tol=1e-9)
                       for m in record.metrics), record.variant  # fmt: skip

    # the ledger: the family's tickets on the segment's scored races, totalling each row
    assert handed, "run_study handed no ticket to the ledger"
    ledger = pd.concat(handed, ignore_index=True)
    ids = {P.race_id(n): n for n in P.CARD}
    bet_on = {(ids[str(r)], int(ck)) for r, ck in zip(ledger["race_id"], ledger["checkpoint"],
                                                      strict=True)}  # fmt: skip
    assert bet_on <= SCORED_PAIRS, sorted(bet_on - SCORED_PAIRS)
    for row in result.rows:
        mine = ledger.loc[ledger["option_id"].astype(str) == f"{SEG_PLANS}/{row['variant']}"]
        if not row["n_bets"]:
            assert mine.empty, row["variant"]
            continue
        assert (mine["family_id"].astype(str) == SEG_PLANS).all()
        assert float(mine["stake"].sum()) == pytest.approx(row["staked_yen"]), row["variant"]
        assert float(mine["paid"].sum()) == pytest.approx(row["returned_yen"]), row["variant"]
        assert mine["race_id"].nunique() == row["n_bets"], row["variant"]
        assert len(mine) == row["n_tickets"], row["variant"]

    # the ledger command knows the family: refused only because it is not frozen there
    with pytest.raises(pr.FamilyNotFrozen):
        pr.write_family_ledger(SEG_PLANS, registry=P.temp_registry(tmp_path / "unfrozen"))


# =========================================================================== the live entry

BEFORE = {
    "win": "win_calibration-abc.json",
    "ordering": "ordering-abc.json",
    "nowcast": "nowcast-abc.json",
    "member": {"DEBUT": {"fit": "member-debut.json", "k": 1.5}},
    "ensemble": {
        "members": [S.BOARD, "board_crosspool_v1", S.FORM],
        "fit": "ensemble-0123456789ab.json",
        "provisional": True,
    },
}
OLD_FIT = '{"model": "ensemble_c4", "fit_id": "0123456789ab"}\n'
LIVE_CASES = {
    # case: (member stem -> the checkpoints with a live fit, the members lacking one)
    "no member has a live fit": ({}, set(PRESENT)),
    "debut_v1 has none": ({S.BOARD: (11, 6), S.FORM: (11, 6)}, {DEBUT}),
    "debut_v1 has one at T-11 only": ({S.BOARD: (11, 6), S.FORM: (11, 6), DEBUT: (11,)}, {DEBUT}),
    "form_ae_v1 has none": ({S.BOARD: (11, 6), DEBUT: (11, 6)}, {S.FORM}),
    "every member has one": ({m: (11, 6) for m in PRESENT}, set()),
}


def member_live_fit(stem: str, checkpoint: int) -> dict:
    """A member's live fit at one checkpoint, in the shape board.ensemble_live reads."""
    rng = np.random.default_rng([1033, checkpoint, len(stem)])
    features = [f"{stem}_x{i}" for i in range(2)]
    return {
        "features": features,
        "mean": [float(v) for v in rng.normal(0.0, 0.3, 2)],
        "std": [float(v) for v in rng.uniform(0.5, 2.0, 2)],
        "beta": [float(v) for v in rng.normal(0.0, 0.6, 2)],
        "era": 0.0,
    }


def lacking(records: list[RunRecord]) -> set[str] | None:
    """The members the records name under "no_live_fit" (params or notes); None if none does."""
    found: set[str] | None = None
    for record in records:
        for where in (record.params, record.notes or {}):
            if "no_live_fit" not in where:
                continue
            value = where["no_live_fit"]
            names = value.split(",") if isinstance(value, str) else list(value)
            found = (found or set()) | {str(n).strip() for n in names if str(n).strip()}
    return found


def test_no_live_entry_while_a_member_lacks_a_live_fit(tmp_path, sw):
    """The segment's live entry in current.json ('ensemble_segments' -> 'debut_maiden') is written
    only when every member fitted has a live fit at T-11 and T-6; otherwise there is none and the
    run's records name the members without one. Either way the fit is on the segment's races, the
    'ensemble' entry, its fit file and every other entry of the pointer are untouched."""
    files = write_files(sw.members, tmp_path / "inputs")
    spec = seg_spec()
    counts = {str(cp): len(segment_races(sw, cp)) for cp in S.CHECKPOINTS}
    for case, (given, without) in LIVE_CASES.items():
        root = tmp_path / case.replace(" ", "-").replace("_", "-")
        folder = root / "data" / "models" / "japan" / "v0"
        folder.mkdir(parents=True)
        pointer = folder / "current.json"
        pointer.write_text(json.dumps(BEFORE), encoding="utf-8")
        (folder / BEFORE["ensemble"]["fit"]).write_text(OLD_FIT, encoding="utf-8")
        fits = {m: {str(k): member_live_fit(m, k) for k in ks} for m, ks in given.items()}
        registry = new_registry(root)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
            forbid_holdout(mp)
            path = ensemble().fit_live(
                files,
                frame=sw.world.frame,
                spec=spec,
                registry=registry,
                labels=sw.labels,
                member_fits=fits or None,
            )

        path = Path(path)
        assert path.is_file() and path.resolve().parent == folder.resolve(), case
        body = json.loads(path.read_text(encoding="utf-8"))
        for cp, n in counts.items():
            assert body["checkpoints"][cp]["n_races"] == n, (case, cp)
        names = json.loads(pointer.read_text(encoding="utf-8"))
        rest = {k: v for k, v in names.items() if k != "ensemble_segments"}
        assert rest == BEFORE, f"{case}: a segment fit changed the pointer's other entries"
        assert (folder / BEFORE["ensemble"]["fit"]).read_text(encoding="utf-8") == OLD_FIT
        records = family_records(registry)
        assert records, f"{case}: the live fit is not a registry record"
        segments = names.get("ensemble_segments") or {}
        if without:
            assert segments.get(NAME) is None, f"{case}: a live entry while {without} lack a fit"
            assert lacking(records) == without, (case, lacking(records))
            continue
        entry = segments[NAME]
        assert set(entry) >= {"segment", "members", "fit", "provisional"}, entry
        assert entry["segment"] == [list(pair) for pair in SEGMENT], entry
        assert sorted(entry["members"]) == sorted(PRESENT)
        assert entry["provisional"] is True, "board and form groups only"
        assert Path(entry["fit"]).name == path.name
        assert not lacking(records), (case, lacking(records))
        for stem in PRESENT:
            assert body["member_fits"][stem] == fits[stem], stem
        assert body.get("absent") == "zero"
