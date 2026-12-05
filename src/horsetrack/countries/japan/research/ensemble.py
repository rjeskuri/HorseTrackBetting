"""The first members stacked in the C4 meta-model, provisional (#812; epic #790, owner's
decisions 2 and 6): the family `japan-ensemble-c4-v1` and its member `stack_c4_v1`.

The inputs are mining-harness members (`research/mining.py`'s export, `models.stacking`'s long
format: race_id, horse_id, member, logp, p, member_fold, member_train_end), named `<stem>-t<k>`
for each stem of `EnsembleSpec.members` and checkpoint k, and the harness frame (one row per
race x horse x checkpoint: race_id, horse_id, race_date, meeting_id, checkpoint, won, ln_q_final,
ln_q_proj, win_dividend, era_pre_reform, starter). #1067: a row at T-k is a decision row, `starter`
False for a runner on the T-k field scratched after T-k; the stack fits on the starters (a race
with a late scratch stays in the fit), predicts every decision row, and a bet on a late scratch is
a refund (`mining.win_bets`), counted in the table's n_refunds and the records' metric n_refunds.

`stack(member_files, *, frame, spec, registry, out_dir)`, per checkpoint:

- level 2: the frame's rows at T-k joined to the members' `<stem>-t<k>` predictions
  (`stacking.join_members`), the folds the walk-forward folds of config/folds.yaml on those rows;
- refuses before any freeze, record or file: a missing column, a repeated row, a holdout day, a
  bad k grid, an `out_dir` inside the repository (`LicensedOutputInRepo`), a member prediction a
  fold uses without provenance, in-sample for its row or trained past the train_end of the fold
  scoring it (`stacking.InvalidProvenance`, from `check_level2` over every fold), and a checkpoint
  where no fold's joined training window meets D9's minimum (`stacking.IneligibleFold`). The folds
  scored are the ones that meet it, each held to `check_level2` again;
- freezes `spec.family_id` with `spec_body(spec)` (members, input groups, grid, folds, bets);
- per grid point (ridge x quadratic, each its own variant, no inner split) fits the offset C4
  meta-model (`models.meta`: u = ln q + sum alpha_k(era) m_k, the era_pre_reform interaction
  when a fold's training rows hold both eras) on each fold's training rows at ln_q_final through
  `meta.oof_predictions`, and predicts its test rows at ln_q_proj;
- writes the first grid point's out-of-fold p as the member `stack_c4_v1` (members
  `stack_c4_v1-t<k>`, `features/japan/members/stack_c4_v1-t<k>.parquet`), itself a valid member;
- records, per grid point and k, the Win rows as the harness scores a member (`mining._settle`,
  `mining._gain`) in `spec.family_id`, and D16's diagnostic, the first grid point's gain minus
  the gain of the same stack without each member, in `<family_id>-loo`; every record is licensed
  (the members are built on JRA-VAN) and the report goes through `write_report`.

`fit_live(member_files, *, frame, spec, registry)` fits the first grid point on every development
row per checkpoint (the same refusals, one fold over every row), writes
`models/japan/v0/ensemble-<id>.json` (the coefficients per checkpoint and each member's live fit,
null while a member supplies none) and sets the pointer `current.json`'s "ensemble" entry
{members, fit, provisional}, its other entries untouched; `provisional` is true while the members
cover fewer than the four input groups of epic #790. One record per checkpoint in
`<family_id>-live`.

#835's v2, `ensemble_spec(**V2)`: the family `japan-ensemble-c4-v2` exporting `stack_c4_v2`
(`EnsembleSpec.stack`), its members every mining member stem and every #813 gradient-boosting
variant `gbm_<variant>_v1`, each in an input group. A spec member with no rows in the member files
at one of the checkpoints is missing: `stack` and `fit_live` run on the members present, each
missing stem and its reason on `StackResult.missing`, a failed record of the family, the report
and the fit file; the pointer's "ensemble" entry names the members fitted and is provisional
unless they cover the four groups. The fit file keeps the pointer's earlier "ensemble" entry as
`previous_ensemble` (the rollback entry, null when there was none).

#1051's `flat_only=True` on `stack` and `fit_live` (owner 2026-12-01, "get jumps out of the
ensemble"): the frame needs a `surface` column (else ValueError before any record), its rows with
surface "jump" are dropped before the members are joined, and the frozen body carries
"flat_only": True; left False (the default) the body has no such key and is byte-for-byte what v1
and v2 froze. With it, every record carries the jump races left out on its notes
("jump_races_excluded", #1065).

#1026's `EnsembleSpec.absent` ("drop", the default, or "zero"), `stacking.join_members`' mode in
`stack` and `fit_live`: under "zero" a race a member does not cover is kept with that member's
logp 0.0. The frozen body and the live fit's JSON carry "absent" only when it is not "drop", so
v1's and v2's bodies and every earlier fit file are unchanged; `board.ensemble_live` reads it.

#1033's segment stacks, `EnsembleSpec.segment` ((column, value) pairs of
`race_types.SEGMENT_COLUMNS`, None by default): `stack` and `fit_live` take `labels` in
`race_types.history_labels`' format (read from the master frame when None, for the frame's years
from `frame.spec.FRAME_START`'s on: the master frame has none earlier, so an earlier race has no
labels row and is out) and keep the frame's rows at T-k only for races labelled every pair at k,
before the members are joined; labels without
a segment column are a ValueError before any record. The frozen body carries "segment" only when
it is set. `SEGMENTS["debut_maiden"]` is `japan-ensemble-c4-seg-debut-maiden-v1`, exporting
`stack_seg_debut_maiden_v1`: v2's members plus `comparables_v1` (#1013; `debut_v1` is already
one), absent "zero". A segment's `fit_live` leaves the "ensemble" entry alone: it sets
current.json's "ensemble_segments" -> {<name>: {segment, members, fit, provisional}} only when
every member fitted has a live fit at every checkpoint (`member_fits`, stem -> {"11": ..., "6":
...}, written to the fit file's "member_fits"), else its records name them under "no_live_fit".

`horsetrack japan ensemble stack|fit-live [--v2 | --segment <name>]` runs both on the real frame
(#811's cached mining frame with each race's `surface` from the store's jravan `races` table,
#1065) and the member files under the data directory. They are flat only by default (#1065,
`--flat-only/--no-flat-only`): the family `<family_id>-flat` (`flat_family`; a segment's too),
frozen with the base family's body plus "flat_only": True, its export under the base family's
member name (`stack_c4_v1`, `stack_c4_v2`, `stack_seg_debut_maiden_v1`, the stacks plans-run
reads); `--no-flat-only` runs the base family as frozen. Each export carries who wrote it in its
parquet schema metadata (`EXPORT_KEY`: the family and "flat_only"; `write_export`,
`export_provenance`), so a reader refuses the other run's export (plans-run's `load_stack`); an
export without it predates #1065 and is never flat only. Nothing here places or sizes a bet.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.frame.spec import FRAME_START
from horsetrack.countries.japan.models import meta, stacking
from horsetrack.countries.japan.research import ensemble_gbm, mining, race_types
from horsetrack.countries.japan.studies.meta import D9_MIN_SEASONS

COUNTRY = "japan"
TICKET = 812
FAMILY = "japan-ensemble-c4-v1"
STACK = "stack_c4_v1"
SOURCES = mining.SOURCES  # the members are built on JRA-VAN boards (D21)
ERA = mining.ERA
INPUT_GROUPS = ("board", "form", "jrdb", "same-day")  # epic #790's four input groups
GROUPS = (("board_flow_v1", "board"), ("form_ae_v1", "form"))
JUMP = "jump"  # the surface of a jump race (`jra.official_card._surface`, jravan races.surface)
FLAT = "-flat"  # #1065: the suffix of a flat-only family's id
JUMP_NOTE = "jump_races_excluded"  # #1065: the notes key of the jump races a flat run left out
CARD_SOURCE = "jravan"  # the store copy whose `races` table gives each race's surface (#811's)
EXPORT_KEY = b"horsetrack.export"  # #1065: the export's schema metadata key naming who wrote it
REQUIRED = mining.CONFIRM_REQUIRED
EXPORT = mining.EXPORT
FOLD = mining.WALK_FORWARD
METHOD = (
    "per checkpoint, the frame's rows at T-k joined to the members <stem>-t<k> "
    "(models.stacking.join_members); per walk_forward fold of config/folds.yaml whose joined "
    "training window meets D9, the offset C4 meta-model (models.meta, form offset, members' logp, "
    "the era_pre_reform interaction when the training rows hold both eras, ridge on the member "
    "terms) fitted at ln_q_final on the training rows and its test rows predicted at ln_q_proj"
)
FOLD_POLICY = (
    "every fold's provenance checked; the folds whose joined training window meets D9 are scored, "
    "a checkpoint with none is refused"
)
LOO = "the first grid point's log-loss gain minus that of the same stack without the member"
MISSING = (
    "a member with no rows <stem>-t<k> in the member files at some checkpoint is missing at every "
    "checkpoint: the stack runs on the members present, and the missing one is a failed record of "
    "the family with its reason, never silently dropped"
)

# #835: every member stem with its input group; the gradient-boosting variants (#813) are fitted
# on the board-flow and market-form features with ln q from the board, and count in "board"
V2_GROUPS = (
    ("board_flow_v1", "board"),
    ("board_crosspool_v1", "board"),
    ("board_absorption_v1", "board"),
    ("draw_v1", "board"),
    ("form_ae_v1", "form"),
    ("debut_v1", "form"),
    ("layoff_v1", "form"),
    ("jrdb_v1", "jrdb"),
    ("same_day_v1", "same-day"),
    *(
        (f"gbm_{v.name}_v1", "board")
        for v in ensemble_gbm.variants(ensemble_gbm.GbmSpec(features=()))
    ),
)
V2 = {
    "family_id": "japan-ensemble-c4-v2",
    "ticket": 835,
    "stack": "stack_c4_v2",
    "members": tuple(stem for stem, _ in V2_GROUPS),
    "groups": V2_GROUPS,
    "seed": 835,
}
# #1033: a race type with its own members gets its own stack, on the races labelled with it at the
# checkpoint; debut and maiden races: v2's members plus the comparables member (#1013, form)
SEGMENTS = {
    "debut_maiden": {
        "family_id": "japan-ensemble-c4-seg-debut-maiden-v1",
        "ticket": 1033,
        "stack": "stack_seg_debut_maiden_v1",
        "members": tuple(dict.fromkeys((*V2["members"], "debut_v1", "comparables_v1"))),
        "groups": (*V2_GROUPS, ("comparables_v1", "form")),
        "segment": (("debut_maiden", race_types.YES),),
        "absent": "zero",
        "seed": 1033,
    }
}


@dataclass(frozen=True, kw_only=True)
class EnsembleSpec:
    """The stack's pre-registered spec; the first (ridge, quadratic) point is the member."""

    family_id: str = FAMILY
    ticket: int = TICKET
    stack: str = STACK  # the exported member's stem
    members: tuple[str, ...] = ("board_flow_v1", "form_ae_v1")
    groups: tuple[tuple[str, str], ...] = GROUPS  # member stem -> input group
    checkpoints: tuple[int, ...] = (11, 6)
    k_grid: tuple[float, ...] = (1.1, 1.25, 1.5, 2.0)
    ridge: tuple[float, ...] = (1.0, 10.0, 100.0)
    quadratic: tuple[bool, ...] = (False, True)
    seed: int = TICKET
    n_boot: int = 1000
    absent: str = "drop"  # #1026: stacking.join_members' mode for a member not covering a race
    segment: tuple[tuple[str, str], ...] | None = None  # #1033: race_types' (column, value) pairs

    def __post_init__(self) -> None:
        if not isinstance(self.absent, str) or self.absent not in stacking.ABSENT_MODES:
            raise ValueError(f"absent must be one of {stacking.ABSENT_MODES}, got {self.absent!r}")
        if self.segment is not None:
            pairs = tuple(tuple(p) for p in self.segment)
            known = all(
                len(p) == 2 and p[0] in race_types.SEGMENT_COLUMNS and isinstance(p[1], str)
                for p in pairs
            )
            if not pairs or not known or len({p[0] for p in pairs}) != len(pairs):
                raise ValueError(
                    "segment must be distinct (column, value) pairs of "
                    f"{race_types.SEGMENT_COLUMNS}, got {self.segment!r}"
                )
            object.__setattr__(self, "segment", pairs)
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError(f"members must be distinct and at least one, got {self.members}")
        groups = dict(self.groups)
        unknown = [m for m in self.members if groups.get(m) not in INPUT_GROUPS]
        if unknown:
            raise ValueError(f"members {unknown} have no input group among {INPUT_GROUPS}")
        if not self.checkpoints or len(set(self.checkpoints)) != len(self.checkpoints):
            raise ValueError(f"the checkpoints are empty or repeat one: {self.checkpoints}")
        ks = [float(k) for k in self.k_grid]
        if not ks or len(set(ks)) < len(ks) or not all(math.isfinite(k) and k > 0 for k in ks):
            raise ValueError(f"the k grid must be distinct positive numbers, got {self.k_grid}")
        ridges = [float(r) for r in self.ridge]
        if not ridges or not all(math.isfinite(r) and r >= 0 for r in ridges):
            raise ValueError(f"the ridge grid must be non-negative numbers, got {self.ridge}")
        if not self.quadratic or not all(isinstance(q, bool) for q in self.quadratic):
            raise ValueError(f"the quadratic grid must be bools, got {self.quadratic}")
        if len(set(self.grid())) != len(self.grid()):
            raise ValueError("the grid repeats a (ridge, quadratic) point")
        if isinstance(self.n_boot, bool) or not isinstance(self.n_boot, int) or self.n_boot < 1:
            raise ValueError(f"n_boot must be a positive integer, got {self.n_boot!r}")

    def grid(self) -> list[tuple[float, bool]]:
        """The (ridge, quadratic) points in order; the first is the exported member."""
        return [(float(r), bool(q)) for r in self.ridge for q in self.quadratic]

    def provisional(self) -> bool:
        """Fewer than the four input groups among the members."""
        groups = dict(self.groups)
        return len({groups[m] for m in self.members}) < len(INPUT_GROUPS)

    def with_members(self, members: Sequence[str]) -> EnsembleSpec:
        """The same spec on `members` (the ones present); ValueError when there is none."""
        if not members:
            raise ValueError(f"{self.family_id}: no member of {list(self.members)} has an export")
        return dataclasses.replace(self, members=tuple(members))


def ensemble_spec(**overrides) -> EnsembleSpec:
    """The family's default spec; `overrides` replace its fields."""
    return EnsembleSpec(**overrides)


def flat_family(spec: EnsembleSpec) -> EnsembleSpec:
    """#1065: the flat-only family of `spec`, `<family_id>-flat`, every other field the same."""
    return dataclasses.replace(spec, family_id=f"{spec.family_id}{FLAT}")


def spec_body(spec: EnsembleSpec, *, flat_only: bool = False) -> dict:
    """The spec as frozen on `spec.family_id` (plain JSON). `flat_only` (#1051) adds the key
    "flat_only": True, `spec.absent` other than "drop" (#1026) the key "absent" and a
    `spec.segment` (#1033) the key "segment"; left at their defaults the body has none of them, as
    v1 and v2 froze it."""
    groups = dict(spec.groups)
    body = {
        "ticket": spec.ticket,
        "stage": "stack",
        "members": list(spec.members),
        "member_names": "<stem>-t<checkpoint>",
        "input_groups": {m: groups[m] for m in spec.members},
        "groups_needed": list(INPUT_GROUPS),
        "provisional": spec.provisional(),
        "checkpoints": [int(c) for c in spec.checkpoints],
        "k_grid": [float(k) for k in spec.k_grid],
        "grid": {"ridge": [float(r) for r in spec.ridge], "quadratic": list(spec.quadratic)},
        "exported": {
            "member": spec.stack,
            "ridge": spec.grid()[0][0],
            "quadratic": spec.grid()[0][1],
        },
        "model": {"form": "offset", "segment_cols": [ERA], "fit_price": "ln_q_final"},
        "predict_price": "ln_q_proj",
        "method": METHOD,
        "folds": dataclasses.asdict(load_country_scheme(COUNTRY))
        | {"policy": FOLD_POLICY, "d9_min_seasons": D9_MIN_SEASONS},
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "bets": mining.BETS,
        "diagnostic": LOO,
        "missing_members": MISSING,
        "comparators": {"crowd": mining.COMPARATORS["crowd"]},
    }
    if flat_only:
        body["flat_only"] = True
    if spec.absent != "drop":
        body["absent"] = spec.absent
    if spec.segment is not None:
        body["segment"] = [list(pair) for pair in spec.segment]
    return body


def segment_name(segment: Sequence[Sequence[str]]) -> str:
    """The `SEGMENTS` name of a segment, else its pairs as 'column=value' joined by '+'."""
    pairs = tuple(tuple(p) for p in segment)
    for name, overrides in SEGMENTS.items():
        if overrides["segment"] == pairs:
            return name
    return "+".join(f"{column}={value}" for column, value in pairs)


@dataclass(frozen=True)
class StackResult:
    """One row per (grid point, checkpoint, k): ridge, quadratic, checkpoint, k, member, n_bets,
    n_refunds, return_per_100, ci_lo, ci_hi, log_loss_gain, n_meetings, n_races; the LOO table
    (checkpoint, left_out, gain, gain_without, gain_delta); the exported member files, the report
    and the missing members (stem -> reason)."""

    table: pd.DataFrame
    loo: pd.DataFrame
    members: dict[str, Path]
    report: Path
    missing: dict[str, str] = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------- inputs


def _refuse(
    frame: pd.DataFrame, spec: EnsembleSpec, out_dir: Path | None, flat_only: bool = False
) -> None:
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"the frame lacks the columns {missing}")
    if flat_only and "surface" not in frame.columns:
        raise ValueError("flat_only needs the frame's surface column; it has none")
    for column in ("won", ERA, mining.STARTER):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; every row needs it")
    if frame.duplicated(["race_id", "horse_id", "checkpoint"]).any():
        raise ValueError("the frame repeats a (race_id, horse_id, checkpoint)")
    days = sorted({mining._as_day(v) for v in pd.unique(frame["race_date"])})
    held = [d for d in days if is_holdout_day(COUNTRY, d)]
    if held:
        raise ValueError(f"{len(held)} holdout days in the frame (first {held[0]}): refused")
    if out_dir is not None and is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository and built on {SOURCES}")


def _flat(frame: pd.DataFrame, flat_only: bool) -> tuple[pd.DataFrame, int | None]:
    """The frame without its jump races (`surface` "jump") and how many races that left out when
    `flat_only`, else the frame as given and None."""
    if not flat_only:
        return frame, None
    if "surface" not in frame.columns:
        raise ValueError("flat_only needs the frame's surface column; it has none")
    jump = frame["surface"].to_numpy() == JUMP
    n_jumps = int(frame.loc[jump, "race_id"].nunique())
    return frame.loc[~jump].reset_index(drop=True), n_jumps


def noting_jumps(records: Sequence[RunRecord], n_jumps: int | None) -> list[RunRecord]:
    """#1065: the records with the jump races a flat run left out on their notes (`JUMP_NOTE`);
    as given when `n_jumps` is None (not flat only)."""
    if n_jumps is None:
        return list(records)
    return [
        dataclasses.replace(r, notes=dict(r.notes or {}) | {JUMP_NOTE: str(n_jumps)})
        for r in records
    ]


def _segment(frame: pd.DataFrame, spec: EnsembleSpec, labels: pd.DataFrame | None) -> pd.DataFrame:
    """The frame's rows at T-k of the races labelled every (column, value) of `spec.segment` at k
    (a race without a labels row at k is out); the frame as given without a segment. `labels` is
    `race_types.history_labels`' format, read when None for the frame's years the master frame has
    (FRAME_START's on; an earlier race has no labels row, so it is out); ValueError when it lacks a
    column the segment needs."""
    if spec.segment is None:
        return frame
    if labels is None:
        years = {mining._as_day(v).year for v in pd.unique(frame["race_date"])}
        years = {y for y in years if y >= FRAME_START.year}
        labels = race_types.history_labels(years, checkpoints=spec.checkpoints)
    need = ["race_id", "checkpoint", *(column for column, _ in spec.segment)]
    lacking = [c for c in need if c not in labels.columns]
    if lacking:
        raise ValueError(f"the labels lack the columns {lacking}; the segment needs {need}")
    ok = np.ones(len(labels), dtype=bool)
    for column, value in spec.segment:
        ok &= np.asarray(labels[column].to_numpy(dtype=object) == value, dtype=bool)
    cps = labels["checkpoint"].to_numpy(dtype="int64")
    keep = pd.MultiIndex.from_arrays([labels["race_id"].astype(str).to_numpy()[ok], cps[ok]])
    rows = pd.MultiIndex.from_arrays(
        [frame["race_id"].astype(str).to_numpy(), frame["checkpoint"].to_numpy(dtype="int64")]
    )
    return frame.loc[rows.isin(keep)].reset_index(drop=True)


def read_members(member_files: Sequence[Path | str], names: Sequence[str]) -> pd.DataFrame:
    """The rows of members `names` in the files, column-scoped to the export's columns that each
    file has (a missing provenance column stays missing for `join_members` to refuse)."""
    parts = []
    for path in member_files:
        have = set(pq.read_schema(path).names)
        if "member" not in have:
            raise ValueError(f"{path} has no member column: not a member file")
        columns = [c for c in EXPORT if c in have]
        parts.append(
            pd.read_parquet(path, columns=columns, filters=[("member", "in", list(names))])
        )
    if not parts:
        return pd.DataFrame(columns=list(EXPORT))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(
        race_id=out["race_id"].astype(str),
        horse_id=out["horse_id"].astype(str),
        member=out["member"].astype(str),
    )


def present_members(
    member_files: Sequence[Path | str], spec: EnsembleSpec
) -> tuple[EnsembleSpec, dict[str, str]]:
    """`spec` on the members whose `<stem>-t<k>` rows the files hold at every checkpoint, and
    the others (stem -> the reason it is missing); reads only the member column."""
    held: set[str] = set()
    for path in member_files:
        if "member" not in pq.read_schema(path).names:
            raise ValueError(f"{path} has no member column: not a member file")
        column = pq.read_table(path, columns=["member"]).column("member")
        held.update(str(v) for v in column.unique().to_pylist() if v is not None)
    present, missing = [], {}
    for stem in spec.members:
        lacking = [f"{stem}-t{cp}" for cp in spec.checkpoints if f"{stem}-t{cp}" not in held]
        if lacking:
            missing[stem] = (
                f"no out-of-fold export: the {len(member_files)} member files hold no rows of "
                f"{', '.join(lacking)}"
            )
        else:
            present.append(stem)
    return spec.with_members(present), missing


@dataclass(frozen=True, eq=False)
class _Level:
    checkpoint: int
    level2: stacking.Level2  # its folds the scored (D9-eligible) ones
    windows: list[stacking.FoldWindow]


def _carried(frame: pd.DataFrame) -> list[str]:
    """`REQUIRED` and the spine columns the day cap orders by (#1066), the checkpoint board's
    `win_odds` the protocol-2 odds-matched null bands by (#1148) and the race's Win
    `payout_rate` stack v3's rule projects its dividend with (#1160), when the frame has them."""
    extra = (*day_cap.SPINE, "win_odds", "payout_rate")
    return [*REQUIRED, *(c for c in extra if c in frame.columns and c not in REQUIRED)]


def _level1(frame: pd.DataFrame, checkpoint: int) -> pd.DataFrame:
    rows = frame.loc[frame["checkpoint"].to_numpy() == checkpoint, _carried(frame)]
    return rows.assign(
        race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str)
    ).reset_index(drop=True)


def _stems(level2: stacking.Level2, spec: EnsembleSpec, checkpoint: int) -> pd.DataFrame:
    """The level-2 frame with each member's column named by its stem."""
    return level2.frame.rename(columns={f"{m}-t{checkpoint}": m for m in spec.members})


def _levels(member_files, frame: pd.DataFrame, spec: EnsembleSpec) -> list[_Level]:
    """Per checkpoint, the joined level 2 on the D9-eligible folds, after every check; the
    members' rows are read a checkpoint at a time."""
    scheme = load_country_scheme(COUNTRY)
    out = []
    for cp in spec.checkpoints:
        preds = read_members(member_files, [f"{m}-t{cp}" for m in spec.members])
        level1 = _level1(frame, cp)
        folds = walk_forward(level1["race_date"], scheme=scheme) if len(level1) else []
        level2 = stacking.join_members(
            level1, folds, preds, members=[f"{m}-t{cp}" for m in spec.members], absent=spec.absent
        )
        stacking.check_level2(level2, min_seasons=0.0)  # provenance, on every fold
        windows = stacking.fold_windows(level2)
        kept = [f for f, w in zip(level2.folds, windows, strict=True) if w.eligible]
        if not kept:
            detail = "; ".join(f"{w.test_start} trains on {w.years:.2f} seasons" for w in windows)
            raise stacking.IneligibleFold(
                f"T-{cp}: no fold's joined training window meets D9's {D9_MIN_SEASONS} seasons "
                f"({detail or 'no fold at all'})"
            )
        level2 = dataclasses.replace(level2, folds=kept)
        out.append(_Level(cp, level2, stacking.check_level2(level2)))
        del preds
    return out


# --------------------------------------------------------------------------- the stack


def _complete(race: np.ndarray, ok: np.ndarray) -> np.ndarray:
    return mining._complete(pd.factorize(race)[0], ok)


def _meta_spec(train: pd.DataFrame, members: Sequence[str], ridge: float, quadratic: bool):
    era = train[ERA].to_numpy(dtype=bool)
    both = bool(era.any() and not era.all())
    return meta.MetaSpec(
        list(members),
        quadratic=quadratic,
        segment_cols=[ERA] if both else [],
        form="offset",
        ridge=ridge,
    )


def _fit(train: pd.DataFrame, members: Sequence[str], ridge: float, quadratic: bool):
    """The offset meta-model on the training races' starters, priced in full at ln_q_final (a
    race with a runner scratched after T-k stays on its starters, #1067); with no member, None
    (the crowd alone)."""
    if not members:
        return None
    ok = mining._fit_rows(
        pd.factorize(train["race_id"].to_numpy())[0],
        np.isfinite(train["ln_q_final"].to_numpy(float)),
        mining.starters(train),
    )
    rows = train.loc[ok]
    return meta.fit_meta(rows, _meta_spec(rows, members, ridge, quadratic))


@dataclass(frozen=True)
class _Failed:
    """A fold whose fit failed: it predicts nothing, and the run goes on."""

    error: str


def _predict(fit, test: pd.DataFrame) -> np.ndarray:
    """p per test row at ln_q_proj; NaN on a race not projected in full or a failed fit."""
    ln_proj = test["ln_q_proj"].to_numpy(dtype=float)
    race = test["race_id"].to_numpy()
    ok = _complete(race, np.isfinite(ln_proj))
    out = np.full(len(test), np.nan)
    if not ok.any() or isinstance(fit, _Failed):
        return out
    q = np.exp(ln_proj[ok])
    if fit is None:
        codes = pd.factorize(race[ok])[0]
        out[ok] = q / np.bincount(codes, weights=q)[codes]
    else:
        out[ok] = fit.predict(test.loc[ok], q)
    return out


def _oof(
    rows: pd.DataFrame, folds: list[Fold], members, ridge: float, quadratic: bool
) -> tuple[np.ndarray, list[str]]:
    """`meta.oof_predictions` of the stack over the folds, and one note per failed fold."""
    failed: list[str] = []

    def fit(train: pd.DataFrame):
        try:
            return _fit(train, members, ridge, quadratic)
        except Exception as exc:  # a failed fold predicts nothing; the run goes on
            failed.append(f"{type(exc).__name__}: {exc}")
            return _Failed(failed[-1])

    return meta.oof_predictions(rows, folds, fit, _predict).to_numpy(), failed


def _scored_rows(rows: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    keep = np.isfinite(p)
    out = rows.loc[keep, ["race_id", "horse_id", "meeting_id", "won", "ln_q_final", "ln_q_proj"]]
    return out.assign(
        p=p[keep],
        win_dividend=rows.loc[keep, "win_dividend"].to_numpy(float),
        **{mining.STARTER: mining.starters(rows)[keep]},
    ).reset_index(drop=True)


def _export(rows: pd.DataFrame, p: np.ndarray, level: _Level, stack_name: str) -> pd.DataFrame:
    """The out-of-fold p in the member format, member_fold and member_train_end its stack fold's."""
    fold_name = np.full(len(rows), None, dtype=object)
    train_end = np.full(len(rows), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for fold in level.level2.folds:
        test = np.asarray(fold.test_idx, dtype=int)
        fold_name[test] = fold.test_start.isoformat()
        train_end[test] = np.datetime64(fold.train_end, "ns")
    keep = np.isfinite(p)
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].to_numpy()[keep],
            "horse_id": rows["horse_id"].to_numpy()[keep],
            "member": f"{stack_name}-t{level.checkpoint}",
            "logp": np.log(p[keep]),
            "p": p[keep],
            "member_fold": fold_name[keep],
            "member_train_end": train_end[keep],
        }
    )


def write_export(export: pd.DataFrame, path: Path, *, family_id: str, flat_only: bool) -> Path:
    """`mining._write_member`'s atomic write of a member export, with who wrote it in the parquet
    schema metadata (#1065, `EXPORT_KEY`): {"family_id": family_id, "flat_only": flat_only}."""
    table = pa.Table.from_pandas(export, preserve_index=False)
    mark = json.dumps({"family_id": family_id, "flat_only": bool(flat_only)}, sort_keys=True)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), EXPORT_KEY: mark.encode("utf-8")}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def export_provenance(path: Path | str) -> dict | None:
    """#1065: who wrote the export at `path`, {"family_id", "flat_only"} (`write_export`); None
    for an export without the mark, written before #1065 and so never flat only."""
    raw = (pq.read_schema(path).metadata or {}).get(EXPORT_KEY)
    return None if raw is None else json.loads(raw)


def _row(base: dict, rows: pd.DataFrame, k: float, spec: EnsembleSpec, gain: float) -> dict:
    out = base | {"k": float(k), "log_loss_gain": gain}
    try:
        out |= mining._settle(rows, k, n_boot=spec.n_boot, level=mining._ci_level(), seed=spec.seed)
        return out | {"status": "scored", "error": ""}
    except Exception as exc:  # a k that cannot be settled is a failed record
        return out | dict(mining._NO_BET) | {"status": "failed", "error": f"{exc}"}


def _record(
    spec, family, variant, params, metrics, status, notes, sha, *, folds="walk_forward:d9-eligible"
) -> RunRecord:
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=family,
        variant=variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds=dict(mining.DECISION_ROWS_BUILD),
        sources=SOURCES,
        fold_scheme=folds,
        components={"harness": "research/ensemble.py", "model": "models/meta.py"},
        params=params,
        metrics=tuple(metrics),
        status=status,
        notes=notes or None,
    )


def _row_records(table: pd.DataFrame, spec: EnsembleSpec, spec_hash: str, sha: str):
    level, searched = mining._ci_level(), len(spec.grid())
    for r in table.itertuples(index=False):
        cp = int(r.checkpoint)
        params = {
            "run": "real",
            "checkpoint": cp,
            "k": float(r.k),
            "member": f"{spec.stack}-t{cp}",
            "ridge": float(r.ridge),
            "quadratic": bool(r.quadratic),
            "exported": bool(r.exported),
            "selection": f"predicted_final@T-{cp}",
            "pool": mining.POOL,
            "stake_yen": int(mining.STAKE),
            "ci_level": level,
            "variants_searched": searched,
            "spec_hash": spec_hash,
        }
        metrics: list[FoldMetric] = []
        if r.status == "scored":
            n_bets, n_races = int(r.n_bets), int(r.n_races)
            if math.isfinite(r.log_loss_gain):
                metrics.append(
                    FoldMetric(FOLD, "log_loss_gain", float(r.log_loss_gain), None, None, n_races)
                )
            metrics.append(FoldMetric(FOLD, "n_bets", float(n_bets), None, None, n_bets))
            if n_bets > 0:
                metrics.append(
                    FoldMetric(
                        FOLD,
                        "return_per_100",
                        float(r.return_per_100),
                        float(r.ci_lo),
                        float(r.ci_hi),
                        n_bets,
                    )
                )
                metrics.append(
                    FoldMetric(FOLD, "n_meetings", float(r.n_meetings), None, None, n_bets)
                )
                metrics.append(mining.refund_metric(FOLD, r))
        notes = {"folds": str(r.folds)} | ({"error": str(r.error)} if r.status == "failed" else {})
        variant = (
            f"{spec.stack}@T-{cp}|ridge{float(r.ridge)!r}|quad{int(r.quadratic)}|k{float(r.k)!r}"
        )
        yield _record(spec, spec.family_id, variant, params, metrics, str(r.status), notes, sha)


def _loo_records(loo: pd.DataFrame, spec: EnsembleSpec, spec_hash: str, sha: str):
    ridge, quadratic = spec.grid()[0]
    for r in loo.itertuples(index=False):
        cp = int(r.checkpoint)
        params = {
            "checkpoint": cp,
            "left_out": str(r.left_out),
            "member": f"{spec.stack}-t{cp}",
            "ridge": ridge,
            "quadratic": quadratic,
            "spec_hash": spec_hash,
        }
        metrics = []
        if math.isfinite(r.gain_delta):
            n = int(r.n_races)
            metrics = [
                FoldMetric(FOLD, "gain_delta", float(r.gain_delta), None, None, n),
                FoldMetric(FOLD, "gain_without", float(r.gain_without), None, None, n),
            ]
        status = "scored" if metrics else "failed"
        variant = f"{spec.stack}@T-{cp}|without-{r.left_out}"
        yield _record(spec, f"{spec.family_id}-loo", variant, params, metrics, status, None, sha)


def _missing_records(spec: EnsembleSpec, missing: dict[str, str], spec_hash: str, sha: str):
    """One failed record of the family per missing member, its reason on params and notes."""
    groups = dict(spec.groups)
    for stem, reason in missing.items():
        params = {
            "member": f"{spec.stack}-t<k>",
            "missing_member": stem,
            "input_group": groups[stem],
            "checkpoints": [int(c) for c in spec.checkpoints],
            "reason": reason,
            "spec_hash": spec_hash,
        }
        notes = {"missing": stem, "reason": reason}
        variant = f"{spec.stack}|missing-{stem}"
        yield _record(spec, spec.family_id, variant, params, [], "failed", notes, sha)


def _gain(rows: pd.DataFrame) -> float:
    try:
        return mining._gain(rows)
    except Exception:  # a diagnostic: NaN when the final price cannot score the races
        return math.nan


def _fmt(value) -> str:
    return mining._fmt(value)


def _report(spec, table, loo, levels, ids, missing) -> str:
    lines = [
        f"# Ensemble stack: {spec.family_id} (#{spec.ticket})",
        "",
        f"- method: {METHOD}",
        f"- members stacked: {', '.join(spec.members)}; provisional: {spec.provisional()}",
        f"- bets: {mining.BETS}; k grid {', '.join(f'{float(k):g}' for k in spec.k_grid)}",
        f"- grid: {spec.grid()} (the first is the exported member {spec.stack})",
        f"- registry runs: {len(ids)}",
    ]
    if spec.segment is not None:
        lines.append(
            f"- segment {segment_name(spec.segment)}: only the races labelled "
            f"{', '.join(f'{c} {v}' for c, v in spec.segment)} at the checkpoint (race_types)"
        )
    lines += [f"- missing member {stem}: {reason}" for stem, reason in missing.items()]
    for level in levels:
        folds = ", ".join(f"{w.test_start} ({w.years:.2f} seasons)" for w in level.windows)
        lines.append(f"- T-{level.checkpoint} scored folds: {folds}")
    lines += [
        "",
        "| ridge | quad | T-k | k | status | bets | refunds | return per ¥100 | lo | hi | "
        "LL gain |",
        "|" + "---|" * 11,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.ridge:g} | {r.quadratic} | {int(r.checkpoint)} | {float(r.k):g} | {r.status} | "
            f"{int(r.n_bets)} | {int(r.n_refunds)} | {_fmt(r.return_per_100)} | {_fmt(r.ci_lo)} "
            f"| {_fmt(r.ci_hi)} | {_fmt(r.log_loss_gain)} |"
        )
    lines += [
        "",
        "## Leave one member out (D16)",
        "",
        "| T-k | left out | gain | without | delta |",
    ]
    lines.append("|---|---|---|---|---|")
    for r in loo.itertuples(index=False):
        lines.append(
            f"| {int(r.checkpoint)} | {r.left_out} | {_fmt(r.gain)} | {_fmt(r.gain_without)} | "
            f"{_fmt(r.gain_delta)} |"
        )
    return "\n".join(lines) + "\n"


def _members_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "members"


def stack(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: EnsembleSpec,
    registry: Registry,
    out_dir: Path | str,
    flat_only: bool = False,
    labels: pd.DataFrame | None = None,
) -> StackResult:
    """The out-of-fold stack of `spec.members` (see the module docstring); `flat_only` (#1051)
    leaves every jump race (frame `surface` "jump") out and freezes "flat_only": True; a
    `spec.segment` (#1033) keeps only its races at each checkpoint by `labels`."""
    out_dir = Path(out_dir)
    _refuse(frame, spec, out_dir, flat_only)
    frame, n_jumps = _flat(_segment(frame, spec, labels), flat_only)
    declared = spec
    spec, missing = present_members(member_files, declared)
    levels = _levels(member_files, frame, spec)
    spec_hash = registry.freeze_family(declared.family_id, spec_body(declared, flat_only=flat_only))

    rows_out: list[dict] = []
    loo_out: list[dict] = []
    written: dict[str, Path] = {}
    grid = spec.grid()
    for level in levels:
        cp = level.checkpoint
        data = _stems(level.level2, spec, cp)
        folds = level.level2.folds
        notes = "; ".join(f"{w.test_start} trained to {w.train_end}" for w in level.windows)
        full_gain = math.nan
        for i, (ridge, quadratic) in enumerate(grid):
            p, failed = _oof(data, folds, spec.members, ridge, quadratic)
            scored = _scored_rows(data, p)
            gain = _gain(scored)
            if i == 0:
                full_gain = gain
                name = f"{spec.stack}-t{cp}"
                written[name] = write_export(
                    _export(data, p, level, spec.stack),
                    _members_dir() / f"{name}.parquet",
                    family_id=declared.family_id,
                    flat_only=flat_only,
                )
            base = {
                "ridge": ridge,
                "quadratic": quadratic,
                "exported": i == 0,
                "checkpoint": cp,
                "member": f"{spec.stack}-t{cp}",
                "n_races": int(scored["race_id"].nunique()),
                "folds": notes + "".join(f"; failed fold: {e}" for e in failed),
            }
            rows_out += [_row(base, scored, float(k), spec, gain) for k in spec.k_grid]
        ridge, quadratic = grid[0]
        for left_out in spec.members:
            rest = [m for m in spec.members if m != left_out]
            p, _ = _oof(data, folds, rest, ridge, quadratic)
            scored = _scored_rows(data, p)
            without = _gain(scored)
            loo_out.append(
                {
                    "checkpoint": cp,
                    "left_out": left_out,
                    "gain": full_gain,
                    "gain_without": without,
                    "gain_delta": full_gain - without,
                    "n_races": int(scored["race_id"].nunique()),
                }
            )
        del data
    order = ["ridge", "quadratic", "exported", "checkpoint", "k", "member", "n_bets", "n_refunds"]
    order += ["return_per_100", "ci_lo", "ci_hi", "log_loss_gain", "n_meetings", "n_races"]
    order += ["status", "error", "folds"]
    table = pd.DataFrame(rows_out, columns=order)
    loo = pd.DataFrame(
        loo_out, columns=["checkpoint", "left_out", "gain", "gain_without", "gain_delta", "n_races"]
    )
    sha = mining._commit()
    records = list(_row_records(table, spec, spec_hash, sha))
    records += list(_missing_records(declared, missing, spec_hash, sha))
    ids = mining._append_all(registry, noting_jumps(records, n_jumps))
    loo_records = noting_jumps(list(_loo_records(loo, spec, spec_hash, sha)), n_jumps)
    ids += mining._append_all(registry, loo_records)
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, table, loo, levels, ids, missing),
        sources=SOURCES,
    )
    return StackResult(table=table, loo=loo, members=written, report=report, missing=missing)


# --------------------------------------------------------------------------- the live fit


def _all_rows_fold(level2: stacking.Level2) -> stacking.Level2:
    """Level 2 with one fold: every row trains, none is tested."""
    if level2.frame.empty:
        raise stacking.IneligibleFold("no development row carries every member: nothing to fit")
    last = pd.to_datetime(level2.frame["race_date"]).max().date()
    fold = Fold(
        train_idx=np.arange(len(level2.frame)),
        test_idx=np.array([], dtype=int),
        train_end=last,
        test_start=last + timedelta(days=1),
        test_end=last + timedelta(days=1),
    )
    return dataclasses.replace(level2, folds=[fold])


def _fit_dict(fit: meta.MetaFit, window: stacking.FoldWindow) -> dict:
    return {
        "spec": dataclasses.asdict(fit.spec),
        "coef": {k: float(v) for k, v in fit.coef.items()},
        "se": {k: float(v) for k, v in fit.se.items()},
        "loglik": float(fit.loglik),
        "n_races": int(fit.n_races),
        "train_from": None if window.train_from is None else window.train_from.isoformat(),
        "train_to": None if window.train_to is None else window.train_to.isoformat(),
    }


def pointer_path() -> Path:
    from horsetrack.countries.japan.models.v0.loader import current_pointer

    return current_pointer()


def fit_live(
    member_files: Sequence[Path | str],
    *,
    frame: pd.DataFrame,
    spec: EnsembleSpec,
    registry: Registry,
    flat_only: bool = False,
    labels: pd.DataFrame | None = None,
    member_fits: Mapping[str, Mapping] | None = None,
) -> Path:
    """The first grid point fitted on every development row per checkpoint on the members
    present, its file and the pointer's "ensemble" entry, or for a `spec.segment` its
    "ensemble_segments" entry (see the module docstring); returns the fit file. `flat_only`
    (#1051) and `labels` (#1033): as for `stack`. `member_fits`: each member's live fit per
    checkpoint, written to the fit file."""
    _refuse(frame, spec, None, flat_only)
    frame, n_jumps = _flat(_segment(frame, spec, labels), flat_only)
    declared = spec
    spec, missing = present_members(member_files, declared)
    joined = []
    for cp in spec.checkpoints:
        preds = read_members(member_files, [f"{m}-t{cp}" for m in spec.members])
        level1 = _level1(frame, cp)
        level2 = stacking.join_members(
            level1, [], preds, members=[f"{m}-t{cp}" for m in spec.members], absent=spec.absent
        )
        level2 = _all_rows_fold(level2)
        joined.append((cp, level2, stacking.check_level2(level2)[0]))
        del preds
    pointer = pointer_path()
    current = json.loads(pointer.read_text(encoding="utf-8")) if pointer.exists() else {}
    if not isinstance(current, dict):
        raise ValueError(f"{pointer}: expected a JSON object naming the fit files")
    name = None if spec.segment is None else segment_name(spec.segment)
    segments = current.get("ensemble_segments") or {}
    if not isinstance(segments, dict):
        raise ValueError(f"{pointer}: 'ensemble_segments' must map a segment to its entry")
    given = member_fits or {}
    live = {m: dict(given[m]) if isinstance(given.get(m), Mapping) else None for m in spec.members}
    no_live_fit = [
        m
        for m in spec.members
        if live[m] is None
        or not all(isinstance(live[m].get(str(cp)), Mapping) for cp in spec.checkpoints)
    ]
    spec_hash = registry.freeze_family(declared.family_id, spec_body(declared, flat_only=flat_only))

    ridge, quadratic = spec.grid()[0]
    fits = {}
    for cp, level2, window in joined:
        fit = _fit(_stems(level2, spec, cp), spec.members, ridge, quadratic)
        fits[str(cp)] = _fit_dict(fit, window)
    body = {
        "model": "ensemble_c4",
        "family_id": spec.family_id,
        "spec_hash": spec_hash,
        "member": spec.stack,
        "members": list(spec.members),
        "missing_members": dict(missing),
        "input_groups": {m: dict(spec.groups)[m] for m in spec.members},
        "provisional": spec.provisional(),
        "ridge": ridge,
        "quadratic": quadratic,
        "predict_price": "ln_q_proj",
        "checkpoints": fits,
        "member_fits": live,  # null for a member without a live fit
        # the rollback entry: the pointer's entry this fit replaces
        "previous_ensemble": current.get("ensemble") if name is None else segments.get(name),
    }
    if spec.absent != "drop":  # read by board.ensemble_live.ensemble_p; absent for a drop fit
        body["absent"] = spec.absent
    if name is not None:
        body["segment"] = [list(pair) for pair in spec.segment]
        body["no_live_fit"] = no_live_fit
    text = json.dumps(body, indent=2, sort_keys=True) + "\n"
    fit_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    body["fit_id"] = fit_id
    target = write_report(
        pointer.parent / f"ensemble-{fit_id}.json",
        json.dumps(body, indent=2, sort_keys=True) + "\n",
        sources=SOURCES,
    )
    entry = {"members": list(spec.members), "fit": target.name, "provisional": spec.provisional()}
    if name is None:
        current["ensemble"] = entry
    elif not no_live_fit:  # never a live entry while a member lacks a live fit
        segment = [list(pair) for pair in spec.segment]
        current["ensemble_segments"] = {**segments, name: {"segment": segment, **entry}}
    if name is None or not no_live_fit:
        write_report(pointer, json.dumps(current, indent=2) + "\n", sources=())

    sha = mining._commit()
    notes = {"missing": ", ".join(missing)}
    if name is not None:
        notes |= {"segment": name, "live_entry": "no" if no_live_fit else "yes"}
        notes |= {"no_live_fit": ", ".join(no_live_fit)} if no_live_fit else {}
    records = []
    for cp, fit in fits.items():
        metrics = [FoldMetric("live", "n_races", float(fit["n_races"]), None, None, fit["n_races"])]
        metrics += [
            FoldMetric("live", f"coef:{name}", value, None, None, fit["n_races"])
            for name, value in fit["coef"].items()
        ]
        params = {
            "checkpoint": int(cp),
            "member": f"{spec.stack}-t{cp}",
            "ridge": ridge,
            "quadratic": quadratic,
            "train_to": fit["train_to"],
            "spec_hash": spec_hash,
        }
        records.append(
            _record(
                spec,
                f"{spec.family_id}-live",
                f"{spec.stack}@T-{cp}|live|to-{fit['train_to']}",
                params,
                metrics,
                "scored",
                {"fit": target.name, "provisional": str(spec.provisional()).lower(), **notes},
                sha,
                folds="live:every-development-row",
            )
        )
    mining._append_all(registry, noting_jumps(records, n_jumps))
    return target


# --------------------------------------------------------------------------- the command


def _with_surface(frame: pd.DataFrame) -> pd.DataFrame:
    """#1065: the frame with each race's `surface` from the card, the store's `races` table of
    `CARD_SOURCE` over the frame's race days, by race_id ("" for a race the card lacks)."""
    from horsetrack.countries.japan.models.v0.store import read_store_table

    if frame.empty:
        return frame.assign(surface=pd.Series([], dtype=object))
    days = [mining._as_day(v) for v in pd.unique(frame["race_date"])]
    card = read_store_table(
        "races",
        columns=["race_id", "surface"],
        start=min(days),
        end=max(days),
        touches_price=False,
        source=CARD_SOURCE,
    ).to_pandas()
    card = card.drop_duplicates("race_id").astype({"race_id": str})
    surface = frame["race_id"].astype(str).map(card.set_index("race_id")["surface"])
    return frame.assign(surface=surface.fillna("").astype(object).to_numpy())


def _command_spec(v2: bool, segment: str) -> EnsembleSpec:
    """v1's spec, #835's v2 or a #1033 segment's; typer.BadParameter for both or an unknown one."""
    if segment and v2:
        raise typer.BadParameter("--v2 and --segment name different families: give one")
    if segment and segment not in SEGMENTS:
        raise typer.BadParameter(f"no segment {segment!r} (have {', '.join(SEGMENTS)})")
    return ensemble_spec(**(SEGMENTS[segment] if segment else V2 if v2 else {}))


def _real_inputs(end: date | None, v2: bool = False, segment: str = ""):
    """#811's cached mining frame (the harness columns and, #1065, each race's card `surface`),
    the members' files under the data directory (`<stem>.parquet` and `<stem>-t<k>.parquet` per
    member stem, never a placebo's) and the spec, v1's, #835's v2 or a #1033 segment's."""
    from horsetrack.countries.japan.research import market_form_run

    spec = _command_spec(v2, segment)
    frame, _ = market_form_run.load_frame(end=end or date.today())
    frame = _with_surface(frame.loc[:, _carried(frame)])
    folder = _members_dir()
    files = sorted(
        {
            p
            for m in spec.members
            for glob in (f"{m}.parquet", f"{m}-t*.parquet")
            for p in folder.glob(glob)
        }
    )
    return frame, files, spec


V2_OPTION = typer.Option(False, "--v2", help="#835: japan-ensemble-c4-v2, every member.")
SEGMENT_OPTION = typer.Option(
    "", "--segment", help="#1033: a segment stack of ensemble.SEGMENTS, e.g. debut_maiden."
)
FLAT_OPTION = typer.Option(
    True,
    "--flat-only/--no-flat-only",
    help="#1065: leave every jump race out, as the family <family_id>-flat (default); "
    "--no-flat-only runs the base family as frozen.",
)


ensemble_app = typer.Typer(
    no_args_is_help=True, help="#812: the first members stacked in the C4 meta-model."
)


@ensemble_app.command("stack")
def stack_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
    v2: bool = V2_OPTION,
    segment: str = SEGMENT_OPTION,
    flat_only: bool = FLAT_OPTION,
) -> None:
    """Freeze the family, stack the members walk-forward, export stack_c4_v1 (v2: stack_c4_v2; a
    segment: its own stack on its races), record the rows, the missing members and the
    leave-one-out diagnostic (private report)."""
    from horsetrack.core.eval.registry import default_registry

    frame, files, spec = _real_inputs(date.fromisoformat(end) if end else None, v2, segment)
    result = stack(
        files,
        frame=frame,
        spec=flat_family(spec) if flat_only else spec,
        registry=default_registry(COUNTRY),
        out_dir=paths.reports_dir() / "ensemble",
        flat_only=flat_only,
    )
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    for stem, reason in result.missing.items():
        typer.echo(f"missing {stem}: {reason}")
    typer.echo(f"{len(result.table)} rows; {len(result.loo)} leave-one-out; report {result.report}")


@ensemble_app.command("export-level1")
def export_level1_command() -> None:
    """#1024: the meld's level-1 members as stack members `<stem>-t11` and `<stem>-t6`, and
    their manifest, under features/japan/members."""
    from horsetrack.countries.japan.research import member_exports

    manifest = member_exports.export_level1()
    for stem, entry in manifest["members"].items():
        if entry["status"] == "written":
            typer.echo(f"member {stem}: {entry['rows_written']} rows from {entry['file']}")
        else:
            typer.echo(f"missing {stem}: {entry['reason']}")


@ensemble_app.command("fit-live")
def fit_live_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
    v2: bool = V2_OPTION,
    segment: str = SEGMENT_OPTION,
    flat_only: bool = FLAT_OPTION,
) -> None:
    """Fit the stack on every development row and point current.json's "ensemble" entry at it (a
    segment: its "ensemble_segments" entry, only when every member has a live fit)."""
    from horsetrack.core.eval.registry import default_registry

    frame, files, spec = _real_inputs(date.fromisoformat(end) if end else None, v2, segment)
    path = fit_live(
        files,
        frame=frame,
        spec=flat_family(spec) if flat_only else spec,
        registry=default_registry(COUNTRY),
        flat_only=flat_only,
    )
    body = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(
        f"ensemble fit {path} (members: {', '.join(body['members'])}; missing: "
        f"{', '.join(body['missing_members']) or 'none'}; provisional: {body['provisional']}; "
        f"previous: {body['previous_ensemble']})"
    )
    if body.get("no_live_fit"):
        typer.echo(f"no live entry: no live fit for {', '.join(body['no_live_fit'])}")
