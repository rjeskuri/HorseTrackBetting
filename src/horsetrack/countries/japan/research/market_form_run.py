"""The market-form mining family on the real store (#811): `horsetrack japan market-form run`.

The family `japan-mining-market-form-v1` runs `research/market_form.py`'s `FEATURES` through the
mining harness (`research/mining.py`). Its frame's construction is pre-registered: `frame_spec()`
is frozen on `japan-mining-market-form-v1-frame` before any row is read.

The mining frame (`build_frame`): one row per starter x checkpoint (T-11, T-6) of the development
race days from FRAME_START, with race_id, horse_id, race_date, meeting_id, checkpoint, won,
ln_q_final (ln of the final Win chance), ln_q_proj, win_dividend, era_pre_reform and `FEATURES`
(float32). The runs are `market_form.load_runs` from RUNS_START (holdout days dropped by the
reader); each race day's card is that day's starters, its features as of the day (results count
from the next day), so a form row is the same at both checkpoints. ln_q_proj and win_dividend are
read from PROJ_START, the first scored fold's test start (earlier rows only train): each day file of
`predicted_final_inputs.v2_day_files` (#798's: the JRA-VAN export, else our logged day; holdout days
left out by name) through `race_inputs` under the board lag file, the race's T-k Win board
projected to the final by its own fold's nowcast (`nowcast_folds.load_folds("full-era")`,
`nowcast_for`) with `predicted_final.project_board`, normalised over the race's starters. A race
where a starter has no projected price (no board at T-k, no fold fit, a starter off the board) or
whose winner has no WIN dividend keeps a null ln_q_proj and is never predicted.

#1067 (decision-time rows; the frozen `frame_spec` text predates it and is not re-frozen): a row at
T-k is a decision row, a runner of the race's field as known at T-k, i.e. a starter or a runner
priced on the T-k board. A runner on the board that did not start (scratched after T-k, its card
row from `mf.load_entries`, the jravan runners with no final odds, in a race with a run: a race
with no result in the store yet has no outcome and no row) is a row with `starter` False,
won 0, ln_q_final and win_dividend NaN; it is on its race day's card (so `weight_vs_standard_kg`'s
standard is the morning card's) but never a run of anyone's form. ln_q_proj is normalised over
the T-k decision rows, ln_q_final over the starters; a race whose T-k board prices a runner with
no card row keeps a null ln_q_proj (`board_runners_without_card_t<k>`). Before PROJ_START there is
no board and the rows are the starters. The counts, written beside the cached frame and in the
frame report (both private), carry the incidence `late_scratch_races_t<k>_<year>` and
`late_scratch_runners_t<k>_<year>`.

`run` freezes the frame spec, builds the frame (cached under `features/japan/market_form/`, keyed
by the spec and the inputs' stamps), discovers on the rows to 2019-12-31, freezes
`confirmation_spec` on `<family>-confirmation`, confirms, and writes the member `form_ae_v1`
(`features/japan/members/form_ae_v1.parquet`: the real run's out-of-fold rows, member
`form_ae_v1-t11` and `form_ae_v1-t6`) beside the harness's own member files. Every output is
private (JRA-VAN, D21): the reports go through `write_report` under the reports folder. A run that
fails outside the harness appends one failed record to the frame family.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.board.snapshot import load_board_lag
from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import predicted_final as pf
from horsetrack.countries.japan.research import predicted_final_inputs as pfi

COUNTRY = "japan"
TICKET = 811
FAMILY_ID = "japan-mining-market-form-v1"
FRAME_FAMILY = f"{FAMILY_ID}-frame"
MEMBER = "form_ae_v1"
SEED = 811
PRIOR = 10.0  # expected wins added to both sides of every A/E
CHECKPOINTS = (11, 6)
RUNS_START = date(1986, 1, 1)  # the jravan runners' first full year
FRAME_START = date(1987, 1, 1)  # a full 365-day window of runs behind every row
PROJ_START = date(2020, 1, 1)
KEY = ["race_id", "horse_no"]
FRAME_BUILD = "1067-decision-rows-run-races"  # in the cache key: an older cached frame is rebuilt
BASE = ["race_id", "horse_id", "race_date", "meeting_id", "won", "era_pre_reform"]


def mining_spec() -> mining.MiningSpec:
    return mining.MiningSpec(
        family_id=FAMILY_ID, ticket=TICKET, features=mf.FEATURES, checkpoints=CHECKPOINTS, seed=SEED
    )


def frame_spec() -> dict:
    """The frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": FAMILY_ID,
        "member": MEMBER,
        "features": list(mf.FEATURES),
        "windows_days": list(mf.WINDOWS),
        "prior": PRIOR,
        "ae": "(wins + prior) / (sum q_final + prior) over the subject's development runs with "
        "race_date in [day - window, day): results count from the next day; 1.0 without a run",
        "affiliation": "each run's own jockey_code and trainer_code (never the masters)",
        "layoff_days": mf.LAYOFF_DAYS,
        "runs": f"jravan runners x races from {RUNS_START}, full_era with the era term; a runner "
        "without final odds is not a run; holdout days dropped by the reader",
        "frame_start": FRAME_START.isoformat(),
        "card": "the race day's starters (runners with final Win odds), known at 00:00 JST",
        "ln_q_final": "ln of 1/win_odds normalised over the race's starters",
        "checkpoints": list(CHECKPOINTS),
        "ln_q_proj": f"from {PROJ_START}: the T-k Win board of the day file (v2_day_files, "
        "race_inputs under the lag file) projected by the race's fold nowcast (full-era, "
        "nowcast_for) through project_board, normalised over the race's starters; null for "
        "the race when a starter has no projected price or its winner no WIN dividend",
        "win_dividend": "the store's WIN dividend per 100 yen (race_inputs' paid rows)",
        "nowcast_variant": pf.V2_NOWCAST_VARIANT,
        "seed": SEED,
    }


# --------------------------------------------------------------------------- the frame


def feature_rows(
    runs: pd.DataFrame, *, start: date, prior: float, entries: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The runs on or after `start` and `entries` (`mf.load_entries` rows: card rows that are no
    run, the runners scratched after a decision time, #1067), each race day's card those rows,
    with `FEATURES` (float32) as of that day over every run in `runs` (an entry is no run) and
    `starter` (True on a run)."""
    hist = mf.history(runs)
    rows = runs.loc[runs["race_date"] >= pd.Timestamp(start)].assign(**{mining.STARTER: True})
    if entries is not None and len(entries):
        extra = entries.loc[entries["race_date"] >= pd.Timestamp(start)]
        # an entry of a race with no run (no result in the store yet) has no outcome: no row
        extra = extra.loc[extra["race_id"].isin(rows["race_id"].unique())]
        extra = extra.assign(**{mining.STARTER: False})
        shared = [c for c in rows.columns if c in extra.columns]
        rows = pd.concat([rows[shared], extra[shared]], ignore_index=True)
    rows = rows.sort_values(["race_date", "race_id", "horse_no"], kind="stable")
    rows = rows.reset_index(drop=True)
    number = pd.to_numeric(rows["horse_no"], errors="coerce").fillna(-1).astype("int64")
    rows = rows.assign(horse_no=number.to_numpy())
    values = np.full((len(rows), len(mf.FEATURES)), np.nan, dtype=np.float32)
    days = rows["race_date"].to_numpy()
    edges = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True])
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        day = pd.Timestamp(days[a]).date()
        made = mf.features_at(rows.iloc[a:b], hist, day, prior)
        values[a:b] = made[list(mf.FEATURES)].to_numpy(dtype=np.float32)
    return rows.assign(**{name: values[:, i] for i, name in enumerate(mf.FEATURES)})


def projected_boards(files, *, lag, folds, checkpoints=CHECKPOINTS):
    """(projected Win prices: race_id, horse_no, checkpoint, odds_proj; WIN dividends: race_id,
    horse_no, win_dividend; counts) over the day files."""
    proj, paid, counts = [], [], Counter()
    for path in files:
        counts["day_files"] += 1
        for race in pfi.race_inputs(path, lag=lag, checkpoints=checkpoints):
            counts["day_file_races"] += 1
            win = race.paid[(race.paid["pool"] == "WIN") & ~race.paid["is_refund"].eq(True)]
            for combination, dividend in zip(win["combination"], win["dividend"], strict=True):
                paid.append((race.race_id, int(combination), float(dividend)))
            try:
                nowcast = folds.nowcast_for(race.race_date)
            except KeyError:
                counts["races_without_fold_fit"] += 1
                continue
            for k in checkpoints:
                board = race.boards.get(k)
                if board is None:
                    counts[f"races_without_board_t{k}"] += 1
                    continue
                projected = pf.project_board(board, nowcast=nowcast, checkpoint_min=k)
                proj += [(race.race_id, int(h), k, float(o)) for h, o in projected.win.items()]
    proj = pd.DataFrame(proj, columns=[*KEY, "checkpoint", "odds_proj"])
    paid = pd.DataFrame(paid, columns=[*KEY, "win_dividend"]).drop_duplicates(KEY)
    return proj, paid, counts


def ln_q_proj(rows: pd.DataFrame) -> np.ndarray:
    """ln of 1/odds_proj normalised over each race's rows; NaN for every row of a race where a row
    has no projected price or a winner (won) has no win_dividend."""
    odds = rows["odds_proj"].to_numpy(dtype=float)
    inverse = 1.0 / odds
    bad = ~(np.isfinite(inverse) & (inverse > 0))
    bad |= rows["won"].to_numpy(dtype=bool) & ~np.isfinite(rows["win_dividend"].to_numpy(float))
    race = pd.factorize(rows["race_id"].to_numpy(dtype=object))[0]
    total = np.bincount(race, weights=np.where(bad, 0.0, inverse))
    spoilt = np.bincount(race, weights=bad.astype(float)) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(inverse / total[race])
    return np.where(spoilt[race], np.nan, out)


def board_at(proj: pd.DataFrame, k: int) -> pd.DataFrame:
    """The runners priced on each race's projected T-k board: race_id, horse_no, odds_proj."""
    return proj.loc[proj["checkpoint"] == k, [*KEY, "odds_proj"]].drop_duplicates(KEY)


def off_card(board: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """The board's runners with no card row in a race that has some (#1067): their race's T-k
    field is not known in full, so its ln_q_proj is null."""
    known = pd.MultiIndex.from_frame(rows[KEY])
    listed = board["race_id"].isin(rows["race_id"].unique()).to_numpy()
    return board.loc[listed & ~pd.MultiIndex.from_frame(board[KEY]).isin(known)]


def build_frame(rows: pd.DataFrame, proj: pd.DataFrame, paid: pd.DataFrame) -> pd.DataFrame:
    """The mining frame from the feature rows and the projected boards (module docstring): at
    each checkpoint, the decision rows (the runners priced on the T-k board and the starters)."""
    rows = rows.merge(paid, on=KEY, how="left", validate="many_to_one")
    keep = [*BASE, mining.STARTER, *mf.FEATURES]
    parts = []
    for k in CHECKPOINTS:
        board = board_at(proj, k)
        part = rows.merge(board, on=KEY, how="left", validate="many_to_one")
        # the T-k field: a runner scratched after T-k is on the board; one scratched before is not
        on_board = np.isfinite(part["odds_proj"].to_numpy(dtype=float))
        part = part.loc[part[mining.STARTER].to_numpy(dtype=bool) | on_board]
        spoilt = part["race_id"].isin(off_card(board, rows)["race_id"].unique()).to_numpy()
        parts.append(
            part[keep].assign(
                checkpoint=k,
                ln_q_final=np.log(part["q_final"].to_numpy(dtype=float)),
                ln_q_proj=np.where(spoilt, np.nan, ln_q_proj(part)),
                win_dividend=part["win_dividend"].to_numpy(dtype=float),
            )
        )
        del part
    return pd.concat(parts, ignore_index=True)


def late_scratch_counts(frame: pd.DataFrame) -> dict[str, int]:
    """The incidence (#1067): per checkpoint k and race year y, the races and the runners on the
    T-k field that did not start, `late_scratch_races_t<k>_<y>` and
    `late_scratch_runners_t<k>_<y>`."""
    late = frame.loc[~frame[mining.STARTER].to_numpy(dtype=bool)]
    ks = late["checkpoint"].to_numpy(dtype="int64")
    years = pd.to_datetime(late["race_date"]).dt.year.to_numpy(dtype="int64")
    races = late["race_id"].to_numpy(dtype=object)
    out = {}
    for k, year in sorted(set(zip(ks.tolist(), years.tolist(), strict=True))):
        at = (ks == k) & (years == year)
        out[f"late_scratch_races_t{k}_{year}"] = len(set(races[at]))
        out[f"late_scratch_runners_t{k}_{year}"] = int(at.sum())
    return out


def late_entries(proj: pd.DataFrame, end: date, *, start: date = PROJ_START) -> pd.DataFrame | None:
    """The card rows from `start` (PROJ_START; #1143's backfill frame from 2009-07-01) to `end`
    that are no run (`mf.load_entries`) and are priced on a projected T-k board: the runners
    scratched after a decision time (#1067); None without a board."""
    if proj.empty or end < start:
        return None
    entries = mf.load_entries(start, end)
    number = pd.to_numeric(entries["horse_no"], errors="coerce").fillna(-1).astype("int64")
    entries = entries.assign(horse_no=number.to_numpy())
    on_board = proj[KEY].drop_duplicates().astype({"horse_no": "int64"})
    return entries.merge(on_board, on=KEY, how="inner", validate="many_to_one")


def _stamp(path: Path) -> list:
    return [path.name, path.stat().st_size, path.stat().st_mtime_ns] if path.exists() else []


def _frame_key(files: list[Path]) -> str:
    store = paths.processed_dir("jravan")
    folds = paths.data_dir() / "models" / COUNTRY / "v0" / "folds" / pf.V2_NOWCAST_VARIANT
    stamps = [_stamp(store / f"{n}.parquet") for n in ("runners", "races", "dividends")]
    stamps += [_stamp(folds / "manifest.json"), [len(files), str(files[-1]) if files else ""]]
    body = json.dumps([_spec_hash(frame_spec()), FRAME_BUILD, stamps], sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def load_frame(*, end: date, rebuild: bool = False) -> tuple[pd.DataFrame, dict]:
    """The mining frame through `end`, from the cache when its key matches, and the counts."""
    files, held = pfi.v2_day_files(PROJ_START)
    files = [f for f in files if date.fromisoformat(Path(f).stem) <= end]
    folder = paths.data_dir() / "features" / COUNTRY / "market_form"
    cache = folder / f"frame-{_frame_key(files)}.parquet"
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists() and not rebuild:
        return pd.read_parquet(cache), json.loads(meta.read_text("utf-8"))
    proj, paid, counts = projected_boards(files, lag=load_board_lag(), folds=load_folds("full-era"))
    runs = mf.load_runs(RUNS_START, end)
    rows = feature_rows(runs, start=FRAME_START, prior=PRIOR, entries=late_entries(proj, end))
    del runs
    frame = build_frame(rows, proj, paid)
    starter = rows[mining.STARTER].to_numpy(dtype=bool)
    counts = dict(counts) | {
        "holdout_day_files_left_out": held,
        "starters": int(starter.sum()),
        "late_scratch_entries": int((~starter).sum()),
        "races": int(rows["race_id"].nunique()),
        "race_days": int(rows["race_date"].nunique()),
        **{
            f"races_with_ln_q_proj_t{k}": int(
                frame.loc[
                    (frame["checkpoint"] == k) & frame["ln_q_proj"].notna(), "race_id"
                ].nunique()
            )
            for k in CHECKPOINTS
        },
        **{
            f"board_runners_without_card_t{k}": len(off_card(board_at(proj, k), rows))
            for k in CHECKPOINTS
        },
        **late_scratch_counts(frame),
    }
    folder.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(cache)
    meta.write_text(json.dumps(counts, sort_keys=True), encoding="utf-8")
    return frame, counts


# --------------------------------------------------------------------------- the run


def export_member(members: dict[str, Path]) -> Path | None:
    """`form_ae_v1.parquet` under the members folder: the real run's rows at each checkpoint,
    member `form_ae_v1-t<k>`; None when no real member predicted."""
    parts = []
    for k in CHECKPOINTS:
        path = members.get(mining._member_name(mining_spec(), "real", k))
        if path is not None:
            parts.append(pd.read_parquet(path).assign(member=f"{MEMBER}-t{k}"))
    if not parts:
        return None
    target = paths.data_dir() / "features" / COUNTRY / "members" / f"{MEMBER}.parquet"
    return mining._write_member(pd.concat(parts, ignore_index=True), target)


def _failed(registry: Registry, stage: str, error: str) -> None:
    registry.append(
        RunRecord(
            hypothesis_id=f"P{TICKET}",
            family_id=FRAME_FAMILY,
            variant=f"run:{stage}",
            ticket=TICKET,
            git_sha=mining._commit(),
            data_builds=dict(mining.DECISION_ROWS_BUILD),
            sources=mining.SOURCES,
            fold_scheme="none",
            components={"harness": "research/market_form_run.py"},
            params={"stage": stage, "spec_hash": _spec_hash(frame_spec())},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
    )


def _frame_report(counts: dict, frame: pd.DataFrame) -> str:
    lines = [f"# Mining frame: {FAMILY_ID} (#{TICKET})", "", "Rows per checkpoint and counts.", ""]
    lines += [f"- rows: {len(frame)}", *(f"- {k}: {v}" for k, v in sorted(counts.items()))]
    return "\n".join(lines) + "\n"


def run(
    *,
    end: date | None = None,
    n_boot: int = 1000,
    registry: Registry | None = None,
    out_dir: Path | str | None = None,
    rebuild: bool = False,
) -> dict:
    """The family end to end (module docstring); returns what it wrote and counted."""
    registry = default_registry(COUNTRY) if registry is None else registry
    out_dir = Path(paths.reports_dir() if out_dir is None else out_dir)
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository; write under the data dir")
    registry.freeze_family(FRAME_FAMILY, frame_spec())
    spec = mining_spec()
    stage = "frame"
    try:
        frame, counts = load_frame(end=date.today() if end is None else end, rebuild=rebuild)
        write_report(
            out_dir / f"{FAMILY_ID}-frame.md", _frame_report(counts, frame), sources=mining.SOURCES
        )
        stage = "discovery"
        early = frame.loc[frame["race_date"] <= pd.Timestamp(spec.discovery_end)]
        discovery = mining.discover(early, spec, registry=registry, out_dir=out_dir)
        del early
        stage = "confirmation"
        body = mining.frozen_confirmation(registry, spec, discovery, n_boot=n_boot)
        registry.freeze_family(f"{FAMILY_ID}-{mining.CONFIRMATION}", body)
        result = mining.confirm(
            frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot
        )
        stage = "export"
        alias = export_member(result.members)
    except (FamilyAlreadyFrozen, mining.FamilyNotFrozen, LicensedOutputInRepo):
        raise
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}")
        raise
    return {
        "frame_rows": len(frame),
        "counts": counts,
        "tested": discovery.tested,
        "survivors": [f"{s.feature}@T-{s.checkpoint}" for s in discovery.survivors],
        "placebo_survivors": discovery.placebo_survivors,
        "confirmation_records": len(result.table),
        "members": {name: str(path) for name, path in result.members.items()},
        "member": None if alias is None else str(alias),
        "report": str(result.report),
    }


market_form_app = typer.Typer(
    no_args_is_help=True, help="#811: market-relative jockey and trainer form, mined."
)


@market_form_app.command("run")
def run_command(
    end: str = typer.Option("", help="Last race day (YYYY-MM-DD); default today."),
    n_boot: int = typer.Option(1000, help="Bootstrap replicates of the confirmation stage."),
    rebuild: bool = typer.Option(False, help="Rebuild the cached mining frame."),
) -> None:
    """Freeze the frame spec, build the frame, discover, freeze and run the confirmation, export
    the member form_ae_v1 and write the committed registry summary of the family."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    registry = default_registry(COUNTRY)
    try:
        out = run(
            end=date.fromisoformat(end) if end else None,
            n_boot=n_boot,
            registry=registry,
            rebuild=rebuild,
        )
    except (FamilyAlreadyFrozen, mining.FamilyNotFrozen, LicensedOutputInRepo) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    stages = ("discovery", "placebo-discovery", mining.CONFIRMATION, "frame")
    write_committed_summary(registry, families=tuple(f"{FAMILY_ID}-{s}" for s in stages))
    typer.echo(json.dumps(out, indent=2, sort_keys=True))
