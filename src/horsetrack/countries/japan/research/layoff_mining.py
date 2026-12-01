"""Layoff and fitness with the full form, the form member `layoff_v1` (#828; epic #790, owner's
decision 4): a mining family run through `research/mining.py` (#807, #808).

`layoff_features(card, form, *, race_date, at)` reads a race day's card against the full form
history (the frame's `runs` block, #907: JRA, NAR and overseas runs, the jravan `horse_runs` of
#377/#403 holding the same runs). A past run counts from 00:00 JST of the day after its race
(availability.yaml's `horse_runs` rule), so only runs with race_date before the race day are read;
a scratched entry (`is_scratched`) is not a run, and runs on a holdout day are dropped (D14). Per
card row, `FEATURES`:

- `days_since_run`: days from the horse's latest earlier run, of any jurisdiction, to race_date;
- `runs_since_layoff`: its earlier runs since its latest gap of LAYOFF_DAYS or more between
  consecutive runs, the gap to race_date included (0 when today is the first run back); every
  earlier run when no gap reached it;
- `no_run_found`: 1 when the form holds no earlier run of the horse. Absent form is unknown, not a
  debut: no feature here says debut, and the two above are null for such a horse;
- `body_wt_vs_median_kg`: the race-day body weight minus the median weight of the horse's earlier
  runs that carry one (NAR and overseas weights included); the race-day weight is null until
  post_utc - 60 min of the runner's own race (the runners' rule);
- `workouts_since_run`: the horse's JRA-VAN hill (坂路) workouts after the day of its latest run
  and before race_date (the #229 rule: a workout counts from the end of its training day), null
  without a `workouts` input, without a run, or when that run precedes the workouts' first day;
- `trainer_layoff_ae`: today's trainer's 365-day A/E with runners off a layoff of LAYOFF_DAYS or
  more (`market_form.features_at`'s, prior AE_PRIOR), the layoff read from the full form here, so
  a NAR run between JRA runs shortens it too; a NAR or overseas run carries no price and adds
  nothing to the A/E.

The private variant (D21): a `jrdb` input (race_id, horse_id and JRDB KYI's
kyi_rest_reason_code, kyi_days_since_stabled, kyi_runs_since_stabled, known from 00:00 JST of the
race day) appends `JRDB_FEATURES`. The family below does not mine them: the harness records its
sources as JRA-VAN only.

`mining_spec`, `FAMILY`, `MEMBER` and `confirm` pin the family; `real_frame` builds the harness
frame a year at a time from the master frame (spine, card, card_weights, y_price, y_result and the
board_t11 / board_t6 Win prices through `money_flow.harness_frame`), every null feature filled with
its race's mean over the runners that have one (0 when none has) so a race with a horse without
form keeps its whole field (`fill_unknown`; `no_run_found` carries the unknown); the construction
is frozen on `<FAMILY>-frame` (`frame_spec`) before any row is read. The command
`horsetrack japan mining layoff discover|freeze|confirm` runs it.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow

FAMILY = "japan-mining-layoff-v1"
FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "layoff_v1"
TICKET = 828
CHECKPOINTS = (11, 6)
LAYOFF_DAYS = 60
WEIGHT_GATE_MIN = 60  # availability.yaml: runners' horse weights from post_utc - 60 min
AE_PRIOR = 10.0  # #811's prior: expected wins added to both sides of the A/E
WORKOUT_COURSE = "hill"  # the wood (ウッド) records start in 2021: hill only keeps one series
FORM_FIRST_YEAR = 1986  # the runs read: every horse of the frame's first year has its form
FEATURES = (
    "days_since_run",
    "runs_since_layoff",
    "no_run_found",
    "body_wt_vs_median_kg",
    "workouts_since_run",
    "trainer_layoff_ae",
)
JRDB_FEATURES = (
    "jrdb_rest_reason_1",
    "jrdb_rest_reason_other",
    "jrdb_days_since_stabled",
    "jrdb_runs_since_stabled",
)
FORM_COLUMNS = (
    "horse_id",
    "race_id",
    "race_date",
    "jurisdiction",
    "jockey_code",
    "trainer_code",
    "horse_wt_kg",
    "finish_pos",
    "win_odds",
    "is_scratched",
)
_SPAN = mf._SPAN


def _num(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _at(values: np.ndarray, pos: np.ndarray, fill) -> np.ndarray:
    """values[pos] where pos >= 0, else `fill` (values may be empty)."""
    if not len(values):
        return np.full(len(pos), fill)
    return np.where(pos >= 0, values[np.maximum(pos, 0)], fill)


# --------------------------------------------------------------------------- the form


@dataclass(frozen=True)
class Form:
    """The form prepared once: per run sorted by (horse, day), its key, the position of the first
    run of its spell, the weighted runs' keys and expanding median, the hill workouts' keys and
    the A/E history of `market_form`."""

    horses: pd.Index
    key: np.ndarray
    spell_start: np.ndarray
    weight_key: np.ndarray
    weight_median: np.ndarray
    workout_key: np.ndarray | None
    workouts_from: int | None
    ae: mf.History


def _ae_runs(form: pd.DataFrame) -> pd.DataFrame:
    """The form as `market_form.history` reads it: won and q_final (1/win_odds normalised over the
    race's priced runs); a run without a price (NAR, overseas) has won 0 and q_final 0."""
    odds = _num(form["win_odds"])
    priced = np.isfinite(odds) & (odds > 0)
    inverse = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    race = pd.factorize(form["race_id"].to_numpy(dtype=object))[0]
    size = int(race.max(initial=-1)) + 1
    total = np.bincount(race[race >= 0], weights=inverse[race >= 0], minlength=size)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(priced & (race >= 0), inverse / total[np.maximum(race, 0)], 0.0)
    won = priced & (_num(form["finish_pos"]) == 1)
    jockey = form["jockey_code"] if "jockey_code" in form else pd.Series(None, index=form.index)
    return pd.DataFrame(
        {
            "race_date": form["race_date"].to_numpy(),
            "horse_id": form["horse_id"].to_numpy(dtype=object),
            "jockey_code": jockey.to_numpy(dtype=object),
            "trainer_code": form["trainer_code"].to_numpy(dtype=object),
            "won": won.astype("int8"),
            "q_final": q,
        }
    )


def prepare(form: pd.DataFrame, *, workouts: pd.DataFrame | None = None) -> Form:
    """`form` (and the workouts: horse_id, workout_date[, course]) prepared for `features_at`."""
    if "is_scratched" in form:
        form = form.loc[~form["is_scratched"].eq(True).to_numpy(dtype=bool)]
    form = form.loc[form["horse_id"].notna().to_numpy(dtype=bool)]
    days = mf._day_numbers(form["race_date"]) if len(form) else np.zeros(0, np.int64)
    keep = ~mf._held(days) if len(form) else np.zeros(0, bool)
    form, days = form.loc[keep], days[keep]
    code, horses = mf._codes(form["horse_id"])
    key = code * _SPAN + days
    order = np.argsort(key, kind="stable")
    key = key[order]
    group = key // _SPAN
    new = np.ones(len(key), dtype=bool)
    new[1:] = (group[1:] != group[:-1]) | (np.diff(key) >= LAYOFF_DAYS)
    spell_start = np.maximum.accumulate(np.where(new, np.arange(len(key)), 0))

    weight = _num(form["horse_wt_kg"])[order]
    has = np.isfinite(weight)
    median = np.zeros(0)
    if has.any():  # the expanding median of each horse's weights, in key order
        by_horse = pd.Series(weight[has]).groupby(group[has], sort=True).expanding().median()
        median = by_horse.droplevel(0).sort_index().to_numpy(dtype=float)

    workout_key, workouts_from = None, None
    if workouts is not None:
        rows = workouts
        if "course" in rows:
            rows = rows.loc[rows["course"].eq(WORKOUT_COURSE).to_numpy(dtype=bool)]
        if len(rows):
            wday = mf._day_numbers(rows["workout_date"])
            whorse = horses.get_indexer(rows["horse_id"].to_numpy(dtype=object)).astype(np.int64)
            workouts_from = int(wday.min())
            workout_key = np.sort(whorse[whorse >= 0] * _SPAN + wday[whorse >= 0])
        else:
            workout_key = np.zeros(0, dtype=np.int64)
    return Form(
        horses=horses,
        key=key,
        spell_start=spell_start,
        weight_key=key[has],
        weight_median=median,
        workout_key=workout_key,
        workouts_from=workouts_from,
        ae=mf.history(_ae_runs(form)),
    )


# --------------------------------------------------------------------------- features


def _announced(card: pd.DataFrame, at) -> np.ndarray:
    gate = pd.to_datetime(card["post_utc"], utc=True).reset_index(drop=True)
    gate = gate - pd.Timedelta(minutes=WEIGHT_GATE_MIN)
    if np.ndim(at) == 0:
        return (gate <= pd.Timestamp(at)).to_numpy(dtype=bool)
    return (gate <= pd.to_datetime(pd.Series(at), utc=True).reset_index(drop=True)).to_numpy(bool)


def _jrdb(card: pd.DataFrame, jrdb: pd.DataFrame) -> dict[str, np.ndarray]:
    keys = ["race_id", "horse_id"]
    rows = card[keys].astype(str).reset_index(drop=True)
    found = jrdb.astype({"race_id": str, "horse_id": str}).drop_duplicates(keys).assign(_row=1.0)
    rows = rows.merge(found, on=keys, how="left", validate="many_to_one")
    code = _num(rows["kyi_rest_reason_code"])
    seen = rows["_row"].notna().to_numpy(dtype=bool)
    return {
        "jrdb_rest_reason_1": np.where(seen, (code == 1).astype(float), np.nan),
        "jrdb_rest_reason_other": np.where(
            seen, (np.isfinite(code) & (code != 1)).astype(float), np.nan
        ),
        "jrdb_days_since_stabled": _num(rows["kyi_days_since_stabled"]),
        "jrdb_runs_since_stabled": _num(rows["kyi_runs_since_stabled"]),
    }


def features_at(
    card: pd.DataFrame,
    form: Form,
    *,
    at,
    race_date: date | None = None,
    jrdb: pd.DataFrame | None = None,
    prior: float = AE_PRIOR,
) -> pd.DataFrame:
    """`layoff_features` on a prepared form; each card row's own race_date when `race_date` is
    None, and `at` one time or one per card row."""
    days = (
        np.full(len(card), mf._day_number(race_date), dtype=np.int64)
        if race_date is not None
        else mf._day_numbers(card["race_date"])
    )
    horse = form.horses.get_indexer(card["horse_id"].to_numpy(dtype=object)).astype(np.int64)
    target = horse * _SPAN + days
    last = mf._last_lookup(form.key, target, horse)
    ran = last >= 0
    last_day = _at(form.key, last, 0) % _SPAN
    since = np.where(ran, days - last_day, np.nan)
    spell = (last - _at(form.spell_start, last, 0) + 1).astype(float)
    out: dict[str, np.ndarray] = {
        "days_since_run": since,
        "runs_since_layoff": np.where(ran, np.where(since >= LAYOFF_DAYS, 0.0, spell), np.nan),
        "no_run_found": (~ran).astype(float),
    }
    wpos = mf._last_lookup(form.weight_key, target, horse)
    median = _at(form.weight_median, wpos, np.nan)
    today = np.where(_announced(card, at), _num(card["horse_wt_kg"]), np.nan)
    out["body_wt_vs_median_kg"] = today - median

    count = np.full(len(card), np.nan)
    if form.workout_key is not None:
        upto = np.searchsorted(form.workout_key, target, side="left")
        after = np.searchsorted(form.workout_key, horse * _SPAN + last_day, side="right")
        known = ran & (form.workouts_from is not None) & (last_day >= (form.workouts_from or 0))
        count = np.where(known, (upto - after).astype(float), np.nan)
    out["workouts_since_run"] = count

    ae = np.ones(len(card))  # market_form's value for a trainer without a run (no form at all)
    for day in np.unique(days) if len(form.ae.horse_key) else ():
        rows = np.flatnonzero(days == day)
        on = (mf._EPOCH + np.timedelta64(int(day), "D")).item()
        made = mf.features_at(card.iloc[rows], form.ae, on, prior)
        ae[rows] = made["trainer_layoff_ae"].to_numpy(dtype=float)
    out["trainer_layoff_ae"] = ae

    names = list(FEATURES)
    if jrdb is not None:
        out |= _jrdb(card, jrdb)
        names += JRDB_FEATURES
    result = pd.DataFrame(
        {"race_id": card["race_id"].to_numpy(), "horse_id": card["horse_id"].to_numpy()}
    )
    return result.assign(**{name: out[name] for name in names})


def layoff_features(
    card: pd.DataFrame,
    form: pd.DataFrame,
    *,
    race_date: date,
    at,
    workouts: pd.DataFrame | None = None,
    jrdb: pd.DataFrame | None = None,
    prior: float = AE_PRIOR,
) -> pd.DataFrame:
    """One row per card row: race_id, horse_id and `FEATURES` (with `JRDB_FEATURES` when `jrdb`
    is given) as known at `at` on race_date (module docstring)."""
    prepared = prepare(form, workouts=workouts)
    return features_at(card, prepared, at=at, race_date=race_date, jrdb=jrdb, prior=prior)


def fill_unknown(features: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Each null of `names` filled with its race's mean over the runners that have a value, 0 when
    none has: the harness drops a race where a runner lacks a feature, and the unknown is carried
    by `no_run_found`, so a race with a horse without form keeps its whole field."""
    race = features["race_id"]
    filled = {
        n: features[n].fillna(features[n].groupby(race).transform("mean")).fillna(0.0)
        for n in names
    }
    return features.assign(**filled)


# --------------------------------------------------------------------------- the family


def mining_spec(**overrides) -> mining.MiningSpec:
    """The family's pre-registered mining spec; `overrides` replace its fields."""
    fields = {
        "family_id": FAMILY,
        "ticket": TICKET,
        "features": FEATURES,
        "checkpoints": CHECKPOINTS,
        "discovery_end": date(2019, 12, 31),
        "seed": TICKET,
        "member": MEMBER,
    }
    return mining.MiningSpec(**(fields | overrides))


def confirm(
    frame: pd.DataFrame,
    spec: mining.MiningSpec,
    discovery: mining.Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> mining.Confirmation:
    """`mining.confirm` of `spec` with its members named `layoff_v1-t<k>` and
    `layoff_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)


def frame_spec() -> dict:
    """The harness frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": FAMILY,
        "member": MEMBER,
        "features": list(FEATURES),
        "layoff_days": LAYOFF_DAYS,
        "form": f"the frame's runs block from {FORM_FIRST_YEAR} (JRA, NAR, overseas), a run known "
        "from 00:00 JST of the next day; scratched entries and holdout days dropped",
        "body_weight": "race-day horse_wt_kg from post_utc - 60 min minus the median of the "
        "horse's earlier weighted runs, NAR and overseas weights included",
        "workouts": f"jravan workouts, course {WORKOUT_COURSE} only, after the last run's day and "
        "before race_date; null when the last run precedes the table's first workout",
        "trainer_layoff_ae": f"market_form.features_at over the full form, prior {AE_PRIOR}; "
        "a form run without a price has won 0 and q_final 0",
        "fill": "each null feature: its race's mean over the runners with a value, else 0; "
        "no_run_found carries the unknown (no feature says debut)",
        "rows": "the frame's spine from FRAME_START; labels y_price, y_result; ln_q_proj from "
        "board_t11 / board_t6 Win prices by money_flow.harness_frame (full-era fold nowcasts)",
        "checkpoints": list(CHECKPOINTS),
        "nowcast_variant": flow.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame

_CARD_COLUMNS = ("jockey_code", "trainer_code", "actual_wt_kg", "horse_wt_kg")


def load_form(last_year: int, *, workouts: bool = True) -> Form:
    """The runs block from FORM_FIRST_YEAR to `last_year` and the hill workouts, prepared."""
    from horsetrack.countries.japan.frame.blocks.runs import load_runs
    from horsetrack.countries.japan.models.v0.store import read_store_table

    runs = load_runs(range(FORM_FIRST_YEAR, last_year + 1), columns=list(FORM_COLUMNS))
    table = None
    if workouts:
        table = read_store_table(
            "workouts",
            columns=["horse_id", "workout_date"],
            start=date(FORM_FIRST_YEAR, 1, 1),
            end=date(last_year, 12, 31),
            touches_price=False,
            where=ds.field("course") == WORKOUT_COURSE,
            source="jravan",
        ).to_pandas()
    return prepare(runs, workouts=table)


def real_frame(
    years: Iterable[int], *, form: Form, nowcasts, echo=print, keep: Sequence[str] | None = None
) -> pd.DataFrame:
    """The harness frame of the real master frame, a year at a time (module docstring); only
    `keep` of the features when given, as float32."""
    from horsetrack.countries.japan.frame.load import load_frame

    names = list(FEATURES) if keep is None else list(dict.fromkeys(keep))
    parts = []
    for year in years:
        rows = load_frame([year], columns=[*flow.FRAME_LABEL_COLUMNS, *_CARD_COLUMNS])
        rows = rows.loc[rows["horse_id"].notna()].reset_index(drop=True)
        labels, boards = flow.labels_and_boards(rows)
        card = pd.DataFrame(
            {
                "race_id": labels["race_id"],
                "race_date": labels["race_date"],
                "horse_id": labels["horse_id"],
                **{c: rows[c].to_numpy() for c in _CARD_COLUMNS},
                "post_utc": pd.to_datetime(rows["post_utc"], utc=True),
            }
        )
        horse_no = pd.to_numeric(rows["horse_no"], errors="coerce").fillna(-1).astype("int64")
        del rows
        feats = []
        for k in CHECKPOINTS:
            made = features_at(card, form, at=card["post_utc"] - pd.Timedelta(minutes=k))
            made = fill_unknown(made, names)[["race_id", "horse_id", *names]]
            feats.append(made.assign(horse_no=horse_no.to_numpy(), checkpoint=np.int64(k)))
        feats = pd.concat(feats, ignore_index=True).astype(dict.fromkeys(names, "float32"))
        part = flow.harness_frame(feats, boards=boards, labels=labels, nowcasts=nowcasts)
        echo(f"{year}: {len(part)} rows, {part['race_id'].nunique()} races")
        parts.append(part)
    if not parts:
        raise ValueError("no year to build")
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- the command


def _out_dir() -> Path:
    return paths.reports_dir() / "mining"


def _discovery_path() -> Path:
    return _out_dir() / f"{FAMILY}-discovery.json"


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
            components={"harness": "research/layoff_mining.py"},
            params={"stage": stage, "spec_hash": _spec_hash(frame_spec())},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
    )


def _frame(registry: Registry, stage: str, years: list[int], keep=None) -> pd.DataFrame:
    """The frame spec frozen, then the harness frame of `years`; a failure is a failed record."""
    registry.freeze_family(FRAME_FAMILY, frame_spec())
    try:
        form = load_form(years[-1])
        return real_frame(years, form=form, nowcasts=flow._nowcasts(), echo=typer.echo, keep=keep)
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}")
        raise


layoff_app = typer.Typer(
    no_args_is_help=True, help="#828: layoff and fitness with the full form, the member layoff_v1."
)


@layoff_app.command("discover")
def discover_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
) -> None:
    """Discovery on the development days to 2019-12-31 (registry records, private report)."""
    spec, registry = mining_spec(), default_registry("japan")
    frame = _frame(registry, "discovery", flow._years(first_year, spec.discovery_end.year))
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = mining.discover(
        frame.reset_index(drop=True), spec, registry=registry, out_dir=_out_dir()
    )
    body = {
        "family_id": FAMILY,
        "survivors": [dataclasses.asdict(s) for s in discovery.survivors],
        "tested": int(discovery.tested),
        "placebo_survivors": int(discovery.placebo_survivors),
        "table": json.loads(discovery.table.to_json(orient="records")),
    }
    path = write_report(_discovery_path(), json.dumps(body, indent=2) + "\n", sources=flow.SOURCES)
    typer.echo(
        f"tested {discovery.tested}, survivors {len(discovery.survivors)}, placebo survivors "
        f"{discovery.placebo_survivors}; discovery saved to {path}"
    )


@layoff_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    discovery = flow.load_discovery(_discovery_path())
    body = mining.confirmation_spec(mining_spec(), discovery, n_boot=n_boot)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@layoff_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files
    layoff_v1-t<k> and layoff_v1-placebo-t<k> and the committed registry summary."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    spec, registry = mining_spec(), default_registry("japan")
    discovery = flow.load_discovery(_discovery_path())
    keep = [s.feature for s in discovery.survivors]
    frame = _frame(registry, "confirmation", flow._years(first_year, last_year), keep=keep)
    result = confirm(frame, spec, discovery, registry=registry, out_dir=_out_dir(), n_boot=n_boot)
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    stages = ("discovery", "placebo-discovery", mining.CONFIRMATION, "frame")
    write_committed_summary(registry, families=tuple(f"{FAMILY}-{s}" for s in stages))
    typer.echo(f"{len(result.table)} rows; report {result.report}")
