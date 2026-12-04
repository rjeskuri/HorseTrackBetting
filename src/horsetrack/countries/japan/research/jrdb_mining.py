"""JRDB's indices at t against the crowd, the private member `jrdb_v1` (#823; epic #790, owner's
decision 4): a mining family run through `research/mining.py` (#807, #808). D21: every record,
report and member file is built on JRDB and stays private.

`jrdb_features(pre_race, board, *, checkpoint)` reads the store table `jrdb_pre_race`
(`jrdb/tables.py`: KYI, CYB and KKA columns, known from 00:00 JST of the race day by
availability.yaml's rule, so every checkpoint of the race day reads them) against the crowd's
Win board at T-k (`money_flow.labels_and_boards`'s shape plus horse_no; only the rows with
checkpoint == k are read). Rows are matched on (race_id, horse_no), a JRDB row's horse_id not
being the spine's; a source column absent from `pre_race` reads as null. One row per board row
at k: `KEYS` (the board's horse_id) and `FEATURES`, every one null for a runner JRDB does not
print:

- `PASS_THROUGH`, under their source names: IDM, the total, info, training, stable, upset and
  longshot indices, the pace and position indices and the days since stabled (KYI); the workout
  and fitness indices (CYB); every `KKA_COLUMNS` count and sire rate (#910);
- `base_odds_gap`: KYI's base odds less the board's Win odds at T-k (null without either; an odds
  of 0 or below is unpriced);
- the string codes as numbers: `kyi_pace_forecast_x_position`, the race's pace forecast (H +1,
  M 0, S -1, else null) times the runner's position index (the forecast is one value per race,
  which a within-race fit cannot use alone); `kyi_grazing_farm_named`, 1 when KYI names a grazing
  farm, else 0; `kyi_grazing_farm_rank_code`, the farm's rank letter A=1 to Z=26 (null without
  one); `cyb_fitness_change_code`, CYB's fitness change code read as a number.

TYB has no release rule (availability.yaml keeps `tyb_` a label prefix of jrdb_pre_race; #832):
a `pre_race` holding a `tyb_*` column is refused with a ValueError and no feature is TYB's. A
`kyi_*` column naming TYB is KYI's.

`mining_spec`, `FAMILY`, `MEMBER`, `discover` and `confirm` pin the family; `discover` and
`confirm` are the harness's with `SOURCES` (JRA-VAN boards and JRDB) on every record and report.
`real_frame` builds the harness frame a year at a time from the master frame (y_price, y_result,
the board_t11 / board_t6 Win prices through `money_flow.harness_frame`) and the store's
jrdb_pre_race (the `SOURCE_COLUMNS` only, never a tyb_ column), every null feature filled with its
race's mean at the same checkpoint (`layoff_mining.fill_unknown`); the construction is frozen on
`<FAMILY>-frame` (`frame_spec`) before any row is read. The command
`horsetrack japan mining jrdb discover|freeze|confirm` runs it from FIRST_YEAR.

v2 (#1042): v1's confirmation is recorded as failed, the unpenalised joint fit of its survivors
being singular (collinear KKA counts) and impractically slow. `FAMILY_V2` confirms the same
survivors (v1's saved discovery, no new discovery) on v1's frame construction (`<FAMILY>-frame`)
with the conditional logit at the fixed ridge `RIDGE_V2`, its members `jrdb_v2-t<k>` and
`jrdb_v2-placebo-t<k>` (`mining_spec_v2`). `freeze --v2` freezes `<FAMILY_V2>-confirmation`
before its scored read and `confirm --v2` runs it; without `--v2` both commands are v1's.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.research import layoff_mining as layoff
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow

FAMILY = "japan-mining-jrdb-v1"
FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "jrdb_v1"
TICKET = 823
FAMILY_V2 = "japan-mining-jrdb-v2"  # v1's survivors confirmed at a fixed ridge (#1042)
MEMBER_V2 = "jrdb_v2"
TICKET_V2 = 1042
RIDGE_V2 = 10.0
CHECKPOINTS = (11, 6)
FIRST_YEAR = 2010  # the ticket's span: jrdb_pre_race from 2010-01
SOURCES = (*mining.SOURCES, "jrdb")  # JRA-VAN boards and JRDB's indices (D21)
PRE_RACE = "jrdb_pre_race"
TYB_PREFIX = "tyb_"
KEYS = flow.KEYS
JOIN = ("race_id", "horse_no")

KYI_INDICES = (
    "kyi_idm",
    "kyi_total_index",
    "kyi_info_index",
    "kyi_training_index",
    "kyi_stable_index",
    "kyi_upset_index",
    "kyi_longshot_index",
    "kyi_pace_index",
    "kyi_position_index",
    "kyi_days_since_stabled",
)
CYB_INDICES = ("cyb_workout_index", "cyb_fitness_index")
_KKA_CONDITIONS = (
    "jra",
    "exchange",
    "other",
    "surface",
    "surface_distance",
    "track_distance",
    "rotation",
    "turn",
    "jockey",
    "going_good",
    "going_yielding",
    "going_heavy",
    "pace_slow",
    "pace_mid",
    "pace_high",
    "season",
    "draw",
    "jockey_distance",
    "jockey_track_distance",
    "jockey_trainer",
    "jockey_owner",
    "jockey_blinkers",
    "trainer_owner",
)
KKA_COLUMNS = (
    *(f"kka_{c}_{place}" for c in _KKA_CONDITIONS for place in ("1st", "2nd", "3rd", "out")),
    "kka_sire_turf_top2_pct",
    "kka_sire_dirt_top2_pct",
    "kka_sire_top2_avg_distance",
    "kka_damsire_turf_top2_pct",
    "kka_damsire_dirt_top2_pct",
    "kka_damsire_top2_avg_distance",
)
PASS_THROUGH = (*KYI_INDICES, *CYB_INDICES, *KKA_COLUMNS)
GAP = "base_odds_gap"
CODED = (
    "kyi_pace_forecast_x_position",
    "kyi_grazing_farm_named",
    "kyi_grazing_farm_rank_code",
    "cyb_fitness_change_code",
)
FEATURES = (*KYI_INDICES, GAP, *CODED[:3], *CYB_INDICES, CODED[3], *KKA_COLUMNS)
BASE_ODDS = "kyi_base_odds"
STRINGS = ("kyi_pace_forecast", "kyi_grazing_farm", "kyi_grazing_farm_rank", "cyb_fitness_change")
SOURCE_COLUMNS = (*KYI_INDICES, BASE_ODDS, *STRINGS, *CYB_INDICES, *KKA_COLUMNS)
PACE_CODES = {"H": 1.0, "M": 0.0, "S": -1.0}


def _num(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _text(values) -> list[str | None]:
    """Stripped upper-case strings, an empty one or a non-string None."""
    return [v.strip().upper() or None if isinstance(v, str) else None for v in values]


def _rank_code(code: str | None) -> float:
    """A rank letter as a number, A=1 to Z=26; anything else null."""
    if code is not None and len(code) == 1 and "A" <= code <= "Z":
        return float(ord(code) - ord("A") + 1)
    return np.nan


def refuse_tyb(pre_race: pd.DataFrame) -> None:
    """ValueError when `pre_race` holds a tyb_ column: TYB has no release rule (#832)."""
    tyb = [str(c) for c in pre_race.columns if str(c).lower().startswith(TYB_PREFIX)]
    if tyb:
        raise ValueError(
            f"TYB columns {tyb} refused: availability.yaml keeps tyb_ a label prefix of "
            f"{PRE_RACE} until the owner's TYB release rule lands (#832)"
        )


def _printed(pre_race: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """`pre_race`'s SOURCE_COLUMNS on `rows` (race_id, horse_no), with `_printed`; a column
    `pre_race` lacks is null."""
    present = [c for c in SOURCE_COLUMNS if c in pre_race.columns]
    pre = pre_race.loc[:, [*JOIN, *present]]
    number = _num(pre["horse_no"])
    pre = pre.loc[np.isfinite(number)].assign(
        race_id=pre["race_id"].astype(str), horse_no=number[np.isfinite(number)].astype(np.int64)
    )
    if pre.duplicated(list(JOIN)).any():
        raise ValueError(f"{PRE_RACE} repeats a (race_id, horse_no)")
    merged = rows.merge(pre.assign(_printed=True), on=list(JOIN), how="left", validate="m:1")
    missing = [c for c in SOURCE_COLUMNS if c not in merged.columns]
    seen = merged["_printed"].eq(True).to_numpy(dtype=bool)
    filled = pd.DataFrame(np.nan, index=merged.index, columns=missing)
    return pd.concat([merged.drop(columns="_printed"), filled], axis=1).assign(_printed=seen)


def jrdb_features(pre_race: pd.DataFrame, board: pd.DataFrame, *, checkpoint: int) -> pd.DataFrame:
    """One row per `board` row at `checkpoint`: KEYS then FEATURES (module docstring)."""
    refuse_tyb(pre_race)
    k = int(checkpoint)
    at = board.loc[board["checkpoint"].to_numpy() == k]
    number = _num(at["horse_no"])
    keys = pd.DataFrame(
        {
            "race_id": at["race_id"].astype(str).to_numpy(),
            "horse_no": np.where(np.isfinite(number), number, -1).astype(np.int64),
            "horse_id": at["horse_id"].to_numpy(),
            "checkpoint": np.full(len(at), k, dtype=np.int64),
        }
    )
    src = _printed(pre_race, keys[list(JOIN)])
    seen = src["_printed"].to_numpy(dtype=bool)
    out: dict[str, np.ndarray] = {name: _num(src[name]) for name in PASS_THROUGH}

    odds = _num(at["win_odds"])
    odds = np.where(odds > 0, odds, np.nan)
    out[GAP] = _num(src[BASE_ODDS]) - odds

    pace = np.array([PACE_CODES.get(c, np.nan) for c in _text(src["kyi_pace_forecast"])])
    out["kyi_pace_forecast_x_position"] = pace.astype(float) * out["kyi_position_index"]
    named = [c is not None for c in _text(src["kyi_grazing_farm"])]
    out["kyi_grazing_farm_named"] = np.array(named, dtype=float)
    ranks = [_rank_code(c) for c in _text(src["kyi_grazing_farm_rank"])]
    out["kyi_grazing_farm_rank_code"] = np.array(ranks, dtype=float)
    out["cyb_fitness_change_code"] = _num(_text(src["cyb_fitness_change"]))

    features = {name: np.where(seen, out[name], np.nan).astype(float) for name in FEATURES}
    return pd.concat([keys, pd.DataFrame(features, index=keys.index)], axis=1)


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


def mining_spec_v2(**overrides) -> mining.MiningSpec:
    """v2's spec (#1042): v1's with family FAMILY_V2, ticket and seed TICKET_V2, member MEMBER_V2
    and ridge RIDGE_V2; `overrides` replace its fields."""
    fields = {
        "family_id": FAMILY_V2,
        "ticket": TICKET_V2,
        "seed": TICKET_V2,
        "member": MEMBER_V2,
        "ridge": RIDGE_V2,
    }
    return mining_spec(**(fields | overrides))


def _member_for(spec: mining.MiningSpec) -> str:
    """The members' stem of the spec's family: MEMBER_V2 for FAMILY_V2, else MEMBER."""
    return MEMBER_V2 if spec.family_id == FAMILY_V2 else MEMBER


def discover(
    frame: pd.DataFrame, spec: mining.MiningSpec, *, registry: Registry, out_dir: Path | str
) -> mining.Discovery:
    """`mining.discover` of `spec`, its records and report naming JRDB among their sources."""
    return mining.discover(frame, spec, registry=registry, out_dir=out_dir, sources=SOURCES)


def confirm(
    frame: pd.DataFrame,
    spec: mining.MiningSpec,
    discovery: mining.Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> mining.Confirmation:
    """`mining.confirm` of `spec` with its members named `<stem>-t<k>` and
    `<stem>-placebo-t<k>` (`jrdb_v2` for FAMILY_V2, else `jrdb_v1`), its records naming JRDB;
    the caller freezes `<family_id>-confirmation` first."""
    member = _member_for(spec)
    if spec.member != member:
        spec = dataclasses.replace(spec, member=member)
    return mining.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=out_dir,
        n_boot=n_boot,
        sources=SOURCES,
    )


def frame_spec() -> dict:
    """The harness frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": FAMILY,
        "member": MEMBER,
        "features": list(FEATURES),
        "first_year": FIRST_YEAR,
        "source": f"store table {PRE_RACE} (KYI, CYB, KKA; 00:00 JST of the race day), columns "
        f"{list(SOURCE_COLUMNS)} only; a tyb_ column is refused (no TYB release rule, #832)",
        "join": "jrdb_pre_race on the spine's (race_id, horse_no); a runner JRDB does not print "
        "has every feature null before the fill",
        "base_odds_gap": "kyi_base_odds minus the board_t<k> Win odds (null without either)",
        "codes": {
            "kyi_pace_forecast_x_position": "H +1, M 0, S -1 times kyi_position_index",
            "kyi_grazing_farm_named": "1 when kyi_grazing_farm names a farm, else 0",
            "kyi_grazing_farm_rank_code": "the rank letter, A=1 to Z=26",
            "cyb_fitness_change_code": "cyb_fitness_change read as a number",
        },
        "fill": "each null feature: its race's mean at the same checkpoint over the runners with "
        "a value, else 0 (layoff_mining.fill_unknown)",
        "rows": "the frame's spine; labels y_price, y_result; ln_q_proj from board_t11 / board_t6 "
        "Win prices by money_flow.harness_frame (full-era fold nowcasts)",
        "checkpoints": list(CHECKPOINTS),
        "nowcast_variant": flow.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame


def load_pre_race(year: int) -> pd.DataFrame:
    """jrdb_pre_race's join keys and SOURCE_COLUMNS of `year`'s development days."""
    from horsetrack.countries.japan.models.v0.store import read_store_table

    return read_store_table(
        PRE_RACE,
        columns=[*JOIN, *SOURCE_COLUMNS],
        start=date(year, 1, 1),
        end=date(year, 12, 31),
        touches_price=False,  # KYI's base odds are JRDB's forecast, not a pool price
        source="jra",
    ).to_pandas()


def real_frame(
    years: Iterable[int], *, nowcasts, echo=print, keep: Sequence[str] | None = None
) -> pd.DataFrame:
    """The harness frame of the real master frame and jrdb_pre_race, a year at a time (module
    docstring); only `keep` of the features when given, as float32."""
    from horsetrack.countries.japan.frame.load import load_frame

    names = list(FEATURES) if keep is None else list(dict.fromkeys(keep))
    parts = []
    for year in years:
        rows = load_frame([year], columns=list(flow.FRAME_LABEL_COLUMNS))
        rows = rows.loc[rows["horse_id"].notna()].reset_index(drop=True)
        labels, boards = flow.labels_and_boards(rows)
        numbers = pd.DataFrame(
            {
                "race_id": labels["race_id"].to_numpy(),
                "horse_id": labels["horse_id"].to_numpy(),
                "horse_no": pd.to_numeric(rows["horse_no"], errors="coerce")
                .fillna(-1)
                .astype("int64")
                .to_numpy(),
            }
        ).drop_duplicates(["race_id", "horse_id"])
        del rows
        boards = boards.merge(numbers, on=["race_id", "horse_id"], how="left", validate="m:1")
        pre = load_pre_race(year)
        feats = []
        for k in CHECKPOINTS:
            made = jrdb_features(pre, boards, checkpoint=k)
            feats.append(layoff.fill_unknown(made, names)[[*KEYS, *names]])
        del pre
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
            sources=SOURCES,
            fold_scheme="none",
            components={"harness": "research/jrdb_mining.py"},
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
        return real_frame(years, nowcasts=flow._nowcasts(), echo=typer.echo, keep=keep)
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}")
        raise


jrdb_app = typer.Typer(
    no_args_is_help=True, help="#823: JRDB's indices at t against the crowd, the member jrdb_v1."
)


@jrdb_app.command("discover")
def discover_command(
    first_year: int = typer.Option(FIRST_YEAR, "--first-year", help="The first race year read."),
) -> None:
    """Discovery on the development days to 2019-12-31 (registry records, private report)."""
    spec, registry = mining_spec(), default_registry("japan")
    frame = _frame(registry, "discovery", flow._years(first_year, spec.discovery_end.year))
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = discover(frame.reset_index(drop=True), spec, registry=registry, out_dir=_out_dir())
    body = {
        "family_id": FAMILY,
        "survivors": [dataclasses.asdict(s) for s in discovery.survivors],
        "tested": int(discovery.tested),
        "placebo_survivors": int(discovery.placebo_survivors),
        "table": json.loads(discovery.table.to_json(orient="records")),
    }
    path = write_report(_discovery_path(), json.dumps(body, indent=2) + "\n", sources=SOURCES)
    typer.echo(
        f"tested {discovery.tested}, survivors {len(discovery.survivors)}, placebo survivors "
        f"{discovery.placebo_survivors}; discovery saved to {path}"
    )


V2_HELP = "v2 (#1042): v1's survivors confirmed at ridge RIDGE_V2, the members jrdb_v2."


@jrdb_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
    v2: bool = typer.Option(False, "--v2", help=V2_HELP),
) -> None:
    """Freeze `<family>-confirmation` on v1's saved discovery (irreversible; again is a no-op);
    with --v2, FAMILY_V2's."""
    spec = mining_spec_v2() if v2 else mining_spec()
    discovery = flow.load_discovery(_discovery_path())
    body = mining.confirmation_spec(spec, discovery, n_boot=n_boot)
    family = f"{spec.family_id}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@jrdb_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(FIRST_YEAR, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
    v2: bool = typer.Option(False, "--v2", help=V2_HELP),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files
    jrdb_v1-t<k> and jrdb_v1-placebo-t<k> (with --v2, jrdb_v2-...; private) and the committed
    registry summary (the licensed values withheld)."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    spec, registry = (mining_spec_v2() if v2 else mining_spec()), default_registry("japan")
    discovery = flow.load_discovery(_discovery_path())
    family = f"{spec.family_id}-{mining.CONFIRMATION}"
    body = mining.frozen_confirmation(registry, spec, discovery, n_boot=n_boot)
    if registry.frozen_spec_hash(family) != _spec_hash(body):  # before the hours of frame
        raise mining.FamilyNotFrozen(f"family {family!r} is not frozen with this spec: freeze it")
    keep = [s.feature for s in discovery.survivors]
    frame = _frame(registry, "confirmation", flow._years(first_year, last_year), keep=keep)
    result = confirm(frame, spec, discovery, registry=registry, out_dir=_out_dir(), n_boot=n_boot)
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    stages = ("discovery", "placebo-discovery", mining.CONFIRMATION, "frame")
    families = tuple(f"{FAMILY}-{s}" for s in stages)
    if v2:
        families += (family,)
    write_committed_summary(registry, families=families)
    typer.echo(f"{len(result.table)} rows; report {result.report}")
