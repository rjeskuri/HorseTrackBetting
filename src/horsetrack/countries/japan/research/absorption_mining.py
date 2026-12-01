"""Day-of announcement absorption and race-day scratch times, the board member
`board_absorption_v1` (#829; epic #790, owner's decision 4): a mining family run through
`research/mining.py` (#807, #808).

`scratch_times(panel)` dates each race-day scratch on the capture panel (`load_captures` of
`frame.blocks.captures`, #899): the first capture of the race on which the runner's Win price is
null and the panel marks it scratched (`scratched`: its WIN or PLACE status text, stripped, is
'SCR', or JRA-VAN's '****' or '----'; `checkpoints.is_scratch`, #1020), after a capture on which
it was priced
(`scratch_utc`, that capture's stamp; `scratch_min_to_post`, its minutes to the post). The scratch
happened between the capture before and that one. A null price without scratch text is unpriced,
not scratched; scratch text with a stale price waits for the price to turn null; a runner null and
scratched on its race's first capture is undated (its scratch precedes every board held).
`write_scratch_times` writes a year of them privately to
`features/japan/scratch_times/<year>.parquet` under the data directory. The table is a measured
alternative for later readers to the card views' scratches: the views keep the owner's accepted
leak (`results_derived` in config/availability.yaml; docs/specs/as-of.md, "Accepted leak") and do
not read it.

`absorption_features(panel, scratch_times, *, checkpoint, going=None)` reads the panel as known
at T-k, as `money_flow.flow_features`: the captures stamped at or before post - k min
(min_to_post >= k), the latest of them a race's "now"; a scratch is known at T-k when
scratch_min_to_post >= k. Per runner not scratched now, `FEATURES`:

- `late_scratch`: 1 when a known scratch of the race is dated after post - LATE_MIN min
  (scratch_min_to_post < 60), else 0. On the frame's panel (window captures from post - 60 min,
  plus one eve and one morning capture) a scratch made between the morning capture and the window
  is dated on the window's first capture, so it counts as late;
- `win_scratch_absorbed`: for the race's latest known late scratch (the horses X dated on one
  capture), with s the Win share (1/O) / sum(1/O) over the runners priced and not scratched on a
  capture, (s_at - s_before) / sum over X of s_before, `at` the scratch's capture and `before` the
  race's latest capture stamped before it: the part of X's money this runner took (over a race's
  remaining runners it sums to 1); NaN without a known late scratch or a price on either capture;
- `win_weight_move`: around the body-weight announcement (about post - 65 min), ln O on the
  latest capture stamped at or before post - 50 min minus ln O on the latest at or before
  post - 70 min (on the frame's panel that base is the morning capture); NaN without either
  capture, or when they are one capture (no board between them);
- `field_8_to_7`: 1 when the race's field (runners not scratched) was 8 or more on its first
  capture and is 7 or fewer now (Place pays two places instead of three), else 0;
- `going_change`: from `going` (one row per race: race_id, meeting_id, surface, post_utc, going,
  going_avail_utc; the frame's `card_going` block, the race's own going gated at post_utc - 60
  min), 1 when the race's going known by post - k differs from the going of the meeting's
  earliest race on the same surface whose going is known by then, else 0; NaN without `going`,
  or when the race's own going is not known by post - k.

`late_scratch`, `field_8_to_7` and `going_change` are race-level: the harness's conditional logit
cannot identify a value shared by every runner of a race, so their discovery fits are recorded as
failed (`mining._fit_one`), kept in the record; the runner-level features carry the family.

`mining_spec`, `FAMILY`, `MEMBER` and `confirm` pin the family; `real_frame` builds the harness
frame a year at a time from the capture panel and the master frame (card_going, card's surface,
y_price, y_result and board_t11 / board_t6 through `money_flow.harness_frame`), writing each
year's scratch times; a null feature stays null (a fit leaves that race out). The construction is
frozen on `<FAMILY>-frame` (`frame_spec`) before any row is read. The command
`horsetrack japan mining absorption discover|freeze|confirm` runs it (nothing here places or
sizes a bet).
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
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow

FAMILY = "japan-mining-absorption-v1"
FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "board_absorption_v1"
TICKET = 829
CHECKPOINTS = (11, 6)
KEYS = flow.KEYS
LATE_MIN = 60  # a scratch dated after post - 60 min is late
WEIGHT_BASE_MIN = 70  # the body weights come out about post - 65 min: the move spans 70 to 50
WEIGHT_END_MIN = 50
FIELD_FROM, FIELD_TO = 8, 7  # Place pays three places on 8 runners or more, two on 5 to 7
FEATURES = (
    "late_scratch",
    "win_scratch_absorbed",
    "win_weight_move",
    "field_8_to_7",
    "going_change",
)
TIMES_COLUMNS = ("race_id", "horse_no", "horse_id", "scratch_utc", "scratch_min_to_post")
PANEL_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "kind",
    "min_to_post",
    "win_odds",
    "scratched",
)
GOING_COLUMNS = ("race_id", "meeting_id", "surface", "post_utc", "going", "going_avail_utc")
_EPS = 1e-9  # minutes: a capture stamped exactly at post - k is readable at T-k


def _ns(values) -> np.ndarray:
    """UTC times as int64 nanoseconds, whatever their unit."""
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(values), utc=True)).as_unit("ns").asi8


# --------------------------------------------------------------------------- scratch times


def scratch_times(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per (race_id, horse_no) whose Win price turns null with scratch text on a capture
    after one on which it was priced (module docstring): TIMES_COLUMNS."""
    rows = panel.loc[:, ["race_id", "horse_no", "horse_id", "stamp_utc", "min_to_post"]]
    odds = panel["win_odds"].to_numpy(dtype=float)
    rows = rows.assign(
        _priced=np.isfinite(odds) & (odds > 0),
        _turned=np.isnan(odds) & panel["scratched"].to_numpy(dtype=bool),
    )
    rows = rows.sort_values(["race_id", "horse_no", "stamp_utc"], kind="mergesort")
    runner = rows.groupby(["race_id", "horse_no"], sort=False).ngroup().to_numpy()
    seen = pd.Series(rows["_priced"].to_numpy(dtype=np.int8)).groupby(runner).cummax()
    # a turned row is unpriced, so `seen` there counts the runner's earlier captures only
    hit = rows["_turned"].to_numpy(dtype=bool) & seen.to_numpy(dtype=bool)
    first = rows.loc[hit].drop_duplicates(["race_id", "horse_no"], keep="first")
    out = pd.DataFrame(
        {
            "race_id": first["race_id"].to_numpy(),
            "horse_no": first["horse_no"].to_numpy(dtype="int64"),
            "horse_id": first["horse_id"].to_numpy(),
            "scratch_utc": first["stamp_utc"].to_numpy(),
            "scratch_min_to_post": first["min_to_post"].to_numpy(dtype="float64"),
        }
    )
    if out.empty:  # keep the stamp's type on an empty table
        out = out.astype({"scratch_utc": "datetime64[us, UTC]"})
    return out.loc[:, list(TIMES_COLUMNS)].reset_index(drop=True)


def scratch_times_path(year: int) -> Path:
    return paths.data_dir() / "features" / "japan" / "scratch_times" / f"{int(year)}.parquet"


def write_scratch_times(times: pd.DataFrame, *, year: int) -> Path:
    """`times` written to `features/japan/scratch_times/<year>.parquet` under the data directory
    (outside the repository, `paths.data_dir`); returns the path."""
    path = scratch_times_path(year)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    times.loc[:, list(TIMES_COLUMNS)].to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- features


def _empty_features() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in (*KEYS, *FEATURES)})
    return out.astype(
        {"race_id": object, "horse_no": "int64", "horse_id": object, "checkpoint": "int64"}
    )


def _late_scratches(times: pd.DataFrame, k: int) -> dict[str, tuple[int, np.ndarray]]:
    """Per race_id, its latest late scratch known at T-k: (the capture's stamp in ns, the horse
    numbers dated on it)."""
    minutes = times["scratch_min_to_post"].to_numpy(dtype=float)
    late = times.loc[(minutes >= k - _EPS) & (minutes < LATE_MIN)]
    if late.empty:
        return {}
    late = late.assign(
        _race=late["race_id"].astype(str).to_numpy(dtype=object), _ns=_ns(late["scratch_utc"])
    )
    out = {}
    for race_id, rows in late.groupby("_race", sort=False):
        stamp = int(rows["_ns"].max())
        horses = rows.loc[rows["_ns"] == stamp, "horse_no"].to_numpy(dtype="int64")
        out[str(race_id)] = (stamp, horses)
    return out


def going_changes(going: pd.DataFrame, *, checkpoint: int) -> pd.Series:
    """`going_change` per race_id at T-`checkpoint` (module docstring), from one row per race."""
    k = int(checkpoint)
    g = going.loc[:, list(GOING_COLUMNS)].drop_duplicates("race_id").reset_index(drop=True)
    value = g["going"].astype(object).where(g["going"].notna(), None)
    g = pd.DataFrame(
        {
            "race_id": g["race_id"].astype(str).to_numpy(dtype=object),
            "meeting_id": g["meeting_id"].astype(object).to_numpy(),
            "surface": g["surface"].astype(object).to_numpy(),
            "post": pd.to_datetime(g["post_utc"], utc=True).to_numpy(),
            "going": value.to_numpy(dtype=object),
            "avail": pd.to_datetime(g["going_avail_utc"], utc=True).to_numpy(),
        }
    )
    g["cut"] = g["post"] - np.timedelta64(k, "m")
    known = g["going"].notna() & g["avail"].notna() & g["meeting_id"].notna()
    known &= g["surface"].notna()
    out = pd.Series(np.nan, index=pd.Index(g["race_id"], name="race_id"), dtype="float64")
    own = known & (g["avail"] <= g["cut"])  # a null post or avail compares false
    if not own.any():
        return out
    targets = g.loc[own, ["race_id", "meeting_id", "surface", "cut", "going"]]
    pool = g.loc[known, ["meeting_id", "surface", "post", "race_id", "avail", "going"]]
    pairs = targets.merge(pool, on=["meeting_id", "surface"], suffixes=("", "_other"))
    pairs = pairs.loc[pairs["avail"] <= pairs["cut"]]
    first = pairs.sort_values(["race_id", "post", "race_id_other"], kind="mergesort")
    first = first.drop_duplicates("race_id", keep="first").set_index("race_id")
    changed = (first["going"] != first["going_other"]).astype("float64")
    out.loc[changed.index] = changed.to_numpy()
    return out


def _race(race: pd.DataFrame, k: int, late: tuple[int, np.ndarray] | None) -> dict | None:
    """One race's readable captures as the features of its runners not scratched now."""
    stamps, s_idx = np.unique(_ns(race["stamp_utc"]), return_inverse=True)  # oldest first
    horses, h_idx = np.unique(race["horse_no"].to_numpy(dtype="int64"), return_inverse=True)
    n_c, n_h = len(stamps), len(horses)
    minutes = np.full(n_c, np.nan)
    minutes[s_idx] = race["min_to_post"].to_numpy(dtype=float)
    present = np.zeros((n_c, n_h), dtype=bool)
    present[s_idx, h_idx] = True
    scratched = np.zeros((n_c, n_h), dtype=bool)
    scratched[s_idx, h_idx] = race["scratched"].to_numpy(dtype=bool)
    odds = np.full((n_c, n_h), np.nan)
    odds[s_idx, h_idx] = race["win_odds"].to_numpy(dtype=float)
    odds[scratched | ~(odds > 0)] = np.nan
    now = n_c - 1
    runner = present[now] & ~scratched[now]
    if not runner.any():
        return None
    ids = np.empty(n_h, dtype=object)
    at_now = s_idx == now
    ids[h_idx[at_now]] = race["horse_id"].to_numpy(dtype=object)[at_now]

    inv = 1.0 / odds
    sums = np.nansum(inv, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(sums > 0, inv / sums, np.nan)

    absorbed = np.full(n_h, np.nan)
    if late is not None:
        stamp, gone = late
        at = int(np.searchsorted(stamps, stamp))
        cols = np.searchsorted(horses, gone)
        on_board = (cols < n_h) & (horses[np.minimum(cols, n_h - 1)] == gone)
        if at < n_c and stamps[at] == stamp and at > 0 and on_board.all():
            before = share[at - 1, cols]
            denom = before.sum() if np.isfinite(before).all() else np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                absorbed = (share[at] - share[at - 1]) / denom

    move = np.full(n_h, np.nan)
    base = np.flatnonzero(minutes >= WEIGHT_BASE_MIN - _EPS)
    end = np.flatnonzero(minutes >= WEIGHT_END_MIN - _EPS)
    if len(base) and len(end) and end[-1] != base[-1]:
        move = np.log(odds[end[-1]]) - np.log(odds[base[-1]])

    field_first = int((present[0] & ~scratched[0]).sum())
    crossed = float(field_first >= FIELD_FROM and int(runner.sum()) <= FIELD_TO)
    out = {
        "horse_no": horses[runner],
        "horse_id": ids[runner],
        "late_scratch": np.full(n_h, float(late is not None)),
        "win_scratch_absorbed": absorbed,
        "win_weight_move": move,
        "field_8_to_7": np.full(n_h, crossed),
    }
    for name in ("late_scratch", "win_scratch_absorbed", "win_weight_move", "field_8_to_7"):
        out[name] = np.asarray(out[name], dtype=float)[runner]
    return out


def absorption_features(
    panel: pd.DataFrame,
    scratch_times: pd.DataFrame,
    *,
    checkpoint: int,
    going: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (race_id, horse_no) not scratched on its race's board at T-`checkpoint`: KEYS
    and FEATURES from the captures readable then, the scratches known then and, with `going`,
    the goings known then (module docstring). `scratch_times` may cover the whole day."""
    k = int(checkpoint)
    readable = panel["min_to_post"].to_numpy(dtype=float) >= k - _EPS
    rows = panel.loc[readable, list(PANEL_COLUMNS)]
    if rows.empty:
        return _empty_features()
    late = _late_scratches(scratch_times, k)
    rows = rows.sort_values(["race_id", "stamp_utc", "horse_no"], kind="mergesort")
    parts = []
    for race_id, race in rows.groupby("race_id", sort=True):
        got = _race(race, k, late.get(str(race_id)))
        if got is None:
            continue
        part = pd.DataFrame(got)
        part.insert(0, "race_id", race_id)
        parts.append(part)
    if not parts:
        return _empty_features()
    out = pd.concat(parts, ignore_index=True)
    if going is None:
        out["going_change"] = np.nan
    else:
        changes = going_changes(going, checkpoint=k)
        out["going_change"] = out["race_id"].astype(str).map(changes).astype("float64")
    out["checkpoint"] = np.int64(k)
    out = out.astype({"horse_no": "int64", "checkpoint": "int64"})
    return out.loc[:, [*KEYS, *FEATURES]]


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
    """`mining.confirm` of `spec` with its members named `board_absorption_v1-t<k>` and
    `board_absorption_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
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
        "panel": "the frame's capture panel (load_captures), a capture readable at T-k when "
        "min_to_post >= k; runners not scratched on the latest readable capture",
        "scratch_times": "the first capture with a null Win price and the panel's scratched flag "
        "(status 'SCR', '****' or '----', checkpoints.is_scratch) after a priced one; known at "
        "T-k when scratch_min_to_post >= k; written to features/japan/scratch_times/<year>.parquet",
        "late_scratch_min": LATE_MIN,
        "win_scratch_absorbed": "the latest known late scratch: Win shares over the priced "
        "unscratched runners, the scratch's capture minus the one before, over the scratched "
        "horses' share before",
        "win_weight_move": f"ln O at the latest capture at or before post - {WEIGHT_END_MIN} min "
        f"minus at the latest at or before post - {WEIGHT_BASE_MIN} min; null when one capture",
        "field_8_to_7": f"field on the race's first capture >= {FIELD_FROM} and now <= {FIELD_TO}",
        "going_change": "card_going's going (known from post_utc - 60 min) of the race known by "
        "post - k against the meeting's earliest race on the same surface (card's surface) "
        "known by then; null when the race's own is not known",
        "fill": "none: a null feature leaves its race out of that fit (mining.discover)",
        "race_level": "late_scratch, field_8_to_7 and going_change are race-level: failed fits "
        "in discovery (mining._fit_one refuses a feature constant within every race)",
        "rows": "the frame's spine; labels y_price, y_result; ln_q_proj from board_t11 / "
        "board_t6 Win prices by money_flow.harness_frame (full-era fold nowcasts)",
        "checkpoints": list(CHECKPOINTS),
        "nowcast_variant": flow.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame

_GOING_FRAME_COLUMNS = ("going", "surface")


def going_table(rows: pd.DataFrame) -> pd.DataFrame:
    """`absorption_features`'s `going` input from master-frame rows read with the spine, the
    card_going block's going (with its card_going_avail_utc) and the card's surface."""
    races = rows.drop_duplicates("race_id")
    return pd.DataFrame(
        {
            "race_id": races["race_id"].astype(str).to_numpy(dtype=object),
            "meeting_id": (races["race_date"].astype(str) + ":" + races["venue"].astype(str))
            .astype(object)
            .to_numpy(),
            "surface": races["surface"].astype(object).to_numpy(),
            "post_utc": pd.to_datetime(races["post_utc"], utc=True).to_numpy(),
            "going": races["going"].astype(object).to_numpy(),
            "going_avail_utc": pd.to_datetime(races["card_going_avail_utc"], utc=True).to_numpy(),
        }
    )


def real_frame(
    years: Iterable[int], *, nowcasts, echo=print, keep: Sequence[str] | None = None
) -> pd.DataFrame:
    """The harness frame of the real panel, a year at a time (module docstring), each year's
    scratch times written privately; only `keep` of the features when given, as float32."""
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_frame

    names = list(FEATURES) if keep is None else list(dict.fromkeys(keep))
    parts = []
    for year in years:
        panel = load_captures([year], columns=list(PANEL_COLUMNS))
        times = scratch_times(panel)
        write_scratch_times(times, year=year)
        rows = load_frame([year], columns=[*flow.FRAME_LABEL_COLUMNS, *_GOING_FRAME_COLUMNS])
        going = going_table(rows)
        feats = pd.concat(
            [absorption_features(panel, times, checkpoint=k, going=going) for k in CHECKPOINTS],
            ignore_index=True,
        )
        del panel
        feats = feats.loc[:, [*KEYS, *names]].astype(dict.fromkeys(names, "float32"))
        labels, boards = flow.labels_and_boards(rows)
        del rows
        feats = feats.assign(race_id=feats["race_id"].astype(str))
        feats = feats.loc[feats["horse_id"].notna()].assign(
            horse_id=lambda f: f["horse_id"].astype(str)
        )
        part = flow.harness_frame(feats, boards=boards, labels=labels, nowcasts=nowcasts)
        echo(f"{year}: {len(part)} rows, {part['race_id'].nunique()} races, {len(times)} scratches")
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
            components={"harness": "research/absorption_mining.py"},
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


absorption_app = typer.Typer(
    no_args_is_help=True,
    help="#829: day-of announcement absorption and scratch times, the member board_absorption_v1.",
)


@absorption_app.command("discover")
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


@absorption_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    discovery = flow.load_discovery(_discovery_path())
    body = mining.confirmation_spec(mining_spec(), discovery, n_boot=n_boot)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@absorption_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files
    board_absorption_v1-t<k> and board_absorption_v1-placebo-t<k> and the committed registry
    summary."""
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
