"""Money flow against the stock, the board member `board_flow_v1` (#810; epic #790, owner's
decisions 2, 4 and 6): the first mining family, run through `research/mining.py` (#807, #808).

`flow_features(panel, *, checkpoint)` reads the capture panel (`load_captures` of
`frame.blocks.captures`, #899) as known at T-k: the captures stamped at or before post - k min
(min_to_post >= k), the
latest of them a race's "now". Per runner not scratched now, in Win (win_odds, win_pool_yen) and
Place (place_lo, place_pool_yen), with s = (1/O) / sum(1/O) over the race's runners not scratched
now and P the pool total:

- `p_yen`: P_now x s_now;
- `p_flow_share_w`, `p_flow_stock_w` (w in 5, 15, 60): from the latest capture stamped at or before
  post - k - w min, the share of the new money that went on the horse, (P_now s_now - P_base
  s_base) / (P_now - P_base), and that share over s_base; NaN without a base or new money. On
  the frame's capture panel (window captures from post - 60 min only, `frame.checkpoints`
  WINDOW_MIN, plus one eve and one morning capture) the 60-minute base falls before the window
  and resolves to the morning capture: the `_60` features are the flow from the morning board
  to T-k, not over the last 60 minutes (the names stay: the v1 spec is frozen with them);
- `p_overnight_flow_share`, `p_overnight_flow_stock`: the same from the latest 'eve' capture (the
  evening close) to the first 'morning' capture;
- `p_slope_30`, `p_curvature_30`: the least-squares slope of ln O on minutes over the captures in
  [post - k - 30, post - k], and twice the quadratic fit's t^2 coefficient;
- `p_shortenings`: the consecutive captures, ending now, whose O is below the one before;
- `p_became_fav`, `p_lost_fav`: the horse has the lowest O now and did not on the morning capture,
  or the reverse (ties to the lower horse number; NaN without a morning capture);
- `p_min_since_max_move`, `p_max_move_per_new_money`: of the steps between consecutive captures in
  [post - k - 60, post - k], the one with the largest |delta ln O|: minutes from its later stamp to
  post - k, and its delta ln O over the pool's growth on that step.

`harness_frame(features, *, boards, labels, nowcasts)` adds what `mining.discover` and
`mining.confirm` read: race_date, meeting_id, won and win_dividend from the labels (the y_price
block's names), ln_q_final (the final Win prices normalised), ln_q_proj (the T-k Win board
projected by its fold's nowcast, `FoldNowcasts.nowcast_for`, normalised over the T-k board; NaN
where it refuses the day), era_pre_reform (D10) and starter (#1067). A features row is a decision
row: a runner with a final Win price (a starter), or one priced on its T-k board that has none
(scratched after T-k: kept with starter False, won False, ln_q_final and win_dividend NaN, its
ln_q_proj and features as at T-k); ln_q_final is normalised over the starters. A features row
without a label, with neither a final price nor a T-k board price (scratched before T-k), or of a
race with no starter (no result yet, so no outcome), is left out. `mining_spec`, `FAMILY`,
`MEMBER` and `confirm` pin the family; the command
`horsetrack japan mining money-flow discover|freeze|confirm` runs it on the real frame a year at a
time (the T-6-to-close move is a target, never a feature; nothing here places or sizes a bet).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-money-flow-v1"
MEMBER = "board_flow_v1"
TICKET = 810
CHECKPOINTS = (11, 6)
KEYS = ("race_id", "horse_no", "horse_id", "checkpoint")
POOLS = {"win": ("win_odds", "win_pool_yen"), "place": ("place_lo", "place_pool_yen")}
WINDOWS = (5, 15, 60)
TREND_MIN = 30
MOVE_MIN = 60
_PER_POOL = (
    "yen",
    *(f"flow_share_{w}" for w in WINDOWS),
    *(f"flow_stock_{w}" for w in WINDOWS),
    "overnight_flow_share",
    "overnight_flow_stock",
    "slope_30",
    "curvature_30",
    "shortenings",
    "became_fav",
    "lost_fav",
    "min_since_max_move",
    "max_move_per_new_money",
)
FEATURE_COLUMNS = tuple(f"{p}_{name}" for p in POOLS for name in _PER_POOL)
PANEL_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "kind",
    "min_to_post",
    "win_odds",
    "place_lo",
    "scratched",
    "win_pool_yen",
    "place_pool_yen",
)
_EPS = 1e-9  # minutes: a capture stamped exactly at post - k is readable at T-k


# --------------------------------------------------------------------------- features


def _empty_features(k: int) -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in (*KEYS, *FEATURE_COLUMNS)})
    return out.astype({"race_id": object, "horse_no": "int64", "horse_id": object}).assign(
        checkpoint=pd.Series(dtype="int64")
    )


def _flow(p_now, s_now, p_base, s_base) -> tuple[np.ndarray, np.ndarray]:
    """(flow share, flow / stock) of the money from the base to now; NaN without new money."""
    new = p_now - p_base
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (p_now * s_now - p_base * s_base) / new if new != 0 else np.full_like(s_now, np.nan)
        ratio = share / s_base
    return np.where(np.isfinite(share), share, np.nan), np.where(np.isfinite(ratio), ratio, np.nan)


def _trend(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column of `y` (rows at times `t`, NaN where unpriced): the least-squares slope of y on
    t, and 2c of the least-squares y = a + b t + c t^2 (NaN with too few points)."""
    n_h = y.shape[1]
    slope, curve = np.full(n_h, np.nan), np.full(n_h, np.nan)
    if len(t) < 2:
        return slope, curve
    t = t - t.mean()
    ok = np.isfinite(y)
    yv = np.where(ok, y, 0.0)
    w = ok.astype(float)
    tc = t[:, None]
    s = [(w * tc**p).sum(axis=0) for p in range(5)]  # sum of t^p over the valid points
    sy = [(w * yv * tc**p).sum(axis=0) for p in range(3)]
    n = s[0]
    denom = n * s[2] - s[1] ** 2
    lin = (n >= 2) & (np.abs(denom) > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(lin, (n * sy[1] - s[1] * sy[0]) / denom, np.nan)
    for h in np.flatnonzero(n >= 3):
        a = np.array(
            [[s[0][h], s[1][h], s[2][h]], [s[1][h], s[2][h], s[3][h]], [s[2][h], s[3][h], s[4][h]]]
        )
        try:
            coef = np.linalg.solve(a, np.array([sy[0][h], sy[1][h], sy[2][h]]))
        except np.linalg.LinAlgError:
            continue
        curve[h] = 2.0 * coef[2]
    return slope, curve


def _fav(odds: np.ndarray) -> int:
    """The column with the lowest finite price (ties: the first, the lower horse number); -1."""
    if not np.isfinite(odds).any():
        return -1
    return int(np.nanargmin(odds))


def _race(race: pd.DataFrame, k: int) -> dict[str, np.ndarray] | None:
    """One race's readable captures as the features of its runners not scratched now."""
    stamps, s_idx = np.unique(race["stamp_utc"].to_numpy(), return_inverse=True)  # oldest first
    horses, h_idx = np.unique(race["horse_no"].to_numpy(dtype="int64"), return_inverse=True)
    n_c, n_h = len(stamps), len(horses)
    minutes = np.full(n_c, np.nan)
    minutes[s_idx] = race["min_to_post"].to_numpy(dtype=float)
    kinds = np.empty(n_c, dtype=object)
    kinds[s_idx] = race["kind"].to_numpy(dtype=object)
    now = n_c - 1
    at_now = s_idx == now
    runner = np.zeros(n_h, dtype=bool)
    runner[h_idx[at_now]] = ~race["scratched"].to_numpy(dtype=bool)[at_now]
    if not runner.any():
        return None
    ids = np.empty(n_h, dtype=object)
    ids[h_idx[at_now]] = race["horse_id"].to_numpy(dtype=object)[at_now]

    eves = np.flatnonzero(kinds == "eve")
    mornings = np.flatnonzero(kinds == "morning")
    eve = int(eves[-1]) if len(eves) else None
    morning = int(mornings[0]) if len(mornings) else None
    trend = np.flatnonzero(minutes <= k + TREND_MIN + _EPS)
    moves = np.flatnonzero(minutes <= k + MOVE_MIN + _EPS)

    out: dict[str, np.ndarray] = {
        "horse_no": horses[runner],
        "horse_id": ids[runner],
    }
    for pool, (price, total) in POOLS.items():
        odds = np.full((n_c, n_h), np.nan)
        odds[s_idx, h_idx] = race[price].to_numpy(dtype=float)
        odds[:, ~runner] = np.nan
        odds[~(odds > 0)] = np.nan
        pot = np.full(n_c, np.nan)
        np.fmax.at(pot, s_idx, race[total].to_numpy(dtype=float))
        inv = 1.0 / odds
        sums = np.nansum(inv, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(sums > 0, inv / sums, np.nan)
        feats = {"yen": pot[now] * share[now]}
        for w in WINDOWS:
            # w = 60 on the frame's capture panel: no window capture before post - 60 min, so the
            # base is the morning capture and `_60` is the morning-to-T-k flow (module docstring)
            older = np.flatnonzero(minutes >= k + w - _EPS)
            if len(older):
                b = int(older[-1])
                feats[f"flow_share_{w}"], feats[f"flow_stock_{w}"] = _flow(
                    pot[now], share[now], pot[b], share[b]
                )
            else:
                feats[f"flow_share_{w}"] = feats[f"flow_stock_{w}"] = np.full(n_h, np.nan)
        if eve is not None and morning is not None:
            feats["overnight_flow_share"], feats["overnight_flow_stock"] = _flow(
                pot[morning], share[morning], pot[eve], share[eve]
            )
        else:
            feats["overnight_flow_share"] = feats["overnight_flow_stock"] = np.full(n_h, np.nan)
        ln = np.log(odds)
        feats["slope_30"], feats["curvature_30"] = _trend(k - minutes[trend], ln[trend])
        shorter = odds[1:] < odds[:-1]
        feats["shortenings"] = np.cumprod(shorter[::-1], axis=0).sum(axis=0).astype(float)
        if morning is None:
            feats["became_fav"] = feats["lost_fav"] = np.full(n_h, np.nan)
        else:
            col = np.arange(n_h)
            fav_now, fav_then = _fav(odds[now]), _fav(odds[morning])
            feats["became_fav"] = ((col == fav_now) & (col != fav_then)).astype(float)
            feats["lost_fav"] = ((col == fav_then) & (col != fav_now)).astype(float)
        since, scaled = np.full(n_h, np.nan), np.full(n_h, np.nan)
        if len(moves) >= 2:
            step = np.diff(ln[moves], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                growth = np.diff(pot[moves]) / pot[moves][:-1]
            size = np.where(np.isfinite(step), np.abs(step), -np.inf)
            for h in np.flatnonzero(np.isfinite(step).any(axis=0)):
                i = int(np.argmax(size[:, h]))
                since[h] = minutes[moves[i + 1]] - k
                with np.errstate(divide="ignore", invalid="ignore"):
                    value = step[i, h] / growth[i]
                scaled[h] = value if np.isfinite(value) else np.nan
        feats["min_since_max_move"], feats["max_move_per_new_money"] = since, scaled
        for name, values in feats.items():
            out[f"{pool}_{name}"] = np.asarray(values, dtype=float)[runner]
    return out


def flow_features(panel: pd.DataFrame, *, checkpoint: int) -> pd.DataFrame:
    """One row per (race_id, horse_no) not scratched on its race's board at T-`checkpoint` (see
    the module docstring): KEYS and FEATURE_COLUMNS, from the captures readable then only. On
    the frame's capture panel the `_60` flow features are the morning-to-T-k flow."""
    k = int(checkpoint)
    readable = panel["min_to_post"].to_numpy(dtype=float) >= k - _EPS
    rows = panel.loc[readable, list(PANEL_COLUMNS)]
    if rows.empty:
        return _empty_features(k)
    rows = rows.sort_values(["race_id", "stamp_utc", "horse_no"], kind="mergesort")
    parts = []
    for race_id, race in rows.groupby("race_id", sort=True):
        got = _race(race, k)
        if got is None:
            continue
        part = pd.DataFrame(got)
        part.insert(0, "race_id", race_id)
        parts.append(part)
    if not parts:
        return _empty_features(k)
    out = pd.concat(parts, ignore_index=True)
    out["checkpoint"] = np.int64(k)
    out = out.astype({"horse_no": "int64", "checkpoint": "int64"})
    return out.loc[:, [*KEYS, *FEATURE_COLUMNS]]


# --------------------------------------------------------------------------- the harness frame

LABEL_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "won",
    "y_final_win_odds",
    "y_win_dividend",
)
HARNESS_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "won",
    "ln_q_final",
    "ln_q_proj",
    "win_dividend",
    "era_pre_reform",
    mining.STARTER,
    "horse_no",
)


def _ln_normalised(odds: np.ndarray, groups: Sequence[np.ndarray]) -> np.ndarray:
    """ln of (1/odds) normalised within each group; NaN where the price is missing."""
    ok = np.isfinite(odds) & (odds > 0)
    inv = np.where(ok, 1.0 / np.where(ok, odds, 1.0), np.nan)
    frame = pd.DataFrame({f"g{i}": g for i, g in enumerate(groups)}).assign(inv=inv)
    total = frame.groupby([f"g{i}" for i in range(len(groups))], sort=False)["inv"].transform("sum")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, np.log(inv / total.to_numpy(dtype=float)), np.nan)


def _projected(boards: pd.DataFrame, days: pd.Series, nowcasts) -> np.ndarray:
    """Each board row's T-k Win price projected to the final by its day's fold nowcast:
    max(1, exp(ln O + mu)), mu the WIN cell's at (k, band); NaN where the day or cell is refused."""
    odds = boards["win_odds"].to_numpy(dtype=float)
    ks = boards["checkpoint"].to_numpy(dtype="int64")
    mu = np.full(len(boards), np.nan)
    codes, uniques = pd.factorize(days)
    models = {}
    for i, day in enumerate(uniques):
        try:
            models[i] = nowcasts.nowcast_for(day)
        except KeyError:
            continue
    by_model: dict[int, list[int]] = {}
    for i, model in models.items():
        by_model.setdefault(id(model), []).append(i)
    for codes_of in by_model.values():
        model = models[codes_of[0]]
        at = np.isin(codes, codes_of) & np.isfinite(odds) & (odds > 0)
        bands = np.searchsorted(np.asarray(model.bands, dtype=float), odds[at], side="right")
        cells = {}
        for k, band in set(zip(ks[at].tolist(), bands.tolist(), strict=True)):
            try:
                cells[(k, band)] = float(model.cell("WIN", k, band).mu)
            except KeyError:
                cells[(k, band)] = math.nan
        mu[at] = [cells[(k, b)] for k, b in zip(ks[at].tolist(), bands.tolist(), strict=True)]
    with np.errstate(over="ignore", invalid="ignore"):
        return np.maximum(1.0, np.exp(np.log(odds) + mu))


def harness_frame(
    features: pd.DataFrame, *, boards: pd.DataFrame, labels: pd.DataFrame, nowcasts
) -> pd.DataFrame:
    """The mining harness's input frame: one row per `features` row with a label row that is a
    decision row at its checkpoint (see the module docstring), HARNESS_COLUMNS then the feature
    columns unchanged."""
    lab = labels.loc[:, list(LABEL_COLUMNS)].reset_index(drop=True)
    final = lab["y_final_win_odds"].to_numpy(dtype=float)
    lab = lab.assign(
        # the outcome is over the starters, the runners with a final Win price (#1067)
        ln_q_final=_ln_normalised(final, [lab["race_id"].to_numpy()]),
        starter=np.isfinite(final) & (final > 0),
    )
    day_of = lab.drop_duplicates("race_id").set_index("race_id")["race_date"]
    board = boards.loc[:, ["race_id", "horse_id", "checkpoint", "win_odds"]].reset_index(drop=True)
    board = board.loc[board["race_id"].isin(day_of.index)].reset_index(drop=True)
    proj = _projected(board, board["race_id"].map(day_of), nowcasts)
    odds = board["win_odds"].to_numpy(dtype=float)
    board = board.assign(
        ln_q_proj=_ln_normalised(
            proj, [board["race_id"].to_numpy(), board["checkpoint"].to_numpy()]
        ),
        on_board=(np.isfinite(odds) & (odds > 0)).astype(float),
    )
    feature_columns = [c for c in features.columns if c not in KEYS]
    out = features.merge(
        lab.drop(columns=["y_final_win_odds"]),
        on=["race_id", "horse_id"],
        how="inner",
        validate="many_to_one",
    )
    out = out.merge(
        board[["race_id", "horse_id", "checkpoint", "ln_q_proj", "on_board"]],
        on=["race_id", "horse_id", "checkpoint"],
        how="left",
        validate="one_to_one",
    )
    # a decision row at T-k is a starter or a runner priced on the T-k board: one scratched after
    # T-k stays (starter False, #1067), one scratched before T-k (on neither) is no row; a race
    # with no starter (no result yet) has no outcome and no row
    starter = out[mining.STARTER].to_numpy(dtype=bool)
    on_board = np.nan_to_num(out["on_board"].to_numpy(dtype=float), nan=0.0) > 0
    run = pd.Series(starter).groupby(out["race_id"].to_numpy()).transform("any").to_numpy(bool)
    out = out.loc[starter | (on_board & run)]
    starter = out[mining.STARTER].to_numpy(dtype=bool)
    days = pd.to_datetime(pd.Series(out["race_date"]).astype(str))
    out = out.assign(
        won=out["won"].to_numpy(dtype=bool) & starter,
        win_dividend=out["y_win_dividend"].astype("float64"),
        era_pre_reform=(days < pd.Timestamp(PRICE_ERA_START)).to_numpy(dtype=bool),
        ln_q_proj=out["ln_q_proj"].astype("float64"),
        starter=starter,
    )
    return out.loc[:, [*HARNESS_COLUMNS, *feature_columns]].reset_index(drop=True)


# --------------------------------------------------------------------------- the family


def mining_spec(**overrides) -> mining.MiningSpec:
    """The family's pre-registered mining spec; `overrides` replace its fields."""
    fields = {
        "family_id": FAMILY,
        "ticket": TICKET,
        "features": FEATURE_COLUMNS,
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
    """`mining.confirm` of `spec` with its members named `board_flow_v1-t<k>` and
    `board_flow_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)


# --------------------------------------------------------------------------- the real frame

NOWCAST_VARIANT = "full-era"  # models.v0.nowcast_folds.FULL_ERA: D10 as amended (#804), as #798
SOURCES = mining.SOURCES
_LABEL_FRAME_COLUMNS = ("y_final_win_odds", "y_win_dividend", "y_finish_pos")
FRAME_LABEL_COLUMNS = (*_LABEL_FRAME_COLUMNS, *(f"board_t{k}_win_odds" for k in CHECKPOINTS))


def _out_dir() -> Path:
    return paths.reports_dir() / "mining"


def _discovery_path() -> Path:
    return _out_dir() / f"{FAMILY}-discovery.json"


def real_frame(
    years: Iterable[int], *, nowcasts, echo=print, keep: Sequence[str] | None = None
) -> pd.DataFrame:
    """The harness frame of the real panel, built a year at a time: the capture panel
    (`load_captures`, column-scoped), the y_price and y_result labels and the board_t11 / board_t6
    Win prices (`load_frame`), the T-k features cast to float32 (only `keep` of them, if given)."""
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_frame

    parts = []
    for year in years:
        panel = load_captures([year], columns=list(PANEL_COLUMNS))
        feats = pd.concat(
            [flow_features(panel, checkpoint=k) for k in CHECKPOINTS], ignore_index=True
        )
        del panel
        names = list(FEATURE_COLUMNS) if keep is None else list(dict.fromkeys(keep))
        feats = feats.loc[:, [*KEYS, *names]].astype(dict.fromkeys(names, "float32"))
        rows = load_frame([year], columns=list(FRAME_LABEL_COLUMNS))
        labels, boards = labels_and_boards(rows)
        del rows
        feats = feats.assign(race_id=feats["race_id"].astype(str))
        feats = feats.loc[feats["horse_id"].notna()].assign(
            horse_id=lambda f: f["horse_id"].astype(str)
        )
        part = harness_frame(feats, boards=boards, labels=labels, nowcasts=nowcasts)
        echo(f"{year}: {len(part)} rows, {part['race_id'].nunique()} races")
        parts.append(part)
    if not parts:
        raise ValueError("no year to build")
    return pd.concat(parts, ignore_index=True)


def labels_and_boards(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`harness_frame`'s labels (row for row) and T-k Win boards from master-frame rows read with
    FRAME_LABEL_COLUMNS (#828 reads them too)."""
    venue = rows["venue"].astype(str)
    labels = pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str),
            "horse_id": rows["horse_id"].astype(str),
            "race_date": pd.to_datetime(rows["race_date"]).dt.date,
            "meeting_id": rows["race_date"].astype(str) + ":" + venue,
            "won": pd.to_numeric(rows["y_finish_pos"], errors="coerce").eq(1).to_numpy(bool),
            "y_final_win_odds": pd.to_numeric(rows["y_final_win_odds"]).astype("float64"),
            "y_win_dividend": pd.to_numeric(rows["y_win_dividend"]).astype("float64"),
        }
    )
    boards = pd.concat(
        [
            pd.DataFrame(
                {
                    "race_id": labels["race_id"],
                    "horse_id": labels["horse_id"],
                    "checkpoint": np.int64(k),
                    "win_odds": pd.to_numeric(rows[f"board_t{k}_win_odds"]).astype("float64"),
                }
            )
            for k in CHECKPOINTS
        ],
        ignore_index=True,
    )
    return labels, boards


def _years(first: int, last: int) -> list[int]:
    from horsetrack.countries.japan.frame.spec import FRAME_START

    return list(range(max(first, FRAME_START.year), last + 1))


def _save_discovery(discovery: mining.Discovery) -> Path:
    body = {
        "family_id": FAMILY,
        "survivors": [dataclasses.asdict(s) for s in discovery.survivors],
        "tested": int(discovery.tested),
        "placebo_survivors": int(discovery.placebo_survivors),
        "table": json.loads(discovery.table.to_json(orient="records")),
    }
    return write_report(_discovery_path(), json.dumps(body, indent=2) + "\n", sources=SOURCES)


def load_discovery(path: Path | None = None) -> mining.Discovery:
    """The discovery `discover` saved (private, under the reports directory)."""
    body = json.loads((path or _discovery_path()).read_text(encoding="utf-8"))
    return mining.Discovery(
        survivors=[mining.Survivor(**s) for s in body["survivors"]],
        tested=int(body["tested"]),
        placebo_survivors=int(body["placebo_survivors"]),
        table=pd.DataFrame(body["table"]),
    )


def _nowcasts():
    from horsetrack.countries.japan.models.v0.nowcast_folds import load_folds

    return load_folds(NOWCAST_VARIANT)


# --------------------------------------------------------------------------- the command

money_flow_app = typer.Typer(
    no_args_is_help=True, help="#810: money flow against the stock, the member board_flow_v1."
)


@money_flow_app.command("discover")
def discover_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
) -> None:
    """Discovery on the development days to 2019-12-31 (registry records, private report)."""
    spec = mining_spec()
    frame = real_frame(
        _years(first_year, spec.discovery_end.year), nowcasts=_nowcasts(), echo=typer.echo
    )
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = mining.discover(
        frame.reset_index(drop=True), spec, registry=default_registry("japan"), out_dir=_out_dir()
    )
    path = _save_discovery(discovery)
    typer.echo(
        f"tested {discovery.tested}, survivors {len(discovery.survivors)}, placebo survivors "
        f"{discovery.placebo_survivors}; discovery saved to {path}"
    )


@money_flow_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    body = mining.confirmation_spec(mining_spec(), load_discovery(), n_boot=n_boot)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@money_flow_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files and the
    private experiment report."""
    spec, discovery = mining_spec(), load_discovery()
    keep = [s.feature for s in discovery.survivors]
    frame = real_frame(
        _years(first_year, last_year), nowcasts=_nowcasts(), echo=typer.echo, keep=keep
    )
    result = confirm(
        frame,
        spec,
        discovery,
        registry=default_registry("japan"),
        out_dir=_out_dir(),
        n_boot=n_boot,
    )
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    report = write_report(
        _out_dir() / f"{FAMILY}-experiment.md",
        experiment_report(spec, discovery, result),
        sources=SOURCES,
    )
    typer.echo(f"{len(result.table)} rows; report {result.report}; experiment report {report}")


# --------------------------------------------------------------------------- the report


def _num(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:.{digits}g}" if isinstance(value, float) else str(value)


def experiment_report(
    spec: mining.MiningSpec, discovery: mining.Discovery, result: mining.Confirmation
) -> str:
    """The private experiment report (docs/experiment-report.md's headings) of a confirmation; it
    holds JRA-VAN figures, so it goes through `write_report` only (D21)."""
    table = result.table
    real = discovery.table[discovery.table["run"] == "real"]
    lines = [
        f"# Experiment report: {FAMILY}, member {MEMBER} (#{TICKET})",
        "",
        "Private (D21): built on JRA-VAN boards; never committed.",
        "",
        "## Hypothesis",
        "",
        "Money arriving on a horse faster than its share of the pool so far (flow against the "
        "stock, in Win and Place, over the last 5 and 15 minutes, from the morning board to T-k "
        "(the `_60` features: on the capture panel their 60-minute base resolves to the morning "
        "capture) and overnight), the trend of its ln "
        "odds, its run of shortenings, favourite changes and its largest move carry information "
        "on the winner beyond the final price. Null: no feature survives BH at q "
        f"{spec.fdr_q} on discovery (to {spec.discovery_end}) more often than the within-race "
        "placebo, and the confirmed member's Win bets at p / q_proj >= k return no more than the "
        "crowd's price pays walk-forward from 2020-Q1.",
        "",
        "## Variants tried",
        "",
        f"Discovery: {discovery.tested} (feature, checkpoint) tested, "
        f"{int((real['status'] == 'failed').sum())} failed fits, {len(discovery.survivors)} "
        f"survivors; the placebo kept {discovery.placebo_survivors}.",
        "",
    ]
    lines += [
        f"- survivor {s.feature}"
        + (" (the morning-to-T-k flow)" if s.feature.endswith("_60") else "")
        + f" at T-{s.checkpoint}, sign {'+' if s.sign > 0 else '-'}"
        for s in discovery.survivors
    ] or ["- no survivor"]
    lines += [
        "",
        "Confirmation (walk-forward folds after discovery_end, meeting bootstrap, one-sided):",
        "",
        "| run | T-k | k | member | status | bets | meetings | return per ¥100 | lo | hi | "
        "LL gain |",
        "|" + "---|" * 11,
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.run} | {int(r.checkpoint)} | {float(r.k):g} | {r.member} | {r.status} | "
            f"{_num(r.n_bets)} | {_num(r.n_meetings)} | {_num(r.return_per_100)} | "
            f"{_num(r.ci_lo)} | {_num(r.ci_hi)} | {_num(r.log_loss_gain)} |"
        )
    scored = table[table["status"] == "scored"]
    above = scored[scored["ci_lo"] > 100.0]
    below = scored[scored["ci_hi"] < 100.0]
    lines += [
        "",
        "## Alternatives rejected and why",
        "",
        "- #809's board panel: superseded by the master frame (epic #892, owner 2026-11-30); the "
        "boards are read through `load_captures`, board_t11 and board_t6.",
        "- The T-6-to-close move as a feature: it is a target, never known at T-6.",
        "- Pair-pool (Quinella, Bracket) flow: left for a later family; this one is Win and Place.",
        "- A penalised fit or a feature selection inside the folds: the harness's unpenalised fit "
        "on the discovery survivors is the pre-registered method (mining.confirmation_spec).",
        "",
        "## What this rules out",
        "",
        f"- {len(above)} of {len(scored)} scored (run, T-k, k) rows have the lower bound above "
        f"¥100 per ¥100; {len(below)} have the upper bound below it.",
        "- A measurement, not a verdict: every row ranks on the private leaderboard (D19).",
        "",
        "## Leaderboard rows",
        "",
    ]
    lines += [
        f"- {spec.family_id}-{mining.CONFIRMATION}/{mining._variant(r)} ({r.run}, {r.status})"
        for r in table.itertuples(index=False)
    ]
    lines += [
        "",
        "## Follow-ups filed",
        "",
        "- A true 60-minute window needs the capture window widened past post - 71 (a v2 "
        "family); in v1 the `_60` features are the morning-to-T-k flow.",
    ]
    return "\n".join(lines) + "\n"
