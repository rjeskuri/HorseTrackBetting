"""Draw and weight interactions with the board's late moves, the member `draw_v1` (#830; epic #790,
owner's decision 4): a mining family run through `research/mining.py` (#807, #808).

The question: does the crowd correct a draw bias, a weight burden, a sire line's going or a field
size early or late? `draw_features(card, panel, *, checkpoint, draw_table=None,
sire_going_table=None)` reads the declared runners of a race day against the capture panel
(`frame.blocks.captures.load_captures`, #899), the captures with min_to_post >= the checkpoint k
only (one stamped exactly at post - k counts). A race's "now" is its latest readable capture and
its field the card's runners neither declared scratched (`is_scratched`) nor scratched on the board
now; a race without a readable capture has no rows. Per field runner, `FEATURES`:

- `late_move`: ln(s_now / s_base) with s = (1/O) / sum(1/O) the Win share over the field's runners
  on one capture, the base the latest capture with min_to_post >= 30 (T-30). Positive: money came
  for the horse against the field. Null without a capture at or before T-30, when the base is the
  now capture itself, and where either price is missing;
- `draw_bias` (the draw by course, distance and rail setting) and `draw_bias_x_move`: the value of
  `draw_table` at (venue, surface, distance_m, rail, draw), and its product with the move;
- `wt_vs_field_kg` and `wt_vs_field_x_move`: actual_wt_kg less the field's mean, and the product;
- `sire_going_bias` (the going by sire line) and `sire_going_x_move`: the value of
  `sire_going_table` at (sire_line, going), and the product;
- `field_size` and `field_size_x_move`: the field's runners, and the product.

A table is a lookup (the caller builds it from earlier results); without one, or at a key it lacks,
the bias and its cross are null.

`History` is the walk-forward table builder of the real run: per cell, the shrunk mean of
(won - q_final) over every earlier run of the cell, summed over (runs + prior) with q_final the
race's normalised 1/final Win odds, so a positive bias is a cell the final price under-rates. A
run counts from the day after its race (the same rule as the form), a scratched entry is not a run
and a holdout day is dropped (D14). The draw cell is (venue, surface, distance_m, rail_setting,
draw), a null rail setting its own value; the sire cell is (sire line, going), the sire line being
the lineage of the pedigree block's sire where it names one, else the sire itself.

`mining_spec`, `FAMILY`, `MEMBER` and `confirm` pin the family; `real_frame` builds the harness
frame a year at a time (card, board_t11 / board_t6 prices, capture panel and labels through
`money_flow.labels_and_boards` and `money_flow.harness_frame`), every null feature filled with its
race's mean over the runners that have one at the same checkpoint (0 when none has:
`layoff_mining.fill_unknown`, called inside the checkpoint loop). #1067: the card's `is_scratched`
is the store's final state, so `real_frame` reads it as known at T-k (`declared_at`: a runner
priced on the T-k board is no declared scratch), and a runner scratched after T-k stays in the
T-k field, its shares, weights and size; the construction is frozen on
`<RUN_FAMILY>-frame` (`frame_spec`) before any row is read. The command
`horsetrack japan mining draw discover|freeze|confirm` runs it on `RUN_FAMILY`
(`japan-mining-draw-v2`). The first run, `FAMILY` (`japan-mining-draw-v1`), filled the T-11 nulls
with a mean over both checkpoints' rows, so a T-11 value read T-6 captures; its records stay on
the registry, `mark_superseded` records it as a failed variant on `<FAMILY>-frame`.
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
import typer

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, RunRecord, _spec_hash, default_registry
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.research import layoff_mining as layoff
from horsetrack.countries.japan.research import market_form as mf
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research import money_flow as flow

FAMILY = "japan-mining-draw-v1"  # the first run: its T-11 fill mixed in T-6 rows (superseded)
RUN_FAMILY = "japan-mining-draw-v2"  # the run the commands make: the fill within one checkpoint
FRAME_FAMILY = f"{RUN_FAMILY}-frame"
SUPERSEDED_FRAME_FAMILY = f"{FAMILY}-frame"
MEMBER = "draw_v1"
TICKET = 830
CHECKPOINTS = (11, 6)
KEYS = flow.KEYS
BASE_MIN = 30  # the late move runs from the latest capture at or before post - 30 min
BIAS_PRIOR = 20.0  # pseudo-runs at no bias in the draw and sire-going means
FEATURES = (
    "late_move",
    "draw_bias",
    "draw_bias_x_move",
    "wt_vs_field_kg",
    "wt_vs_field_x_move",
    "sire_going_bias",
    "sire_going_x_move",
    "field_size",
    "field_size_x_move",
)
CROSSES = (
    ("draw_bias", "draw_bias_x_move"),
    ("wt_vs_field_kg", "wt_vs_field_x_move"),
    ("sire_going_bias", "sire_going_x_move"),
    ("field_size", "field_size_x_move"),
)
CARD_COLUMNS = (
    "race_id",
    "race_date",
    "venue",
    "surface",
    "distance_m",
    "rail",
    "going",
    "horse_no",
    "horse_id",
    "draw",
    "actual_wt_kg",
    "sire_line",
    "is_scratched",
)
CAPTURE_COLUMNS = (
    "race_id",
    "horse_no",
    "stamp_utc",
    "horse_id",
    "kind",
    "min_to_post",
    "win_odds",
    "scratched",
)
_EPS = flow._EPS  # minutes: a capture stamped exactly at post - k is readable at T-k
_SPAN = mf._SPAN


def _num(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, copy=True)


def _text(values) -> pd.Series:
    """Values as strings, a null as "" (a null rail setting is a value of its own)."""
    series = pd.Series(values).reset_index(drop=True)
    return series.astype(object).where(series.notna(), "").astype(str)


# --------------------------------------------------------------------------- the late move


def _shares(odds: pd.Series, race: pd.Series) -> pd.Series:
    """(1/odds) / sum(1/odds) within each race over the runners with a price; NaN without one."""
    inverse = 1.0 / odds.where(odds > 0)
    return inverse / inverse.groupby(race).transform("sum")


def _field(card: pd.DataFrame, panel: pd.DataFrame, k: int) -> pd.DataFrame:
    """The card's field of each race with a capture readable at T-k, with the Win price of its now
    capture (`odds_now`) and of its T-30 base (`odds_base`, NaN where the race has none or the
    base is the now capture); the columns of `card` plus `now_stamp`."""
    seen = panel.loc[panel["min_to_post"].to_numpy(dtype=float) >= k - _EPS]
    seen = seen.loc[seen["race_id"].astype(str).isin(set(card["race_id"].astype(str)))]
    if seen.empty:
        return card.iloc[0:0].assign(odds_now=np.nan, odds_base=np.nan)
    seen = seen.assign(race_id=seen["race_id"].astype(str))
    stamps = seen[["race_id", "stamp_utc", "min_to_post"]].drop_duplicates(["race_id", "stamp_utc"])
    stamps = stamps.sort_values(["race_id", "min_to_post", "stamp_utc"], kind="mergesort")
    now = stamps.groupby("race_id", sort=False).head(1)
    base = stamps.loc[stamps["min_to_post"] >= BASE_MIN - _EPS]
    base = base.groupby("race_id", sort=False).head(1)
    base = base.merge(now[["race_id", "stamp_utc"]], on="race_id", suffixes=("", "_now"))
    base = base.loc[base["stamp_utc"] != base["stamp_utc_now"]]  # the now capture is no base

    def board(picked: pd.DataFrame, name: str) -> pd.DataFrame:
        found = seen.merge(picked[["race_id", "stamp_utc"]], on=["race_id", "stamp_utc"])
        found = found.drop_duplicates(["race_id", "horse_no"], keep="last")
        return found[["race_id", "horse_no", "win_odds", "scratched"]].rename(
            columns={"win_odds": f"odds_{name}", "scratched": f"scratched_{name}"}
        )

    rows = card.loc[~card["is_scratched"].eq(True).to_numpy(dtype=bool)]
    rows = rows.assign(race_id=rows["race_id"].astype(str))
    rows = rows.loc[rows["race_id"].isin(set(now["race_id"]))]
    rows = rows.merge(board(now, "now"), on=["race_id", "horse_no"], how="left")
    rows = rows.loc[~rows["scratched_now"].eq(True).to_numpy(dtype=bool)]
    rows = rows.merge(board(base, "base"), on=["race_id", "horse_no"], how="left")
    return rows.drop(columns=["scratched_now", "scratched_base"]).reset_index(drop=True)


def _base(card: pd.DataFrame, panel: pd.DataFrame, k: int) -> pd.DataFrame:
    """The card's fields at T-k with the late move, the weight against the field and the field
    size: KEYS, the card's cell columns and those three features."""
    rows = _field(card, panel, k)
    race = rows["race_id"]
    odds_now = pd.to_numeric(rows["odds_now"], errors="coerce").astype("float64")
    odds_base = pd.to_numeric(rows["odds_base"], errors="coerce").astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        move = np.log(_shares(odds_now, race) / _shares(odds_base, race))
    weight = pd.to_numeric(rows["actual_wt_kg"], errors="coerce").astype("float64")
    return rows.assign(
        checkpoint=np.int64(k),
        late_move=move.where(np.isfinite(move)).to_numpy(dtype=float),
        wt_vs_field_kg=(weight - weight.groupby(race).transform("mean")).to_numpy(),
        field_size=race.groupby(race).transform("size").to_numpy(dtype=float),
    )


def _finish(base: pd.DataFrame, draw_bias, sire_going_bias) -> pd.DataFrame:
    """KEYS and FEATURES of `_base` rows with the two biases (arrays, one per row) and the
    crosses of each main feature with the late move."""
    out = base.assign(draw_bias=np.asarray(draw_bias, dtype=float))
    out = out.assign(sire_going_bias=np.asarray(sire_going_bias, dtype=float))
    out = out.assign(**{cross: out[main] * out["late_move"] for main, cross in CROSSES})
    out = out.astype({"horse_no": "int64", "checkpoint": "int64"})
    return out.loc[:, [*KEYS, *FEATURES]].reset_index(drop=True)


def _lookup(base: pd.DataFrame, table: pd.DataFrame | None, keys: Sequence[str], value: str):
    """`table`'s `value` at the `keys` of each `base` row (NaN without a table or a key it lacks);
    a null text key is "", as a rail setting without a value is."""
    if table is None:
        return np.full(len(base), np.nan)
    wanted = {"venue", "surface", "rail", "sire_line", "going"}
    left = pd.DataFrame({c: _text(base[c]) if c in wanted else _num(base[c]) for c in keys})
    right = pd.DataFrame(
        {c: _text(table[c]) if c in wanted else _num(table[c]) for c in keys}
    ).assign(_value=_num(table[value]))
    found = left.merge(right, on=list(keys), how="left", validate="many_to_one")
    return found["_value"].to_numpy(dtype=float)


DRAW_KEYS = ("venue", "surface", "distance_m", "rail", "draw")
SIRE_KEYS = ("sire_line", "going")


def draw_features(
    card: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    checkpoint: int,
    draw_table: pd.DataFrame | None = None,
    sire_going_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per field runner of each race with a capture readable at T-`checkpoint`: KEYS then
    `FEATURES` (module docstring)."""
    base = _base(card, panel, int(checkpoint))
    draw = _lookup(base, draw_table, DRAW_KEYS, "draw_bias")
    sire = _lookup(base, sire_going_table, SIRE_KEYS, "sire_going_bias")
    return _finish(base, draw, sire)


# --------------------------------------------------------------------------- walk-forward biases


@dataclass(frozen=True)
class Cells:
    """The runs of one kind of cell by day: per (cell, race day) the sums of won - q_final and the
    run count, cumulated within the cell, under the key code * _SPAN + day (sorted)."""

    cells: pd.Index
    key: np.ndarray
    excess: np.ndarray
    runs: np.ndarray

    def bias(self, cell: np.ndarray, days: np.ndarray, prior: float = BIAS_PRIOR) -> np.ndarray:
        """Per query row, the shrunk mean excess over the cell's runs on days before its own
        (NaN where the cell has none, or the cell is None)."""
        code = self.cells.get_indexer(cell).astype(np.int64)
        pos = mf._last_lookup(self.key, code * _SPAN + days, code)
        at = np.maximum(pos, 0)
        with np.errstate(invalid="ignore"):
            return np.where(pos >= 0, self.excess[at] / (self.runs[at] + prior), np.nan)


def _cells(cell: np.ndarray, days: np.ndarray, excess: np.ndarray) -> Cells:
    """`Cells` of the runs with a cell (not None)."""
    known = np.array([c is not None for c in cell], dtype=bool)
    code, cells = mf._codes(cell[known])
    key, inverse = np.unique(code * _SPAN + days[known], return_inverse=True)
    inverse = inverse.reshape(-1)
    group = key // _SPAN
    sums = pd.DataFrame(
        {
            "g": group,
            "excess": np.bincount(inverse, weights=excess[known], minlength=len(key)),
            "runs": np.bincount(inverse, minlength=len(key)).astype(float),
        }
    )
    total = sums.groupby("g", sort=False)[["excess", "runs"]].cumsum()
    return Cells(cells, key, total["excess"].to_numpy(), total["runs"].to_numpy())


def _join(parts: Sequence[pd.Series]) -> np.ndarray:
    """The "|"-joined text of `parts` per row, None where any part is null."""
    frame = pd.concat([pd.Series(p).reset_index(drop=True) for p in parts], axis=1)
    ok = frame.notna().all(axis=1).to_numpy()
    text = frame.astype(object).astype(str).agg("|".join, axis=1).to_numpy(dtype=object)
    return np.where(ok, text, None)


def draw_cell(venue, surface, distance_m, rail, draw) -> np.ndarray:
    """The draw cell key of each row: venue|surface|distance_m|rail|draw, a null rail as ""."""
    return _join(
        [
            pd.Series(venue).astype(object),
            pd.Series(surface).astype(object),
            pd.Series(_num(distance_m)).map(lambda v: None if pd.isna(v) else str(int(v))),
            _text(rail),
            pd.Series(_num(draw)).map(lambda v: None if pd.isna(v) else str(int(v))),
        ]
    )


def sire_cell(sire_line, going) -> np.ndarray:
    """The sire-going cell key of each row: sire_line|going."""
    line = pd.Series(sire_line).astype(object)
    line = line.where(line.notna() & line.ne(""))
    return _join([line, pd.Series(going).astype(object)])


@dataclass(frozen=True)
class History:
    """The draw and the sire-going `Cells` of every earlier run."""

    draw: Cells
    sire: Cells

    def lookup(self, base: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(draw_bias, sire_going_bias) of `_base` rows as of their own race day."""
        days = mf._day_numbers(base["race_date"])
        draw = draw_cell(
            base["venue"], base["surface"], base["distance_m"], base["rail"], base["draw"]
        )
        return (
            self.draw.bias(draw, days),
            self.sire.bias(sire_cell(base["sire_line"], base["going"]), days),
        )


def history_of(runs: pd.DataFrame) -> History:
    """`History` of `runs` (race_id, race_date, venue, surface, distance_m, rail, draw, going,
    sire_line, is_scratched, win_odds, finish_pos): scratched entries and holdout days are dropped;
    q_final is each race's normalised 1/win_odds over its priced runners."""
    runs = runs.loc[~runs["is_scratched"].eq(True).to_numpy(dtype=bool)]
    days = mf._day_numbers(runs["race_date"]) if len(runs) else np.zeros(0, np.int64)
    runs, days = runs.loc[~mf._held(days)], days[~mf._held(days)]
    odds = pd.Series(_num(runs["win_odds"]), index=runs.index)
    race = runs["race_id"].astype(str)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = _shares(odds, race).to_numpy(dtype=float)
    won = (_num(runs["finish_pos"]) == 1).astype(float)
    ok = np.isfinite(q)  # a run without a price in the race's final board has no excess
    excess = np.where(ok, won - np.where(ok, q, 0.0), 0.0)
    draw = draw_cell(runs["venue"], runs["surface"], runs["distance_m"], runs["rail"], runs["draw"])
    sire = sire_cell(runs["sire_line"], runs["going"])
    draw, sire = np.where(ok, draw, None), np.where(ok, sire, None)
    return History(draw=_cells(draw, days, excess), sire=_cells(sire, days, excess))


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


def run_spec(**overrides) -> mining.MiningSpec:
    """The spec of the run the commands make: `mining_spec` on `RUN_FAMILY`."""
    return mining_spec(**({"family_id": RUN_FAMILY} | overrides))


def confirm(
    frame: pd.DataFrame,
    spec: mining.MiningSpec,
    discovery: mining.Discovery,
    *,
    registry: Registry,
    out_dir: Path | str,
    n_boot: int = 1000,
) -> mining.Confirmation:
    """`mining.confirm` of `spec` with its members named `draw_v1-t<k>` and
    `draw_v1-placebo-t<k>`; the caller freezes `<family_id>-confirmation` first."""
    if spec.member != MEMBER:
        spec = dataclasses.replace(spec, member=MEMBER)
    return mining.confirm(frame, spec, discovery, registry=registry, out_dir=out_dir, n_boot=n_boot)


def frame_spec() -> dict:
    """The harness frame's pre-registered construction (frozen on FRAME_FAMILY before any read)."""
    return {
        "ticket": TICKET,
        "family": RUN_FAMILY,
        "member": MEMBER,
        "features": list(FEATURES),
        "late_move": f"ln(s_now / s_base), s = (1/O) / sum(1/O) over the field's Win prices on one "
        f"capture, now the latest capture readable at T-k, base the latest capture at or before "
        f"T-{BASE_MIN}; null without a base or a price",
        "field": "the card's runners neither declared scratched nor scratched on the board now",
        "draw_bias": f"per (venue, surface, distance_m, rail_setting, draw), the sum of (won - "
        f"q_final) over every earlier run of the cell on earlier race days, over (runs + "
        f"{BIAS_PRIOR}); q_final the race's normalised 1/final Win odds; a null rail setting is "
        "its own value",
        "sire_going_bias": "as draw_bias per (sire line, going), going the card_going value (post "
        "- 60 min); sire line the pedigree sire's lineage name, else the sire's name",
        "wt_vs_field_kg": "actual_wt_kg less the mean of the field's",
        "crosses": "each of draw_bias, wt_vs_field_kg, sire_going_bias, field_size times late_move",
        "history": "every race day of the frame from FRAME_START strictly before the race's day; "
        "scratched entries and holdout days dropped (D14)",
        "fill": "each null feature: its race's mean over the runners with a value at the same "
        "checkpoint (never a later checkpoint's rows), else 0",
        "rows": "the frame's spine from FRAME_START; labels y_price, y_result; ln_q_proj from "
        "board_t11 / board_t6 Win prices by money_flow.harness_frame (full-era fold nowcasts)",
        "checkpoints": list(CHECKPOINTS),
        "nowcast_variant": flow.NOWCAST_VARIANT,
    }


# --------------------------------------------------------------------------- the real frame

_FRAME_COLUMNS = (
    "venue",
    "surface",
    "distance_m",
    "rail_setting",
    "going",
    "draw",
    "actual_wt_kg",
    "is_scratched",
    "ped_sire_name",
    "ped_sire_lineage_name",
)
_HISTORY_COLUMNS = (*_FRAME_COLUMNS, "y_final_win_odds", "y_finish_pos")


def _card(rows: pd.DataFrame) -> pd.DataFrame:
    """The frame's rows as `draw_features`' card (a race day's declared runners)."""
    line = rows["ped_sire_lineage_name"].astype(object)
    line = line.where(line.notna(), rows["ped_sire_name"].astype(object))
    return pd.DataFrame(
        {
            "race_id": rows["race_id"].astype(str).to_numpy(),
            "race_date": pd.to_datetime(rows["race_date"]).dt.date.to_numpy(),
            "venue": rows["venue"].astype(str).to_numpy(),
            "surface": rows["surface"].astype(str).to_numpy(),
            "distance_m": pd.to_numeric(rows["distance_m"], errors="coerce").to_numpy(),
            "rail": rows["rail_setting"].astype(object).to_numpy(),
            "going": rows["going"].astype(object).to_numpy(),
            "horse_no": pd.to_numeric(rows["horse_no"], errors="coerce").to_numpy(),
            "horse_id": rows["horse_id"].astype(str).to_numpy(),
            "draw": pd.to_numeric(rows["draw"], errors="coerce").to_numpy(),
            "actual_wt_kg": pd.to_numeric(rows["actual_wt_kg"], errors="coerce").to_numpy(),
            "sire_line": line.to_numpy(),
            "is_scratched": rows["is_scratched"].astype("boolean").fillna(False).to_numpy(bool),
        }
    )


def declared_at(card: pd.DataFrame, boards: pd.DataFrame, k: int) -> pd.DataFrame:
    """`card` with `is_scratched` as known at T-k (#1067): the store's flag is the race's final
    state, so a runner priced on its T-k Win board (`boards`: race_id, horse_id, checkpoint,
    win_odds; scratched later, if at all) is no declared scratch at T-k, and one flagged and off
    the board is. A late scratch thus stays in the T-k field and its shares."""
    at = boards.loc[boards["checkpoint"].to_numpy() == k]
    odds = pd.to_numeric(at["win_odds"], errors="coerce").to_numpy(dtype=float)
    priced = at.loc[np.isfinite(odds) & (odds > 0), ["race_id", "horse_id"]].astype(str)
    keys = card[["race_id", "horse_id"]].astype(str)
    on_board = pd.MultiIndex.from_frame(keys).isin(pd.MultiIndex.from_frame(priced))
    return card.assign(is_scratched=card["is_scratched"].to_numpy(dtype=bool) & ~on_board)


def _development(rows: pd.DataFrame) -> pd.DataFrame:
    """`rows` without a runner lacking a horse id and without the holdout days (D14)."""
    rows = rows.loc[rows["horse_id"].notna()]
    if rows.empty:
        return rows.reset_index(drop=True)
    return rows.loc[~mf._held(mf._day_numbers(rows["race_date"]))].reset_index(drop=True)


def load_history(last_year: int, *, first_year: int | None = None) -> History:
    """`History` of every development run from FRAME_START to `last_year`, a year at a time."""
    from horsetrack.countries.japan.frame.load import load_frame
    from horsetrack.countries.japan.frame.spec import FRAME_START

    parts = []
    for year in range(first_year or FRAME_START.year, last_year + 1):
        rows = _development(load_frame([year], columns=list(_HISTORY_COLUMNS)))
        card = _card(rows)
        parts.append(
            card.assign(
                win_odds=pd.to_numeric(rows["y_final_win_odds"], errors="coerce").to_numpy(),
                finish_pos=pd.to_numeric(rows["y_finish_pos"], errors="coerce").to_numpy(),
            )
        )
    if not parts:
        raise ValueError("no year to read")
    return history_of(pd.concat(parts, ignore_index=True))


def real_frame(
    years: Iterable[int],
    *,
    history: History,
    nowcasts,
    echo=print,
    keep: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The harness frame of the real master frame, a year at a time (module docstring); only
    `keep` of the features when given, as float32."""
    from horsetrack.countries.japan.frame.blocks.captures import load_captures
    from horsetrack.countries.japan.frame.load import load_frame

    names = list(FEATURES) if keep is None else list(dict.fromkeys(keep))
    parts = []
    for year in years:
        rows = load_frame([year], columns=[*_FRAME_COLUMNS, *flow.FRAME_LABEL_COLUMNS])
        rows = _development(rows)
        labels, boards = flow.labels_and_boards(rows)
        card = _card(rows)
        del rows
        panel = load_captures([year], columns=list(CAPTURE_COLUMNS))
        feats = []
        for k in CHECKPOINTS:
            base = _base(declared_at(card, boards, k), panel, k)
            made = _finish(base, *history.lookup(base))
            made = made.assign(race_id=made["race_id"].astype(str))
            # the fill reads one checkpoint only: a T-6 capture is not known at T-11
            feats.append(layoff.fill_unknown(made, names)[[*KEYS, *names]])
        del panel
        feats = pd.concat(feats, ignore_index=True)
        feats = feats.astype(dict.fromkeys(names, "float32"))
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
    return _out_dir() / f"{RUN_FAMILY}-discovery.json"


def _failed(registry: Registry, stage: str, error: str) -> None:
    registry.append(
        RunRecord(
            hypothesis_id=f"P{TICKET}",
            family_id=FRAME_FAMILY,
            variant=f"run:{stage}",
            ticket=TICKET,
            git_sha=mining._commit(),
            data_builds={},
            sources=mining.SOURCES,
            fold_scheme="none",
            components={"harness": "research/draw_mining.py"},
            params={"stage": stage, "spec_hash": _spec_hash(frame_spec())},
            metrics=(),
            status="failed",
            notes={"error": error},
        )
    )


def mark_superseded(registry: Registry) -> None:
    """Record the first run (`FAMILY`) as a failed variant on its frame family, once: its T-11
    fill was a mean over both checkpoints' rows (a look-ahead). Nothing is deleted or changed."""
    variant = "run:superseded"
    if any(r.variant == variant for r in registry.records(SUPERSEDED_FRAME_FAMILY)):
        return
    registry.append(
        RunRecord(
            hypothesis_id=f"P{TICKET}",
            family_id=SUPERSEDED_FRAME_FAMILY,
            variant=variant,
            ticket=TICKET,
            git_sha=mining._commit(),
            data_builds={},
            sources=mining.SOURCES,
            fold_scheme="none",
            components={"harness": "research/draw_mining.py"},
            params={"superseded_by": RUN_FAMILY},
            metrics=(),
            status="failed",
            notes={
                "error": "the T-11 null fill was a race mean over both checkpoints' rows, so a "
                f"T-11 value read T-6 captures; the discovery and confirmation records of {FAMILY} "
                f"stay on the record, superseded by {RUN_FAMILY}"
            },
        )
    )


def _frame(registry: Registry, stage: str, years: list[int], keep=None) -> pd.DataFrame:
    """The frame spec frozen, then the harness frame of `years`; a failure is a failed record."""
    registry.freeze_family(FRAME_FAMILY, frame_spec())
    try:
        history = load_history(years[-1])
        return real_frame(
            years, history=history, nowcasts=flow._nowcasts(), echo=typer.echo, keep=keep
        )
    except Exception as exc:
        _failed(registry, stage, f"{type(exc).__name__}: {exc}")
        raise


draw_app = typer.Typer(
    no_args_is_help=True,
    help="#830: draw and weight interactions with the late moves, the member draw_v1.",
)


@draw_app.command("discover")
def discover_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
) -> None:
    """Discovery on the development days to 2019-12-31 (registry records, private report)."""
    spec, registry = run_spec(), default_registry("japan")
    mark_superseded(registry)
    frame = _frame(registry, "discovery", flow._years(first_year, spec.discovery_end.year))
    frame = frame.loc[pd.to_datetime(frame["race_date"].astype(str)).dt.date <= spec.discovery_end]
    discovery = mining.discover(
        frame.reset_index(drop=True), spec, registry=registry, out_dir=_out_dir()
    )
    body = {
        "family_id": RUN_FAMILY,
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


@draw_app.command("freeze")
def freeze_command(
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates of the confirmation."),
) -> None:
    """Freeze `<family>-confirmation` on the saved discovery (irreversible; again is a no-op)."""
    discovery = flow.load_discovery(_discovery_path())
    body = mining.confirmation_spec(run_spec(), discovery, n_boot=n_boot)
    family = f"{RUN_FAMILY}-{mining.CONFIRMATION}"
    typer.echo(f"frozen {family} {default_registry('japan').freeze_family(family, body)}")


@draw_app.command("confirm")
def confirm_command(
    first_year: int = typer.Option(2003, "--first-year", help="The first race year read."),
    last_year: int = typer.Option(..., "--last-year", help="The last race year read."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap replicates (as frozen)."),
) -> None:
    """Confirmation walk-forward from 2020-Q1 on the frozen spec; writes the member files
    draw_v1-t<k> and draw_v1-placebo-t<k> and the committed registry summary."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    spec, registry = run_spec(), default_registry("japan")
    discovery = flow.load_discovery(_discovery_path())
    keep = [s.feature for s in discovery.survivors]
    frame = _frame(registry, "confirmation", flow._years(first_year, last_year), keep=keep)
    result = confirm(frame, spec, discovery, registry=registry, out_dir=_out_dir(), n_boot=n_boot)
    for name, path in result.members.items():
        typer.echo(f"member {name}: {path}")
    stages = ("discovery", "placebo-discovery", mining.CONFIRMATION, "frame")
    families = [f"{f}-{s}" for f in (FAMILY, RUN_FAMILY) for s in stages]
    write_committed_summary(registry, families=tuple(families))
    typer.echo(f"{len(result.table)} rows; report {result.report}")
