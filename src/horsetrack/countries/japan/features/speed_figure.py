"""The in-house speed figure (#1214; docs/feature-spec.md 2.2): one figure per past run, on the
frame's long block `runs` (JRA-VAN form: JRA, NAR and overseas runs).

A run's figure is how many seconds per 1000 m it ran faster than its adjusted par: the par of its
cell plus a going offset plus a pace term, minus its own `finish_time_s / (distance_m / 1000)`.
Higher is faster; two runners of one race differ by exactly their time difference per km. The
method is `SPEC`, frozen under `FAMILY` by the validation (`speed_figure_validation`) before any
scored read; a changed method is a new family.

- **Observations**: one per race, its winning time per km (the `finish_pos` 1 runners' time; a
  race whose winner is not in the block, as most overseas fields, adds nothing) and its early
  fraction per km (the winning time minus the winner's last 3F; none without a last 3F, as every
  NAR run).
- **Pars, walk-forward with decay**: a race of day d weighs `0.5 ** ((D - d) / half_life)` in the
  fit for day D, and only races of days before D enter it (no hard window). The fit is one weighted
  least squares over every earlier race: an intercept per cell (`par_cell`), an additive offset per
  going key (`going.key`, `GOOD` the baseline) and one pace slope on the early fraction centred on
  its cell's decayed mean, the offsets and the slope with a ridge of `ridge` effective races toward
  0. The cell intercepts are eliminated per cell, so the fit keeps per-cell decayed sums and is
  updated one race day at a time.
- **No figure** (NaN, never filled), with the reason a form feature carries for it: a scratched run
  or a run on a surface in `no_figure_surfaces` (`structurally_undefined`); no time, a time outside
  `plausible_s_per_km`, an unknown going or cell (`not_published`); a cell whose decayed weight is
  below `min_effective_races` on the run's day (`history_absent`).

Availability: a run's figure uses races of earlier days and its own race's winner, all published by
the run's `avail_utc` (00:00 JST of the next day), so `figure_avail_utc` is that `avail_utc`. The
result is independent of the input's row order and of any later day: the fit for day D is the same
arithmetic whatever follows it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from horsetrack.countries.japan.features.registry import Reason

FAMILY = "japan-speed-figure-v1"
SPEC = {
    "family": FAMILY,
    "ticket": 1214,
    "source": "frame long block runs (JRA-VAN form: JRA, NAR and overseas runs)",
    "figure": (
        "adjusted par minus the run's finish_time_s / (distance_m / 1000), in seconds per 1000 m; "
        "higher is faster"
    ),
    "scale": "seconds per 1000 m",
    "par_cell": ["jurisdiction", "venue", "surface", "distance_m"],
    "par_observation": (
        "one per race: the winning time per km (finish_pos 1); a race without a timed winner in "
        "the block adds nothing"
    ),
    "decay_half_life_days": 365,
    "walk_forward": (
        "the fit for race day D uses races of days before D only, each weighted "
        "0.5 ** ((D - d) / decay_half_life_days); no hard window"
    ),
    "min_effective_races": 10.0,
    "going": {
        "key": ["jurisdiction", "surface", "going"],
        "baseline": "GOOD",
        "treatment": "an additive s/km offset per key, fitted jointly with the cell pars",
    },
    "pace": {
        "early_fraction": "the winning time minus the winner's last 3F, per km of the distance",
        "treatment": (
            "one slope on the early fraction centred on its cell's decayed mean, fitted jointly; a "
            "race without a winner's last 3F (every NAR run) has no pace term"
        ),
    },
    "ridge": 1.0,
    "plausible_s_per_km": [50.0, 90.0],
    "no_figure_surfaces": ["jump"],
    "no_figure": [
        "scratched",
        "jump",
        "no finish time or a time outside plausible_s_per_km",
        "unknown going, venue, surface or distance",
        "a cell whose decayed weight is below min_effective_races on the run's day",
    ],
    "validation": {
        "summary": "figure_best3 of the form concept at T-10 (the best figure of the last 3 runs)",
        "metric": "per JRA race, Spearman of figure_best3 against finish order (better positive)",
        "races": "development days only; a race with fewer than two runners with both is skipped",
        "interval": "normal, clustered by race day (by race when one day)",
        "years": "after the par burn-in: the runs block is dense from 1986",
    },
}
INPUT_COLUMNS = (
    "horse_id", "race_id", "race_date", "jurisdiction", "venue", "surface", "distance_m", "going",
    "is_scratched", "finish_pos", "finish_time_s", "last_3f_s", "avail_utc",
)  # fmt: skip
_REBASE = 500.0  # doublings of the stored weights before they are brought back to the day's scale


def figures(runs: pd.DataFrame, *, spec: dict = SPEC) -> pd.DataFrame:
    """One row per run of `runs` (the frame's `runs` columns), in its order: `horse_id`, `race_id`,
    `race_date`, `figure`, `figure_avail_utc` (the run's `avail_utc`) and `figure_reason` (the
    Reason value of a missing figure, else None)."""
    missing = [c for c in INPUT_COLUMNS if c not in runs.columns]
    if missing:
        raise ValueError(f"the speed figure needs the runs columns {missing}")
    frame = runs.reset_index(drop=True)
    figure, reason = _figures(frame, spec)
    return pd.DataFrame(
        {
            "horse_id": frame["horse_id"],
            "race_id": frame["race_id"],
            "race_date": frame["race_date"],
            "figure": figure,
            "figure_avail_utc": frame["avail_utc"],
            "figure_reason": reason,
        }
    )


def _sorted_codes(values: pd.Series) -> np.ndarray:
    """Codes of non-null `values` in the sorted order of their distinct values, so two inputs that
    share values order them alike."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        categories = values.cat.categories
        rank = np.empty(len(categories), np.int64)
        rank[np.argsort(np.asarray(categories.astype(str)), kind="stable")] = np.arange(len(rank))
        return rank[values.cat.codes.to_numpy()]
    codes, _ = pd.factorize(values, sort=True)
    return codes.astype(np.int64)


def _key_codes(frame: pd.DataFrame, columns: list[str], rows: np.ndarray) -> np.ndarray:
    """Dense codes 0.. of the key `columns` on `rows` (no null among them), in the key's sorted
    order; -1 elsewhere."""
    combined = np.zeros(len(rows), np.int64)
    for column in columns:
        codes = _sorted_codes(frame[column].iloc[rows])
        combined = combined * (int(codes.max(initial=-1)) + 1) + codes
    out = np.full(len(frame), -1, np.int64)
    out[rows] = np.unique(combined, return_inverse=True)[1].reshape(-1)
    return out


def _figures(frame: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    n = len(frame)
    figure = np.full(n, np.nan)
    reason = np.full(n, None, dtype=object)
    if n == 0:
        return figure, reason
    dates = pd.to_datetime(frame["race_date"])
    day = dates.to_numpy("datetime64[D]").astype(np.int64)
    scratched = frame["is_scratched"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    surface_out = frame["surface"].isin(spec["no_figure_surfaces"]).to_numpy()
    km = pd.to_numeric(frame["distance_m"], errors="coerce").to_numpy(float) / 1000.0
    time = pd.to_numeric(frame["finish_time_s"], errors="coerce").to_numpy(float)
    last3f = pd.to_numeric(frame["last_3f_s"], errors="coerce").to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pace = time / km
        early = (time - last3f) / km
    lo, hi = spec["plausible_s_per_km"]
    keys = [*spec["par_cell"], *spec["going"]["key"]]
    known = frame[keys].notna().all(axis=1).to_numpy() & dates.notna().to_numpy() & (km > 0)
    timed = np.isfinite(pace) & (pace >= lo) & (pace <= hi)
    eligible = ~scratched & ~surface_out
    scorable = eligible & known & timed
    reason[~eligible] = Reason.STRUCTURALLY_UNDEFINED.value
    reason[eligible & ~scorable] = Reason.NOT_PUBLISHED.value
    rows = np.flatnonzero(scorable)
    if len(rows) == 0:
        return figure, reason

    cell = _key_codes(frame, spec["par_cell"], rows)
    going = _key_codes(frame, spec["going"]["key"], rows)
    baseline = (frame["going"] == spec["going"]["baseline"]).to_numpy(dtype=bool, na_value=False)
    shifted = np.where(baseline | (going < 0), -1, going)
    distinct = np.unique(shifted[shifted >= 0])
    going = np.where(shifted >= 0, np.searchsorted(distinct, shifted), -1)
    race = np.full(n, -1, np.int64)
    race[rows] = _sorted_codes(frame["race_id"].iloc[rows])

    # one observation per race: its winning time per km and its winner's early fraction per km
    finish = pd.to_numeric(frame["finish_pos"], errors="coerce").to_numpy(float)
    winners = rows[finish[rows] == 1]
    valid_early = np.isfinite(early) & (last3f > 0) & (last3f < time)
    by_race = pd.DataFrame(
        {
            "race": race[winners],
            "day": day[winners],
            "cell": cell[winners],
            "going": going[winners],
            "y": pace[winners],
            "e": np.where(valid_early[winners], early[winners], np.nan),
        }
    ).groupby("race", sort=True)
    races = by_race.agg(
        day=("day", "first"), cell=("cell", "first"), going=("going", "first"), y=("y", "min")
    )
    races["e"] = by_race["e"].mean()
    race_early = np.full(int(race.max()) + 1, np.nan)
    race_early[races.index.to_numpy()] = races["e"].to_numpy()
    races = races.sort_values("day", kind="stable")  # by (day, race)

    fit = _Fit(int(cell.max()) + 1, len(distinct), spec)
    order = rows[np.argsort(day[rows], kind="stable")]
    runner_days = day[order]
    race_days = races["day"].to_numpy()
    for d in np.union1d(np.unique(runner_days), np.unique(race_days)):
        lo_r, hi_r = np.searchsorted(runner_days, [d, d + 1])
        if hi_r > lo_r and fit.started:
            mine = order[lo_r:hi_r]
            figure[mine] = fit.adjusted(d, cell[mine], going[mine], race_early[race[mine]])
            figure[mine] -= pace[mine]
        lo_x, hi_x = np.searchsorted(race_days, [d, d + 1])
        if hi_x > lo_x:
            day_races = races.iloc[lo_x:hi_x]
            fit.add(
                d,
                day_races["cell"].to_numpy(),
                day_races["going"].to_numpy(),
                day_races["y"].to_numpy(),
                day_races["e"].to_numpy(),
            )
    reason[rows[np.isnan(figure[rows])]] = Reason.HISTORY_ABSENT.value
    return figure, reason


class _Fit:
    """The walk-forward fit's per-cell decayed sums and the cells-eliminated normal equations.

    Weights are stored as `2 ** ((d - ref) / half_life)` (a race's weight on day D is the stored
    one times `2 ** (-(D - ref) / half_life)`), so a day adds races without touching the others.
    Values are kept relative to each cell's first observation for precision. Parameter 0 is the
    pace slope, 1 + j the offset of going key j. The totals are updated one cell at a time in the
    cells' order, so a day's fit is the same arithmetic whatever days follow it."""

    def __init__(self, cells: int, goings: int, spec: dict) -> None:
        self.half_life = float(spec["decay_half_life_days"])
        self.min_weight = float(spec["min_effective_races"])
        self.ridge = float(spec["ridge"])
        self.ref: int | None = None
        k = 1 + goings
        # per cell: all races (W, Sy), races with an early fraction (WL, Se, See, SyL, Sey) and per
        # going key (Sg, Sgy; with an early fraction SgL, Seg)
        self.W, self.Sy, self.WL, self.Se = (np.zeros(cells) for _ in range(4))
        self.See, self.SyL, self.Sey = (np.zeros(cells) for _ in range(3))
        self.Sg, self.Sgy, self.SgL, self.Seg = (np.zeros((cells, goings)) for _ in range(4))
        self.off_y, self.off_e = np.full(cells, np.nan), np.full(cells, np.nan)
        self.Ac, self.bc = np.zeros((cells, k, k)), np.zeros((cells, k))
        self.A, self.b = np.zeros((k, k)), np.zeros(k)
        self.seen = np.zeros(goings, bool)

    @property
    def started(self) -> bool:
        return self.ref is not None

    def _scale(self, d: int) -> float:
        return 2.0 ** (-(d - self.ref) / self.half_life)

    def _solve(self, scale: float) -> tuple[float, np.ndarray]:
        """The pace slope and the going offsets (0 for a key not yet seen) on the current sums."""
        active = np.r_[0, 1 + np.flatnonzero(self.seen)]
        matrix = self.A[np.ix_(active, active)] * scale + self.ridge * np.eye(len(active))
        theta = np.linalg.solve(matrix, self.b[active] * scale)
        gamma = np.zeros(self.seen.shape)
        gamma[self.seen] = theta[1:]
        return float(theta[0]), gamma

    def adjusted(
        self, d: int, cell: np.ndarray, going: np.ndarray, early: np.ndarray
    ) -> np.ndarray:
        """The adjusted par (s/km) of runs of day `d` from races before it; NaN without a par."""
        scale = self._scale(d)
        beta, gamma = self._solve(scale)
        W = self.W[cell]
        with np.errstate(divide="ignore", invalid="ignore"):
            level = self.Sy[cell]
            for j in np.flatnonzero(self.seen):
                level = level - self.Sg[cell, j] * gamma[j]
            par = self.off_y[cell] + level / W
            offset = np.zeros(len(cell))
            keyed = going >= 0
            offset[keyed] = gamma[going[keyed]]
            par = par + offset
            WL = self.WL[cell]
            has_pace = np.isfinite(early) & (WL > 0)
            centred = (early - self.off_e[cell]) - self.Se[cell] / WL
            par = par + np.where(has_pace, beta * centred, 0.0)
        return np.where(W * scale >= self.min_weight, par, np.nan)

    def add(self, d: int, cell: np.ndarray, going: np.ndarray, y: np.ndarray, e: np.ndarray):
        """Add day `d`'s races (sorted by race) to the sums."""
        if self.ref is None:
            self.ref = int(d)
        level = (d - self.ref) / self.half_life
        if level > _REBASE:
            self._rescale(2.0**-level)
            self.ref, level = int(d), 0.0
        w = 2.0**level
        fresh = np.isnan(self.off_y[cell])
        first_cells, first = np.unique(cell[fresh], return_index=True)
        self.off_y[first_cells] = y[fresh][first]
        has_e = np.isfinite(e)
        fresh_e = has_e & np.isnan(self.off_e[cell])
        first_cells, first = np.unique(cell[fresh_e], return_index=True)
        self.off_e[first_cells] = e[fresh_e][first]
        yc = y - self.off_y[cell]
        ec = e - self.off_e[cell]
        np.add.at(self.W, cell, w)
        np.add.at(self.Sy, cell, w * yc)
        ce, ye, ee = cell[has_e], yc[has_e], ec[has_e]
        np.add.at(self.WL, ce, w)
        np.add.at(self.Se, ce, w * ee)
        np.add.at(self.See, ce, w * ee * ee)
        np.add.at(self.SyL, ce, w * ye)
        np.add.at(self.Sey, ce, w * ee * ye)
        g = going >= 0
        self.seen[going[g]] = True
        np.add.at(self.Sg, (cell[g], going[g]), w)
        np.add.at(self.Sgy, (cell[g], going[g]), w * yc[g])
        ge = g & has_e
        np.add.at(self.SgL, (cell[ge], going[ge]), w)
        np.add.at(self.Seg, (cell[ge], going[ge]), w * ec[ge])
        self._refresh(np.unique(cell))

    def _refresh(self, touched: np.ndarray) -> None:
        """Recompute the touched cells' within-cell normal equations and move the totals."""
        W, WL = self.W[touched], self.WL[touched]
        Sg = self.Sg[touched]
        with np.errstate(divide="ignore", invalid="ignore"):
            ebar = np.where(WL > 0, self.Se[touched] / WL, 0.0)
        k = self.A.shape[0]
        A = np.zeros((len(touched), k, k))
        b = np.zeros((len(touched), k))
        A[:, 0, 0] = np.where(WL > 0, self.See[touched] - self.Se[touched] * ebar, 0.0)
        cross = self.Seg[touched] - ebar[:, None] * self.SgL[touched]
        A[:, 0, 1:] = cross
        A[:, 1:, 0] = cross
        A[:, 1:, 1:] = -Sg[:, :, None] * Sg[:, None, :] / W[:, None, None]
        diagonal = np.arange(1, k)
        A[:, diagonal, diagonal] += Sg
        b[:, 0] = self.Sey[touched] - ebar * self.SyL[touched]
        b[:, 1:] = self.Sgy[touched] - Sg * (self.Sy[touched] / W)[:, None]
        for i, c in enumerate(touched):
            self.A += A[i] - self.Ac[c]
            self.b += b[i] - self.bc[c]
        self.Ac[touched], self.bc[touched] = A, b

    def _rescale(self, factor: float) -> None:
        for name in ("W", "Sy", "WL", "Se", "See", "SyL", "Sey", "Sg", "Sgy", "SgL", "Seg"):
            setattr(self, name, getattr(self, name) * factor)
        self.Ac, self.bc, self.A, self.b = (x * factor for x in (self.Ac, self.bc, self.A, self.b))
