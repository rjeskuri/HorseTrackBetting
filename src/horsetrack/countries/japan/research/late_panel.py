"""The sub-T-6 late panel from our own JRA odds logs and its late forecast of the final Win price
(#1092, epic #1022): `horsetrack japan late-panel freeze|build`.

JRA-VAN's history boards stop at about T-6 (stamp + lag, nothing inside post_close_min), so our own
logs (`odds_snapshots/jra/<day>/<VENUE>.jsonl.gz`, and the VM copy `vm/htb-vm/odds_snapshots/jra/`
for a venue the Mac lacks) are the only source of T-5 to T-1 boards. Pre-registered as
`japan-late-panel-v1` (`family_spec`, frozen with `late-panel freeze` before any read).

The panel (`race_panel`, pure): one row per race x runner priced on the Win board at post - k, k in
`K_GRID`. Each pool's board at k is `late_window.board_at`'s: the latest capture whose rows of that
pool were fetched (`fetched_utc`, else `snapshot_utc`) by post - k, pool by pool, never a row
fetched later (`frame/blocks/logs.py`'s late board takes rows fetched up to the post).
- `win_odds`, `page_age_min` ((post - k) less the board's page clock);
- `move_t11`, `move_t6`: ln q_k - ln q_ref, q = 1/O normalised over its own board's priced Win
  runners, ref the Win board at post - 11 or post - 6; `updated_*` whether the board at k carries a
  later page clock than the reference. Without one (the same capture, an unchanged clock, or no
  clock or reference) the move is NaN, never a zero move;
- `place_minus_win`, `qn_minus_win`, `bq_minus_win`: each pool board's marginal less the marginal
  Harville gives from the Win shares at k, over the same priced runners or pairs (Place: m (1/lo)
  normalised, m = 3 with 8+ runners priced on Win, 2 with 5 to 7, none below; Quinella: each
  runner's share of the priced pairs' 1/odds; bracket: each bracket's share, split to its runners by
  Win share, brackets JRA's draw of the drawn horses, the largest horse number on the Win rows
  fetched by then); `*_age_min` each pool board's page age;
- y = ln O_final - ln O_k on `late_window.final_board`'s Win board (NaN without one: the row is
  predicted, never trained or scored); `win_odds_t6` the T-6 reference price; the card's labels
  through `nowcast_t6.race_labels` (field band of the runners priced at k; "unknown" without one).

The late forecast (`nowcast_late`), per k: the T-6 forecast carried forward as the offset,
ln O_T6 + y_hat_t6 - ln O_k (#1050's `PRIOR_VARIANT` out-of-fold y_hat where it exists, else 0; the
random walk at k where the runner has no T-6 price), plus a ridge (unpenalised intercept, penalty
`RIDGE_ALPHA` on the training rows' standardised `RIDGE_COLUMNS`, NaN as 0) fitted leave one day
out: a day's rows are predicted by a fit on the other days' rows with a y only. Scored per k
against the random walk at k (y_hat 0) and the carried T-6 forecast (the offset), over the rows
with a y and a forecast. With a handful of days this is descriptive.

`build` refuses (`FamilyNotFrozen`) before it opens a file unless the family is frozen with this
spec, and refuses a report path inside the repository before it reads anything. Holdout days are
dropped by name before any of their files is listed; the holdout is never opened. It writes the
panel and its forecast to `features/japan/late_panel/`, one registry record, and appends the counts
and scores to the private running report through `write_report`. Results (`won`) come from the
store's runners table when it has the race; a race without them keeps its rows. Nothing here
places or sizes a bet.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.holdout import _git_sha, is_holdout_day
from horsetrack.core.eval.registry import (
    FamilyAlreadyFrozen,
    FoldMetric,
    Registry,
    RunRecord,
    _spec_hash,
    default_registry,
)
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.snapshot import post_times_for
from horsetrack.countries.japan.models.v0 import nowcast_t6
from horsetrack.countries.japan.research import late_window as lw
from horsetrack.countries.japan.research.cross_pool_mining import _bracket_of, _quinella, _top

COUNTRY, TICKET, HYPOTHESIS_ID = "japan", 1092, "E19"  # E19: the nowcast hypothesis, as #1050
FAMILY_ID = "japan-late-panel-v1"
VARIANT = "ridge-lodo"
# our logs of public JRA pages; the store's cards and results and #1050's prior are JRA-VAN's
SOURCES = ("jra", "jravan")
FOLD = "lodo:logged-days"
K_GRID = (6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5)
REFERENCES = {"t11": 11.0, "t6": 6.0}
WIN, PLACE, QN, BQ = "WIN", "PLACE", "QUINELLA", "BRACKET_QUINELLA"
POOLS = (WIN, PLACE, QN, BQ)
CROSS_COLUMNS = (
    "place_minus_win",
    "qn_minus_win",
    "bq_minus_win",
    "place_age_min",
    "qn_age_min",
    "bq_age_min",
)
FEATURE_COLUMNS = (
    "win_odds",
    "page_age_min",
    "move_t11",
    "move_t6",
    "updated_t11",
    "updated_t6",
    *CROSS_COLUMNS,
)
RIDGE_COLUMNS = ("move_t6", "move_t11", "place_minus_win", "qn_minus_win", "bq_minus_win")
RIDGE_ALPHA = 100.0
PRIOR_VARIANT = "hgb-d5-lr0.1"  # #1050's best variant, as #1091 names it
LABELS = ("class_group", "surface", "field_band")
KEYS = ("race_id", "race_date", "horse_no", "k")
PANEL_COLUMNS = (*KEYS, "y", "win_odds_t6", *LABELS, *FEATURE_COLUMNS)
LIVE_COLUMNS = (*KEYS, "win_odds_t6", *FEATURE_COLUMNS)
EXPORT_COLUMNS = (*KEYS, "y", "y_hat", "y_hat_carry", "won", *PANEL_COLUMNS[5:])
BOOLS = ("updated_t11", "updated_t6")
TEXTS = ("race_id", *LABELS)
BRACKETS = 8
VM_ROOT = ("vm", "htb-vm", "odds_snapshots", "jra")
REPORT_NAME = "late-panel-japan.md"
EXPORT_NAME = "late_panel.parquet"


class FamilyNotFrozen(RuntimeError):
    """`FAMILY_ID` is not frozen with `family_spec()`: nothing was read or written."""


def family_spec() -> dict:
    return {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "question": "how much of the remaining move to the final Win price the late boards (T-6 "
        "to T-1.5) predict beyond the T-6 forecast carried forward, on our own logs",
        "data": "odds_snapshots/jra/<day>/<VENUE>.jsonl.gz read raw, the VM copy "
        "vm/htb-vm/odds_snapshots/jra/<day>/ for a venue the Mac lacks; post times from the "
        "<VENUE>.races.json sidecar beside the log, else the stored card",
        "days": "every logged development day; holdout days dropped by name before any read",
        "k_grid_min": list(K_GRID),
        "references_min": dict(REFERENCES),
        "pools": list(POOLS),
        "board_at_k": "late_window.board_at per pool: the latest capture whose rows of the pool "
        "were fetched (fetched_utc, else snapshot_utc) at or before post - k",
        "move": "ln q_k - ln q_ref, q = 1/O normalised over its own board's priced Win runners; "
        "NaN unless the board at k has a later page clock than the reference",
        "cross_pool": "pool marginal at k less the Harville marginal from the Win shares at k, "
        "over the same priced runners or pairs: Place m (1/lo) normalised (m 3 with 8+ Win "
        "runners, 2 with 5 to 7); Quinella and bracket each runner's or bracket's share of the "
        "priced pairs, the bracket's split by Win share; each pool board's page age",
        "target": "y = ln O_final - ln O_k on late_window.final_board's WIN board; NaN without",
        "labels": "nowcast_t6.race_labels of the store's card (processed/jravan/races.parquet), "
        "field band of the runners priced at k",
        "results": "won from processed/jravan/runners.parquet finish_pos when the store has the "
        "race, else null; the rows stay",
        "prior": {
            "source": "features/japan/nowcast_t6/<variant>.parquet y_hat (#1050, out of fold)",
            "variant": PRIOR_VARIANT,
            "missing": 0.0,
        },
        "forecast": {
            "offset": "ln O_T6 + y_hat_t6 - ln O_k; 0 without a T-6 price",
            "ridge_columns": list(RIDGE_COLUMNS),
            "missing_as": 0.0,
            "standardise": "on the training rows",
            "alpha": RIDGE_ALPHA,
            "intercept": "unpenalised",
            "cross_fit": "leave one logged day out, per k, training rows with a y only",
        },
        "scores": {
            "rmse_late": "y - y_hat",
            "rmse_rw": "y (the random walk at k)",
            "rmse_carry": "y - offset (the T-6 forecast carried forward)",
            "rows": "rows with a y and a forecast",
        },
    }


def freeze(registry: Registry | None = None) -> str:
    """Freeze the family's spec (irreversible; again with the same spec is a no-op)."""
    registry = registry or default_registry(COUNTRY)
    return registry.freeze_family(FAMILY_ID, family_spec())


def _check_frozen(registry: Registry) -> str:
    spec_hash = _spec_hash(family_spec())
    if registry.frozen_spec_hash(FAMILY_ID) != spec_hash:
        raise FamilyNotFrozen(
            f"{FAMILY_ID} is not frozen with its spec: run `horsetrack japan late-panel freeze` "
            "first; nothing was read"
        )
    return spec_hash


# --------------------------------------------------------------------------- one race's panel


def _horses(board: lw.Board | None) -> dict[int, float]:
    """The board's priced runners by horse number (a combination that is not one is skipped)."""
    out: dict[int, float] = {}
    for combination, odds in ({} if board is None else board.odds).items():
        try:
            horse = int(str(combination))
        except ValueError:
            continue
        if math.isfinite(odds) and odds > 0:
            out[horse] = float(odds)
    return out


def _ln_shares(prices: Mapping[int, float]) -> dict[int, float]:
    return nowcast_t6._ln_shares(prices) if prices else {}


def _number(value) -> float:
    return math.nan if value is None else float(value)


def _updated(board: lw.Board, ref: lw.Board | None) -> bool:
    """A later page clock than the reference board's; never without both clocks."""
    if ref is None or board.source_update_utc is None or ref.source_update_utc is None:
        return False
    return bool(board.source_update_utc > ref.source_update_utc)


def _drawn(p: pd.DataFrame, t: pd.Timestamp) -> int:
    """The largest horse number on the Win rows fetched by t, priced or not (the drawn field)."""
    rows = p[(p["pool"] == WIN) & (p["avail"] <= t)]
    numbers = pd.to_numeric(rows["combination"], errors="coerce")
    return int(numbers.max()) if numbers.notna().any() else 0


def _pairs(board: lw.Board | None, valid: Iterable[int]) -> list[tuple[int, int, float]]:
    """(a, b, 1/odds) of the board's priced pairs naming two numbers in `valid`."""
    valid = set(valid)
    out = []
    for combination, odds in ({} if board is None else board.odds).items():
        ends = str(combination).split(",")
        if len(ends) != 2 or not (math.isfinite(odds) and odds > 0):
            continue
        try:
            a, b = int(ends[0]), int(ends[1])
        except ValueError:
            continue
        if a in valid and b in valid:
            out.append((a, b, 1.0 / odds))
    return out


def _marginals(matrix: np.ndarray) -> np.ndarray:
    """Each row's share of the matrix total; NaN on a row with nothing in it."""
    rows, total = matrix.sum(axis=1), matrix.sum()
    if total <= 0:
        return np.full(len(rows), np.nan)
    return np.where(rows > 0, rows / total, np.nan)


def _cross(p: pd.DataFrame, post: datetime, k: float, horses: list[int], s: np.ndarray) -> dict:
    """The Place, Quinella and bracket columns of the runners `horses` (Win shares `s`) at k."""
    n = len(horses)
    index = {h: i for i, h in enumerate(horses)}
    boards = {pool: lw._board_at(p, post, k, pool) for pool in (PLACE, QN, BQ)}
    out = {c: np.full(n, np.nan) for c in CROSS_COLUMNS}
    for pool, name in ((PLACE, "place"), (QN, "qn"), (BQ, "bq")):
        board = boards[pool]
        out[f"{name}_age_min"][:] = _number(None if board is None else board.page_age_min)

    places = 3 if n >= 8 else 2 if n >= 5 else 0
    lo = {h: o for h, o in _horses(boards[PLACE]).items() if h in index}
    if places and lo:
        idx = np.array([index[h] for h in sorted(lo)])
        inv = np.array([1.0 / lo[h] for h in sorted(lo)])
        implied = _top(s[None, :], np.array([places == 3]))[0][idx]
        out["place_minus_win"][idx] = places * (inv / inv.sum() - implied / implied.sum())

    harville = _quinella(s[None, :])[0] if n >= 2 else np.zeros((n, n))
    observed = np.zeros((n, n))
    for a, b, inv_odds in _pairs(boards[QN], index):
        if a != b:
            observed[index[a], index[b]] += inv_odds
            observed[index[b], index[a]] += inv_odds
    if observed.sum() > 0:
        out["qn_minus_win"] = _marginals(observed) - _marginals(harville * (observed > 0))

    drawn = _drawn(p, lw._at(post, k))
    pairs = _pairs(boards[BQ], range(1, BRACKETS + 1))
    if pairs and drawn:
        bracket = _bracket_of(np.asarray(horses, dtype=float), np.full(n, drawn)) - 1
        member = np.zeros((n, BRACKETS))
        member[np.arange(n), bracket] = 1.0
        observed = np.zeros((BRACKETS, BRACKETS))
        for x, y, inv_odds in pairs:  # a same-bracket pair lands twice on the diagonal
            observed[x - 1, y - 1] += inv_odds
            observed[y - 1, x - 1] += inv_odds
        implied = member.T @ harville @ member * (observed > 0)
        gap = _marginals(observed) - _marginals(implied)
        totals = member.T @ s
        out["bq_minus_win"] = gap[bracket] * s / totals[bracket]
    return out


def _dtypes(columns: Sequence[str]) -> dict[str, str]:
    out = {}
    for c in columns:
        if c == "horse_no":
            out[c] = "int64"
        elif c in BOOLS:
            out[c] = "bool"
        elif c not in (*TEXTS, "race_date"):
            out[c] = "float64"
    return out


def _frame(records: list[dict], columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(columns))
    return frame.astype(_dtypes(columns))


def _panel(race: lw.RaceLog, card: Mapping | None, ks: Iterable[float]) -> pd.DataFrame:
    p = lw._prepare(race.rows)
    post = race.post_utc
    refs = {name: lw._board_at(p, post, m, WIN) for name, m in REFERENCES.items()}
    ref_ln = {name: _ln_shares(_horses(board)) for name, board in refs.items()}
    t6 = _horses(refs["t6"])
    final = _horses(lw._final_board(p, WIN))
    records = []
    for k in ks:
        board = lw._board_at(p, post, k, WIN)
        odds = _horses(board)
        if not odds:
            continue
        horses = sorted(odds)
        ln_q = _ln_shares(odds)
        cross = _cross(p, post, k, horses, np.exp([ln_q[h] for h in horses]))
        labels = nowcast_t6.race_labels(card or {}, len(horses))
        updated = {name: _updated(board, refs[name]) for name in REFERENCES}
        for i, h in enumerate(horses):
            row = {
                "race_id": race.race_id,
                "race_date": race.race_date,
                "horse_no": h,
                "k": float(k),
                "y": math.log(final[h]) - math.log(odds[h]) if h in final else math.nan,
                "win_odds_t6": t6.get(h, math.nan),
                **labels,
                "win_odds": odds[h],
                "page_age_min": _number(board.page_age_min),
            }
            for name, ln_ref in ref_ln.items():
                row[f"updated_{name}"] = updated[name]
                moved = updated[name] and h in ln_ref
                row[f"move_{name}"] = ln_q[h] - ln_ref[h] if moved else math.nan
            row.update({c: float(cross[c][i]) for c in CROSS_COLUMNS})
            records.append(row)
    return _frame(records, PANEL_COLUMNS)


def race_panel(race: lw.RaceLog, *, card: Mapping | None = None) -> pd.DataFrame:
    """One row per k of K_GRID x runner priced on the Win board at post - k (module docstring);
    `card` a mapping with `race_class` and `surface`, or None. Pure."""
    return _panel(race, card, K_GRID)


# --------------------------------------------------------------------------- reading the logs


def _race_id_parts(race_id: str) -> tuple[date, str, int]:
    _, day, venue, no = str(race_id).split(":")
    return date.fromisoformat(day), venue, int(no)


def _read_races(
    path: Path, day: date, posts: Mapping[int, datetime], *, only: str | None = None
) -> tuple[list[lw.RaceLog], int]:
    """The day's races in one venue log (the four pools' rows only) with a post time, and the
    number of logged races without one; `only` keeps one race id."""
    chunks: dict[str, list[pd.DataFrame]] = {}
    prefix = f"jra:{day.isoformat()}:"
    for member in odds_log.iter_members(path):
        by_race: dict[str, list[dict]] = {}
        for row in member:
            race_id = row.get("race_id")
            if row.get("pool") not in POOLS or (only is not None and race_id != only):
                continue
            if str(race_id).startswith(prefix) and lw._race_no(race_id) is not None:
                by_race.setdefault(race_id, []).append(row)
        for race_id, rows in by_race.items():
            chunks.setdefault(race_id, []).append(lw._prepare(pd.DataFrame(rows)))
    races, missing = [], 0
    for race_id in sorted(chunks):
        post = posts.get(lw._race_no(race_id))
        if post is None:
            missing += 1
            continue
        rows = pd.concat(chunks.pop(race_id), ignore_index=True)
        races.append(lw.RaceLog(race_id=race_id, race_date=day, post_utc=post, rows=rows))
    return races, missing


def late_inputs_live(day_logs: Path | str, race: str, k: float) -> pd.DataFrame:
    """The panel's features of `race` at post - k from the day's logs (display-only): one row per
    runner priced on the Win board at post - k, the rows fetched later never read; empty without a
    post time or a board."""
    day, venue, no = _race_id_parts(race)
    folder = Path(day_logs)
    post = post_times_for(day, venue, day_dir=folder).get(no)
    if post is None:
        return _frame([], LIVE_COLUMNS)
    races, _ = _read_races(folder / f"{venue}.jsonl.gz", day, {no: post}, only=race)
    if not races:
        return _frame([], LIVE_COLUMNS)
    panel = _panel(races[0], None, (float(k),))
    return panel.loc[:, list(LIVE_COLUMNS)].reset_index(drop=True)


# --------------------------------------------------------------------------- the late forecast


@dataclass(frozen=True)
class LateForecast:
    predictions: pd.DataFrame  # race_id, race_date, horse_no, k, y, y_hat, y_hat_carry
    scores: pd.DataFrame  # k, n_days, n_races, n_rows, rmse_late, rmse_rw, rmse_carry


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _ridge(x: np.ndarray, r: np.ndarray) -> tuple[float, np.ndarray]:
    """Intercept and coefficients: penalty RIDGE_ALPHA on the standardised columns, none on the
    intercept; a constant column gets no weight."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    keep = sd > 1e-12
    coef = np.zeros(x.shape[1])
    if keep.any():
        z = (x[:, keep] - mu[keep]) / sd[keep]
        a = z.T @ z + RIDGE_ALPHA * np.eye(int(keep.sum()))
        coef[keep] = np.linalg.solve(a, z.T @ (r - r.mean())) / sd[keep]
    return float(r.mean() - mu @ coef), coef


def _offset(rows: pd.DataFrame, prior: pd.DataFrame | None) -> np.ndarray:
    """The T-6 forecast carried forward to each row: ln O_T6 + y_hat_t6 - ln O_k, 0 without O_T6."""
    y6 = np.zeros(len(rows))
    if prior is not None and len(prior):
        known = {
            (str(r), int(h)): float(v)
            for r, h, v in zip(prior["race_id"], prior["horse_no"], prior["y_hat_t6"], strict=True)
            if v is not None and math.isfinite(float(v))
        }
        keys = zip(rows["race_id"].astype(str), rows["horse_no"].astype(int), strict=True)
        y6 = np.array([known.get(key, 0.0) for key in keys], dtype=float)
    o6 = rows["win_odds_t6"].to_numpy(dtype=float)
    ok = np.isfinite(o6) & (o6 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        carry = np.log(np.where(ok, o6, 1.0)) + y6 - np.log(rows["win_odds"].to_numpy(dtype=float))
    return np.where(ok, carry, 0.0)


def _rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors**2))) if len(errors) else math.nan


def nowcast_late(panel: pd.DataFrame, *, prior: pd.DataFrame | None = None) -> LateForecast:
    """The late forecast of y per k, cross-fitted leave one day out (module docstring); `prior` a
    DataFrame (race_id, horse_no, y_hat_t6), None for 0 everywhere."""
    rows = panel.reset_index(drop=True)
    days = np.array([_as_date(d) for d in rows["race_date"]], dtype=object)
    y = rows["y"].to_numpy(dtype=float)
    k_all = rows["k"].to_numpy(dtype=float)
    offset = _offset(rows, prior)
    x_all = rows.loc[:, list(RIDGE_COLUMNS)].to_numpy(dtype=float)
    x_all = np.where(np.isfinite(x_all), x_all, 0.0)
    y_hat = np.full(len(rows), np.nan)
    scores = []
    for k in K_GRID:
        at_k = np.isclose(k_all, k)
        scored = at_k & np.isfinite(y)
        for day in sorted(set(days[at_k])):
            test = at_k & (days == day)
            train = scored & (days != day)
            if not train.any():
                continue
            intercept, coef = _ridge(x_all[train], y[train] - offset[train])
            y_hat[test] = offset[test] + intercept + x_all[test] @ coef
        ok = scored & np.isfinite(y_hat)
        scores.append({
            "k": float(k),
            "n_days": len(set(days[ok])),
            "n_races": int(rows.loc[ok, "race_id"].nunique()),
            "n_rows": int(ok.sum()),
            "rmse_late": _rmse(y[ok] - y_hat[ok]),
            "rmse_rw": _rmse(y[ok]),
            "rmse_carry": _rmse(y[ok] - offset[ok]),
        })  # fmt: skip
    predictions = rows.loc[:, ["race_id", "race_date", "horse_no", "k", "y"]].assign(
        y_hat=y_hat, y_hat_carry=offset
    )
    return LateForecast(predictions=predictions, scores=pd.DataFrame(scores))


# --------------------------------------------------------------------------- exports and store


def exports_dir() -> Path:
    return paths.data_dir() / "features" / COUNTRY / "late_panel"


def export_path() -> Path:
    return exports_dir() / EXPORT_NAME


def read_exports() -> pd.DataFrame:
    """The exported panel rows and their forecast (EXPORT_COLUMNS); empty before any build."""
    path = export_path()
    if not path.is_file():
        return _frame([], EXPORT_COLUMNS)
    return pq.read_table(path).to_pandas()


def _table(frame: pd.DataFrame) -> pa.Table:
    columns = {}
    for c in EXPORT_COLUMNS:
        values = frame[c]
        if c in TEXTS:
            columns[c] = pa.array([str(v) for v in values], pa.string())
        elif c == "race_date":
            columns[c] = pa.array([_as_date(v) for v in values], pa.date32())
        elif c == "horse_no":
            columns[c] = pa.array(values.to_numpy(dtype=np.int64), pa.int64())
        elif c in BOOLS:
            columns[c] = pa.array(values.to_numpy(dtype=bool), pa.bool_())
        else:
            columns[c] = pa.array(values.to_numpy(dtype=float), pa.float64())
    return pa.table(columns)


def _write_exports(frame: pd.DataFrame, manifest: dict) -> Path:
    target = export_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_inside(target.parent, env.repo_root()):
        raise LicensedOutputInRepo(f"{target} is inside the repository and is built on {SOURCES}")
    tmp = target.with_name(f".{target.name}.tmp")
    pq.write_table(_table(frame), tmp)
    tmp.replace(target)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    write_report(exports_dir() / "manifest.json", text, sources=SOURCES)
    return target


def _stamp(path: Path) -> str:
    try:
        st = path.stat()
    except OSError:
        return "missing"
    return f"{st.st_size}:{st.st_mtime_ns}"


def _store_cards(days: Sequence[date]) -> dict[str, dict]:
    """race_id -> {race_class, surface} from the store's races table for `days`; empty without."""
    path = paths.processed_dir("jravan") / "races.parquet"
    if not days or not path.is_file():
        return {}
    table = pq.read_table(
        path,
        columns=["race_id", "race_class", "surface"],
        filters=[("race_date", "in", sorted(days))],
    )
    return {
        str(r): {"race_class": c, "surface": s}
        for r, c, s in zip(*(table[n].to_pylist() for n in table.column_names), strict=True)
        if r is not None
    }


def _with_results(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """`won` (1, 0; NaN for a race the store's runners table holds no winner of) and the number of
    races with one."""
    path = paths.processed_dir("jravan") / "runners.parquet"
    won = np.full(len(panel), np.nan)
    days = sorted({_as_date(d) for d in panel["race_date"]})
    if not days or not path.is_file():
        return panel.assign(won=won), 0
    table = pq.read_table(
        path,
        columns=["race_id", "horse_no", "finish_pos"],
        filters=[("race_date", "in", days)],
    )
    winners: set[tuple[str, int]] = set()
    for race_id, horse, finish in zip(
        *(table[n].to_pylist() for n in table.column_names), strict=True
    ):
        if race_id is not None and horse is not None and finish is not None and int(finish) == 1:
            winners.add((str(race_id), int(horse)))
    resulted = {race_id for race_id, _ in winners}
    keys = zip(panel["race_id"].astype(str), panel["horse_no"].astype(int), strict=True)
    for i, key in enumerate(keys):
        if key[0] in resulted:
            won[i] = 1.0 if key in winners else 0.0
    return panel.assign(won=won), len(resulted & set(panel["race_id"].astype(str)))


def _prior(race_ids: Iterable[str]) -> tuple[pd.DataFrame | None, str]:
    """#1050's out-of-fold T-6 forecast (PRIOR_VARIANT's y_hat) of the races; None without one."""
    path = nowcast_t6.export_path(PRIOR_VARIANT)
    race_ids = sorted(set(race_ids))
    if not race_ids or not path.is_file():
        return None, "missing"
    table = pq.read_table(
        path, columns=["race_id", "horse_no", "y_hat"], filters=[("race_id", "in", race_ids)]
    )
    frame = pd.DataFrame({
        "race_id": [str(r) for r in table["race_id"].to_pylist()],
        "horse_no": table["horse_no"].to_numpy(),
        "y_hat_t6": table["y_hat"].to_numpy(),
    })  # fmt: skip
    return frame.drop_duplicates(["race_id", "horse_no"], keep="last"), _stamp(path)


# --------------------------------------------------------------------------- the build


@dataclass(frozen=True)
class BuildResult:
    days: tuple[date, ...]
    report_path: Path
    run_id: str
    scores: pd.DataFrame
    export_path: Path


def _roots() -> tuple[Path, Path]:
    data = paths.data_dir()
    return data / "odds_snapshots" / "jra", data.joinpath(*VM_ROOT)


def _day_names(roots: Sequence[Path], days: Iterable | None) -> list[date]:
    """Development days to read, holdout days dropped by name before any of their files is
    listed."""
    if days is None:
        named = set()
        for root in roots:
            for child in root.iterdir() if root.is_dir() else ():
                try:
                    named.add(date.fromisoformat(child.name))
                except ValueError:
                    continue
    else:
        named = {_as_date(d) for d in days}
    return sorted(d for d in named if not is_holdout_day(COUNTRY, d))


def _day_logs(roots: Sequence[Path], day: date) -> dict[str, Path]:
    """Venue -> log of the day: the Mac's own, else the VM copy's."""
    logs: dict[str, Path] = {}
    for root in roots:
        folder = root / day.isoformat()
        if folder.is_dir():
            for log in sorted(folder.glob("*.jsonl.gz")):
                logs.setdefault(log.name.removesuffix(".jsonl.gz"), log)
    return logs


def build(
    *,
    registry: Registry,
    days: Iterable[date] | str | None = None,
    report_path: Path | str | None = None,
) -> BuildResult:
    """Build the panel of the logged development days, refit the late forecast over every exported
    day, write the exports, one registry record and the private report's new section. `days`: None
    every logged day, "new" the logged days not yet exported, else those days."""
    spec_hash = _check_frozen(registry)
    report = Path(report_path) if report_path is not None else paths.reports_dir() / REPORT_NAME
    if is_inside(report, env.repo_root()):
        raise LicensedOutputInRepo(f"{report} is inside the repository; the report is private")
    old = read_exports()
    roots = _roots()
    if isinstance(days, str):
        if days != "new":
            raise ValueError(f"days is None, 'new' or a list of dates, got {days!r}")
        done = {_as_date(d) for d in old["race_date"]}
        names = [d for d in _day_names(roots, None) if d not in done]
    else:
        names = _day_names(roots, days)

    cards = _store_cards(names)
    read, frames, builds, counts = [], [], {}, Counter()
    for day in names:
        logs = _day_logs(roots, day)
        if not logs:
            continue
        read.append(day)
        for venue, path in logs.items():
            posts = post_times_for(day, venue, day_dir=path.parent)
            races, missing = _read_races(path, day, posts)
            counts["races_without_post_time"] += missing
            counts["races_read"] += len(races)
            for race in races:
                frames.append(race_panel(race, card=cards.get(race.race_id)))
            builds[f"odds_log:{day.isoformat()}:{venue}"] = lw._digest(path)

    kept = old[~old["race_date"].map(_as_date).isin(read)] if len(old) else old
    parts = [f for f in (kept.loc[:, list(PANEL_COLUMNS)], *frames) if len(f)]
    panel = pd.concat(parts, ignore_index=True) if parts else _frame([], PANEL_COLUMNS)
    panel = panel.astype(_dtypes(PANEL_COLUMNS))
    panel, n_resulted = _with_results(panel)
    prior, prior_stamp = _prior(panel["race_id"].astype(str))
    forecast = nowcast_late(panel, prior=prior)
    exported = panel.assign(
        y_hat=forecast.predictions["y_hat"].to_numpy(),
        y_hat_carry=forecast.predictions["y_hat_carry"].to_numpy(),
    ).loc[:, list(EXPORT_COLUMNS)]

    store = paths.processed_dir("jravan")
    builds |= {
        "jravan_store": f"processed/jravan/races+runners@{_stamp(store / 'races.parquet')}+"
        f"{_stamp(store / 'runners.parquet')}",
        "nowcast_t6_prior": f"features/japan/nowcast_t6/{PRIOR_VARIANT}.parquet@{prior_stamp}",
    }
    panel_days = sorted({_as_date(d) for d in panel["race_date"]})
    n_prior = 0 if prior is None else int(len(prior))
    params = {
        "spec_hash": spec_hash,
        "days_read": [d.isoformat() for d in read],
        "days_in_panel": [d.isoformat() for d in panel_days],
        "n_races": int(panel["race_id"].nunique()),
        "n_rows": int(len(panel)),
        "races_read": int(counts["races_read"]),
        "races_without_post_time": int(counts["races_without_post_time"]),
        "races_with_results": int(n_resulted),
        "prior_runners": n_prior,
    }
    run_id = registry.append(_record(params, builds, forecast.scores))
    manifest = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "run_id": run_id,
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(exported)),
        **{k: v for k, v in params.items() if k != "spec_hash"},
        "spec_hash": spec_hash,
    }
    target = _write_exports(exported, manifest)
    previous = report.read_text(encoding="utf-8") if report.is_file() else _report_head()
    section = _report_section(params, forecast.scores, run_id, target)
    path = write_report(report, previous + section, sources=SOURCES)
    return BuildResult(tuple(read), path, run_id, forecast.scores, target)


def _record(params: dict, builds: dict[str, str], scores: pd.DataFrame) -> RunRecord:
    metrics = []
    for r in scores.itertuples():
        for name in ("rmse_late", "rmse_rw", "rmse_carry"):
            value = float(getattr(r, name))
            if math.isfinite(value):
                n = int(r.n_rows)
                metrics.append(FoldMetric(FOLD, f"{name}@T-{r.k:g}", value, None, None, n))
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=FAMILY_ID,
        variant=VARIANT,
        ticket=TICKET,
        git_sha=_git_sha(),
        data_builds=builds,
        sources=SOURCES,
        fold_scheme="leave one logged development day out, per k",
        components={
            "panel": "research/late_panel.py",
            "prior": f"models/v0/nowcast_t6.py:{PRIOR_VARIANT}",
        },
        params=params,
        metrics=tuple(metrics),
        status="scored" if metrics else "failed",
        notes={"run_utc": datetime.now(timezone.utc).isoformat()},  # a rebuild is a new record
    )


# --------------------------------------------------------------------------- the report


def _num(value, digits: int = 4) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _report_head() -> str:
    return "\n".join([
        "# Late panel and late forecast (Japan, #1092), running report",
        "",
        f"Family `{FAMILY_ID}` (spec hash `{_spec_hash(family_spec())}`). Private: the prior and "
        "the cards are JRA-VAN's, so every figure stays here (D21). Each build appends a section; "
        "nothing earlier is rewritten. RMSE of y = ln O_final - ln O_k over the runner rows with "
        "a y and a forecast: the late forecast (leave one day out), the random walk at k, and "
        "the T-6 forecast carried forward. With a handful of days this is descriptive.",
        "",
        "",
    ])  # fmt: skip


def _report_section(params: dict, scores: pd.DataFrame, run_id: str, target: Path) -> str:
    read = ", ".join(params["days_read"]) or "none"
    lines = [
        f"## Build {datetime.now(timezone.utc).isoformat(timespec='seconds')}, run `{run_id}`",
        "",
        f"- Days read by this build: {read}.",
        f"- Panel: {len(params['days_in_panel'])} days ({', '.join(params['days_in_panel'])}), "
        f"{params['n_races']} races, {params['n_rows']} runner rows.",
        f"- Races read: {params['races_read']}; logged without a post time, left out: "
        f"{params['races_without_post_time']}; races with store results: "
        f"{params['races_with_results']}; runners with a #1050 prior: {params['prior_runners']}.",
        f"- Exports: `{target}`.",
        "",
        "| k | days | races | rows | RMSE late | RMSE random walk | RMSE carried T-6 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in scores.itertuples():
        lines.append(
            f"| T-{r.k:g} | {r.n_days} | {r.n_races} | {r.n_rows} | {_num(r.rmse_late)} | "
            f"{_num(r.rmse_rw)} | {_num(r.rmse_carry)} |"
        )
    return "\n".join([*lines, "", ""])


# --------------------------------------------------------------------------- the command

late_panel_app = typer.Typer(
    no_args_is_help=True,
    help="#1092: the sub-T-6 late panel from our logs, its late forecast and exports.",
)


@late_panel_app.command("freeze")
def freeze_command() -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    try:
        spec_hash = freeze()
    except (FamilyAlreadyFrozen, ValueError) as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"frozen {FAMILY_ID} {spec_hash}")


@late_panel_app.command("build")
def build_command(
    days: str = typer.Option(
        "", "--days", help="new (the logged days not yet exported) or YYYY-MM-DD,...; default all."
    ),
    report: str = typer.Option("", help=f"Private report path (default reports/{REPORT_NAME})."),
) -> None:
    """Build the panel, refit the late forecast leave one day out, export, record and report."""
    from horsetrack.countries.japan.studies.ability import write_committed_summary

    registry = default_registry(COUNTRY)
    text = days.strip()
    chosen = None if not text else text if text == "new" else [
        date.fromisoformat(d.strip()) for d in text.split(",") if d.strip()
    ]  # fmt: skip
    try:
        result = build(registry=registry, days=chosen, report_path=report or None)
    except FamilyNotFrozen as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"days={','.join(d.isoformat() for d in result.days)}")
    typer.echo(f"exports={result.export_path}\nreport={result.report_path}\nrun {result.run_id}")
    write_committed_summary(registry, families=(FAMILY_ID,))
