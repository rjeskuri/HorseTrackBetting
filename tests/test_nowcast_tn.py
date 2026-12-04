"""Ticket #1135: the final Win price forecast re-fitted on Team-Nave's late boards, from the board
at every k in 6..1 minutes before the post, with the board's own path.

Module under test: `horsetrack.countries.japan.models.v0.nowcast_tn` (new), and the command
`horsetrack japan nowcast-tn freeze|run` (registered in `horsetrack.cli` like `nowcast-t6`). The
names below are the tests' choice; extra keyword arguments with defaults are free. Contract:

- `FAMILY_ID = "japan-nowcast-tn-v1"`; `KS`, the checkpoints, the minutes 6, 5, 4, 3, 2 and 1;
  `VARIANTS`, every counted variant; `BASELINE`, a variant in VARIANTS that is not gradient
  boosting. Every variant whose name starts with "hgb" is a HistGradientBoosting fit early-stopped
  on the latest tenth of its fold's training race days (at least one, never a random split), so a
  fold with fewer than two training race days cannot fit it. Fits are deterministic (seeded).
- `features(frame, k) -> (rows, dropped)`, pure. `frame` is the master frame as
  `frame.load.load_frame` returns it; the builder reads only the spine's columns (race_id,
  horse_id, race_date, venue, race_no, horse_no, post_utc), the card's `race_class` and
  `surface`, y_price's `y_final_win_odds` (the price that pays) and the `tn_late_t<j>` blocks
  (#1130). The board at k is block `tn_late_t<k>` as built (the block owns the picking rule; #1141
  moves it onto the shared availability rule); nothing of a block t<j> with j < k is read. One row
  per runner priced on the Win board at k (has_tn_late_t<k> 1 and a positive `_win_odds`) of a
  race kept, with race_id, horse_id, horse_no, y and:
  - `ln_o` = ln O_k; `ln_q` = ln q_k, q = 1/O normalised over the race's runners priced at k;
  - the path: `move_t<j>` for every block j of #1130 older than k (15, 11, 10, ..., k + 1),
    ln q_k - ln q_j, q_j normalised over the race's runners priced on block t<j>; NaN where the
    runner is unpriced there (no board included). A `move_t<j>` with j <= k is absent or all NaN;
  - `velocity` = (ln q_k - ln q_prev) / the minutes from `_prev_stamp_utc` to `_stamp_utc` of
    block k, q_prev normalised over the race's runners with a `_prev_win_odds` on block k (a runner
    scratched at k but priced before stays in that sum); NaN without a previous board, for a runner
    unpriced on it, and when the two stamps are equal (velocity is per elapsed minute between
    distinct stamps, owner 2026-12-04);
  - `acceleration` = (velocity_k - velocity_{k+1}) / the minutes from block k+1's stamp to block
    k's, velocity_{k+1} the same quantity on block t<k+1>; NaN when either velocity is NaN or the
    two blocks' stamps are equal (so at least three distinct boards, owner 2026-12-04). No
    interpolation anywhere;
  - `n_snapshots_10m` and `age_s`: block k's own (age_s is an input, owner 2026-12-04);
  - `class_group` (the card's race_class grouped as `nowcast_t6.class_groups()`: {DEBUT},
    {MAIDEN}, {C1}, {C2}, {C3}, {OP, L}, {G1, G2, G3}), `surface` (the card's), `field_band` (the
    runners priced on the Win board at k: <= 10, 11-14, 15-18). The tests pin the partitions the
    labels induce, and the surface text;
  - y = ln O_final - ln O_k, O_final the runner's `y_final_win_odds`; NaN without one (the runner
    is predicted, never trained or scored on y).
  `dropped` counts the races left out, each once, checked in this order: `"holdout"` (a race on a
  holdout day, `core.eval.holdout.is_holdout_day` asked at the call: nothing else of it is looked
  at), `"vendor_gap"` (`teamnave.gaps.vendor_gap(race_date, venue, race_no)` of the committed
  config, whatever the blocks hold), `"jump"` (card surface "jump"), `"no_win_board"` (no runner
  priced on the Win board at k).
- `nowcast_tn_live(rows, *, post_utc, k, card, lag) -> pd.DataFrame`: one race's `teamnave_odds`
  rows (`teamnave.tables.SCHEMA`, TAN and FUKU, label snapshots with a null stamp included), the
  race's post time, the card ({"race_class", "surface"}) and the board lag; horse_no and the same
  feature columns as `features` gives the race from frame files built on the same rows, by the
  same picking rule as `tn_late`. A jump card gives no row. Nothing stamped after post - k, and no
  label snapshot, moves a value.
- The run, `horsetrack japan nowcast-tn freeze` then `run`: `freeze` freezes `family_spec()` and
  reads no frame or store file; `run` exits non-zero before it reads any file under `processed/`
  unless the family is frozen with exactly that spec. Frozen, it reads the master frame through
  `load_frame` (the years with a spine file from 2020; only the spine, card, y_price, y_result and
  tn_late blocks are built here), builds `features` at every k, and fits every variant per fold:
  the japan scheme with the late warm-up `min_train` 8 quarters (D9 as amended by #1142,
  `late_min_train`, frozen in the spec), walk-forward over the development race days of
  Team-Nave's span (from 2020-09-26), each fold on the rows with a y of the days on or before its
  embargoed `train_end`. One registry record or more per variant x k (`params["variant"]`,
  `params["k"]`, "teamnave" in its sources); a variant x k that cannot be fitted is a `failed`
  record, never missing; the scored ones' metric names cover RMSE ("rmse"), KL ("kl"), the
  winner's log loss ("loss" or "nll") and the random walk ("rw" or "random"). The records' params
  carry the races dropped under keys naming "holdout", "gap" and "jump". Per variant x k the
  out-of-fold export `$HORSETRACK_DATA_DIR/features/japan/nowcast_tn/<variant>-t<k>.parquet`
  (race_id, horse_id, horse_no, fold, train_end, y_hat and one `ln_q_proj...` column, q_proj
  normalised within the race) holds every runner `features` keeps at k on a fold's test days
  once, with its fold's train_end, before its race day; a `manifest.json` beside them. A private
  report (`core.eval.reports.write_report`, under the data dir's `reports/`) holds, for every k, a
  line naming k ("T-<k>", "t<k>" or "| <k> |") with the remaining-move share printed with four
  decimals: sum (ln O_final - ln O_k)^2 / sum (ln O_final - ln O_T15)^2 over the runners
  `features` keeps at k with a final price and a T-15 Win price (`tn_late_t15_win_odds`).
- Holdout days (D14) never reach a feature, fit, score, export, record or report.

Every price is synthetic and made up here (D21). The pure tests hand `features` frames built in
the shape `load_frame` returns; their expected values are worked out below from those frames'
columns by the formulas above, and anchored by a race whose numbers are written out. The world
tests build real frame files from a synthetic `teamnave_odds` and jravan store (#1130's blocks as
they are), and derive expectations from the loaded frame. The owner's T-6 offset (2026-12-04: the
JRA-VAN T-6 forecast, Team-Nave learning the increment) is the spec's choice; the world carries
synthetic #1050 and #1091 out-of-fold exports for it, even on the holdout day (they never would:
the holdout rule must drop that day, not a missing offset).
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import io
import json
import math
import os
import pathlib
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

from horsetrack.core import env, paths
from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.teamnave.gaps import vendor_gap

# isort: split
# (its own block: the sibling helper module)
import nowcast_tn_synth as syn
from nowcast_tn_synth import LAG, TN_KS, Race, Snapshot

MODULE = "horsetrack.countries.japan.models.v0.nowcast_tn"
COUNTRY = "japan"
FAMILY_ID = "japan-nowcast-tn-v1"
KS = (6, 5, 4, 3, 2, 1)
LATE_MIN_TRAIN = 8  # D9 as amended by #1142: the crowd-only late layers' warm-up, in quarters
NUMERIC = ("ln_o", "ln_q", "velocity", "acceleration", "n_snapshots_10m", "age_s")
GROUP = {  # the class grouping, for the partitions only (the labels are the module's)
    "DEBUT": "debut",
    "MAIDEN": "maiden",
    "C1": "c1",
    "C2": "c2",
    "C3": "c3",
    "OP": "open",
    "L": "open",
    "G1": "graded",
    "G2": "graded",
    "G3": "graded",
}
CLASSES = tuple(GROUP)
DROPS = ("holdout", "vendor_gap", "jump", "no_win_board")


def moves_of(k: int) -> tuple[str, ...]:
    return tuple(f"move_t{j}" for j in TN_KS if j > k)


# The vendor's gaps of the committed config/teamnave.yaml that the fixtures use, restated:
# (day, venue or None for every venue, race_no or None for every race).
GAPS = (
    (date(2022, 10, 8), None, None),  # final_only
    (date(2024, 2, 10), None, None),  # final_only
    (date(2024, 7, 27), "NII", 12),  # partial, this race only
    (date(2024, 11, 3), None, None),  # partial, the whole day
)


def in_gap(day: date, venue: str, race_no: int) -> bool:
    return any(
        d == day and v in (None, venue) and n in (None, race_no) for d, v, n in GAPS
    )  # fmt: skip


def assert_gaps_restated(races: Sequence[Race]) -> None:
    """Fixture check: GAPS agrees with the committed config on every race used."""
    for race in races:
        committed = vendor_gap(race.day, race.venue, race.race_no) is not None
        assert committed == in_gap(race.day, race.venue, race.race_no), race.race_id


# ---------------------------------------------------------------------------------------------
# Values out of a frame row
# ---------------------------------------------------------------------------------------------


def num(value: object) -> float:
    if value is None or value is pd.NA:
        return math.nan
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out


def stamp(value: object) -> pd.Timestamp | None:
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    out = pd.Timestamp(value)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def text(value: object) -> str | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def day_of(race_id: str) -> date:
    return date.fromisoformat(str(race_id).split(":")[1])


def minutes(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (a - b).total_seconds() / 60.0


def ln_shares(prices: Mapping[int, float]) -> dict[int, float]:
    total = sum(1.0 / o for o in prices.values())
    return {h: math.log((1.0 / o) / total) for h, o in prices.items()}


def field_key(n: int) -> int:
    return 0 if n <= 10 else 1 if n <= 14 else 2


# ---------------------------------------------------------------------------------------------
# The expected rows, worked out from a frame's columns by the contract's formulas
# ---------------------------------------------------------------------------------------------


def _priced(rows: Sequence[dict], j: int, column: str = "win_odds") -> dict[int, float]:
    out = {}
    for row in rows:
        if num(row[f"has_tn_late_t{j}"]) != 1:
            continue
        odds = num(row[f"tn_late_t{j}_{column}"])
        if math.isfinite(odds) and odds > 0:
            out[int(row["horse_no"])] = odds
    return out


def _velocity(rows: Sequence[dict], j: int) -> dict[int, float]:
    """Each runner's velocity on block j (NaN where undefined)."""
    now, before = _priced(rows, j), _priced(rows, j, "prev_win_odds")
    ln_now = ln_shares(now) if now else {}
    ln_before = ln_shares(before) if before else {}
    out = {}
    for row in rows:
        h = int(row["horse_no"])
        out[h] = math.nan
        t, t0 = stamp(row[f"tn_late_t{j}_stamp_utc"]), stamp(row[f"tn_late_t{j}_prev_stamp_utc"])
        if h in ln_now and h in ln_before and t is not None and t0 is not None and t > t0:
            out[h] = (ln_now[h] - ln_before[h]) / minutes(t, t0)
    return out


def reference(frame: pd.DataFrame, k: int, *, held: frozenset[date] = frozenset()):
    """(race_id, horse_no) -> the expected row, and the races dropped by reason."""
    want: dict[tuple[str, int], dict] = {}
    dropped = dict.fromkeys(DROPS, 0)
    records = frame.to_dict("records")
    races: dict[str, list[dict]] = {}
    for row in records:
        races.setdefault(str(row["race_id"]), []).append(row)
    for race_id, rows in races.items():
        first = rows[0]
        day = day_of(race_id)
        if day in held:
            dropped["holdout"] += 1
            continue
        if in_gap(day, str(first["venue"]), int(first["race_no"])):
            dropped["vendor_gap"] += 1
            continue
        if text(first["surface"]) == "jump":
            dropped["jump"] += 1
            continue
        priced = _priced(rows, k)
        if not priced:
            dropped["no_win_board"] += 1
            continue
        ln_q = ln_shares(priced)
        older = {j: _priced(rows, j) for j in TN_KS if j > k}
        ln_older = {j: ln_shares(p) if p else {} for j, p in older.items()}
        v_k, v_k1 = _velocity(rows, k), _velocity(rows, k + 1)
        for row in rows:
            h = int(row["horse_no"])
            if h not in priced:
                continue
            t_k = stamp(row[f"tn_late_t{k}_stamp_utc"])
            t_k1 = stamp(row[f"tn_late_t{k + 1}_stamp_utc"])
            acc = math.nan
            if (
                math.isfinite(v_k[h])
                and math.isfinite(v_k1.get(h, math.nan))
                and t_k is not None
                and t_k1 is not None
                and t_k != t_k1
            ):
                acc = (v_k[h] - v_k1[h]) / minutes(t_k, t_k1)
            final = num(row["y_final_win_odds"])
            race_class = text(row["race_class"])
            want[(race_id, h)] = {
                "horse_id": str(row["horse_id"]),
                "ln_o": math.log(priced[h]),
                "ln_q": ln_q[h],
                **{
                    f"move_t{j}": (ln_q[h] - ln_older[j][h]) if h in ln_older[j] else math.nan
                    for j in older
                },
                "velocity": v_k[h],
                "acceleration": acc,
                "n_snapshots_10m": num(row[f"tn_late_t{k}_n_snapshots_10m"]),
                "age_s": num(row[f"tn_late_t{k}_age_s"]),
                "y": math.log(final) - math.log(priced[h]) if final > 0 else math.nan,
                "class_key": GROUP.get(race_class, "unknown") if race_class else "unknown",
                "surface": text(row["surface"]),
                "field_key": field_key(len(priced)),
            }
    return want, dropped


def keyed(rows: pd.DataFrame) -> dict[tuple[str, int], dict]:
    out = {}
    for row in rows.to_dict("records"):
        key = (str(row["race_id"]), int(row["horse_no"]))
        assert key not in out, ("a runner twice", key)
        out[key] = row
    return out


def assert_partition(got: Sequence, want: Sequence, what: str) -> None:
    """`got` puts two items together exactly when `want` does."""
    assert len(got) == len(want), what
    for i in range(len(got)):
        for j in range(len(got)):
            assert (got[i] == got[j]) == (want[i] == want[j]), (what, i, j, list(got), list(want))


def assert_rows(rows: pd.DataFrame, want: Mapping, k: int, where: object) -> None:
    """`rows` are exactly the expected runners with the expected values (module docstring)."""
    columns = {"race_id", "horse_id", "horse_no", "y", *NUMERIC, *moves_of(k)}
    columns |= {"class_group", "surface", "field_band"}
    missing = sorted(columns - set(rows.columns))
    assert not missing, (where, k, missing)
    for j in TN_KS:
        name = f"move_t{j}"
        if j <= k and name in rows.columns:
            assert rows[name].isna().all(), (where, k, name, "a block at or after post - k")
    got = keyed(rows)
    assert set(got) == set(want), (where, k, sorted(set(got) ^ set(want))[:6])
    order = sorted(want)
    for name in ("y", *NUMERIC, *moves_of(k)):
        np.testing.assert_allclose(
            [num(got[key][name]) for key in order],
            [want[key][name] for key in order],
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"{where}: k {k}, {name}",
        )
    assert [str(got[key]["horse_id"]) for key in order] == [want[key]["horse_id"] for key in order]
    assert [text(got[key]["surface"]) for key in order] == [want[key]["surface"] for key in order]
    for column, wanted in (("class_group", "class_key"), ("field_band", "field_key")):
        assert_partition(
            [text(got[key][column]) for key in order],
            [want[key][wanted] for key in order],
            f"{where}: k {k}, {column}",
        )


def assert_dropped(dropped: Mapping, want: Mapping, k: int, where: object) -> None:
    for reason in DROPS:
        assert int(dropped.get(reason, 0)) == want[reason], (where, k, reason, dict(dropped))


# ---------------------------------------------------------------------------------------------
# The hand-built races
# ---------------------------------------------------------------------------------------------

EVERY_MINUTE = (30, 25, 20, 16, 15, 13, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
TWO_MINUTES = (30, 22, 17, 15, 12, 10, 8, 6, 4, 2)
IRREGULAR = (28, 18, 15, 11, 9, 6, 5, 3, 1)
GAPPY = (25, 16, 14, 11, 10, 7, 4, 3, 2)
SECONDS = (29.5, 21.25, 15.0, 12.75, 11.0, 8.5, 6.0, 5.75, 4.5, 3.25, 2.0, 1.5, 1.0)


def spread() -> tuple[Race, ...]:
    """Fourteen flat races over every class, both surfaces, every field band and every cadence,
    with scratches, late prices, runners without a final price and runners on no board."""
    out = []
    cadences = (EVERY_MINUTE, TWO_MINUTES, IRREGULAR, GAPPY, SECONDS)
    sizes = (5, 8, 10, 11, 14, 15, 18, 7, 12, 16, 9, 13, 6, 17)
    for i, size in enumerate(sizes):
        day = date(2023, 4, 1) + timedelta(days=7 * (i // 3))
        venue = ("TOK", "HAN", "NAK")[i % 3]
        race_id = f"jra:{day.isoformat()}:{venue}:{3 + i % 9:02d}"
        scratch = {2: 9.0} if i % 4 == 1 else {size: 4.0} if i % 4 == 2 else {}
        late = {1: 12.0} if i % 5 == 0 else {3: 7.0} if i % 5 == 3 else {}
        out.append(
            syn.series(
                race_id,
                f"{11 + i % 5}:{(10 * i) % 60:02d}",
                race_class=CLASSES[i % len(CLASSES)],
                surface=("turf", "dirt")[i % 2],
                runners=size,
                offsets=cadences[i % len(cadences)],
                scratch=scratch,
                late=late,
                no_final=(size - 1,) if i % 3 == 0 else (),
                extra=(size + 2,) if i % 6 == 4 else (),
                scale=0.6 + 0.3 * (i % 4),
            )
        )
    return tuple(out)


SPREAD = spread()

# The drops: board values on every race, held day, gap, jump and missing boards apart
KEPT = (
    syn.series("jra:2024-06-01:TOK:11", "15:40", race_class="C2", surface="turf", runners=9,
               offsets=EVERY_MINUTE),
    syn.series("jra:2024-06-02:HAN:11", "15:35", race_class="OP", surface="dirt", runners=12,
               offsets=IRREGULAR, scratch={4: 5.0}),
)  # fmt: skip
LATE_START = syn.series(  # the history starts at post - 4: no Win board at k 6 and 5
    "jra:2024-06-01:TOK:09", "14:25", race_class="C1", surface="turf", runners=8,
    offsets=(4, 3, 2, 1),
)  # fmt: skip
LABELS_ONLY = syn.series(  # PRE-LAST-ODDS and LAST-ODDS only: no Win board at any k
    "jra:2024-06-01:TOK:10", "15:00", race_class="C3", surface="dirt", runners=7, offsets=(),
)  # fmt: skip
JUMP = syn.series(
    "jra:2024-06-01:TOK:08", "13:50", race_class="OP", surface="jump", runners=10,
    offsets=TWO_MINUTES,
)  # fmt: skip
G_FINAL = syn.series(  # final_only: the whole day
    "jra:2024-02-10:TOK:01", "10:05", race_class="MAIDEN", surface="dirt", runners=8,
    offsets=GAPPY,
)  # fmt: skip
G_RACE = syn.series(  # partial: NII 12 only
    "jra:2024-07-27:NII:12", "16:25", race_class="C1", surface="turf", runners=11,
    offsets=EVERY_MINUTE,
)  # fmt: skip
G_BESIDE = syn.series(  # the same day and venue, not in a gap
    "jra:2024-07-27:NII:11", "15:45", race_class="C2", surface="turf", runners=10,
    offsets=EVERY_MINUTE,
)  # fmt: skip
G_DAY = syn.series(  # partial: the whole day
    "jra:2024-11-03:TOK:11", "15:40", race_class="G3", surface="turf", runners=14,
    offsets=TWO_MINUTES,
)  # fmt: skip
HELD = date(2024, 6, 8)
HELD_RACES = (
    syn.series("jra:2024-06-08:TOK:11", "15:40", race_class="C2", surface="turf", runners=10,
               offsets=EVERY_MINUTE, poison=25.0),
    syn.series("jra:2024-06-08:TOK:08", "13:50", race_class="OP", surface="jump", runners=9,
               offsets=TWO_MINUTES, poison=25.0),  # a jump race on the held day: holdout first
)  # fmt: skip
DROP_RACES = (*KEPT, LATE_START, LABELS_ONLY, JUMP, G_FINAL, G_RACE, G_BESIDE, G_DAY)


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    summary = tmp_path / "summary"  # a registry summary is never regenerated into the repo here
    monkeypatch.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    return root


@pytest.fixture
def tn(data_dir, monkeypatch) -> ModuleType:
    module = importlib.import_module(MODULE)
    syn.stand_in(monkeypatch, (), module)  # no holdout day unless a test says so
    return module


# ---------------------------------------------------------------------------------------------
# DoD: the features at every k, the board and its path
# ---------------------------------------------------------------------------------------------


def test_features_at_each_k_are_the_board_its_path_and_the_race_type(tn):
    """Fourteen races over every cadence (one-minute, two-minute, irregular, gapped and
    off-minute stamps), field band, class and surface, with scratches, late prices, runners
    without a final price and runners on no board: at every k, one row per runner priced on the
    k board, with ln O_k, ln q_k, the move to every older block, velocity, acceleration, the
    block's 10-minute count and age, the race type and y, all as the contract's formulas give
    them on the frame's columns."""
    frame = syn.frame_of(SPREAD)
    seen_velocity = seen_acceleration = 0
    for k in KS:
        want, dropped = reference(frame, k)
        assert len(want) > 100, k  # fixture: most runners are priced at every k
        rows, got_dropped = tn.features(frame, k)
        assert_rows(rows, want, k, "spread")
        assert_dropped(got_dropped, dropped, k, "spread")
        seen_velocity += sum(math.isfinite(w["velocity"]) for w in want.values())
        seen_acceleration += sum(math.isfinite(w["acceleration"]) for w in want.values())
    assert seen_velocity > 300 and seen_acceleration > 150  # fixture: the path is exercised
    # different k, different values: the race's board and path move with k
    one = (SPREAD[0].race_id, 2)
    values = {k: reference(frame, k)[0][one]["ln_o"] for k in KS}
    assert len({round(v, 9) for v in values.values()}) >= 4, values


def test_features_at_k_never_read_a_board_stamped_after_post_minus_k(tn):
    """For every k, every block t<j> with j < k (the boards stamped after post - k) is made wild
    (prices, stamps, previous boards, counts, scratches and has_ flags) and every final price
    changed: the features at k are the same; only y moves, with the final price."""
    frame = syn.frame_of(SPREAD)
    rng = np.random.default_rng(1135)
    for k in KS:
        base, _ = tn.features(frame, k)
        wild = frame.copy()
        for j in (j for j in TN_KS if j < k):
            p = f"tn_late_t{j}_"
            for suffix in ("win_odds", "prev_win_odds", "place_lo", "place_hi", "age_s"):
                wild[p + suffix] = wild[p + suffix] * rng.uniform(0.2, 5.0, len(wild)) + 0.5
            for suffix in ("stamp_utc", "prev_stamp_utc", "avail_utc"):
                shift = pd.to_timedelta(rng.integers(-900, 900, len(wild)), unit="s")
                wild[p + suffix] = wild[p + suffix] + shift
            wild[p + "n_snapshots_10m"] = rng.integers(0, 40, len(wild)).astype("int32")
            wild[f"has_tn_late_t{j}"] = rng.integers(0, 2, len(wild)).astype("int8")
        wild["y_final_win_odds"] = wild["y_final_win_odds"] * 1.7
        got, _ = tn.features(wild, k)
        a, b = keyed(base), keyed(got)
        assert set(a) == set(b), k
        for name in (*NUMERIC, *moves_of(k)):
            np.testing.assert_allclose(
                [num(b[key][name]) for key in sorted(a)],
                [num(a[key][name]) for key in sorted(a)],
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"k {k}: {name} read a board stamped after post - {k}",
            )
        for name in ("class_group", "surface", "field_band"):
            assert [text(b[key][name]) for key in sorted(a)] == [
                text(a[key][name]) for key in sorted(a)
            ], (k, name)
        moved = [num(b[key]["y"]) - num(a[key]["y"]) for key in sorted(a)]
        finite = [m for m in moved if math.isfinite(m)]
        assert finite and np.allclose(finite, math.log(1.7)), k


# ---------------------------------------------------------------------------------------------
# Velocity and acceleration from the previous board and its stamp: one race, by hand
# ---------------------------------------------------------------------------------------------

# Snapshots 7, 5.5, 3 and 1 minute out, the last minute twice (two snapshots, one stamp). Horse 3
# is on the board unpriced until post - 3; horse 4 is scratched from post - 3 on.
HAND = Race(
    "jra:2023-04-01:NAK:05",
    "15:00",
    "C1",
    "turf",
    (1, 2, 3, 4),
    (
        Snapshot(7.0, {1: 2.6, 2: 3.4, 3: None, 4: 5.0}),
        Snapshot(5.5, {1: 2.4, 2: 3.6, 3: None, 4: 6.0}),
        Snapshot(3.0, {1: 2.0, 2: 4.0, 3: 8.0, 4: None}, frozenset({4})),
        Snapshot(1.0, {1: 1.9, 2: 4.2, 3: 7.5, 4: None}, frozenset({4})),
        Snapshot(1.0, {1: 1.8, 2: 4.4, 3: 7.0, 4: None}, frozenset({4})),
    ),
    {1: 1.7, 2: 4.6, 3: 6.8, 4: None},
)


def q_of(odds: float, board: Sequence[float]) -> float:
    return (1.0 / odds) / sum(1.0 / o for o in board)


def test_velocity_and_acceleration_from_the_previous_board_and_its_stamp(tn):
    """By hand on one race. Velocity at k is per minute between the k board's stamp and its
    previous board's, each q normalised over its own board's priced runners (scratched horse 4
    stays in the previous board's sum); NaN without a previous board, unpriced on it, or with the
    same stamp. Acceleration is the change from block k+1's velocity over the minutes between the
    two blocks' stamps; NaN when either velocity is NaN or the blocks share a stamp."""
    frame = syn.frame_of([HAND])
    s0, s1, s2 = (2.6, 3.4, 5.0), (2.4, 3.6, 6.0), (2.0, 4.0, 8.0)
    # post - 5.5 against post - 7 (1.5 min), and post - 3 against post - 5.5 (2.5 min)
    v_s1 = {h: (math.log(q_of(a, s1)) - math.log(q_of(b, s0))) / 1.5 for h, a, b in
            ((1, 2.4, 2.6), (2, 3.6, 3.4), (4, 6.0, 5.0))}  # fmt: skip
    v_s2 = {h: (math.log(q_of(a, s2)) - math.log(q_of(b, s1))) / 2.5 for h, a, b in
            ((1, 2.0, 2.4), (2, 4.0, 3.6))}  # fmt: skip
    nan = math.nan
    cases = {
        # k: {horse: (velocity, acceleration)}
        6: {1: (nan, nan), 2: (nan, nan), 4: (nan, nan)},  # post - 7 has no board before it
        5: {1: (v_s1[1], nan), 2: (v_s1[2], nan), 4: (v_s1[4], nan)},  # block 6: no velocity
        4: {1: (v_s1[1], nan), 2: (v_s1[2], nan), 4: (v_s1[4], nan)},  # block 5: same board
        3: {
            1: (v_s2[1], (v_s2[1] - v_s1[1]) / 2.5),
            2: (v_s2[2], (v_s2[2] - v_s1[2]) / 2.5),
            3: (nan, nan),  # unpriced on the previous board
        },
        2: {1: (v_s2[1], nan), 2: (v_s2[2], nan), 3: (nan, nan)},  # block 3: the same board
        1: {1: (nan, nan), 2: (nan, nan), 3: (nan, nan)},  # its previous board has its stamp
    }
    ages = {6: 60.0, 5: 30.0, 4: 90.0, 3: 0.0, 2: 60.0, 1: 0.0}
    counts = {6: 1, 5: 2, 4: 2, 3: 3, 2: 3, 1: 5}
    for k, horses in cases.items():
        rows, _ = tn.features(frame, k)
        got = {int(h): r for (_, h), r in keyed(rows).items()}
        assert sorted(got) == sorted(horses), (k, sorted(got))
        for h, (velocity, acceleration) in horses.items():
            for name, value in (("velocity", velocity), ("acceleration", acceleration)):
                assert num(got[h][name]) == pytest.approx(value, rel=1e-9, nan_ok=True), (
                    k, h, name)  # fmt: skip
            assert num(got[h]["age_s"]) == pytest.approx(ages[k]), (k, h)
            assert num(got[h]["n_snapshots_10m"]) == counts[k], (k, h)
    # the move at k 3 to the post - 7 board (blocks 7 and 6) and to the post - 5.5 one (5, 4)
    rows, _ = tn.features(frame, 3)
    one = {int(h): r for (_, h), r in keyed(rows).items()}[1]
    want_7 = math.log(q_of(2.0, s2)) - math.log(q_of(2.6, s0))
    want_55 = math.log(q_of(2.0, s2)) - math.log(q_of(2.4, s1))
    for name, value in (("move_t7", want_7), ("move_t6", want_7), ("move_t5", want_55),
                        ("move_t4", want_55), ("move_t15", nan), ("move_t8", nan)):  # fmt: skip
        assert num(one[name]) == pytest.approx(value, rel=1e-9, nan_ok=True), name
    assert num(one["ln_q"]) == pytest.approx(math.log(q_of(2.0, s2)))
    assert num(one["y"]) == pytest.approx(math.log(1.7) - math.log(2.0))


# ---------------------------------------------------------------------------------------------
# Drops: vendor gaps, jump races, races without a Win board at k, counted
# ---------------------------------------------------------------------------------------------


def test_vendor_gap_races_jump_races_and_missing_boards_are_dropped_and_counted(tn):
    """Every race carries board values (the gap races too, as a stale frame would): the races of
    the committed config's gaps (2024-02-10 final_only, 2024-07-27 NII 12 and 2024-11-03 partial)
    are dropped at every k and counted under "vendor_gap", the race beside NII 12 kept; a jump
    race counts under "jump"; a race whose boards start at post - 4 counts under "no_win_board"
    at k 6 and 5 only, a race with label snapshots alone at every k."""
    assert_gaps_restated((*DROP_RACES, *SPREAD, *HELD_RACES, HAND))
    frame = syn.frame_of(DROP_RACES)
    for k in KS:
        want, dropped = reference(frame, k)
        assert dropped == {
            "holdout": 0,
            "vendor_gap": 3,
            "jump": 1,
            "no_win_board": 2 if k >= 5 else 1,
        }, (k, dropped)  # fixture
        rows, got = tn.features(frame, k)
        assert_rows(rows, want, k, "drops")
        assert_dropped(got, dropped, k, "drops")
        races = {str(r) for r in rows["race_id"]}
        assert G_BESIDE.race_id in races, k
        assert not races & {G_FINAL.race_id, G_RACE.race_id, G_DAY.race_id, JUMP.race_id}, k
        assert (LATE_START.race_id in races) is (k <= 4), k


# ---------------------------------------------------------------------------------------------
# D14: holdout days are never read
# ---------------------------------------------------------------------------------------------


def test_holdout_day_races_are_dropped_before_anything_else(tn, monkeypatch):
    """The held day's races (one of them a jump race; their final prices poisoned) give no row,
    count under "holdout" only, and change nothing of the other races' rows; the holdout rule is
    asked about the held day."""
    frame = syn.frame_of((*DROP_RACES, *HELD_RACES))
    without = syn.frame_of(DROP_RACES)
    asked = syn.stand_in(monkeypatch, {HELD}, tn)
    for k in KS:
        want, dropped = reference(frame, k, held=frozenset({HELD}))
        assert dropped["holdout"] == 2 and dropped["jump"] == 1, dropped  # fixture
        rows, got = tn.features(frame, k)
        assert_rows(rows, want, k, "held")
        assert_dropped(got, dropped, k, "held")
        assert not {day_of(r) for r in rows["race_id"]} & {HELD}, k
        alone, _ = tn.features(without, k)
        assert_rows(alone, want, k, "without the held day")
    assert HELD in set(asked), "the holdout rule was not asked about the held day"


# ---------------------------------------------------------------------------------------------
# The live function
# ---------------------------------------------------------------------------------------------


def test_live_features_never_read_rows_stamped_after_post_minus_k(tn):
    """One race's teamnave_odds rows through `nowcast_tn_live` at every k: wild prices on every
    row stamped after post - k, an extra snapshot after post - k and wild label snapshots change
    no value."""
    for race in (SPREAD[0], SPREAD[2], SPREAD[4], HAND):
        rows = syn.tn_frame(race)
        post = pd.Timestamp(race.post_utc)
        for k in KS:
            cut = post - pd.Timedelta(minutes=k)
            base = tn.nowcast_tn_live(rows, post_utc=race.post_utc, k=k, card=race.card, lag=LAG)
            assert len(base), (race.race_id, k)  # fixture: a board at every k
            wild = rows.copy()
            stamps = pd.to_datetime(wild["stamp_utc"], utc=True)
            late = (stamps > cut).to_numpy()
            label = stamps.isna().to_numpy()
            factor = np.where(wild["combination"].astype(int) % 2 == 1, 3.5, 0.3)
            for column in ("odds", "odds_hi"):
                values = wild[column].astype(float)
                wild[column] = np.where(late | label, values * factor, values)
            timed = rows.loc[rows["stamp_utc"].notna()]
            extra = timed.loc[timed["seq"] == timed["seq"].max()].copy()  # TAN and FUKU
            assert set(extra["kind"]) == {"TAN", "FUKU"}  # fixture
            extra["seq"] = 500
            after = pd.Series(cut + pd.Timedelta(seconds=30), index=extra.index)
            extra["stamp_utc"] = after.astype(rows["stamp_utc"].dtype)
            extra["odds"] = extra["odds"].astype(float) * 0.5
            wild = pd.concat([wild, extra], ignore_index=True)
            assert wild["stamp_utc"].dtype == rows["stamp_utc"].dtype  # fixture: same column
            got = tn.nowcast_tn_live(wild, post_utc=race.post_utc, k=k, card=race.card, lag=LAG)
            a = {int(h): r for h, r in zip(base["horse_no"], base.to_dict("records"), strict=True)}
            b = {int(h): r for h, r in zip(got["horse_no"], got.to_dict("records"), strict=True)}
            assert sorted(a) == sorted(b), (race.race_id, k)
            for name in (*NUMERIC, *moves_of(k)):
                np.testing.assert_allclose(
                    [num(b[h][name]) for h in sorted(a)],
                    [num(a[h][name]) for h in sorted(a)],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{race.race_id} k {k}: {name}",
                )


# ---------------------------------------------------------------------------------------------
# The world: real frame files built from a synthetic Team-Nave store
# ---------------------------------------------------------------------------------------------

CADENCES = (EVERY_MINUTE, TWO_MINUTES, IRREGULAR, GAPPY)
SLOTS = (("NAK", 10, "14:50"), ("NAK", 11, "15:25"), ("CHU", 11, "15:45"))
TRAIN_DAYS = (date(2020, 9, 26), date(2020, 9, 27), date(2020, 10, 3))
HELD_DAY = date(2022, 10, 2)  # a fold-1 test day and a fold-2 training day; finals poisoned
GAP_DAY = date(2022, 10, 8)  # final_only in the committed config: tn_late leaves it empty
FOLD1_DAYS = (date(2022, 10, 1), HELD_DAY, GAP_DAY, date(2022, 10, 9))
FOLD2_DAYS = (date(2023, 1, 7), date(2023, 1, 8))
WORLD_DAYS = (*TRAIN_DAYS, *FOLD1_DAYS, *FOLD2_DAYS)
YEARS = (2020, 2022, 2023)
POISON = 20.0  # ln of the held day's final prices' factor (its dividends still fit an int64)
SPECIAL = {
    # a scratch from post - 9, a runner unpriced before post - 12, one without a final price,
    # a spine runner on no board
    "jra:2020-09-26:NAK:10": dict(
        runners=12, scratch={3: 9.0}, late={7: 12.0}, no_final=(2,), extra=(16,)
    ),
    "jra:2020-09-27:NAK:11": dict(surface="jump"),
    "jra:2022-10-01:NAK:10": dict(scratch={5: 4.0}, no_final=(1,)),
    "jra:2022-10-01:NAK:11": dict(runners=16),
    "jra:2022-10-09:CHU:11": dict(offsets=(4, 3, 2, 1)),  # no Win board at k 6 and 5
    "jra:2023-01-07:CHU:11": dict(surface="jump"),
    "jra:2023-01-08:NAK:10": dict(offsets=()),  # label snapshots only
}


def world_races() -> tuple[Race, ...]:
    out, i = [], 0
    for day in WORLD_DAYS:
        slots = SLOTS + ((("CHU", 12, "16:10"),) if day == HELD_DAY else ())
        for venue, no, post in slots:
            race_id = f"jra:{day.isoformat()}:{venue}:{no:02d}"
            kwargs = dict(
                race_class=CLASSES[i % len(CLASSES)],
                surface=("turf", "dirt")[i % 2],
                runners=6 + (i * 5) % 9,
                offsets=CADENCES[i % len(CADENCES)],
                scale=1.0 + 0.2 * (i % 3),
                poison=POISON if day == HELD_DAY else 0.0,
            )
            kwargs.update(SPECIAL.get(race_id, {}))
            out.append(syn.series(race_id, post, **kwargs))
            i += 1
    return tuple(out)


WORLD = world_races()
SCHEME = dataclasses.replace(load_country_scheme(COUNTRY), min_train=LATE_MIN_TRAIN)


def world_folds(days) -> list[Fold]:
    return walk_forward(sorted(days), scheme=SCHEME)


FOLDS = world_folds(d for d in WORLD_DAYS if d not in (HELD_DAY, GAP_DAY))
FOLD1, FOLD2 = FOLDS
TRAIN_END = {1: date(2022, 9, 24), 2: date(2022, 12, 31)}


def window_of(day: date) -> Fold | None:
    return next((f for f in FOLDS if f.test_start <= day <= f.test_end), None)


@dataclass
class World:
    root: Path
    frame: pd.DataFrame  # every block of every year, no holdout day
    summary: Path


def summarise_in(mp: pytest.MonkeyPatch, summary: Path, module: ModuleType | None = None) -> None:
    mp.setattr("horsetrack.core.eval.registry.summary_dir", lambda country: summary)
    if module is not None:
        mp.setattr(module, "summary_dir", lambda country: summary, raising=False)


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Iterator[World]:
    base = tmp_path_factory.mktemp("nowcast-tn-world")
    root = (base / "data").resolve()
    root.mkdir()
    # fixture checks: the folds are the late warm-up's, whatever days the calendar keeps
    assert [(f.test_start, f.train_end) for f in FOLDS] == [
        (date(2022, 10, 1), TRAIN_END[1]),
        (date(2023, 1, 1), TRAIN_END[2]),
    ]
    for days in (WORLD_DAYS, [d for d in WORLD_DAYS if d != HELD_DAY]):
        assert [f.train_end for f in world_folds(days)] == [TRAIN_END[1], TRAIN_END[2]]
    assert_gaps_restated(WORLD)
    assert {r.day for r in WORLD if in_gap(r.day, r.venue, r.race_no)} == {GAP_DAY}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        summarise_in(mp, base / "summary")
        syn.stand_in(mp, ())
        syn.write_world(root, WORLD)
        syn.build_world(YEARS)
        syn.write_offsets(root, WORLD)
        frame = syn.load_world(YEARS)
        yield World(root, frame, base / "summary")


def priced_keys(frame: pd.DataFrame, k: int) -> set[tuple[str, str]]:
    """(race_id, horse_id) of the runners `features` keeps at k: no holdout day, no gap, flat,
    priced on the Win board at k (from the loaded frame's columns)."""
    keep = set()
    for row in frame.to_dict("records"):
        race_id = str(row["race_id"])
        day = day_of(race_id)
        if day == HELD_DAY or in_gap(day, str(row["venue"]), int(row["race_no"])):
            continue
        if text(row["surface"]) == "jump" or num(row[f"has_tn_late_t{k}"]) != 1:
            continue
        if num(row[f"tn_late_t{k}_win_odds"]) > 0:
            keep.add((race_id, str(row["horse_id"])))
    return keep


def test_live_function_equals_the_history_builder_on_the_same_series(world, tn):
    """Each world race's teamnave_odds rows, handed to `nowcast_tn_live` with its post time, card
    and the build's lag, give the rows `features` builds at every k from the frame files built on
    the same rows (the scratch, the unpriced runner, the runner on no board, label snapshots and
    every cadence included); a jump race gives no live row."""
    compared = 0
    built = {k: tn.features(world.frame, k)[0] for k in KS}
    for race in WORLD:
        if race.day == GAP_DAY:
            continue  # the history drops a vendor gap; live boards have none
        for k in KS:
            live = tn.nowcast_tn_live(
                syn.tn_frame(race), post_utc=race.post_utc, k=k, card=race.card, lag=LAG
            )
            if race.surface == "jump":
                assert len(live) == 0, (race.race_id, k)
                continue
            rows = built[k]
            history = rows.loc[rows["race_id"].astype(str) == race.race_id]
            a = {int(h): r for h, r in zip(history["horse_no"], history.to_dict("records"),
                                           strict=True)}  # fmt: skip
            b = {int(h): r for h, r in zip(live["horse_no"], live.to_dict("records"), strict=True)}
            assert sorted(b) == sorted(a), (race.race_id, k)
            if not a:
                continue
            common = [
                c
                for c in history.columns
                if c in live.columns
                and c not in ("race_id", "horse_id", "horse_no", "race_date", "post_utc")
                and not c.startswith("y")  # outcomes: the history's only
                and pd.api.types.is_numeric_dtype(history[c])
                and not pd.api.types.is_bool_dtype(history[c])
            ]
            for name in sorted({*NUMERIC, *moves_of(k), *common}):
                np.testing.assert_allclose(
                    [num(b[h][name]) for h in sorted(a)],
                    [num(a[h][name]) for h in sorted(a)],
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{race.race_id} k {k}: {name}",
                )
            for name in ("class_group", "surface", "field_band"):
                assert [text(b[h][name]) for h in sorted(a)] == [
                    text(a[h][name]) for h in sorted(a)
                ], (race.race_id, k, name)
            compared += len(a)
    assert compared > 900  # fixture: most runners at every k


# ---------------------------------------------------------------------------------------------
# The run: refused until frozen, then records, exports and the report
# ---------------------------------------------------------------------------------------------

PARQUET_READS = (
    (pq, "read_table"),
    (pq, "ParquetFile"),
    (pq, "ParquetDataset"),
    (pq, "read_metadata"),
    (pq, "read_schema"),
    (ds, "dataset"),
    (pd, "read_parquet"),
)
OPENS = ((builtins, "open"), (io, "open"), (os, "open"), (pathlib.Path, "open"))


@contextmanager
def watching_reads() -> Iterator[list[str]]:
    """Every path handed to a parquet read or an open while the block runs."""
    opened: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        for owner, attr in (*PARQUET_READS, *OPENS):
            real = getattr(owner, attr)

            def spy(*args, _real=real, **kwargs):
                target = args[0] if args else kwargs.get("source", kwargs.get("file", ""))
                opened.append(str(target))
                return _real(*args, **kwargs)

            mp.setattr(owner, attr, spy)
        yield opened


def processed_reads(opened: Sequence[str]) -> list[str]:
    """The frame, store and Team-Nave files among `opened`."""
    return [p for p in opened if f"{os.sep}processed{os.sep}" in p]


def cli(*args: str) -> Result:
    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "nowcast-tn", *args])


def exports_dir(root: Path) -> Path:
    return root / "features" / COUNTRY / "nowcast_tn"


def export_file(root: Path, variant: str, k: int) -> Path:
    return exports_dir(root) / f"{variant}-t{k}.parquet"


def exports_under(root: Path) -> list[Path]:
    folder = exports_dir(root)
    return sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


def reports_under(root: Path) -> dict[Path, str]:
    folder = root / "reports"
    if not folder.is_dir():
        return {}
    return {p: p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*.md"))}


def copy_inputs(source: Path, target: Path) -> None:
    """The store, the frame files, the T-6 exports and the lag file of `source`, nothing else."""
    shutil.copytree(source / "processed", target / "processed")
    for name in ("nowcast_t6", "nowcast_t6_v2"):
        shutil.copytree(source / "features" / COUNTRY / name, target / "features" / COUNTRY / name)
    (target / "reports").mkdir(parents=True)
    shutil.copy2(source / "reports" / "jravan-board-lag.json", target / "reports")


@dataclass
class Ran:
    module: ModuleType
    root: Path
    asked: list[date]
    refused: Result
    refused_reads: list[str]
    refused_records: list
    refused_files: list[Path]
    freeze: Result
    freeze_reads: list[str]
    spec: dict | None
    run: Result
    run_reads: list[str]
    records: list
    reports: dict[Path, str]


@pytest.fixture(scope="module")
def ran(world) -> Iterator[Ran]:
    """`run` before the freeze, `freeze`, then `run`, the held day a holdout day throughout."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(world.root))
        module = importlib.import_module(MODULE)
        summarise_in(mp, world.summary, module)
        asked = syn.stand_in(mp, {HELD_DAY}, module)
        with watching_reads() as refused_reads:
            refused = cli("run")
        refused_records = default_registry(COUNTRY).records(FAMILY_ID)
        refused_files = exports_under(world.root)
        with watching_reads() as freeze_reads:
            frozen = cli("freeze")
        spec = default_registry(COUNTRY).frozen_spec(FAMILY_ID)
        with watching_reads() as run_reads:
            result = cli("run")
        yield Ran(
            module=module,
            root=world.root,
            asked=asked,
            refused=refused,
            refused_reads=refused_reads,
            refused_records=refused_records,
            refused_files=refused_files,
            freeze=frozen,
            freeze_reads=freeze_reads,
            spec=spec,
            run=result,
            run_reads=run_reads,
            records=default_registry(COUNTRY).records(FAMILY_ID),
            reports=reports_under(world.root),
        )


@pytest.mark.parametrize("case", ["not-frozen", "frozen-with-another-spec"])
def test_run_refuses_until_the_family_is_frozen_with_its_spec(case, request, tmp_path):
    """`run` exits non-zero before it opens any file under processed/ (frame, store, Team-Nave),
    records nothing and exports nothing, while the family is not frozen or is frozen with another
    spec. Not frozen, `freeze` then freezes it without reading one, and the same data runs."""
    if case == "not-frozen":
        ran = request.getfixturevalue("ran")
        assert ran.module.FAMILY_ID == FAMILY_ID
        refused, reads = ran.refused, ran.refused_reads
        records, files = ran.refused_records, ran.refused_files
        assert ran.freeze.exit_code == 0, ran.freeze.output
        assert not processed_reads(ran.freeze_reads), processed_reads(ran.freeze_reads)
        assert ran.spec is not None
        assert ran.run.exit_code == 0, ran.run.output
    else:
        world = request.getfixturevalue("world")
        root = (tmp_path / "data").resolve()
        copy_inputs(world.root, root)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root))
            module = importlib.import_module(MODULE)
            summarise_in(mp, tmp_path / "summary", module)
            syn.stand_in(mp, {HELD_DAY}, module)
            assert module.FAMILY_ID == FAMILY_ID
            default_registry(COUNTRY).freeze_family(FAMILY_ID, {"family_id": FAMILY_ID, "not": 1})
            with watching_reads() as reads:
                refused = cli("run")
            records = default_registry(COUNTRY).records(FAMILY_ID)
            files = exports_under(root)
    assert cli("run", "--help").exit_code == 0  # a refusal, not a missing command
    assert refused.exit_code != 0, refused.output
    assert not processed_reads(reads), processed_reads(reads)
    assert records == []
    assert files == []


def numbers_in(value, key: str = "") -> list[tuple[str, int]]:
    """Every (key, whole number) in nested params."""
    if isinstance(value, Mapping):
        return [x for k, v in value.items() for x in numbers_in(v, str(k))]
    if isinstance(value, list | tuple):
        return [x for v in value for x in numbers_in(v, key)]
    if isinstance(value, int) and not isinstance(value, bool):
        return [(key.lower(), value)]
    return []


def test_every_variant_x_k_is_a_record_scored_against_the_random_walk(ran):
    """The spec was frozen first, with the late warm-up's 8 quarters. Every variant (the
    baseline and at least one gradient-boosting fit) has a record at every k from 6 to 1, scored
    on RMSE, KL and the winner's log loss against the random walk, licensed (teamnave); the
    world's dropped races are on the record: 3 vendor-gap races, 2 jump races, 4 holdout races."""
    assert ran.run.exit_code == 0, ran.run.output
    t = ran.module
    assert set(t.KS) == set(KS)
    variants = list(t.VARIANTS)
    assert len(variants) == len(set(variants)) >= 2
    assert t.BASELINE in variants and not t.BASELINE.startswith("hgb")
    assert any(v.startswith("hgb") for v in variants)
    assert ran.spec is not None
    warmups = [n for key, n in numbers_in(ran.spec) if "min_train" in key]
    assert LATE_MIN_TRAIN in warmups, warmups
    assert ran.records
    assert all("teamnave" in r.sources for r in ran.records)
    for variant in variants:
        for k in KS:
            mine = [
                r
                for r in ran.records
                if r.params.get("variant") == variant and r.params.get("k") == k
            ]
            assert mine, (variant, k)
            assert all(r.status in ("scored", "failed") for r in mine), (variant, k)
            scored = [r for r in mine if r.status == "scored"]
            assert scored, (variant, k, [r.params.get("error") for r in mine])
            names = {m.metric.lower() for r in scored for m in r.metrics}
            assert any("rmse" in n for n in names), (variant, k, sorted(names))
            assert any("kl" in n for n in names), (variant, k, sorted(names))
            assert any("loss" in n or "nll" in n for n in names), (variant, k, sorted(names))
            assert any("rw" in n or "random" in n for n in names), (variant, k, sorted(names))
    counts = [x for r in ran.records for x in numbers_in(r.params)]
    gaps = [(r.race_id, r.surface) for r in WORLD if r.day == GAP_DAY]
    jumps = [r for r in WORLD if r.surface == "jump"]
    held = [r for r in WORLD if r.day == HELD_DAY]
    assert (len(gaps), len(jumps), len(held)) == (3, 2, 4)  # fixture
    for word, n in (("gap", len(gaps)), ("jump", len(jumps)), ("holdout", len(held))):
        assert any(word in key and value == n for key, value in counts), (word, n)


def test_out_of_fold_exports_per_variant_and_k(ran, world):
    """Per variant x k, `features/japan/nowcast_tn/<variant>-t<k>.parquet` holds every runner
    `features` keeps at k on the folds' test days once, by (race_id, horse_id): each with its
    fold's train_end (the late warm-up's walk-forward: 2022-09-24 and 2022-12-31), before its race
    day, one fold label per fold, and its ln_q_proj summing to 1 over the race in q."""
    assert ran.run.exit_code == 0, ran.run.output
    assert (exports_dir(world.root) / "manifest.json").is_file()
    for k in KS:
        want = {key for key in priced_keys(world.frame, k) if window_of(day_of(key[0]))}
        assert len(want) > 60, k  # fixture
        for variant in ran.module.VARIANTS:
            path = export_file(world.root, variant, k)
            assert path.is_file(), path
            frame = pd.read_parquet(path)
            missing = {"race_id", "horse_id", "horse_no", "fold", "train_end", "y_hat"}
            missing -= set(frame.columns)
            assert not missing, (variant, k, missing)
            proj = [c for c in frame.columns if c.startswith("ln_q_proj")]
            assert len(proj) == 1, (variant, k, list(frame.columns))
            keys = [(str(r), str(h)) for r, h in zip(frame["race_id"], frame["horse_id"],
                                                     strict=True)]  # fmt: skip
            assert len(keys) == len(set(keys)), (variant, k)
            assert set(keys) == want, (variant, k, sorted(set(keys) ^ want)[:4])
            labels: dict[date, set[str]] = {}
            q_sum: dict[str, float] = {}
            for race_id, end, label, ln_q in zip(
                frame["race_id"], frame["train_end"], frame["fold"], frame[proj[0]], strict=True
            ):
                day = day_of(race_id)
                fold = window_of(day)
                end = pd.Timestamp(end).date()
                assert end == fold.train_end < day, (variant, k, race_id, end)
                labels.setdefault(fold.train_end, set()).add(str(label))
                q_sum[str(race_id)] = q_sum.get(str(race_id), 0.0) + math.exp(float(ln_q))
            assert all(len(v) == 1 for v in labels.values()), (variant, k, labels)
            assert len({next(iter(v)) for v in labels.values()}) == len(FOLDS), (variant, k)
            for race_id, total in q_sum.items():
                assert total == pytest.approx(1.0, abs=1e-9), (variant, k, race_id)


def remaining_shares(frame: pd.DataFrame) -> dict[int, float]:
    """The remaining-move share at each k, from the loaded frame's columns."""
    out = {}
    for k in KS:
        num_sum = den_sum = 0.0
        keep = priced_keys(frame, k)
        for row in frame.to_dict("records"):
            if (str(row["race_id"]), str(row["horse_id"])) not in keep:
                continue
            final = num(row["y_final_win_odds"])
            o15 = num(row["tn_late_t15_win_odds"]) if num(row["has_tn_late_t15"]) == 1 else math.nan
            ok = num(row[f"tn_late_t{k}_win_odds"])
            if final > 0 and o15 > 0:
                num_sum += (math.log(final) - math.log(ok)) ** 2
                den_sum += (math.log(final) - math.log(o15)) ** 2
        out[k] = num_sum / den_sum
    return out


def names_k(line: str, k: int) -> bool:
    pattern = rf"(?:\bT-{k}\b|\bt{k}\b|\|\s*{k}\s*\||\bk\s*=\s*{k}\b|post\s*[-−]\s*{k}\b)"
    return re.search(pattern, line) is not None


def test_remaining_move_share_by_k_is_in_the_private_report(ran, world):
    """The private report, under the data dir's reports/ and outside the repository, names the
    family and holds a line per k with the remaining-move share at k (four decimals), the share
    worked out here from the frame: development runners kept at k with a final and a T-15 price."""
    assert ran.run.exit_code == 0, ran.run.output
    shares = remaining_shares(world.frame)
    printed = {k: f"{v:.4f}" for k, v in shares.items()}
    assert len(set(printed.values())) == len(KS), printed  # fixture: every k its own share
    mine = {p: t for p, t in ran.reports.items() if FAMILY_ID in t}
    assert mine, sorted(ran.reports)
    repo = env.repo_root().resolve()
    for path in mine:
        assert path.resolve().is_relative_to(world.root), path
        assert not path.resolve().is_relative_to(repo), path
    lines = [line for t in mine.values() for line in t.splitlines()]
    for k, value in printed.items():
        found = [line for line in lines if value in line and names_k(line, k)]
        assert found, (k, value, "no report line names k with its remaining-move share")


@dataclass
class Rerun:
    root: Path
    records: list


@pytest.fixture(scope="module")
def perturbed(ran, world, tmp_path_factory) -> Iterator[Rerun]:
    """The main run's data dir copied, every outcome after fold 1's train_end changed (final
    prices, and so the winners), y_price and y_result rebuilt, and the run again."""
    base = tmp_path_factory.mktemp("nowcast-tn-perturbed")
    root = (base / "data").resolve()
    shutil.copytree(world.root, root)
    factor = {h: math.exp(0.6 if h % 2 else -0.4) for h in range(1, 20)}
    races = [
        syn.with_final(r, factor) if r.day > TRAIN_END[1] and r.day != HELD_DAY else r
        for r in WORLD
    ]
    assert sum(r.day > TRAIN_END[1] for r in races) > 10  # fixture
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        summarise_in(mp, base / "summary", ran.module)
        syn.stand_in(mp, ())
        syn.write_jravan(root, races)
        from horsetrack.countries.japan.frame.build import build_year

        for year in (2022, 2023):
            build_year(year, blocks=["spine", "y_price", "y_result"])
        syn.stand_in(mp, {HELD_DAY}, ran.module)
        result = cli("run")
        assert result.exit_code == 0, result.output
        yield Rerun(root, default_registry(COUNTRY).records(FAMILY_ID))


def fold_rows(path: Path, fold: Fold) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    days = np.array([day_of(r) for r in frame["race_id"]], dtype=object)
    inside = np.array([fold.test_start <= d <= fold.test_end for d in days], dtype=bool)
    out = frame.loc[inside].copy()
    out.index = [(str(r), str(h)) for r, h in zip(out["race_id"], out["horse_id"], strict=True)]
    return out.sort_index()


def test_the_fold_fit_uses_only_training_rows(ran, perturbed, world):
    """With every final price and winner after fold 1's train_end changed, fold 1's out-of-fold
    predictions are the same for every variant at every k (its fits, early stopping and any
    selection read no outcome after its train_end, its own test days included), while fold 2,
    which trains on those days, moves at every k."""
    assert ran.run.exit_code == 0, ran.run.output
    for k in KS:
        moved = 0.0
        for variant in ran.module.VARIANTS:
            before = export_file(world.root, variant, k)
            after = export_file(perturbed.root, variant, k)
            a, b = fold_rows(before, FOLD1), fold_rows(after, FOLD1)
            assert len(a) and list(a.index) == list(b.index), (variant, k)
            for column in [c for c in a.columns if c == "y_hat" or c.startswith("ln_q_proj")]:
                np.testing.assert_allclose(
                    b[column].to_numpy(dtype=float),
                    a[column].to_numpy(dtype=float),
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"{variant} k {k}: fold 1 read an outcome after its train_end",
                )
            a2, b2 = fold_rows(before, FOLD2), fold_rows(after, FOLD2)
            assert list(a2.index) == list(b2.index), (variant, k)
            diff = np.abs(b2["y_hat"].to_numpy(dtype=float) - a2["y_hat"].to_numpy(dtype=float))
            moved = max(moved, float(diff.max()) if len(diff) else 0.0)
        assert moved > 1e-6, f"k {k}: the training outcomes do not reach fold 2's fits"


def test_holdout_days_are_never_read(ran, world):
    """D14: the held day's frame rows (its final prices poisoned by e^20) are in the frame files,
    yet the holdout rule is asked about it and none of it reaches an export, a fit (every
    prediction stays within the honest range), a record or the report."""
    assert ran.run.exit_code == 0, ran.run.output
    assert HELD_DAY in set(ran.asked), "the holdout rule was not asked about the held day"
    assert HELD_DAY in {day_of(r) for r in world.frame["race_id"]}  # fixture: it is in the files
    held_text = HELD_DAY.isoformat()
    for k in KS:
        for variant in ran.module.VARIANTS:
            frame = pd.read_parquet(export_file(world.root, variant, k))
            assert not [r for r in frame["race_id"] if day_of(r) == HELD_DAY], (variant, k)
            y_hat = frame["y_hat"].to_numpy(dtype=float)
            assert np.all(np.abs(y_hat) < 5.0), (variant, k, float(np.abs(y_hat).max()))
    for record in ran.records:
        assert held_text not in json.dumps(record.params, default=str), record.variant
    for path, body in ran.reports.items():
        assert held_text not in body, path


@pytest.fixture(scope="module")
def starved(world, tmp_path_factory) -> Iterator[Rerun]:
    """A copy of the inputs where every day is held but one training day and two fold-1 test
    days: fold 1 trains on a single race day, so no gradient-boosting variant can early-stop."""
    base = tmp_path_factory.mktemp("nowcast-tn-starved")
    root = (base / "data").resolve()
    copy_inputs(world.root, root)
    keep = {TRAIN_DAYS[0], date(2022, 10, 1), date(2022, 10, 9)}
    folds = world_folds(keep)
    assert [f.train_end for f in folds] == [TRAIN_END[1]]  # fixture: one fold, one training day
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        module = importlib.import_module(MODULE)
        summarise_in(mp, base / "summary", module)
        syn.stand_in(mp, set(WORLD_DAYS) - keep, module)
        assert cli("freeze").exit_code == 0
        cli("run")
        yield Rerun(root, default_registry(COUNTRY).records(FAMILY_ID))


def test_a_variant_x_k_that_cannot_be_fitted_is_a_failed_record(ran, starved):
    """With one training race day, every gradient-boosting variant fails at every k: each is a
    failed record, never missing, and exports no row; every variant x k still has its record."""
    t = ran.module
    hgb = [v for v in t.VARIANTS if v.startswith("hgb")]
    assert hgb
    for k in KS:
        for variant in t.VARIANTS:
            mine = [
                r
                for r in starved.records
                if r.params.get("variant") == variant and r.params.get("k") == k
            ]
            assert mine, (variant, k)
            assert all(r.status in ("scored", "failed") for r in mine), (variant, k)
            if variant in hgb:
                assert all(r.status == "failed" for r in mine), (variant, k)
                path = export_file(starved.root, variant, k)
                if path.is_file():
                    assert len(pd.read_parquet(path)) == 0, (variant, k)
