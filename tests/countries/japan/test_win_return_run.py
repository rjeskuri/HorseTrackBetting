"""The real run of the first Win return study (ticket #1294, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.win_return_run`, a new module; the
machinery is `studies.win_return`, pinned in test_win_return.py and test_win_return_study.py):

- `study_spec()`: `win_return.build_spec` with the run's frozen choices, stable call to call:
  the decisions BET (the betting-time decision, #1290) and T-3 (the challenger); the families
  (concept -> columns) covering wave 1 (`missing_values_run.FAMILIES`) and wave 2
  (`missing_values_wave2.FAMILIES`), each column a declared feature of its concept; per decision
  each concept's declared fill (`Concept.fill_at(decision).value`); the late tier (#1291) as a
  non-empty subset of the market family whose features are #1291's (their era note names it,
  `source_not_yet_existing` before 2020-09-26); D9's embargo (`config/folds.yaml`); the scored
  quarters every complete development quarter from 2021Q1 (each ends before the holdout's start,
  `config/holdout.yaml`, and the next quarter does not). build_spec keeps its arguments under
  their own names.
- `run_study(*, out_dir, registry, spec=None, load=None, log=None) -> RunOutcome` (spec None:
  `study_spec()`; load None: the store read, not pinned here). `load(spec)` returns the study
  frames by decision (the `score_study` input). An `out_dir` inside the repository is refused
  before anything is frozen or read. Otherwise the spec is frozen with
  `registry.freeze_family(FAMILY_ID, spec)` before `load(spec)` is called; the run scores
  (`win_return.score_study`: one record per variant, the fold models exported under
  `win_return.model_dir(decision)`) and writes the private report through
  `core.eval.reports.write_report` under `out_dir` (`RunOutcome.report_path`; `spec_hash` the
  frozen hash). A failure after the freeze appends one failed record per variant, with the same
  variant identity (params, components, fold scheme, sources) a scored run gives it and the error
  in notes["error"], and re-raises, so a later successful rerun adds no variant. The holdout is
  never opened.

The board price at d (review fix on #1294). The store's Win share is not the pool share: it is
q = (1/O) / sum(1/O) over the displayed board (`features/market.py`, every price read through
float32), and JRA rounds each displayed price O down to the 0.1 grid (breakage), so v1's
`payout_rate / q` = O x payout_rate x sum(1/O) overstates the price the board showed. The rebuilt
rule is a new family version (`japan-win-return-v1`, spec sha256 d6db15b2..., keeps its failed
records):

- `displayed_odds(share, race_id, *, payout_rate) -> (odds, fallback)`, two arrays aligned with
  the rows: per row the Win odds the board displayed, rebuilt from its race's shares by the common
  scale that puts every priced runner of the race on the 0.1 grid. Any scale must work: shares
  normalised over the whole board, over the card runners only (sum below 1), or over a subset of
  the board (the scale above `payout_rate`). When every price of a race in tenths shares a common
  factor g, every multiple of the favourite's price / g puts the race on the grid; the board is
  the fit whose `payout_rate` x sum(1/O) over the race's priced runners is near 1 (breakage puts a
  full board's at or a little above 1), not the smallest fit from 1.0 (half the board when g = 2
  and the favourite is 2.0 or more, 2/3 of it when g = 3 and the favourite is 1.5), and the race
  is not a fallback. The odds are the displayed prices on the grid (equal to 1e-9, so never above
  them). Rows of a race need not be contiguous; a NaN share is unpriced (NaN odds). A race whose
  shares no common scale puts on the grid falls back, declared and counted: each of its priced
  runners is flagged True in `fallback` and priced at `payout_rate / q` rounded down to the 0.1
  grid (the highest price a board could have displayed, never above v1's price). Solved races and
  unpriced races are False. The displayed price does not depend on `payout_rate` across realistic
  rates (PAYOUT and 0.75 here).
- `load_frames(spec)`: `odds_d` is that displayed price at d from the store's market file: at T-3
  from win_ln_share_t3; at BET from win_ln_share_t5 + win_phase_t5_d, and where the phase is
  `source_not_yet_existing` (before 2020-09-26) from win_ln_share_t2.
- `study_spec()` is frozen under a family id other than v1's, and its odds_d data rule is not
  v1's, so a rerun freezes and records under the new family while v1 stays as it was.

Not pinned: the store read's other columns, the report's text, the public experiment report and
the ledger row.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import env, paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import load_country_scheme
from horsetrack.core.eval.registry import Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.features.registry import Reason, default_registry
from horsetrack.countries.japan.features.store import store_dir
from horsetrack.countries.japan.frame.spec import frame_dir
from horsetrack.countries.japan.studies import missing_values_run as wave1
from horsetrack.countries.japan.studies import missing_values_wave2 as wave2
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies import win_return_run as run

import win_return_synth as synth

BOOT = {"n_boot": 100, "level": 0.95, "seed": 5}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _small_spec() -> dict:
    return wr.build_spec(
        families={"alpha": ["x_signal", "x_noise", "late_move"]},
        fills={"BET": {"alpha": "fold_mean"}},
        late=["late_move"],
        decisions=["BET"],
        quarters=["2021Q1", "2021Q2"],
        ridge_grid=[1.0, 100.0],
        late_grid=[1.0, 100.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
        odds_edges=[3.0, 10.0, 30.0],
        null_seeds=[11, 12],
    )


@pytest.fixture(scope="module")
def frames():
    return {"BET": synth.frames()["BET"]}


def _variant(record) -> tuple:
    return tuple(record.params[k] for k in ("model", "decision", "price", "rule"))


def _complete_quarters(first: str, before: date) -> list[str]:
    out, year, q = [], int(first[:4]), int(first[-1])
    while True:
        end = date(year + (q == 4), 1 if q == 4 else 3 * q + 1, 1) - timedelta(days=1)
        if end >= before:
            return out
        out.append(f"{year}Q{q}")
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)


def test_study_spec_freezes_the_filed_study():
    spec = run.study_spec()
    assert run.study_spec() == spec
    assert json.loads(json.dumps(spec)) == spec
    assert (spec["family_id"], spec["ticket"]) == (wr.FAMILY_ID, 1294)
    assert set(spec["decisions"]) == {"BET", "T-3"}
    assert {wr.MAIN_MODEL, wr.RECENT_MODEL, wr.MARKET, wr.CALIBRATED} <= set(spec["models"])
    assert set(spec["prices"]) == {wr.BOARD, wr.CEILING}
    assert len(spec["rules"]) == 1
    assert spec["variants"] == len(spec["models"]) * 2 * 2 * 1 == len(wr.variant_keys(spec))
    assert (spec["betting_row"]["model"], spec["betting_row"]["decision"]) == (wr.MAIN_MODEL, "BET")
    assert spec["betting_row"]["price"] == wr.BOARD

    features = default_registry()
    assert set(wave1.FAMILIES) | set(wave2.FAMILIES) <= set(spec["families"])
    for concept, columns in spec["families"].items():
        own = {f.name for f in features.concept(concept).features}
        assert columns and set(columns) <= own, concept
        for decision in spec["decisions"]:
            declared = features.concept(concept).fill_at(decision)
            assert spec["fills"][decision][concept] == declared.value, (concept, decision)
    late = spec["late"]
    assert late and set(late) <= set(spec["families"]["market"])
    for name in late:
        feature = features.feature(name)
        assert Reason.SOURCE_NOT_YET_EXISTING in feature.reasons, name
        assert "#1291" in feature.era_note, name

    assert spec["embargo_days"] == load_country_scheme("japan").embargo_days
    start = load_country_yaml("japan", "holdout")["holdout"]["start"]
    start = start if isinstance(start, date) else date.fromisoformat(str(start))
    assert spec["quarters"] == _complete_quarters("2021Q1", start)


def test_run_freezes_before_reading_then_scores_every_variant_and_writes_the_private_report(
    tmp_path, frames
):
    registry = _registry(tmp_path)
    spec = _small_spec()
    calls = []

    def load(handed):
        assert registry.frozen_spec(wr.FAMILY_ID) == spec  # frozen before any read
        assert registry.records() == []  # nothing scored yet
        calls.append(handed)
        return {d: f.copy() for d, f in frames.items()}

    out = tmp_path / "reports"
    outcome = run.run_study(out_dir=out, registry=registry, spec=spec, load=load)
    assert calls == [spec]
    assert outcome.spec_hash == registry.frozen_spec_hash(wr.FAMILY_ID)
    assert outcome.report_path.is_file()
    assert out.resolve() in outcome.report_path.resolve().parents
    records = registry.records(wr.FAMILY_ID)
    assert sorted(_variant(r) for r in records) == sorted(tuple(k) for k in wr.variant_keys(spec))
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]
    assert all(r.holdout_open is None for r in registry.records())
    models = tmp_path / "data" / "features" / "japan" / "models" / "condlogit" / "BET"
    assert models.is_dir() and any(models.rglob("*"))  # the fold models, out of the tree


def test_a_report_dir_inside_the_repository_is_refused_before_anything_is_frozen_or_read(
    tmp_path,
):
    registry = _registry(tmp_path)
    calls = []

    def load(handed):
        calls.append(handed)
        raise AssertionError("read after a refused report dir")

    with pytest.raises((paths.DataDirInsideRepo, LicensedOutputInRepo)):
        run.run_study(
            out_dir=env.repo_root() / "docs", registry=registry, spec=_small_spec(), load=load
        )
    assert calls == []
    assert registry.frozen_spec(wr.FAMILY_ID) is None
    assert registry.records() == []


def test_a_failed_read_records_every_variant_failed_and_a_rerun_adds_no_variant(tmp_path, frames):
    registry = _registry(tmp_path)
    spec = _small_spec()

    def broken(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        run.run_study(out_dir=tmp_path / "reports", registry=registry, spec=spec, load=broken)
    assert registry.frozen_spec(wr.FAMILY_ID) == spec
    records = registry.records(wr.FAMILY_ID)
    assert sorted(_variant(r) for r in records) == sorted(tuple(k) for k in wr.variant_keys(spec))
    assert all(r.status == "failed" for r in records)
    assert all("synthetic store missing" in (r.notes or {}).get("error", "") for r in records)
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]

    run.run_study(
        out_dir=tmp_path / "reports",
        registry=registry,
        spec=spec,
        load=lambda handed: {d: f.copy() for d, f in frames.items()},
    )
    assert registry.family_size(wr.FAMILY_ID) == spec["variants"]  # failures counted once
    scored = [r for r in registry.records(wr.FAMILY_ID) if r.status == "scored"]
    assert sorted(_variant(r) for r in scored) == sorted(tuple(k) for k in wr.variant_keys(spec))


# ---------------------------------------------------------------------------------------------
# The board price at d (review fix: the displayed price, not payout_rate / share)
# ---------------------------------------------------------------------------------------------

V1_FAMILY = "japan-win-return-v1"
V1_SPEC_SHA256 = "d6db15b2fb89ff4350e7c6bac5185b636797b0d2506990600c90e14596ab09b4"
V1_ODDS_RULE = (
    "payout_rate / share at d (the board's odds up to its breakage); q_d is the share "
    "renormalised over the race's priced runners"
)
GRID = 0.1  # JRA displays every Win price rounded down to the 0.1 grid (breakage)
PAYOUT = 0.80  # config/jra.yaml: the Win payout rate of every scored race
NAN = float("nan")
KEY_COLUMNS = ["race_id", "horse_id"]

# Displayed boards on the 0.1 grid. Each full board has payout x sum(1/O) >= 1, as breakage makes
# every JRA board, and its prices in tenths share no common factor, so one scale fits it.
BOARD_LONG = [2.8, 4.1, 5.6, 7.9, 9.4, 12.7, 16.3, 21.5, 28.9, 37.2, 52.6, 71.3, 98.8, 123.4,
              345.6, 567.8]  # fmt: skip
BOARD_FAVOURITE = [1.3, 5.9, 7.8, 14.2, 19.6, 33.5, 46.1, 88.4, 156.7, 213.9]
BOARD_SMALL = [1.1, 4.6, 9.3, 17.8, 26.5]
BOARD_SUBSET = [2.1, 3.7, 6.2, 8.8, 11.9, 15.4, 24.3, 31.6, 49.2, 77.7, 104.5, 188.1]
OFF_SUBSET = (1, 4, 10)  # board entries that are not card runners of BOARD_SUBSET's race
BOARD_NUDGED = [1.9, 3.6, 5.1, 7.7, 13.4, 22.8, 73.5]
# No common scale puts these on the grid: irrational ratios, and one grid price nudged off it.
OFF_GRID_IRRATIONAL = [1.7 * 2**0.5, 3.1 * 3**0.5, 7 * 5**0.5, 19 * 7**0.5, 41 * 11**0.5]
OFF_GRID_NUDGED = [o * (1 + 2**0.5 / 1000) if i == 3 else o for i, o in enumerate(BOARD_NUDGED)]


def _f32(odds) -> np.ndarray:
    """Prices as the store reads them, through float32 and widened back (`features/market.py`)."""
    return np.asarray(odds, dtype=np.float64).astype(np.float32).astype(np.float64)


def _shares(odds, over=None) -> np.ndarray:
    """q = (1/O) / sum(1/O) for every entry of the board, the sum over the entries `over`
    (default the whole board), through ln as the store holds it."""
    inv = 1.0 / _f32(odds)
    total = inv.sum() if over is None else inv[list(over)].sum()
    return np.exp(np.log(inv / total))


def _breakage_holds(board) -> bool:
    return PAYOUT * float(np.sum(1.0 / np.asarray(board))) >= 1.0


def _pure_rows() -> pd.DataFrame:
    """One row per card runner of seven races, in a shuffled order: `share` the runner's Win
    share, `displayed` its displayed price (NaN unpriced), `kind` grid / unpriced / off_grid."""
    rows: list[dict] = []

    def add(race, board, keep, over, kind, unpriced=0):
        share = _shares(board, over)
        for i in keep:
            displayed = board[i] if kind == "grid" else NAN
            rows.append({"race_id": race, "share": share[i], "displayed": displayed, "kind": kind})
        rows.extend(
            {"race_id": race, "share": NAN, "displayed": NAN, "kind": kind} for _ in range(unpriced)
        )

    long_rows = [i for i in range(len(BOARD_LONG)) if i not in (2, 9)]
    sub_rows = [i for i in range(len(BOARD_SUBSET)) if i not in OFF_SUBSET]
    # shares over the whole board, two of its entries not card runners (the rows sum below 1)
    add("R-LONG", BOARD_LONG, long_rows, None, "grid")
    add("R-FAV", BOARD_FAVOURITE, range(len(BOARD_FAVOURITE)), None, "grid")
    add("R-SMALL", BOARD_SMALL, range(len(BOARD_SMALL)), None, "grid")
    # shares renormalised over a subset of the board, plus a card runner off the board at d
    add("R-SUBSET", BOARD_SUBSET, sub_rows, sub_rows, "grid", unpriced=1)
    add("R-NONE", [], [], None, "unpriced", unpriced=3)
    add("X-IRRATIONAL", OFF_GRID_IRRATIONAL, range(5), None, "off_grid")
    add("X-NUDGED", OFF_GRID_NUDGED, range(len(OFF_GRID_NUDGED)), None, "off_grid")

    for board in (BOARD_LONG, BOARD_FAVOURITE, BOARD_SMALL, BOARD_SUBSET, BOARD_NUDGED):
        assert _breakage_holds(board)  # the fixture's boards are boards JRA could display
    subset = np.asarray(BOARD_SUBSET)[sub_rows]
    assert 1.0 / np.sum(1.0 / subset) > PAYOUT  # the subset's scale is above the payout rate
    frame = pd.DataFrame(rows)
    order = np.random.default_rng(1294).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


@pytest.mark.parametrize("payout", [PAYOUT, 0.75])
def test_displayed_odds_rebuild_the_board_price_whatever_scale_normalised_the_shares(payout):
    rows = _pure_rows()
    share = rows["share"].to_numpy(dtype=float)
    odds, fallback = run.displayed_odds(share, rows["race_id"].to_numpy(), payout_rate=payout)
    odds, fallback = np.asarray(odds, dtype=float), np.asarray(fallback)
    assert odds.shape == fallback.shape == (len(rows),)
    assert fallback.dtype == bool

    kind = rows["kind"].to_numpy()
    priced = np.isfinite(share)
    on_grid = (kind == "grid") & priced
    np.testing.assert_allclose(
        odds[on_grid], rows["displayed"].to_numpy()[on_grid], rtol=0, atol=1e-9
    )  # the displayed price itself, so never above it (v1's payout / q is above it here)
    assert np.isnan(odds[~priced]).all()
    assert not fallback[kind != "off_grid"].any()

    off = kind == "off_grid"
    assert fallback[off].all()  # every priced runner of a race with no grid solution, counted
    ceiling, got = payout / share[off], odds[off]
    assert np.all(np.abs(got / GRID - np.round(got / GRID)) < 1e-6), got  # on the 0.1 grid
    assert np.all(got <= ceiling + 1e-9), (got, ceiling)  # never above payout / q
    assert np.all(got > ceiling - GRID - 1e-9), (got, ceiling)  # the highest grid price below


# Boards whose prices in tenths all share a common factor g, so every multiple of the favourite's
# price / g puts the board on the grid. Breakage holds on each, and its payout x sum(1/O) is near 1
# at either payout rate while the next fits are a factor (g - 1) / g or (g + 1) / g away. The
# smallest fit from 1.0 halves C-EVEN and C-EVEN-LONG, gives 2/3 of C-THIRDS (1.0, which does not
# divide 1.5) and 2/5 of C-HALVES; on C-EVEN-SHORT (1.6 = 2 x 0.8) it is the board itself.
COMMON_FACTOR_BOARDS = {  # race -> (g, the displayed board)
    "C-EVEN": (2, [2.0, 3.6, 5.8, 7.4, 11.2, 16.8, 25.4, 48.6, 92.2]),
    "C-EVEN-LONG": (2, [2.6, 3.8, 4.6, 7.2, 10.4, 14.6, 19.4, 27.6, 41.2, 66.4, 103.8, 251.6]),
    "C-THIRDS": (3, [1.5, 4.2, 6.6, 9.9, 15.3, 24.6, 39.9, 87.3]),
    "C-HALVES": (5, [2.5, 3.0, 4.0, 7.0, 11.5, 19.5, 38.5]),
    "C-EVEN-SHORT": (2, [1.6, 4.2, 6.2, 8.6, 13.4, 21.8, 38.6, 77.4]),
}


def _common_factor_rows() -> pd.DataFrame:
    """One row per runner of COMMON_FACTOR_BOARDS' races, shares over the whole board, in a
    shuffled order: `share` the runner's Win share, `displayed` its displayed price."""
    rows: list[dict] = []
    first_fit_wrong = set()
    for race, (factor, board) in COMMON_FACTOR_BOARDS.items():
        tenths = np.rint(np.asarray(board) * 10).astype(np.int64)
        assert np.gcd.reduce(tenths) == factor, race
        unit = int(tenths[0]) // factor  # each multiple of it is a favourite that fits the grid
        if unit * -(-10 // unit) != tenths[0]:  # the smallest such favourite from 1.0
            first_fit_wrong.add(race)
        assert _breakage_holds(board), race  # a board JRA could display
        inverse = float(np.sum(1.0 / np.asarray(board)))
        assert all(0.94 < p * inverse < 1.06 for p in (PAYOUT, 0.75)), race
        share = _shares(board)
        rows.extend(
            {"race_id": race, "share": s, "displayed": o} for s, o in zip(share, board, strict=True)
        )
    assert first_fit_wrong == set(COMMON_FACTOR_BOARDS) - {"C-EVEN-SHORT"}
    frame = pd.DataFrame(rows)
    order = np.random.default_rng(1294).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


@pytest.mark.parametrize("payout", [PAYOUT, 0.75])
def test_displayed_odds_rebuild_boards_whose_prices_share_a_common_factor(payout):
    rows = _common_factor_rows()
    share = rows["share"].to_numpy(dtype=float)
    race = rows["race_id"].to_numpy()
    odds, fallback = run.displayed_odds(share, race, payout_rate=payout)
    odds, fallback = np.asarray(odds, dtype=float), np.asarray(fallback)
    assert not fallback.any()  # every race fits the grid, so none falls back

    displayed = rows["displayed"].to_numpy(dtype=float)
    scale = {
        r: sorted({round(float(x), 4) for x in odds[race == r] / displayed[race == r]})
        for r in COMMON_FACTOR_BOARDS
    }
    np.testing.assert_allclose(
        odds, displayed, rtol=0, atol=1e-9, err_msg=f"odds / displayed by race: {scale}"
    )  # the displayed board, not a fit the common factor divides


# The store path: four races either side of 2020-09-26 and their boards (displayed prices) at d,
# T-5, T-2 and T-3. Before 2020-09-26 the board at d is JRA-VAN's last pre-close board, carried
# as win_ln_share_t2, and the T-5 to d phase is `source_not_yet_existing`.
STORE_RACES = (
    (
        "E19",
        date(2019, 6, 1),
        {
            "d": [1.8, 3.1, 4.9, 8.1, 13.6, 29.4, 123.4],
            "t5": [1.9, 2.9, 5.2, 7.8, 14.3, 27.7, 131.6],
            "t3": [1.7, 3.2, 5.0, 8.4, 13.1, 30.5, 117.9],
        },
    ),
    (
        "E20",
        date(2020, 9, 19),
        {
            "d": [2.3, 2.5, 4.1, 8.7, 15.8, 35.2, 211.5],
            "t5": [2.2, 2.7, 3.9, 9.1, 16.4, 33.7, 198.3],
            "t3": [2.4, 2.4, 4.3, 8.3, 15.1, 38.3, 224.7],
        },
    ),
    (
        "L20",
        date(2020, 9, 26),
        {
            "d": [1.3, 5.7, 6.9, 11.8, 17.2, 41.6, 345.6],
            "t5": [1.3, 5.3, 7.4, 11.2, 18.3, 38.9, 302.1],
            "t2": [1.2, 6.6, 7.1, 13.8, 17.5, 48.3, 377.7],
            "t3": [1.3, 5.9, 6.6, 12.3, 16.9, 43.2, 356.9],
        },
    ),
    (
        "L21",
        date(2021, 2, 13),
        {
            "d": [2.7, 2.9, 3.3, 5.6, 18.4, 47.1, 98.6],
            "t5": [2.6, 3.1, 3.2, 5.9, 17.3, 50.8, 92.7],
            "t2": [2.9, 2.7, 3.4, 5.3, 19.9, 44.4, 104.2],
            "t3": [2.8, 2.8, 3.3, 5.5, 18.8, 46.5, 101.3],
        },
    ),
)
LATE_START = date(2020, 9, 26)
LAST_YEAR = 2021  # the spec's last quarter is 2021Q1
FILLER = {  # one race in every other year the study reads: the store has races every year
    "d": [1.1, 4.6, 9.3, 17.8, 26.5],
    "t5": [1.2, 4.3, 9.9, 16.4, 28.7],
    "t3": [1.1, 4.9, 8.8, 18.6, 25.2],
}
STORE_TYPES = {
    "race_id": pa.string(),
    "horse_id": pa.string(),
    "venue": pa.string(),
    "win_phase_t5_d__reason": pa.string(),
    "race_date": pa.date32(),
    "finish_pos": pa.int64(),
    "is_scratched": pa.bool_(),
}
BET_COLUMNS = [
    *KEY_COLUMNS,
    "race_date",
    "win_ln_share_t5",
    "win_phase_t5_d",
    "win_phase_t5_d__reason",
    "win_ln_share_t2",
    "win_late_share",
    "win_ln_share_t20",
    "win_ln_share_open",
    "win_velocity_5m",
]
T3_COLUMNS = [*KEY_COLUMNS, "race_date", "win_ln_share_t3", "win_velocity_5m"]
RUN_COLUMNS = [*KEY_COLUMNS, "race_date", "venue", "finish_pos", "is_scratched"]
PRICE_COLUMNS = [*KEY_COLUMNS, "y_final_win_odds", "y_win_dividend"]


def _store_rows() -> pd.DataFrame:
    """One row per card runner with the store's market columns at BET and T-3, the frame's runs
    and prices, and the displayed price at d of each decision (`bet_odds`, `t3_odds`). L21 also
    has a card runner on no board (scratched)."""
    named = {day.year for _, day, _ in STORE_RACES}
    filler = [
        (f"F{year}", date(year, 6, 1), FILLER)
        for year in range(run.FIRST_YEAR, LAST_YEAR + 1)
        if year not in named
    ]
    rows = []
    for race, day, boards in [*filler, *STORE_RACES]:
        late = day >= LATE_START
        boards = boards if late else boards | {"t2": boards["d"]}
        for board in boards.values():
            assert _breakage_holds(board)
        ln = {cp: np.log(_shares(board)) for cp, board in boards.items()}
        for i, displayed in enumerate(boards["d"]):
            rows.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-{i + 1:02d}",
                    "race_date": day,
                    "win_ln_share_t5": ln["t5"][i],
                    "win_phase_t5_d": ln["d"][i] - ln["t5"][i] if late else NAN,
                    "win_phase_t5_d__reason": (
                        None if late else Reason.SOURCE_NOT_YET_EXISTING.value
                    ),
                    "win_ln_share_t2": ln["t2"][i],
                    "win_ln_share_t3": ln["t3"][i],
                    "finish_pos": i + 1,
                    "is_scratched": False,
                    "y_final_win_odds": displayed,
                    "y_win_dividend": 100.0 * displayed if i == 0 else NAN,
                    "bet_odds": displayed,
                    "t3_odds": boards["t3"][i],
                }
            )
    rows.append(
        {
            "race_id": "L21",
            "horse_id": "L21-08",
            "race_date": date(2021, 2, 13),
            "win_ln_share_t5": NAN,
            "win_phase_t5_d": NAN,
            "win_phase_t5_d__reason": Reason.NOT_PUBLISHED.value,
            "win_ln_share_t2": NAN,
            "win_ln_share_t3": NAN,
            "finish_pos": None,
            "is_scratched": True,
            "y_final_win_odds": NAN,
            "y_win_dividend": NAN,
            "bet_odds": NAN,
            "t3_odds": NAN,
        }
    )
    frame = pd.DataFrame(rows)
    frame["venue"] = "05"
    for column in ("win_late_share", "win_ln_share_t20", "win_ln_share_open"):
        frame[column] = NAN  # the late-share cross-check finds nothing to check
    frame["win_velocity_5m"] = 0.1 * np.arange(len(frame))
    return frame


def _write(part: pd.DataFrame, columns: list[str], out) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        c: pa.array(part[c].tolist(), STORE_TYPES.get(c, pa.float64()), from_pandas=True)
        for c in columns
    }
    pq.write_table(pa.table(arrays), out)


def _write_store(rows: pd.DataFrame) -> None:
    """Every year from the study's first to LAST_YEAR: the market file at BET and at T-3, the
    frame's runs and its y_price labels."""
    years = np.array([d.year for d in rows["race_date"]])
    for year in range(run.FIRST_YEAR, LAST_YEAR + 1):
        part = rows[years == year]
        _write(part, BET_COLUMNS, store_dir() / "market" / "BET" / f"{year}.parquet")
        _write(part, T3_COLUMNS, store_dir() / "market" / "T-3" / f"{year}.parquet")
        _write(part, RUN_COLUMNS, frame_dir() / "long" / "runs" / f"{year}.parquet")
        _write(part, PRICE_COLUMNS, frame_dir() / "runners" / "y_price" / f"{year}.parquet")


def _store_spec() -> dict:
    return wr.build_spec(
        families={"market": ["win_velocity_5m"]},
        fills={"BET": {"market": "fold_mean"}, "T-3": {"market": "fold_mean"}},
        late=["win_velocity_5m"],
        decisions=["BET", "T-3"],
        quarters=["2021Q1"],
        ridge_grid=[1.0],
        late_grid=[1.0],
        inner_splits=2,
        embargo_days=7,
        bootstrap=BOOT,
        odds_edges=[3.0, 10.0, 30.0],
        null_seeds=[11],
        payout_rate=PAYOUT,
    )


@pytest.mark.parametrize(("decision", "expected"), [("BET", "bet_odds"), ("T-3", "t3_odds")])
def test_the_store_read_prices_each_runner_at_the_board_displayed_at_d(decision, expected):
    rows = _store_rows()
    _write_store(rows)
    frame = run.load_frames(_store_spec())[decision]
    got = frame[[*KEY_COLUMNS, "odds_d"]].merge(
        rows[[*KEY_COLUMNS, "race_date", expected]],
        on=KEY_COLUMNS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    assert (got["_merge"] == "both").all()  # every card runner, priced at d or not
    late = np.array([d >= LATE_START for d in got["race_date"]])
    for name, part in (("before 2020-09-26", ~late), ("from 2020-09-26", late)):
        np.testing.assert_allclose(
            got["odds_d"].to_numpy(dtype=float)[part],
            got[expected].to_numpy(dtype=float)[part],
            rtol=0,
            atol=1e-9,
            err_msg=f"{decision}, {name}",
        )


def test_the_displayed_price_rule_is_a_new_family_so_a_rerun_leaves_v1_as_it_was(tmp_path):
    spec = run.study_spec()
    assert spec["family_id"] == wr.FAMILY_ID != V1_FAMILY
    assert spec["data"]["odds_d"] != V1_ODDS_RULE  # the frozen data rule is the rebuilt price
    registry = _registry(tmp_path)
    v1_hash = registry.freeze_family(V1_FAMILY, {"family_id": V1_FAMILY, "stands_in": "v1"})

    def broken(handed):
        raise RuntimeError("synthetic store missing")

    with pytest.raises(RuntimeError, match="synthetic store missing"):
        run.run_study(out_dir=tmp_path / "reports", registry=registry, load=broken)
    assert registry.frozen_spec(wr.FAMILY_ID) == spec
    assert registry.frozen_spec_hash(wr.FAMILY_ID) != V1_SPEC_SHA256
    assert registry.frozen_spec_hash(V1_FAMILY) == v1_hash
    assert registry.records(V1_FAMILY) == []
    failed = registry.records(wr.FAMILY_ID)
    assert len(failed) == spec["variants"] and all(r.status == "failed" for r in failed)
