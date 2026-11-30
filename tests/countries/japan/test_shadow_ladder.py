"""The odds ladder of the shadow feed (tickets #499, #627, #819): observed and projected odds at
T-20, T-11, T-6, T-final_min and the final, per (race, pool, combination).

Contract pinned here (`horsetrack.countries.japan.board.shadow_feed.build_shadow`, unchanged
signature):
- Every entry of the shadow feed's `pools` (each WIN runner, PLACE runner and Wide pair on the
  board, beside its value fields and flags) carries `ladder`: an object with the checkpoints 20,
  11, 6, final_min and 0 (the final) as keys (text "20", "11", "6", "2", "0" once the feed is
  JSON, final_min being decision.yaml's `primary_min`, 2 as shipped, read from the config on each
  build; ticket #819, the owner's decision 3a: T-11 and T-6 as in the JRA-VAN history), each
  either {"odds": x, "observed": true}, {"odds": x, "observed": false} or null. The old keys
  "10" and "5" are gone.
- The page clock of a row is its `source_update_utc`, else its `snapshot_utc` (no key, or null).
- A checkpoint k > 0 already passed (now at or after post - k) is observed: the low figure of the
  latest row of the combination, among the rows available (fetched) by now, whose page clock is at
  or before post - k (the plain feed's reference rule, `board/feed.py`); null when that row is
  unpriced or there is none. A row captured before post - k whose page clock is after it is not
  that row; one captured after post - k whose page clock is before it is.
- The final (0) is observed only once the final board exists (a final capture, `final_board`), with
  that board's low figure; until then it is projected.
- A checkpoint still ahead is projected from the board read at now (O_now, the current low figure)
  with the nowcast the shadow values use (`models.nowcast`, a fitted `NowcastV0`, read, not
  refitted): ln O_k = ln O_now + mu(tau_now, b) - mu(k, b), b = band_of(O_now, nowcast.bands) for
  both terms, mu(pool, tau, b) the fitted cell's mean on the nowcast's grid (60, 30, 16, 5, 2, 1),
  linear in tau between neighbouring grid taus (T-20, T-11, T-6, a tau_now off the grid), the
  T-60 cell beyond T-60, and mu(0) = 0. The projected odds are exp of that (the median), floored
  at 1.0.
- tau is the board's real age (#819): the minutes from the page clock of the row the price comes
  from to the post (0 after the post), not from its capture stamp, its fetch, now, or the race's
  newest capture of another pool. The row O_now comes from is the latest by availability
  (`fetched_utc`, else `snapshot_utc`) among the rows available by now, as before; only its age is
  read from its page clock.
- mu(tau) reads only the cells it needs: the exact grid cell, or the two grid cells bracketing tau
  (only the upper one below the smallest grid tau). A fitted nowcast missing an unrelated (pool,
  tau) (`NowcastV0.cell` raises KeyError for it) still projects; a checkpoint whose projection
  needs the missing cell (for tau or for k) is null.
- Without models every projected checkpoint is null (observed ones stay); a pool the nowcast has
  no cells for gets null ahead while its observed checkpoints stay.
- The ladder is display only: the values, flags and shadow log are unchanged (their own tests).
- Ticket #627 on #819's rungs: an observed point (k > 0, and the final) also carries `projected`:
  the odds the previous rung projected for it, or null. The previous rung of T-11 is T-20, of T-6
  T-11, of T-final_min T-6 and of the final T-final_min; T-20's is the board at post - 30. The
  projection is the one of the ahead checkpoints applied to the row of the combination at the
  previous rung's cutoff (post - 30, 20, 11, 6, final_min; the observed-checkpoint rule above, by
  page clock, among the rows available by now): project(row's odds, tau = minutes from that row's
  page clock to the post, k). It is null when there is no such row, it is unpriced, there are no
  models or the nowcast cannot project it. A point still ahead keeps exactly {"odds", "observed"}.
  The figure comes from the log alone, so a rebuild (a restart, a fresh cache) gives the same ones.

The nowcasts are built here from known cells (no fit file), and every expected odds figure is
derived here from the logged rows and those cells, tau from each row's own page clock. Most races
here capture every pool at now with the page clock 10 s before the stamp (`shadow_fakes`); the
page-clock tests set it apart from the stamp and the fetch. All rows are synthetic and written
under tmp_path; nothing waits on a real clock.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import json
import math
from bisect import bisect_right
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from horsetrack.core import paths
from horsetrack.countries.japan import odds_log
from horsetrack.countries.japan.board.flags import FlagRules
from horsetrack.countries.japan.board.shadow_feed import build_shadow
from horsetrack.countries.japan.board.snapshot import load_decision_grid
from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels

# isort: split
from decision_fakes import shipped_primary_min, use_primary_min
from shadow_fakes import (
    PLACE,
    WIDE,
    WIN,
    FakeOrdering,
    FakeWin,
    Race,
    SyntheticDay,
    capture_rows,
    instant,
    log_path,
)

UTC = timezone.utc
DAY = date(2026, 11, 21)
T0 = datetime(2026, 11, 21, 2, 0, tzinfo=UTC)  # now in every test: 11:00 in Tokyo
RULES = FlagRules(floor_max_odds=1.3, tail_min_odds=50.0, tail_rank=6, stale_s=40.0)
N_DRAWS = 16
BANDS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
GRID = load_decision_grid()
POOLS = (WIN, PLACE, WIDE)
FINAL_MIN = shipped_primary_min()  # decision.yaml's primary_min: 2 as shipped
FINAL_TEXT = "最終オッズ"
TOL = 0.0051  # a projected figure may be rounded to two decimals


def checkpoints_of(final_min: int = FINAL_MIN) -> tuple[int, ...]:
    """The ladder's rungs (#819): T-20, T-11, T-6, T-final_min and the final (0)."""
    return (20, 11, 6, final_min, 0)


def previous_of(final_min: int = FINAL_MIN) -> dict[int, int]:
    """The rung whose projection an observed k shows (#627 on #819's rungs); T-20's is post - 30."""
    return {20: 30, 11: 20, 6: 11, final_min: 6, 0: final_min}


def keys_of(final_min: int = FINAL_MIN) -> set[str]:
    return {str(k) for k in checkpoints_of(final_min)}


CHECKPOINTS = checkpoints_of()

EIGHT = (1.25, 2.9, 4.6, 7.3, 11.8, 26.0, 64.0, 152.0)
EIGHT2 = (1.7, 3.6, 5.4, 9.2, 16.5, 33.0, 72.0, 118.0)
SIX = (1.8, 3.4, 6.2, 12.5, 38.0, 85.0)
FACTORS = (1.0, 1.06, 0.97, 1.11, 1.03, 0.92, 1.08)  # capture i of a race moves by FACTORS[i]
PAGE_LAG = 10 / 60  # shadow_fakes' page clock is 10 s before the stamp: a tenth-of-a-minute shift


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch) -> Path:
    d = (tmp_path / "data").resolve()
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# ---------------------------------------------------------------- known nowcasts

MuFn = Callable[[str, int, int], float]

BAND_A = {0: -0.9, 1: -0.4, 2: 0.25, 3: 0.5, 4: 0.8, 5: 1.1, 6: 1.3}
POOL_A = {WIN: 1.0, PLACE: 0.6, WIDE: 0.8}
BAND_B = {0: 0.9, 1: 0.9, 2: -0.2, 3: -0.6, 4: 0.4, 5: -1.0, 6: 0.7}
POOL_B = {WIN: -0.7, PLACE: 1.2, WIDE: 0.5}


def mu_a(pool: str, tau: int, band: int) -> float:
    return POOL_A[pool] * BAND_A[band] * math.sqrt(tau) / 8.0


def mu_b(pool: str, tau: int, band: int) -> float:
    return POOL_B[pool] * BAND_B[band] * math.log1p(tau) / 4.0


def nowcast_of(mu: MuFn, pools=POOLS, fit_id: str = "test-fit", missing=()) -> NowcastV0:
    """A fitted v0 nowcast with the cell means mu(pool, tau, band) on every grid tau and band, but
    none (no cell, no sigma0: `cell` raises KeyError) for each (pool, tau) in `missing`."""
    sigma0 = {(p, t): 0.12 for p in pools for t in GRID.minutes if (p, t) not in missing}
    cells = {
        (p, t, b): DriftCell(p, t, b, 40, float(mu(p, t, b)), 0.1)
        for p in pools
        for t in GRID.minutes
        if (p, t) not in missing
        for b in range(len(BANDS) + 1)
    }
    return NowcastV0(BANDS, GRID, 50.0, ("2026-11-14",), sigma0, cells, fit_id)


def models_of(nowcast: NowcastV0) -> ShadowModels:
    ids = {"win": "win-a1", "ordering": "ord-b2", "nowcast": nowcast.fit_id}
    return ShadowModels(win=FakeWin(), ordering=FakeOrdering(), nowcast=nowcast, ids=ids)


# ---------------------------------------------------------------- independent references


def ref_band(odds: float) -> int:
    return bisect_right(list(BANDS), float(odds))


def ref_mu(mu: MuFn, pool: str, tau: float, band: int, missing=()) -> float:
    """The cell mean at any tau: linear between grid taus, the T-60 cell beyond, 0 at the post.
    Reads only the exact cell or the two bracketing it; KeyError when one of those is missing."""
    if tau <= 0:
        return 0.0
    grid = sorted(GRID.minutes)

    def at(t: int) -> float:
        if (pool, t) in missing:
            raise KeyError((pool, t))
        return mu(pool, t, band)

    if tau >= grid[-1]:
        return at(grid[-1])
    if tau in grid:
        return at(int(tau))
    lo = max([0, *(t for t in grid if t < tau)])
    hi = min(t for t in grid if t > tau)
    m0, m1 = (0.0 if lo == 0 else at(lo)), at(hi)
    return m0 + (tau - lo) / (hi - lo) * (m1 - m0)


def ref_projected(
    mu: MuFn, pool: str, odds_now: float, tau_now: float, k: int, missing=()
) -> float | None:
    """The projected median odds at post - k, or None when a cell it needs is missing."""
    b = ref_band(odds_now)
    try:
        shift = ref_mu(mu, pool, tau_now, b, missing) - ref_mu(mu, pool, k, b, missing)
    except KeyError:
        return None
    return max(1.0, odds_now * math.exp(shift))


def _key(row: dict) -> tuple[str, str]:
    return row["pool"], row["combination"]


def core(point: dict | None) -> dict | None:
    """The odds and observed flag of a ladder point, without its #627 `projected`."""
    return None if point is None else {"odds": point["odds"], "observed": point["observed"]}


def ref_available(row: dict) -> datetime:
    """When a row could first be known: its fetch time, else its capture time."""
    return instant(row.get("fetched_utc") or row["snapshot_utc"])


def page_clock(row: dict) -> datetime:
    """The page's own clock: source_update_utc, else the capture stamp (no key, or null)."""
    return instant(row.get("source_update_utc") or row["snapshot_utc"])


def age(row: dict, post: datetime) -> float:
    """tau of a row: the minutes from its page clock to the post, 0 after the post."""
    return max(0.0, (post - page_clock(row)) / timedelta(minutes=1))


def _priced(row: dict) -> bool:
    return row.get("odds") is not None and row.get("status_raw") != "SCR"


def ref_ladders(
    rows: list[dict],
    race: Race,
    now: datetime,
    mu: MuFn | None,
    *,
    no_cells=(),
    missing=(),
    final_min: int = FINAL_MIN,
) -> dict[tuple[str, str], dict[str, dict | None]]:
    """{(pool, combination): {"20": entry or None, ...}} from the logged rows of `race` available
    (fetched) by now; every observed checkpoint the latest row whose page clock is at or before
    post - k, every tau from a row's page clock (#819)."""
    previous = previous_of(final_min)
    mine = [r for r in rows if r["race_id"] == race.race_id and r["pool"] in POOLS]
    mine = sorted(mine, key=lambda r: instant(r["snapshot_utc"]))  # stable: log order
    final_snaps = {
        instant(r["snapshot_utc"])
        for r in mine
        if r.get("source_update_utc") is None and FINAL_TEXT in (r.get("status_raw") or "")
    }
    out: dict[tuple[str, str], dict[str, dict | None]] = {}

    def at_rung(history: list[dict], k: int) -> dict | None:
        cutoff = race.post - timedelta(minutes=k)
        before = [r for r in history if page_clock(r) <= cutoff]
        return before[-1] if before else None

    def earlier(history: list[dict], pool: str, k: int) -> float | None:
        """What the previous rung projected for the observed checkpoint k (#627)."""
        row = at_rung(history, previous[k])
        if row is None or mu is None or pool in no_cells or not _priced(row):
            return None
        return ref_projected(mu, pool, row["odds"], age(row, race.post), k, missing)

    for key in sorted({_key(r) for r in mine if ref_available(r) <= now}):
        history = [r for r in mine if _key(r) == key and ref_available(r) <= now]
        pool = key[0]
        current = max(enumerate(history), key=lambda ir: (ref_available(ir[1]), ir[0]))[1]
        tau_now = age(current, race.post)
        ladder: dict[str, dict | None] = {}
        for k in checkpoints_of(final_min):
            if k == 0:
                finals = [r for r in history if instant(r["snapshot_utc"]) in final_snaps]
                if finals:
                    ladder["0"] = {
                        "odds": finals[0]["odds"],
                        "observed": True,
                        "projected": earlier(history, pool, 0),
                    }
                    continue
            elif now >= race.post - timedelta(minutes=k):
                ref = at_rung(history, k)
                ok = ref is not None and _priced(ref)
                ladder[str(k)] = (
                    {"odds": ref["odds"], "observed": True, "projected": earlier(history, pool, k)}
                    if ok
                    else None
                )
                continue
            odds = None
            if mu is not None and pool not in no_cells and _priced(current):
                odds = ref_projected(mu, pool, current["odds"], tau_now, k, missing)
            ladder[str(k)] = None if odds is None else {"odds": odds, "observed": False}
        out[key] = ladder
    return out


# ---------------------------------------------------------------- the synthetic day


def race(venue: str, no: int, minutes: float, base) -> Race:
    return Race(DAY, venue, no, T0 + timedelta(minutes=minutes), base)


def before_post(r: Race, minutes: float) -> datetime:
    """post - minutes, to the second."""
    return r.post - timedelta(seconds=round(minutes * 60))


def capture_at(
    day: SyntheticDay,
    r: Race,
    snap: datetime,
    factor: float,
    *,
    clock: datetime | None | str = "lag",
    fetched: datetime | None = None,
    pools=POOLS,
    drop=(),
    unpriced=(),
) -> None:
    """A capture of `r` stamped `snap` and fetched at `fetched` (the stamp when None), its page
    clock `clock` ("lag": shadow_fakes' 10 s before the stamp; None: the key null; "absent": no
    key), only the rows of `pools`, without the WIN runners in `drop` and with the WIN runners in
    `unpriced` scratched (no odds)."""
    rows = []
    for row in capture_rows(r, snap, factor):
        if row["pool"] not in pools:
            continue
        if row["pool"] == WIN and int(row["combination"]) in drop:
            continue
        if row["pool"] == WIN and int(row["combination"]) in unpriced:
            row["odds"], row["status_raw"] = None, "SCR"
        row["fetched_utc"] = (fetched or snap).astimezone(UTC).isoformat()
        if clock == "absent":
            del row["source_update_utc"]
        elif clock is None:
            row["source_update_utc"] = None
        elif clock != "lag":
            row["source_update_utc"] = clock.astimezone(UTC).isoformat()
        rows.append(row)
    odds_log.append_capture(log_path(DAY, r.venue), rows)
    day.rows.extend(rows)


def capture_final(day: SyntheticDay, r: Race, at: datetime, factor: float) -> None:
    """A capture of the final board: every row final (no source update, the final text)."""
    rows = capture_rows(r, at, factor)
    for row in rows:
        row["status_raw"] = FINAL_TEXT
        row["source_update_utc"] = None
    odds_log.append_capture(log_path(DAY, r.venue), rows)
    day.rows.extend(rows)


EXACT_11 = 11 - PAGE_LAG  # a capture stamped 10 s after post - 11: its page clock is post - 11
EXACT_6 = 6 - PAGE_LAG

# (venue, no, minutes to post at now, base, captures as minutes before post; the last is at now)
CASES = [
    ("TOK", 1, 75.0, EIGHT, (90, 75)),  # beyond T-60: every checkpoint ahead, the T-60 cell
    ("TOK", 2, 45.0, SIX, (50, 45)),  # between T-60 and T-30
    ("TOK", 3, 25.0, EIGHT2, (40, 25)),  # T-20 ahead too: interpolated between 30 and 16
    ("TOK", 4, 12.5, EIGHT, (25, 19, 12.5)),  # before T-11: T-20 observed, the rest projected
    # page clocks exactly at T-11 and T-6, stamped after them: observed from those captures
    ("TOK", 5, 3.5, SIX, (25, 19, 12.5, EXACT_11, 8, EXACT_6, 3.5)),
    ("KYO", 1, 12.5, SIX, (15, 12.5)),  # T-20 passed with no capture before it: null
    ("KYO", 2, 1.5, EIGHT2, (20, 9, 4, 1.5)),  # T-2 observed; the final from tau 1.5 + 10 s
    ("KYO", 3, 8.0, EIGHT, (31, 8.0)),  # T-20 and T-11 from the same capture
    ("KYO", 4, 4.0, EIGHT2, (30, 10.9, 6.05, 4.0)),  # stamped after T-11 / T-6, pages not
]


def synthetic_day() -> tuple[SyntheticDay, list[Race]]:
    races = [race(v, no, minutes, base) for v, no, minutes, base, _ in CASES]
    gone = race("HAN", 1, -3.0, EIGHT2)  # post 3 min ago, its final board captured
    day = SyntheticDay(DAY, [*races, gone])
    for r, (*_, offsets) in zip(races, CASES, strict=True):
        for i, off in enumerate(offsets):
            capture_at(day, r, before_post(r, off), FACTORS[i])
    for i, off in enumerate((25, 10, 4, 1)):
        capture_at(day, gone, before_post(gone, off), FACTORS[i])
    capture_final(day, gone, gone.post + timedelta(minutes=1), 0.94)
    return day, [*races, gone]


def build(now: datetime, models, **options) -> dict:
    settings = dict(now=lambda: now, models=models, flag_rules=RULES, n_draws=N_DRAWS, seed=3)
    settings.update(options)
    return json.loads(json.dumps(build_shadow(DAY, **settings)))  # the feed is JSON-ready


def by_id(feed: dict) -> dict[str, dict]:
    return {r["race_id"]: r for r in feed["races"]}


def assert_ladders(
    got_race: dict, want: dict, where: str, final_min: int = FINAL_MIN
) -> dict[str, int]:
    """Every entry's ladder against the reference; counts of observed, projected, null, floored."""
    counts = {"observed": 0, "projected": 0, "null": 0, "floored": 0, "earlier": 0}
    pools = got_race["pools"]
    for (pool, combination), ladder in want.items():
        entry = pools[pool][combination]
        assert "ladder" in entry, (where, pool, combination, sorted(entry))
        shown = entry["ladder"]
        assert isinstance(shown, dict), (where, pool, combination, shown)
        assert set(shown) == keys_of(final_min), (where, pool, combination, shown)
        for k, expected in ladder.items():
            got = shown[k]
            at = (where, pool, combination, k, got, expected)
            if expected is None:
                assert got is None, at
                counts["null"] += 1
                continue
            assert isinstance(got, dict) and got.get("observed") is expected["observed"], at
            if expected["observed"]:
                assert got["odds"] == expected["odds"], at
                assert set(got) == {"odds", "observed", "projected"}, at  # #627
                if expected["projected"] is None:
                    assert got["projected"] is None, at
                else:
                    assert got["projected"] == pytest.approx(expected["projected"], abs=TOL), at
                    assert got["projected"] >= 1.0, at
                    counts["earlier"] += 1
                counts["observed"] += 1
            else:
                assert set(got) == {"odds", "observed"}, at  # a point ahead keeps its shape
                assert got["odds"] == pytest.approx(expected["odds"], abs=TOL), at
                assert got["odds"] >= 1.0, at
                counts["projected"] += 1
                counts["floored"] += expected["odds"] == 1.0
    return counts


# ---------------------------------------------------------------- every race


@pytest.mark.parametrize("mu", [mu_a, mu_b], ids=["drift-a", "drift-b"])
def test_every_entry_has_its_ladder(mu):
    # the cases are written for the shipped D2 grid (T-20 between 16 and 30, T-11 and T-6 between
    # 5 and 16)
    assert GRID.minutes == (60, 30, 16, 5, 2, 1)
    day, races = synthetic_day()
    feed = build(T0, models_of(nowcast_of(mu)))

    got = by_id(feed)
    assert set(got) == {r.race_id for r in races}
    totals = {"observed": 0, "projected": 0, "null": 0, "floored": 0, "earlier": 0}
    for r in races:
        want = ref_ladders(day.rows, r, T0, mu)
        assert {(p, c) for p in POOLS for c in got[r.race_id]["pools"][p]} == set(want), r.race_id
        for name, n in assert_ladders(got[r.race_id], want, r.race_id).items():
            totals[name] += n
    # the fixture exercises every kind of cell
    assert totals["observed"] > 50 and totals["projected"] > 100 and totals["null"] > 0, totals
    assert totals["floored"] > 0, totals
    # #627: many observed points carry the previous rung's projection, and some have none
    assert totals["earlier"] > 40 and totals["earlier"] < totals["observed"], totals


@pytest.mark.parametrize("final_min", [None, 5, 1], ids=["shipped", "primary-5", "primary-1"])
def test_ladder_rungs_are_20_11_6_final_and_0(request, tmp_path, final_min):
    """The ladder's keys are 20, 11, 6, final_min and 0 (#819): T-10 and T-5 are gone, and the
    final rung is decision.yaml's primary_min (2 as shipped; 5 or 1 when the config says so), its
    observed and projected points at post - final_min and the final's projection made from it."""
    assert FINAL_MIN == 2 == GRID.primary, (FINAL_MIN, GRID)  # the shipped decision.yaml
    if final_min is not None:
        use_primary_min(request, tmp_path, final_min)
    fm = FINAL_MIN if final_min is None else final_min
    day, races = synthetic_day()
    got = by_id(build(T0, models_of(nowcast_of(mu_a))))
    kinds = {"observed": 0, "projected": 0}
    for r in races:
        want = ref_ladders(day.rows, r, T0, mu_a, final_min=fm)
        assert_ladders(got[r.race_id], want, f"{r.race_id} final_min {fm}", final_min=fm)
        for pool in POOLS:
            for entry in got[r.race_id]["pools"][pool].values():
                assert set(entry["ladder"]) == {"20", "11", "6", str(fm), "0"}, entry["ladder"]
                assert not {"10", "5"} - {str(fm)} & set(entry["ladder"]), entry["ladder"]
                point = entry["ladder"][str(fm)]
                if point is not None:
                    kinds["observed" if point["observed"] else "projected"] += 1
    # the final rung is both observed (races past post - final_min) and projected somewhere
    assert kinds["observed"] >= 20 and kinds["projected"] >= 50, kinds
    if fm != FINAL_MIN:  # the shipped rung would show other figures
        shipped = {
            r.race_id: ref_ladders(day.rows, r, T0, mu_a, final_min=FINAL_MIN) for r in races
        }
        apart = sum(
            1
            for r in races
            for key, ladder in ref_ladders(day.rows, r, T0, mu_a, final_min=fm).items()
            if ladder[str(fm)] is not None
            and shipped[r.race_id][key][str(FINAL_MIN)] is not None
            and abs(ladder[str(fm)]["odds"] - shipped[r.race_id][key][str(FINAL_MIN)]["odds"])
            > 3 * TOL
        )
        assert apart >= 20, apart


def test_observed_and_projected_follow_the_board_read():
    """The definition-of-done day: one race read before T-11, then after T-6's capture. Its
    captures at post - 11 and post - 6 are stamped 10 s after those cutoffs, their page clocks
    exactly at them: T-11 and T-6 are observed from them (not from the captures before)."""
    r = race("NAK", 4, 12.5, EIGHT)
    day = SyntheticDay(DAY, [r])
    offsets = (25, 19, 12.5, EXACT_11, 7, EXACT_6, 3.5)
    for i, off in enumerate(offsets):
        capture_at(day, r, before_post(r, off), FACTORS[i])
    models = models_of(nowcast_of(mu_a))
    cache: dict = {}
    early = T0  # post - 12.5
    late = r.post - timedelta(minutes=3.5)  # the last capture, after T-6's

    for now, passed in ((early, {"20"}), (late, {"20", "11", "6"})):
        feed = build(now, models, cache=cache)
        (got,) = feed["races"]
        want = ref_ladders(day.rows, r, now, mu_a)
        assert_ladders(got, want, f"{r.race_id} at {now.isoformat()}")
        for pool in POOLS:
            for combination, entry in got["pools"][pool].items():
                ladder = entry["ladder"]
                for k in ("20", "11", "6", "2", "0"):
                    assert ladder[k] is not None, (now, pool, combination, k)
                    assert ladder[k]["observed"] is (k in passed), (now, pool, combination, k)
        again = build(now, models, cache=cache)  # a cached rebuild shows the same ladders
        assert again["races"] == feed["races"]
    # WIN runner 1 at T-11 and T-6: the captures whose page clocks sit on the cutoffs
    (got,) = build(late, models, cache=cache)["races"]
    win1 = got["pools"][WIN]["1"]["ladder"]
    assert core(win1["11"]) == {"odds": round(EIGHT[0] * FACTORS[3], 2), "observed": True}
    assert core(win1["6"]) == {"odds": round(EIGHT[0] * FACTORS[5], 2), "observed": True}


# ---------------------------------------------------------------- the formula by hand


HAND_MU = {60: 0.5, 30: 0.40, 16: 0.26, 5: 0.15, 2: 0.08, 1: 0.05}  # WIN, band 1 (2 <= O < 5)


def hand_mu(pool: str, tau: int, band: int) -> float:
    if pool == WIN and band == 1:
        return HAND_MU[tau]
    if band == 0:
        return -0.8  # favourites shorten into the post: the final floors at 1.0
    return -0.3  # any other band: a wrong band shows


def test_the_projection_of_a_known_cell():
    """WIN runner 2 at 4.0 now (band 1), its page one minute older than the stamp; its T-20
    capture is at 5.2 (band 2), runner 1 at 1.6."""
    base = (1.6, 4.0, 7.5, 13.0, 31.0, 64.0, 120.0, 210.0)
    far, mid, near = (race("SAP", no, m, base) for no, m in ((1, 75.0), (2, 12.5), (3, 3.5)))
    day = SyntheticDay(DAY, [far, mid, near])
    capture_at(day, far, T0, 1.0, clock=T0 - timedelta(minutes=1))
    for r in (mid, near):
        early = r.post - timedelta(minutes=25)
        capture_at(day, r, early, 1.3, clock=early)
        capture_at(day, r, T0, 1.0, clock=T0 - timedelta(minutes=1))
    feed = build(T0, models_of(nowcast_of(hand_mu)))
    got = by_id(feed)

    def ladder(r: Race, combination: str) -> dict:
        return got[r.race_id]["pools"][WIN][combination]["ladder"]

    # tau from the page clock: far 76, mid 13.5, near 4.5 (the stamps would say 75, 12.5, 3.5)
    # mu(76) = mu(60) = 0.5, mu(20) = 0.26 + 4/14 * 0.14 = 0.30, mu(11) = 0.15 + 6/11 * 0.11 = 0.21,
    # mu(6) = 0.15 + 1/11 * 0.11 = 0.16, mu(2) = 0.08, mu(0) = 0;
    # mu(13.5) = 0.15 + 8.5/11 * 0.11 = 0.235; mu(4.5) = 0.08 + 2.5/3 * 0.07 = 0.13833
    hand = {
        far: {"20": 4.88561, "11": 5.34571, "6": 5.61979, "2": 6.08785, "0": 6.59489},
        mid: {"11": 4.10126, "6": 4.31154, "2": 4.67063, "0": 5.05964},
        near: {"2": 4.24027, "0": 4.59343},
    }
    # what a tau from the stamp would show instead
    stamped = {mid: {"11": 4.06045, "6": 4.26864, "2": 4.62416, "0": 5.00929},
               near: {"2": 4.14248, "0": 4.48749}}  # fmt: skip
    for r, want in hand.items():
        shown = ladder(r, "2")
        for k, odds in want.items():
            assert shown[k] is not None and shown[k]["observed"] is False, (r.race_id, k, shown)
            assert shown[k]["odds"] == pytest.approx(odds, abs=TOL), (r.race_id, k, shown)
            if r in stamped:
                assert abs(shown[k]["odds"] - stamped[r][k]) > TOL, (r.race_id, k, shown)
    for r in (mid, near):
        assert core(ladder(r, "2")["20"]) == {"odds": 5.2, "observed": True}, r.race_id
    assert core(ladder(near, "2")["11"]) == {"odds": 5.2, "observed": True}
    assert core(ladder(near, "2")["6"]) == {"odds": 5.2, "observed": True}
    # runner 1 (1.6, band 0, mu -0.8 at every tau): flat to T-2, the final floored at 1.0
    for r in (far, mid, near):
        shown = ladder(r, "1")
        assert shown["2"]["odds"] == pytest.approx(1.6, abs=TOL), (r.race_id, shown)
        assert shown["0"] == {"odds": pytest.approx(1.0, abs=1e-9), "observed": False}, shown


# ---------------------------------------------------------------- the final board


def test_the_final_is_observed_once_the_final_board_exists():
    day, races = synthetic_day()
    gone = races[-1]
    feed = build(T0, models_of(nowcast_of(mu_a)))
    got = by_id(feed)[gone.race_id]
    want = ref_ladders(day.rows, gone, T0, mu_a)
    counts = assert_ladders(got, want, gone.race_id)
    assert counts["projected"] == 0 and counts["observed"] == 5 * len(want), counts
    win_final = got["pools"][WIN]["1"]["ladder"]["0"]
    assert core(win_final) == {"odds": round(gone.base[0] * 0.94, 2), "observed": True}
    # before the final capture (just after the post) the final is still projected
    before = by_id(build(gone.post + timedelta(seconds=30), models_of(nowcast_of(mu_a))))
    assert before[gone.race_id]["pools"][WIN]["1"]["ladder"]["0"]["observed"] is False


# ---------------------------------------------------------------- without a projection


def test_without_models_only_observed_checkpoints_show():
    day, races = synthetic_day()
    feed = build(T0, None)
    got = by_id(feed)
    nulls = 0
    for r in races:
        want = ref_ladders(day.rows, r, T0, None)
        counts = assert_ladders(got[r.race_id], want, r.race_id)
        assert counts["projected"] == 0, (r.race_id, counts)
        nulls += counts["null"]
    assert nulls > 100


def test_a_pool_the_nowcast_does_not_fit_shows_dashes_ahead():
    """The nowcast fits WIN and PLACE only: Wide keeps its observed checkpoints, null ahead."""
    day, races = synthetic_day()
    feed = build(T0, models_of(nowcast_of(mu_a, pools=(WIN, PLACE))))
    got = by_id(feed)
    projected = 0
    for r in races:
        want = ref_ladders(day.rows, r, T0, mu_a, no_cells=(WIDE,))
        assert_ladders(got[r.race_id], want, r.race_id)
        for ladder in (e["ladder"] for e in got[r.race_id]["pools"][WIDE].values()):
            assert all(v is None or v["observed"] for v in ladder.values()), (r.race_id, ladder)
        projected += sum(
            v is not None and not v["observed"]
            for e in got[r.race_id]["pools"][WIN].values()
            for v in e["ladder"].values()
        )
    assert projected > 20


# ---------------------------------------------------------------- the anchor of a projection


def test_the_projection_starts_from_the_capture_of_the_row_it_uses():
    """Staggered captures: every pool at post - 25 and post - 12, then Wide alone at post - 9; now
    is post - 7. WIN and PLACE project from their rows' page clock (post - 12 and 10 s), Wide from
    the Wide-only capture's (post - 9 and 10 s); neither from the Wide-only capture for WIN, nor
    from now (tau 7)."""
    r = race("CHU", 6, 7.0, EIGHT)
    day = SyntheticDay(DAY, [r])
    capture_at(day, r, r.post - timedelta(minutes=25), 1.0)
    capture_at(day, r, r.post - timedelta(minutes=12), 1.06)
    capture_at(day, r, r.post - timedelta(minutes=9), 0.97, pools=(WIDE,))

    (got,) = build(T0, models_of(nowcast_of(mu_a)))["races"]
    want = ref_ladders(day.rows, r, T0, mu_a)
    counts = assert_ladders(got, want, r.race_id)
    assert counts["projected"] > 50, counts

    anchors = {WIN: 12.0 + PAGE_LAG, PLACE: 12.0 + PAGE_LAG, WIDE: 9.0 + PAGE_LAG}
    told = {WIN: 0, PLACE: 0, WIDE: 0}  # projections a wrong anchor would miss
    for pool, combination in want:
        current = [
            row for row in day.rows if (row["pool"], row["combination"]) == (pool, combination)
        ][-1]
        assert age(current, r.post) == pytest.approx(anchors[pool], abs=1e-9)
        shown = got["pools"][pool][combination]["ladder"]
        for k in ("6", "2", "0"):
            assert shown[k] is not None and shown[k]["observed"] is False, (pool, combination, k)
            right = ref_projected(mu_a, pool, current["odds"], anchors[pool], int(k))
            assert shown[k]["odds"] == pytest.approx(right, abs=TOL), (pool, combination, k)
            wrong = {ref_projected(mu_a, pool, current["odds"], tau, int(k))
                     for tau in (9.0 + PAGE_LAG, 7.0)}  # fmt: skip
            told[pool] += all(abs(w - right) > 3 * TOL for w in wrong if w is not None)
    assert told[WIN] >= 10 and told[PLACE] >= 5, told  # the fixture tells the anchors apart


def test_tau_is_measured_from_the_page_clock():
    """Captures whose stamp, fetch and page clock all differ; now is T0 for every race. tau is the
    minutes from the page clock of the row the price comes from to the post (#819), the row
    being the latest fetched by now:
    - CHU 7 (post - 7 at now): every pool stamped post - 12, page post - 13, fetched post - 11:
      WIN and PLACE project from tau 13; a Wide-only capture stamped post - 9, page post - 9.5,
      fetched post - 8: Wide from tau 9.5 (not 12, 11, 9 or 8 from stamps and fetches, not 7).
    - CHU 8 (post - 7): stamped post - 17, page post - 15, fetched post - 14.5: tau 15 (below the
      T-16 grid cell, where the stamp's 17 is above it).
    - CHU 9 (post - 4): stamped post - 6.5 with a null page clock, fetched post - 5.5: tau 6.5
      (the stamp, as the page clock's fallback); its T-6 is observed from that row. Its first
      capture has no page-clock key at all: T-11 is observed from it, by its stamp.
    - CHU 10 (post - 7): stamped post - 9, page post - 9.2, fetched post - 6.5, after now: not on
      the board yet, so O_now and tau 25 come from the post - 25 capture; T-11 is observed from it.
    - CHU 11 (post - 4): stamped post - 7 (before T-6), page post - 5.5 (after it), fetched
      post - 5.2: tau 5.5, and T-6 is observed from the post - 25 capture, not from this row.
    - CHU 12 (post - 4): stamped post - 5.8 (after T-6), page post - 6.3 (before it), fetched
      post - 5.6: tau 6.3, and T-6 is observed from this row."""
    lagged = race("CHU", 7, 7.0, EIGHT)
    crossing = race("CHU", 8, 7.0, SIX)
    blank = race("CHU", 9, 4.0, EIGHT2)
    unseen = race("CHU", 10, 7.0, EIGHT)
    late_page = race("CHU", 11, 4.0, SIX)
    early_page = race("CHU", 12, 4.0, EIGHT2)
    day = SyntheticDay(DAY, [lagged, crossing, blank, unseen, late_page, early_page])

    def at(r: Race, minutes: float) -> datetime:
        return before_post(r, minutes)

    for r, first in ((lagged, 25), (crossing, 30), (unseen, 25), (late_page, 25),
                     (early_page, 25)):  # fmt: skip
        capture_at(day, r, at(r, first), 1.0, clock=at(r, first))
    capture_at(day, blank, at(blank, 25), 1.0, clock="absent")
    capture_at(day, lagged, at(lagged, 12), 1.06, clock=at(lagged, 13), fetched=at(lagged, 11))
    capture_at(day, lagged, at(lagged, 9), 0.97, clock=at(lagged, 9.5), fetched=at(lagged, 8),
               pools=(WIDE,))  # fmt: skip
    capture_at(day, crossing, at(crossing, 17), 1.11, clock=at(crossing, 15),
               fetched=at(crossing, 14.5))  # fmt: skip
    capture_at(day, blank, at(blank, 6.5), 0.92, clock=None, fetched=at(blank, 5.5))
    capture_at(day, unseen, at(unseen, 9), 1.08, clock=at(unseen, 9.2), fetched=at(unseen, 6.5))
    capture_at(day, late_page, at(late_page, 7), 1.11, clock=at(late_page, 5.5),
               fetched=at(late_page, 5.2))  # fmt: skip
    capture_at(day, early_page, at(early_page, 5.8), 0.92, clock=at(early_page, 6.3),
               fetched=at(early_page, 5.6))  # fmt: skip

    # (race, pool) -> (the tau wanted, the taus a wrong reading would use)
    anchors = {}
    for pool in POOLS:
        anchors[(lagged, pool)] = (13.0, (12.0, 11.0, 7.0)) if pool != WIDE else (
            9.5, (9.0, 8.0, 13.0, 7.0))  # fmt: skip
        anchors[(crossing, pool)] = (15.0, (17.0, 14.5, 7.0))
        anchors[(blank, pool)] = (6.5, (5.5, 4.0))
        anchors[(unseen, pool)] = (25.0, (9.0, 9.2, 6.5, 7.0))
        anchors[(late_page, pool)] = (5.5, (7.0, 5.2, 4.0))
        anchors[(early_page, pool)] = (6.3, (5.8, 5.6, 4.0))
    ahead = {lagged: ("6", "2", "0"), crossing: ("6", "2", "0"), unseen: ("6", "2", "0"),
             blank: ("2", "0"), late_page: ("2", "0"), early_page: ("2", "0")}  # fmt: skip
    got = by_id(build(T0, models_of(nowcast_of(mu_a))))
    told: dict[tuple[str, str], int] = {}
    wants = {r: ref_ladders(day.rows, r, T0, mu_a) for r in ahead}
    for r, want in wants.items():
        for (pool, combination), ladder in want.items():
            right_tau, wrong_taus = anchors[(r, pool)]
            history = [
                row
                for row in day.rows
                if row["race_id"] == r.race_id
                and (row["pool"], row["combination"]) == (pool, combination)
                and ref_available(row) <= T0
            ]
            current = history[-1]
            assert age(current, r.post) == pytest.approx(right_tau, abs=1e-9), (r.race_id, pool)
            for k in ahead[r]:
                right = ref_projected(mu_a, pool, current["odds"], right_tau, int(k))
                assert ladder[k] == {"odds": right, "observed": False}, (r.race_id, pool, k)
                wrong = [ref_projected(mu_a, pool, current["odds"], t, int(k)) for t in wrong_taus]
                apart = all(abs(w - right) > 3 * TOL for w in wrong if w is not None)
                told[(r.race_id, pool)] = told.get((r.race_id, pool), 0) + apart
        # the fixture tells the anchors apart in every pool of every race
        for pool in POOLS:
            assert told.get((r.race_id, pool), 0) >= 3, (r.race_id, pool, told)
    for r, want in wants.items():
        counts = assert_ladders(got[r.race_id], want, r.race_id)
        assert counts["projected"] >= 2 * len(want), (r.race_id, counts)

    # the observed checkpoints follow the page clock among the rows fetched by now
    win1 = {r: got[r.race_id]["pools"][WIN]["1"]["ladder"] for r in ahead}
    assert core(win1[blank]["6"]) == {"odds": round(EIGHT2[0] * 0.92, 2), "observed": True}
    assert core(win1[blank]["11"]) == {"odds": EIGHT2[0], "observed": True}
    assert core(win1[unseen]["11"]) == {"odds": EIGHT[0], "observed": True}
    assert core(win1[lagged]["11"]) == {"odds": round(EIGHT[0] * 1.06, 2), "observed": True}
    assert core(win1[late_page]["6"]) == {"odds": SIX[0], "observed": True}  # not 1.11's row
    assert core(win1[early_page]["6"]) == {"odds": round(EIGHT2[0] * 0.92, 2), "observed": True}


# ---------------------------------------------------------------- a nowcast with a missing cell


def test_a_missing_grid_cell_blanks_only_the_checkpoints_that_need_it():
    """A fit without WIN cells at T-60 still projects WIN from tau 7 (cells 5 and 16) to T-6, T-2
    and the final; tau 45 (between 30 and 60) and tau 75 (beyond 60) need the T-60 cell, so WIN
    is null ahead there while PLACE and Wide project. A fit without WIN at T-5, read at tau 25:
    T-20 (cells 16, 30), T-2 (cell 2) and the final project; T-11 and T-6 (cells 5, 16) are
    null."""
    near = race("FUK", 1, 7.0, EIGHT)
    mid = race("FUK", 2, 45.0, SIX)
    far = race("FUK", 3, 75.0, EIGHT2)
    early = race("NII", 1, 25.0, EIGHT)
    day = SyntheticDay(DAY, [near, mid, far, early])
    for r, offsets in ((near, (25, 12, 7)), (mid, (50, 45)), (far, (90, 75)), (early, (40, 25))):
        for i, off in enumerate(offsets):
            capture_at(day, r, before_post(r, off), FACTORS[i])

    def win_ladders(feed: dict, r: Race) -> dict[str, dict]:
        return {c: e["ladder"] for c, e in by_id(feed)[r.race_id]["pools"][WIN].items()}

    no60 = frozenset({(WIN, 60)})
    feed = build(T0, models_of(nowcast_of(mu_a, missing=no60)))
    for r in (near, mid, far, early):
        assert_ladders(by_id(feed)[r.race_id], ref_ladders(day.rows, r, T0, mu_a, missing=no60),
                       f"no WIN T-60: {r.race_id}")  # fmt: skip
    for combination, ladder in win_ladders(feed, near).items():
        for k in ("6", "2", "0"):
            assert ladder[k] is not None and ladder[k]["observed"] is False, (combination, k)
    for r in (mid, far):
        for ladder in win_ladders(feed, r).values():
            assert all(ladder[k] is None for k in ("20", "11", "6", "2", "0")), (r.race_id, ladder)
        for pool in (PLACE, WIDE):
            for combination, entry in by_id(feed)[r.race_id]["pools"][pool].items():
                assert entry["ladder"]["6"] is not None, (r.race_id, pool, combination)
                assert entry["ladder"]["6"]["observed"] is False, (r.race_id, pool, combination)

    no5 = frozenset({(WIN, 5)})
    feed = build(T0, models_of(nowcast_of(mu_a, missing=no5)))
    for r in (near, mid, far, early):
        assert_ladders(by_id(feed)[r.race_id], ref_ladders(day.rows, r, T0, mu_a, missing=no5),
                       f"no WIN T-5: {r.race_id}")  # fmt: skip
    for combination, ladder in win_ladders(feed, early).items():
        for k in ("20", "2", "0"):
            assert ladder[k] is not None and ladder[k]["observed"] is False, (combination, k)
        assert ladder["11"] is None and ladder["6"] is None, (combination, ladder)
    for combination, ladder in win_ladders(feed, mid).items():  # tau 45 needs only 30 and 60
        assert all(ladder[k] is not None for k in ("20", "2", "0")), (combination, ladder)


# ---------------------------------------------------------------- the earlier projection (#627)

# WIN cell means by band and grid tau for the hand-worked race below; any band or tau not listed
# (bands 0, 4, 5, 6) has mean 0, every other pool -0.1.
H_MU = {
    1: {60: 0.50, 30: 0.40, 16: 0.26, 5: 0.15, 2: 0.08, 1: 0.05},  # 2 <= O < 5
    2: {60: -0.30, 30: -0.24, 16: -0.18, 5: -0.09, 2: -0.04, 1: -0.02},  # 5 <= O < 10
    3: {60: 0.90, 30: 0.70, 16: 0.50, 5: 0.30, 2: 0.12, 1: 0.06},  # 10 <= O < 20
}
SEVEN = (4.0, 7.5, 13.0, 31.0, 64.0, 120.0, 210.0, 330.0)


def h_mu(pool: str, tau: int, band: int) -> float:
    return H_MU.get(band, {}).get(tau, 0.0) if pool == WIN else -0.1


def test_an_observed_checkpoint_carries_the_previous_rungs_projection():
    """SAP 6 posted 3 minutes before now, its final board captured. WIN runners (base 4.0, 7.5,
    13.0), captures (factor), page clock at the stamp unless said: post - 35 (1.5), post - 26
    (1.0), post - 14 (2.6, page post - 14.5, fetched post - 13), post - 8 (1.3), post - 4 (0.6),
    the final at post + 1 (0.5). Runner 2 is scratched on the post - 26 capture, runner 3 is on
    none before post - 14. So T-20, T-11, T-6 and T-2 read the captures at post - 26, 14, 8 and
    4, and each projection is made from the previous rung's row and its page clock: T-20 from
    post - 35 (tau 35), T-11 from post - 26 (tau 26), T-6 from post - 14 (tau 14.5, not the stamp's
    14 or the fetch's 13), T-2 from post - 8, the final from post - 4. Worked by hand from H_MU."""
    r = race("SAP", 6, -3.0, SEVEN)
    day = SyntheticDay(DAY, [r])

    def at(minutes: float) -> datetime:
        return before_post(r, minutes)

    capture_at(day, r, at(35), 1.5, clock=at(35), drop=(3,))
    capture_at(day, r, at(26), 1.0, clock=at(26), drop=(3,), unpriced=(2,))
    capture_at(day, r, at(14), 2.6, clock=at(14.5), fetched=at(13))
    capture_at(day, r, at(8), 1.3, clock=at(8))
    capture_at(day, r, at(4), 0.6, clock=at(4))
    capture_final(day, r, r.post + timedelta(minutes=1), 0.5)

    feed = build(T0, models_of(nowcast_of(h_mu)))
    (got,) = feed["races"]
    win = got["pools"][WIN]

    def rung(runner: str, key: str) -> dict | None:
        return win[runner]["ladder"][key]

    def seen_as(odds: float, projected: float | None) -> dict:
        want = {"odds": odds, "observed": True}
        return {
            **want,
            "projected": None if projected is None else pytest.approx(projected, abs=TOL),
        }

    f = {k: round(SEVEN[0] * x, 2) for k, x in (("20", 1.0), ("11", 2.6), ("6", 1.3), ("2", 0.6))}
    f["0"] = round(SEVEN[0] * 0.5, 2)
    assert rung("1", "20") == seen_as(f["20"], 5.69109)
    assert rung("1", "11") == seen_as(f["11"], 4.64734)
    # tau 14.5 (the page clock), not 14 (the stamp, 12.02828) or 13 (the fetch, 11.81156)
    assert rung("1", "6") == seen_as(f["6"], 12.13812)
    assert rung("1", "2") == seen_as(f["2"], 4.82646)
    assert rung("1", "0") == seen_as(f["0"], 2.72409)  # the final carries the T-2 projection

    # runner 2: unpriced at post - 26, so T-20 has no figure and T-11 no earlier projection
    assert rung("2", "20") is None
    assert rung("2", "11") == seen_as(round(SEVEN[1] * 2.6, 2), None)
    assert rung("2", "6") == seen_as(round(SEVEN[1] * 1.3, 2), 22.75898)
    assert rung("2", "2") == seen_as(round(SEVEN[1] * 0.6, 2), 9.04961)
    assert rung("2", "0") == seen_as(round(SEVEN[1] * 0.5, 2), 5.10767)

    # runner 3: no row at post - 26 or before: nothing for T-20, T-11 has no earlier projection
    assert rung("3", "20") is None
    assert rung("3", "11") == seen_as(round(SEVEN[2] * 2.6, 2), None)
    assert rung("3", "6") == seen_as(round(SEVEN[2] * 1.3, 2), 33.8)  # band 4: mean 0, no drift
    assert rung("3", "2") == seen_as(round(SEVEN[2] * 0.6, 2), 21.36724)
    assert rung("3", "0") == seen_as(round(SEVEN[2] * 0.5, 2), 7.24847)

    # the independent reference agrees on every entry of every pool
    want = ref_ladders(day.rows, r, T0, h_mu)
    counts = assert_ladders(got, want, r.race_id)
    assert counts["projected"] == 0 and counts["earlier"] > 100, counts


@pytest.mark.parametrize("final_min", [None, 5, 1], ids=["shipped", "primary-5", "primary-1"])
@pytest.mark.parametrize("mu", [mu_a, mu_b], ids=["drift-a", "drift-b"])
def test_each_rung_projects_from_the_previous_one(request, tmp_path, final_min, mu):
    """A race past its post, its final board captured, with a capture between every two rungs
    (post - 35, 24, 15, 9, 5.5, 4, 1.5): each observed point's `projected` is the projection made
    from the row at the previous rung (T-20 from post - 30, T-11 from T-20, T-6 from T-11,
    T-final_min from T-6, the final from T-final_min), with that row's page clock as tau. Neither
    the old chain (T-10 and T-5) nor the point's own row nor the rung two back gives the figures."""
    if final_min is not None:
        use_primary_min(request, tmp_path, final_min)
    fm = FINAL_MIN if final_min is None else final_min
    previous = previous_of(fm)
    r = race("OOI", 3, -3.0, EIGHT2)
    day = SyntheticDay(DAY, [r])
    offsets = (35, 24, 15, 9, 5.5, 4, 1.5)
    for i, off in enumerate(offsets):
        capture_at(day, r, before_post(r, off), FACTORS[i])
    capture_final(day, r, r.post + timedelta(minutes=1), 0.9)

    (got,) = build(T0, models_of(nowcast_of(mu)))["races"]
    want = ref_ladders(day.rows, r, T0, mu, final_min=fm)
    counts = assert_ladders(got, want, f"{r.race_id} final_min {fm}", final_min=fm)
    assert counts["projected"] == 0 and counts["earlier"] >= 4 * len(want), counts

    def rung_row(pool: str, combination: str, k: int) -> dict:
        """The capture a rung reads, from the offsets: the last whose page clock is at or before
        post - k (page clock 10 s before each stamp)."""
        i = max(j for j, off in enumerate(offsets) if off + PAGE_LAG >= k)
        return next(
            row
            for row in day.rows
            if (row["pool"], row["combination"]) == (pool, combination)
            and instant(row["snapshot_utc"]) == before_post(r, offsets[i])
        )

    told = 0
    for (pool, combination), _ in want.items():
        ladder = got["pools"][pool][combination]["ladder"]
        for k in checkpoints_of(fm):
            point = ladder[str(k)]
            source = rung_row(pool, combination, previous[k])
            right = ref_projected(mu, pool, source["odds"], age(source, r.post), k)
            assert point["observed"] is True, (pool, combination, k, point)
            assert point["projected"] == pytest.approx(right, abs=TOL), (pool, combination, k)
            others = []
            if k > 0:  # the point's own row, and the rung two back
                own = rung_row(pool, combination, k)
                others.append(ref_projected(mu, pool, own["odds"], age(own, r.post), k))
            if previous[k] in previous:
                two_back = rung_row(pool, combination, previous[previous[k]])
                others.append(ref_projected(mu, pool, two_back["odds"], age(two_back, r.post), k))
            told += all(abs(o - right) > 3 * TOL for o in others if o is not None)
    assert told >= 3 * len(want), told
    # the old chain's rungs are gone from the ladder
    for pool in POOLS:
        for entry in got["pools"][pool].values():
            assert set(entry["ladder"]) == keys_of(fm), entry["ladder"]


def test_a_checkpoint_ahead_and_the_earlier_projection_follow_the_clock():
    """NAK 5 read at three times: while T-11 is the next checkpoint T-20 is observed with its
    projection from the post - 30 board (the post - 40 capture), and when T-11 passes it shows the
    T-20 projection made from the post - 25 capture. Points ahead keep their shape."""
    r = race("NAK", 5, 12.5, EIGHT)
    day = SyntheticDay(DAY, [r])
    for i, off in enumerate((40, 25, 12.5, 9, 4, 1.5)):
        capture_at(day, r, before_post(r, off), FACTORS[i])
    models = models_of(nowcast_of(mu_a))
    cache: dict = {}
    for now in (r.post - timedelta(minutes=12.5), r.post - timedelta(minutes=8),
                r.post - timedelta(minutes=1.5)):  # fmt: skip
        (got,) = build(now, models, cache=cache)["races"]
        want = ref_ladders(day.rows, r, now, mu_a)
        counts = assert_ladders(got, want, now.isoformat())
        assert counts["earlier"] >= 20 and counts["projected"] >= 20, (now, counts)
        for entry in got["pools"][WIN].values():
            twenty = entry["ladder"]["20"]
            assert twenty["observed"] is True and twenty["projected"] is not None, (now, twenty)
            for k, point in entry["ladder"].items():
                if point is not None and not point["observed"]:
                    assert set(point) == {"odds", "observed"}, (now, k, point)


# ---------------------------------------------------------------- without a projection to show


def test_without_models_every_observed_checkpoint_has_a_null_projection():
    day, races = synthetic_day()
    got = by_id(build(T0, None))
    observed = 0
    for r in races:
        for pool in POOLS:
            for entry in got[r.race_id]["pools"][pool].values():
                for point in entry["ladder"].values():
                    if point is None:
                        continue
                    assert set(point) == {"odds", "observed"} | (
                        {"projected"} if point["observed"] else set()
                    ), point
                    if point["observed"]:
                        assert point["projected"] is None, (r.race_id, point)
                        observed += 1
    assert observed > 100


def test_a_pool_without_cells_has_null_projections_on_observed_checkpoints():
    """Wide has no cells in the nowcast: its observed points carry projected null, while WIN's
    carry figures."""
    day, races = synthetic_day()
    got = by_id(build(T0, models_of(nowcast_of(mu_a, pools=(WIN, PLACE)))))
    wide = win = 0
    for r in races:
        for pool in (WIDE, WIN):
            for entry in got[r.race_id]["pools"][pool].values():
                for point in entry["ladder"].values():
                    if point is not None and point["observed"]:
                        assert "projected" in point, (r.race_id, pool, point)
                        if pool == WIDE:
                            assert point["projected"] is None, (r.race_id, point)
                            wide += 1
                        else:
                            win += point["projected"] is not None
    assert wide > 30 and win > 20, (wide, win)


def test_a_missing_cell_blanks_only_the_earlier_projection_that_needs_it():
    """No WIN cell at T-5: an earlier projection whose tau or k lies between 2 and 16 (or at 5)
    needs it and is null; one that reads only other cells (KYO 3's T-20 from tau 31 to k = 20)
    still shows. The reference decides each point from the cells it reads."""
    day, races = synthetic_day()
    no5 = frozenset({(WIN, 5)})
    got = by_id(build(T0, models_of(nowcast_of(mu_a, missing=no5))))
    nulls = shown = 0
    for r in races:
        want = ref_ladders(day.rows, r, T0, mu_a, missing=no5)
        counts = assert_ladders(got[r.race_id], want, r.race_id)
        shown += counts["earlier"]
        for entry in got[r.race_id]["pools"][WIN].values():
            nulls += sum(
                p is not None and p["observed"] and p["projected"] is None
                for p in entry["ladder"].values()
            )
    assert nulls > 10 and shown > 40, (nulls, shown)
    win_shown = sum(
        p is not None and p["observed"] and p["projected"] is not None
        for r in races
        for entry in got[r.race_id]["pools"][WIN].values()
        for p in entry["ladder"].values()
    )
    assert 0 < win_shown < nulls, (win_shown, nulls)


# ---------------------------------------------------------------- the log alone


def ladders_of(feed: dict) -> dict:
    return {
        (r["race_id"], pool, combination): entry["ladder"]
        for r in feed["races"]
        for pool in POOLS
        for combination, entry in r["pools"][pool].items()
    }


def test_a_rebuild_after_a_restart_gives_the_same_projections():
    """The projections come from the log: a build that has followed the clock with a cache, a
    fresh cache (a restarted server) and a build with no cache at all agree on every ladder."""
    day, races = synthetic_day()
    models = models_of(nowcast_of(mu_a))
    cache: dict = {}
    for back in (60, 20, 8, 3):  # the server follows the clock up to now
        build(T0 - timedelta(minutes=back), models, cache=cache)
    followed = ladders_of(build(T0, models, cache=cache))
    restarted = ladders_of(build(T0, models, cache={}))
    stateless = ladders_of(build(T0, models))
    assert followed == restarted == stateless
    with_projection = sum(
        p is not None and p["observed"] and p["projected"] is not None
        for ladder in followed.values()
        for p in ladder.values()
    )
    assert with_projection > 40
    for r in races:  # and they are the reference's
        assert_ladders(by_id(build(T0, models))[r.race_id], ref_ladders(day.rows, r, T0, mu_a), "")
