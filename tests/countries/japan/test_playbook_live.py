"""Tests for #1372: Live Saturday 3-venue T-3 and BET playbook scorer CLI & /best-bets.

Contract pinned here for `horsetrack.countries.japan.bets.playbook_live`,
`horsetrack japan playbook-live` (`src/horsetrack/cli.py`), and
`horsetrack.countries.japan.board.best_bets.build_best_bets`:

- `load_playbook_bundle(bundle_dir: Path | None = None) -> PlaybookBundle`:
  Loads the frozen `2026-12-12-playbook` bundle produced by
  `dynamic_staking_v2_run._write_live_bundle` (defaulting to
  `$HORSETRACK_DATA_DIR/features/japan/models/live/2026-12-12-playbook`):
  `live-spec.json`, `pool_depths_vhat.json`, `manifest.json`,
  `T-3/regime_meta_calibrator.json`, `BET/regime_meta_calibrator.json`,
  `T-3/dual_stage_ordering_manifest.json`, `BET/dual_stage_ordering_manifest.json`.
  Fails closed (`ValueError`) if `live-spec.json` names any pool outside
  `LOCKED_POOLS = ("WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA")`.
- `compute_intraday_track_bias(completed_results, *, race_date, venue, surface, as_of_utc,
  buffer_minutes=30.0)`:
  Computes strictly causal same-day `(venue, surface)` rail (`draw_bias`) and front-runner
  (`front_bias`) bias plus `prior_races`, counting only completed races on `race_date` at
  `(venue, surface)` whose `post_utc + buffer_minutes <= as_of_utc`.
- `score_live_race(race_id, *, post_utc, odds_rows, bundle, pass_horizon, as_of_utc,
  policy="aggressive", max_stake_yen=10_000, prior_t3_slips=None, runner_scores=None,
  race_meta=None, completed_results=None, boost_calendar=None, max_board_age_s=300.0)
  -> list[dict[str, Any]]`:
  - `Pass 1 ("T-3")`: reads latest `WIN` and `BRACKET_QUINELLA` snapshots with
    `timestamp <= min(as_of_utc, post_utc - 180s)` and within `max_board_age_s` of cutoff;
    emits at most 2 `WIN` and 2 `BRACKET_QUINELLA` slips with integer `¥100` stakes in
    `[100, max_stake_yen]`.
  - `Pass 2 ("BET")`: reads latest `PLACE` and `QUINELLA` snapshots with
    `timestamp <= min(as_of_utc, post_utc - 66s)` and within `max_board_age_s`; conditions on
    `prior_t3_slips` via covariance without mutating or re-emitting them; emits at most 1 `PLACE`
    and 1 `QUINELLA` slip; uses `takeout.race_takeout` for per-race `payout_rate_race`.
  - Strictly excludes `WIDE`/`QUINELLA_PLACE`, `TRIO`, `FORECAST`, `TIERCE`.
- `score_live_day(race_date, *, as_of_utc, bundle=None, day_dir=None, venues=None,
  policy="aggressive", max_stake_yen=10_000, log_path=None, dry_run=False, runner_scores=None,
  completed_results=None, boost_calendar=None, max_board_age_s=300.0) -> dict[str, Any]`:
  Chronologically scores all active venues on `race_date` across due `T-3` and `BET` passes,
  appending idempotently to the hash-chained shadow log when `dry_run=False`.
- Hash-chained shadow log:
  - `playbook_log_path(race_date: date) -> Path` ->
    `$HORSETRACK_DATA_DIR/shadow/playbook/<YYYY-MM-DD>.jsonl`.
  - `append_playbook_records(path: Path, records) -> list[dict[str, Any]]`:
    Refuses any path inside the git repository with `LicensedOutputInRepo` (D21), deduplicates
    by `(race_id, pass_horizon, ticket_key)`, and chains `prev_sha256` -> `record_sha256`.
  - `verify_playbook_log(path: Path) -> list[dict[str, Any]]`:
    Passes on an intact chain and raises `PlaybookLogTampered` (a `ValueError` subclass) on any
    payload edit, broken `prev_sha256`, modified `record_sha256`, or deleted line.
- Board & CLI:
  - `best_bets.build_best_bets(..., playbook_bundle=...)` attaches `playbook_tickets` when a live
    playbook bundle is configured/present while staying 100% backward compatible when absent.
  - `horsetrack japan playbook-live` CLI supports `--date`, `--as-of`, `--policy`,
    `--max-stake-yen` (`10000` / `20000`), `--dry-run`, `--log-path`, `--bundle-dir`, `--day-dir`,
    and never modifies `betting.yaml` or `pat.py` (D19).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from datetime import date, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from horsetrack.cli import app as cli_app
from horsetrack.core import env, paths
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan import odds_log, takeout
from horsetrack.countries.japan.board import best_bets
from horsetrack.countries.japan.studies import dynamic_staking_v2 as ds2
from horsetrack.countries.japan.studies import regime_meta_calibrator as rmc

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
RACE_DAY = date(2026, 12, 12)  # Saturday 3-venue JRA race day
THREE_VENUES = ("NAK", "HSN", "CKY")
LOCKED_POOLS = frozenset({"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"})
EXCLUDED_POOLS = frozenset({"WIDE", "QUINELLA_PLACE", "TRIO", "FORECAST", "TIERCE"})
ZERO_SHA = "0" * 64

CONT_COLS = (
    "flow_align",
    "agree_score",
    "payout_rate_boost",
    "intraday_draw_ae",
    "intraday_front_ae",
    "kappa_pair_oof",
)


class _LazyPlaybookModule:
    """Import `playbook_live` lazily so pytest collects every test cleanly in the red state."""

    def __getattr__(self, name: str) -> Any:
        mod = importlib.import_module("horsetrack.countries.japan.bets.playbook_live")
        return getattr(mod, name)


pl = _LazyPlaybookModule()


def _jst(hour: int, minute: int, second: int = 0, day: date = RACE_DAY) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=JST).astimezone(UTC)


def _rid(venue: str, race_no: int, day: date = RACE_DAY) -> str:
    return f"jra:{day.isoformat()}:{venue}:{race_no:02d}"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _meta_design_dim() -> int:
    """Exact feature dimension of `regime_meta_calibrator._build_2d_design` (`cont_2d_full_0ab`)."""
    n_band_cols = len(rmc.ODDS_BANDS) * (1 + 1 + len(rmc.HINGE_KNOTS))
    n_cat_cols = (
        len(rmc.SUB_REGIMES)
        + len(rmc.FINE_CLASSES)
        + len(rmc.WEIGHT_TYPES)
        + len(rmc.FILLY_LEVELS)
        + len(rmc.RNO_BANDS)
        + len(rmc.VENUE_TIERS)
        + len(rmc.FIELD_BANDS)
    )
    return n_band_cols + n_cat_cols + len(CONT_COLS)


def _synthetic_meta_pool_entry(*, pool: str) -> dict[str, Any]:
    """Analytical 2D smooth-monotone meta-calibrator weights matching `_write_live_bundle`."""
    p_dim = _meta_design_dim()
    theta = np.zeros(p_dim, dtype=float)
    slopes = (0.88, 0.82, 0.65, 0.35)  # lt6x, 6_15x, 15_30x, ge30x
    stride = 1 + 1 + len(rmc.HINGE_KNOTS)
    for b_idx, slope in enumerate(slopes):
        theta[b_idx * stride] = 1.0  # band intercept centered at EV_raw = 1.0
        theta[b_idx * stride + 1] = slope  # positive monotone EV slope

    cont_start = p_dim - len(CONT_COLS)
    # Positive weights on payout_rate_boost, intraday_draw_ae, intraday_front_ae
    theta[cont_start + 2] = 0.05  # payout_rate_boost
    theta[cont_start + 3] = 0.06  # intraday_draw_ae
    theta[cont_start + 4] = 0.05  # intraday_front_ae

    h_inv = np.eye(p_dim, dtype=float) * 0.0004
    return {
        "architecture": rmc.ARCH_CONT_2D_FULL_0AB,
        "n_train": 600,
        "fitted": True,
        "mu_pool": 0.80 if pool in ("WIN", "PLACE") else 0.775,
        "sigma_resid_sq": 0.25,
        "hinge_knots": list(rmc.HINGE_KNOTS),
        "softplus_tau": float(rmc.SOFTPLUS_TAU),
        "odds_bands": list(rmc.ODDS_BANDS),
        "cont_cols": list(CONT_COLS),
        "cont_means": [0.0] * len(CONT_COLS),
        "cont_stds": [1.0, 1.0, 0.05, 0.15, 0.15, 1.0],
        "cont_active": [True] * len(CONT_COLS),
        "theta": [round(float(v), 6) for v in theta],
        "h_inv": [[round(float(x), 8) for x in row] for row in h_inv],
        "h_inv_diag": [round(float(v), 8) for v in np.diag(h_inv)],
    }


def _write_synthetic_bundle(
    data_dir: Path,
    *,
    bundle_name: str = "2026-12-12-playbook",
    pools_override: list[str] | None = None,
) -> Path:
    """Create a complete synthetic frozen live bundle matching `_write_live_bundle` schema."""
    bundle_dir = data_dir / "features" / "japan" / "models" / "live" / bundle_name
    (bundle_dir / "T-3").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "BET").mkdir(parents=True, exist_ok=True)

    live_spec = {
        "family_id": ds2.FAMILY_ID,
        "spec_hash": "synthetic1372abcdef0123456789",
        "staking_version": "v2",
        "pools": list(pools_override) if pools_override is not None else list(ds2.LOCKED_POOLS),
        "excluded_pools": ["WIDE", "TRIO", "FORECAST"],
        "two_pass_clock": {
            "T-3": list(ds2.T3_PASS_POOLS),
            "BET": list(ds2.BET_PASS_POOLS),
        },
        "gating": "unified_R_lcb_gt_1_and_conf_dml_gt_0",
        "exclusions": [
            "jump_races",
            "floor_bound_pools",
            "non_positive_conf_dml",
            "non_positive_lcb_edge",
        ],
        "min_stake_yen": 100,
        "stake_step_yen": 100,
        "max_stake_caps_yen": [10_000, 20_000],
        "max_stake_yen": 10_000,
        "live_day_cap_yen": None,
        "max_tickets_per_race": 6,
        "max_win_dutch": 2,
        "max_waku_dutch_options": [1, 2],
        "moderate_risk_scale_yen": float(ds2.MODERATE_RISK_SCALE_YEN),
        "aggressive_risk_scale_yen": float(ds2.AGGRESSIVE_RISK_SCALE_YEN),
        "recommended": {
            "variant": "concave_kelly_aggressive:cap20000:w2b2:k0.0",
            "policy": ds2.POLICY_CONCAVE_KELLY_AGGRESSIVE,
            "max_stake_yen": 20_000,
            "max_win_dutch": 2,
            "max_waku_dutch": 2,
            "kappa_lcb": 0.0,
        },
        "upstream_provenance": {"synthetic": "1372"},
    }
    (bundle_dir / "live-spec.json").write_text(
        json.dumps(live_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    depth_tbl = {
        "WIN": {
            "maiden": 200_000_000.0,
            "allowance_conditions": 260_000_000.0,
            "open_graded": 320_000_000.0,
            "default": 240_000_000.0,
        },
        "PLACE": {
            "maiden": 160_000_000.0,
            "allowance_conditions": 210_000_000.0,
            "open_graded": 260_000_000.0,
            "default": 190_000_000.0,
        },
        "BRACKET_QUINELLA": {
            "maiden": 35_000_000.0,
            "allowance_conditions": 48_000_000.0,
            "open_graded": 60_000_000.0,
            "default": 45_000_000.0,
        },
        "QUINELLA": {
            "maiden": 95_000_000.0,
            "allowance_conditions": 140_000_000.0,
            "open_graded": 180_000_000.0,
            "default": 120_000_000.0,
        },
    }
    (bundle_dir / "pool_depths_vhat.json").write_text(
        json.dumps(depth_tbl, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    for dec in ("T-3", "BET"):
        weights = {p: _synthetic_meta_pool_entry(pool=p) for p in ds2.LOCKED_POOLS}
        (bundle_dir / dec / "regime_meta_calibrator.json").write_text(
            json.dumps(weights, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        ord_manifest = {
            "source": "dual_stage_order",
            "family_id": "japan-dual-stage-order-v1",
            "decision": dec,
            "n_races": 1200,
            "median_gammas": [0.85, 0.72],
        }
        (bundle_dir / dec / "dual_stage_ordering_manifest.json").write_text(
            json.dumps(ord_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    manifest = {
        "created_utc": "2026-12-11T00:00:00+00:00",
        "git_sha": "synthetic1372",
        "staking_version": "v2",
        "family_id": ds2.FAMILY_ID,
        "inherited_base_train_cutoff": "2026-11-30",
        "meta_calibrator_quarters": ["2025Q4", "2026Q1", "2026Q2", "2026Q3"],
        "holdout_days_opened": 0,
        "min_stake_yen": 100,
        "stake_step_yen": 100,
        "max_stake_caps_yen": [10_000, 20_000],
        "max_win_dutch": 2,
        "max_waku_dutch_options": [1, 2],
        "live_spec": live_spec,
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_dir


def _build_race_odds_rows(
    race_id: str,
    at_utc: datetime,
    *,
    win_odds: dict[int, float] | None = None,
    place_odds: dict[int, tuple[float, float]] | None = None,
    bracket_odds: dict[tuple[int, int], float] | None = None,
    quinella_odds: dict[tuple[int, int], float] | None = None,
    include_excluded_traps: bool = True,
) -> list[dict[str, Any]]:
    """Build synthetic `odds_log` capture rows for a 9-runner race (brackets 1..8)."""
    w_map = win_odds or {
        1: 3.4,
        2: 4.6,
        3: 6.2,
        4: 8.5,
        5: 11.0,
        6: 16.0,
        7: 24.0,
        8: 38.0,
        9: 55.0,
    }
    p_map = place_odds or {
        1: (2.1, 2.7),
        2: (2.0, 2.6),
        3: (2.2, 2.9),
        4: (2.5, 3.4),
        5: (3.0, 4.1),
        6: (3.8, 5.2),
        7: (5.0, 7.0),
        8: (7.5, 10.5),
        9: (10.0, 14.0),
    }
    if bracket_odds is None:
        # Deliberately generous odds on (1,2), (3,4), and (1,3) so 2x BRACKET_QUINELLA triggers
        b_map: dict[tuple[int, int], float] = {}
        for a, b in combinations(range(1, 9), 2):
            b_map[(a, b)] = 35.0
        b_map[(1, 2)] = 16.0
        b_map[(3, 4)] = 34.0
        b_map[(1, 3)] = 18.0
        b_map[(8, 8)] = 90.0
    else:
        b_map = dict(bracket_odds)

    if quinella_odds is None:
        # Deliberately generous quinella odds on (1,2) and (1,3) so QUINELLA overlay triggers
        q_map: dict[tuple[int, int], float] = {}
        for a, b in combinations(range(1, 10), 2):
            q_map[(a, b)] = 45.0
        q_map[(1, 2)] = 18.5
        q_map[(1, 3)] = 21.0
        q_map[(2, 3)] = 24.0
    else:
        q_map = dict(quinella_odds)

    stamp_iso = at_utc.astimezone(UTC).isoformat()

    def _row(pool: str, comb: str, odds: float, hi: float | None = None) -> dict[str, Any]:
        r: dict[str, Any] = {
            "snapshot_utc": stamp_iso,
            "fetched_utc": stamp_iso,
            "source_update_utc": stamp_iso,
            "race_id": race_id,
            "pool": pool,
            "combination": comb,
            "odds": float(odds),
            "status_raw": "10時00分現在",
            "page_state": None,
        }
        if hi is not None:
            r["odds_hi"] = float(hi)
        return r

    rows: list[dict[str, Any]] = []
    for h, o in sorted(w_map.items()):
        rows.append(_row("WIN", str(h), o))
    for h, (lo, hi) in sorted(p_map.items()):
        rows.append(_row("PLACE", str(h), lo, hi))
    for (b1, b2), o in sorted(b_map.items()):
        rows.append(_row("BRACKET_QUINELLA", f"{b1},{b2}", o))
    for (h1, h2), o in sorted(q_map.items()):
        rows.append(_row("QUINELLA", f"{h1},{h2}", o))

    if include_excluded_traps:
        # Huge tempting odds in excluded pools: scorer must NEVER emit any of these
        rows.append(_row("QUINELLA_PLACE", "1,2", 18.0, 24.0))
        rows.append(_row("WIDE", "1,2", 18.0, 24.0))
        rows.append(_row("TRIO", "1,2,3", 120.0))
        rows.append(_row("FORECAST", "1,2", 45.0))
        rows.append(_row("TIERCE", "1,2,3", 320.0))

    return rows


def _strong_runner_scores() -> dict[int, float]:
    """Ordering utilities `u` giving strong edge on runners 1, 2, 3 vs market WIN odds."""
    return {
        1: 1.65,  # high-conviction overlay (~40% win vs ~23.5% market @ 3.4 -> EV ~ 1.36)
        2: 1.20,  # second WIN overlay (~26% win vs ~17.4% market @ 4.6 -> EV ~ 1.20)
        3: 0.55,
        4: 0.10,
        5: -0.35,
        6: -0.70,
        7: -1.05,
        8: -1.40,
        9: -1.80,
    }


def _default_race_meta(
    race_id: str,
    *,
    surface: str = "turf",
    race_class: str = "C1",
    race_class_raw: str = "3歳以上1勝クラス",
) -> dict[str, Any]:
    return {
        "race_id": race_id,
        "surface": surface,
        "race_class": race_class,
        "race_class_raw": race_class_raw,
        "weight_type": "set",
        "is_filly_only": False,
        "is_jump": False,
        "brackets": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 8},
        "horse_ids": {h: f"h{h:02d}" for h in range(1, 10)},
        "style_early_pct": {
            1: 0.90,
            2: 0.75,
            3: 0.55,
            4: 0.50,
            5: 0.40,
            6: 0.30,
            7: 0.25,
            8: 0.15,
            9: 0.10,
        },
    }


def _write_card_log(
    day_dir: Path,
    venue: str,
    races: list[tuple[str, datetime, str, str]],
) -> None:
    """Write `<VENUE>.cards.jsonl.gz` matching `best_bets._Card` schema."""
    rows: list[dict[str, Any]] = []
    for rid, post_utc, surface, race_class in races:
        snap = (post_utc - timedelta(hours=2)).astimezone(UTC).isoformat()
        rows.append(
            {
                "table": "races",
                "race_id": rid,
                "snapshot_utc": snap,
                "surface": surface,
                "race_class": race_class,
                "race_class_raw": "3歳以上1勝クラス",
                "is_jump": False,
            }
        )
        brackets = [1, 2, 3, 4, 5, 6, 7, 8, 8]
        for h_no, brk in enumerate(brackets, 1):
            rows.append(
                {
                    "table": "racecard_runners",
                    "race_id": rid,
                    "snapshot_utc": snap,
                    "horse_no": h_no,
                    "horse_id": f"h{h_no:02d}",
                    "horse_name": f"SynthHorse{h_no}",
                    "bracket": brk,
                }
            )
    odds_log.append_capture(day_dir / f"{venue}.cards.jsonl.gz", rows)


def _setup_three_venue_day(data_dir: Path) -> tuple[Path, dict[tuple[str, int], datetime]]:
    """Write synthetic 3-venue Saturday (NAK, HSN, CKY) odds logs, post times, and cards."""
    day_dir = data_dir / "odds_snapshots" / "jra" / RACE_DAY.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    posts: dict[tuple[str, int], datetime] = {
        ("NAK", 1): _jst(10, 5),
        ("HSN", 1): _jst(10, 15),
        ("CKY", 1): _jst(10, 25),
        ("NAK", 2): _jst(10, 35),
        ("HSN", 2): _jst(10, 45),
        ("CKY", 2): _jst(10, 55),
    }

    for venue in THREE_VENUES:
        v_posts = {no: post for (v, no), post in posts.items() if v == venue}
        odds_log.write_post_times(
            day_dir / f"{venue}.races.json",
            v_posts,
            _jst(8, 0),
        )
        card_races = [
            (_rid(venue, no), post, "turf" if no == 1 else "dirt", "C1")
            for no, post in sorted(v_posts.items())
        ]
        _write_card_log(day_dir, venue, card_races)
        for no, post in sorted(v_posts.items()):
            rid = _rid(venue, no)
            # Early capture (T-11), T-3 capture (post - 190s), BET capture (post - 75s)
            for offset_s in (660, 190, 75):
                rows = _build_race_odds_rows(rid, post - timedelta(seconds=offset_s))
                odds_log.append_capture(day_dir / f"{venue}.jsonl.gz", rows)

    return day_dir, posts


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# --------------------------------------------------------------------------- 1. Bundle loader


def test_load_playbook_bundle_and_fail_closed_pool_validation(data_dir: Path) -> None:
    """Loads frozen `2026-12-12-playbook` bundle and fails closed on missing or bad pools."""
    # Missing bundle fails clearly
    with pytest.raises(FileNotFoundError):
        pl.load_playbook_bundle()

    bundle_dir = _write_synthetic_bundle(data_dir)
    bundle = pl.load_playbook_bundle()
    assert bundle.bundle_dir == bundle_dir
    assert tuple(bundle.live_spec["pools"]) == ds2.LOCKED_POOLS
    assert set(bundle.pool_depths_vhat) >= LOCKED_POOLS
    assert set(bundle.meta_calibrators) == {"T-3", "BET"}
    assert set(bundle.ordering_manifests) == {"T-3", "BET"}
    assert bundle.manifest["staking_version"] == "v2"

    # Tampered live-spec adding excluded pools must fail closed
    for bad_pool in ("WIDE", "TRIO", "FORECAST"):
        bad_dir = _write_synthetic_bundle(
            data_dir,
            bundle_name=f"bad-{bad_pool.lower()}",
            pools_override=[*ds2.LOCKED_POOLS, bad_pool],
        )
        with pytest.raises(ValueError):
            pl.load_playbook_bundle(bad_dir)


# --------------------------------------------------------------------------- 2. Pass 1 (T-3)


def test_t3_pass_scoring_cutoffs_staleness_and_2x_caps(data_dir: Path) -> None:
    """Pass 1 (`T-3`) emits only `WIN` (<=2) and `BRACKET_QUINELLA` (<=2) in ¥100 multiples,
    enforces `timestamp <= post_utc - 180s` & `max_board_age_s`, excluding WIDE/TRIO/FORECAST."""
    bundle = pl.load_playbook_bundle(_write_synthetic_bundle(data_dir))
    post = _jst(10, 5)
    rid = _rid("NAK", 1)
    meta = _default_race_meta(rid)
    scores = _strong_runner_scores()

    # Exact T-3 cutoff (post - 180s) + post-cutoff trap (post - 120s) giving horse 9 huge odds
    rows_t3 = _build_race_odds_rows(rid, post - timedelta(seconds=180))
    rows_post_cutoff = _build_race_odds_rows(
        rid,
        post - timedelta(seconds=120),
        win_odds={1: 1.5, 2: 1.8, 3: 8.0, 4: 10.0, 5: 12.0, 6: 18.0, 7: 25.0, 8: 40.0, 9: 99.0},
    )
    slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows_t3 + rows_post_cutoff,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=100),  # wall clock later, but T-3 cutoff still post-180s
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta,
        max_board_age_s=300.0,
    )

    assert slips, "expected positive-EV T-3 slips on synthetic overlay race"
    pools_emitted = [s["pool"] for s in slips]
    assert set(pools_emitted) <= {"WIN", "BRACKET_QUINELLA"}
    assert not (set(pools_emitted) & EXCLUDED_POOLS)
    assert pools_emitted.count("WIN") <= 2
    assert pools_emitted.count("BRACKET_QUINELLA") <= 2
    assert "WIN" in pools_emitted and "BRACKET_QUINELLA" in pools_emitted

    # Must ignore post-cutoff snapshot at post-120s (runner 9 must not appear; board <= post-180s)
    t3_cutoff = post - timedelta(seconds=180)
    for slip in slips:
        assert slip["pass_horizon"] == "T-3"
        assert isinstance(slip["stake_yen"], int)
        assert 100 <= slip["stake_yen"] <= 10_000
        assert slip["stake_yen"] % 100 == 0
        assert datetime.fromisoformat(str(slip["board_timestamp_utc"])) <= t3_cutoff
        if slip["pool"] == "WIN":
            assert str(slip["combination"]) != "9"

    # Negative: overly stale snapshot (post - 180s - 600s > max_board_age_s=300s) emits nothing
    stale_rows = _build_race_odds_rows(rid, post - timedelta(seconds=780))
    stale_slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=stale_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta,
        max_board_age_s=300.0,
    )
    assert stale_slips == []

    # Negative: snapshot strictly after T-3 cutoff (post - 179s) alone emits nothing
    late_only_rows = _build_race_odds_rows(rid, post - timedelta(seconds=179))
    late_slips = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=late_only_rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=100),
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta,
        max_board_age_s=300.0,
    )
    assert late_slips == []


# --------------------------------------------------------------------------- 3. Pass 2 (BET)


def test_bet_pass_cutoff_and_covariance_conditioning_on_locked_t3(data_dir: Path) -> None:
    """Pass 2 (`BET`) emits only `PLACE` (<=1) and `QUINELLA` (<=1) up to `post_utc - 66s`,
    reduces overlapping `PLACE` stake when `T-3` `WIN` is locked on the same horse via covariance,
    and never mutates or re-emits locked `T-3` slips."""
    bundle = pl.load_playbook_bundle(_write_synthetic_bundle(data_dir))
    post = _jst(10, 15)
    rid = _rid("HSN", 1)
    meta = _default_race_meta(rid)
    scores = _strong_runner_scores()

    # Exact BET cutoff capture (post - 66s) + post-cutoff trap (post - 30s)
    rows_bet = _build_race_odds_rows(rid, post - timedelta(seconds=66))
    rows_too_late = _build_race_odds_rows(
        rid,
        post - timedelta(seconds=30),
        place_odds={h: (1.05, 1.10) for h in range(1, 9)} | {9: (25.0, 35.0)},
        quinella_odds={(8, 9): 150.0},
    )

    bet_unconditioned = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows_bet + rows_too_late,
        bundle=bundle,
        pass_horizon="BET",
        as_of_utc=post - timedelta(seconds=20),
        policy="aggressive",
        max_stake_yen=20_000,
        prior_t3_slips=None,
        runner_scores=scores,
        race_meta=meta,
        max_board_age_s=300.0,
    )
    assert bet_unconditioned, "expected positive-EV BET slips (PLACE and/or QUINELLA)"
    bet_pools = [s["pool"] for s in bet_unconditioned]
    assert set(bet_pools) <= {"PLACE", "QUINELLA"}
    assert not (set(bet_pools) & EXCLUDED_POOLS)
    assert bet_pools.count("PLACE") <= 1
    assert bet_pools.count("QUINELLA") <= 1
    bet_cutoff = post - timedelta(seconds=66)
    for slip in bet_unconditioned:
        assert slip["pass_horizon"] == "BET"
        assert datetime.fromisoformat(str(slip["board_timestamp_utc"])) <= bet_cutoff
        assert slip["combination"] != "9" and slip["combination"] != "8,9"

    # Now condition BET on a large locked T-3 WIN stake on horse 1
    place_uncond_h1 = next(
        (
            s["stake_yen"]
            for s in bet_unconditioned
            if s["pool"] == "PLACE" and s["combination"] == "1"
        ),
        0,
    )
    assert place_uncond_h1 > 0, "fixture expects horse 1 PLACE to be backed when unconditioned"

    locked_t3 = [
        {
            "race_id": rid,
            "race_date": RACE_DAY.isoformat(),
            "venue": "HSN",
            "race_no": 1,
            "pass_horizon": "T-3",
            "pool": "WIN",
            "ticket_key": "h01",
            "combination": "1",
            "horse_ids": "h01",
            "stake_yen": 20_000,
            "sd_ticket": 1.8,
            "se_meta_est": 0.02,
            "payout_rate_race": 0.80,
        }
    ]
    locked_before = copy.deepcopy(locked_t3)

    bet_conditioned = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows_bet,
        bundle=bundle,
        pass_horizon="BET",
        as_of_utc=post - timedelta(seconds=60),
        policy="aggressive",
        max_stake_yen=20_000,
        prior_t3_slips=locked_t3,
        runner_scores=scores,
        race_meta=meta,
        max_board_age_s=300.0,
    )
    # Locked T-3 record is untouched and not re-emitted in BET output
    assert locked_t3 == locked_before
    assert all(s["pass_horizon"] == "BET" for s in bet_conditioned)
    place_cond_h1 = next(
        (
            s["stake_yen"]
            for s in bet_conditioned
            if s["pool"] == "PLACE" and s["combination"] == "1"
        ),
        0,
    )
    assert place_cond_h1 < place_uncond_h1, (
        f"covariance conditioning on ¥20,000 T-3 WIN #1 must shrink BET PLACE #1 stake "
        f"({place_cond_h1} vs unconditioned {place_uncond_h1})"
    )


# --------------------------------------------------------------------------- 4. Takeout boosts


def test_takeout_boost_raises_payout_rate_and_live_ev(data_dir: Path) -> None:
    """`takeout.race_takeout` boosts enter live `payout_rate_race`, raising calibrated EV/stake."""
    bundle = pl.load_playbook_bundle(_write_synthetic_bundle(data_dir))
    post = _jst(10, 25)
    rid = _rid("CKY", 1)
    meta = _default_race_meta(rid)
    scores = _strong_runner_scores()

    # Keep PLACE unappealing and set QUINELLA (1,2) moderately attractive so boost lift is clear
    rows = _build_race_odds_rows(
        rid,
        post - timedelta(seconds=70),
        place_odds={h: (1.15, 1.25) for h in range(1, 10)},
        quinella_odds={
            **{(a, b): 20.0 for a, b in combinations(range(1, 10), 2)},
            (1, 2): 9.2,
        },
    )

    no_boost_cal = takeout.BoostCalendar(entries=())
    ultra_boost_cal = takeout.BoostCalendar(
        entries=(
            takeout.Boost(
                kind="ultra_premium",
                date=RACE_DAY,
                venue="CKY",
                race_no=1,
                pools=("QUINELLA",),
            ),
        )
    )

    slips_base = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="BET",
        as_of_utc=post - timedelta(seconds=66),
        policy="aggressive",
        max_stake_yen=20_000,
        runner_scores=scores,
        race_meta=meta,
        boost_calendar=no_boost_cal,
    )
    slips_boost = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="BET",
        as_of_utc=post - timedelta(seconds=66),
        policy="aggressive",
        max_stake_yen=20_000,
        runner_scores=scores,
        race_meta=meta,
        boost_calendar=ultra_boost_cal,
    )

    q_boost = next((s for s in slips_boost if s["pool"] == "QUINELLA"), None)
    assert q_boost is not None, "expected QUINELLA slip under ultra_premium boost"
    assert q_boost["payout_rate_race"] == pytest.approx(0.85, abs=1e-6)

    q_base = next((s for s in slips_base if s["pool"] == "QUINELLA"), None)
    if q_base is not None:
        assert q_base["payout_rate_race"] == pytest.approx(0.775, abs=1e-6)
        assert q_boost["ev_meta_post"] > q_base["ev_meta_post"]
        assert q_boost["stake_yen"] > q_base["stake_yen"]
    else:
        # Even stronger proof: boost rescued a marginal ticket from 0 stake to positive stake
        assert q_boost["stake_yen"] >= 100


# --------------------------------------------------------------------------- 5. Policies & caps


def test_policies_and_10k_vs_20k_stake_caps(data_dir: Path) -> None:
    """Supports `aggressive`, `moderate`, `flat_1000` and `--max-stake-yen` 10000 vs 20000."""
    bundle = pl.load_playbook_bundle(_write_synthetic_bundle(data_dir))
    post = _jst(10, 35)
    rid = _rid("NAK", 2)
    meta = _default_race_meta(rid)
    rows = _build_race_odds_rows(rid, post - timedelta(seconds=185))
    scores = _strong_runner_scores()

    common = dict(
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        runner_scores=scores,
        race_meta=meta,
    )

    agg_20k = pl.score_live_race(rid, policy="aggressive", max_stake_yen=20_000, **common)
    agg_10k = pl.score_live_race(rid, policy="aggressive", max_stake_yen=10_000, **common)
    mod_20k = pl.score_live_race(rid, policy="moderate", max_stake_yen=20_000, **common)
    flat_1k = pl.score_live_race(rid, policy="flat_1000", max_stake_yen=10_000, **common)

    assert agg_20k and agg_10k and mod_20k and flat_1k
    assert any(s["stake_yen"] > 10_000 for s in agg_20k), (
        f"aggressive 20k cap should scale strong overlay above ¥10,000; got {agg_20k}"
    )
    assert all(100 <= s["stake_yen"] <= 20_000 and s["stake_yen"] % 100 == 0 for s in agg_20k)
    assert all(100 <= s["stake_yen"] <= 10_000 and s["stake_yen"] % 100 == 0 for s in agg_10k)
    assert sum(s["stake_yen"] for s in mod_20k) < sum(s["stake_yen"] for s in agg_20k)
    assert all(s["stake_yen"] == 1_000 for s in flat_1k)

    with pytest.raises(ValueError):
        pl.score_live_race(rid, policy="full_kelly", max_stake_yen=10_000, **common)
    for bad_cap in (0, 50, 150, -1000):
        with pytest.raises(ValueError):
            pl.score_live_race(rid, policy="aggressive", max_stake_yen=bad_cap, **common)


# --------------------------------------------------------------------------- 6. Intraday track bias


def _completed_race_rows(
    race_id: str,
    *,
    race_date: date,
    venue: str,
    surface: str,
    post_utc: datetime,
    winner_draw: int,
    completed: bool = True,
) -> list[dict[str, Any]]:
    """Build 8-runner race result rows where `winner_draw` wins from equal market odds."""
    out: list[dict[str, Any]] = []
    for draw in range(1, 9):
        # Inside draws have higher early speed so winner_draw=1 produces positive draw + front bias
        early_pct = 0.92 - 0.10 * (draw - 1)
        fin = (
            (1 if draw == winner_draw else (2 if draw == winner_draw + 1 else draw + 1))
            if completed
            else None
        )
        out.append(
            {
                "race_id": race_id,
                "race_date": race_date.isoformat(),
                "venue": venue,
                "surface": surface,
                "post_utc": post_utc.astimezone(UTC).isoformat(),
                "completed": completed,
                "horse_no": draw,
                "draw": draw,
                "field_size": 8,
                "style_early_pct": early_pct,
                "odds_d": 8.0,
                "finish_pos": fin,
            }
        )
    return out


def test_intraday_track_bias_30min_causality_and_isolation(data_dir: Path) -> None:
    """Completed same-day `(venue, surface)` races with `post_utc + 30 min <= as_of_utc` feed
    intraday rail & front-runner bias; races < 30 min post-off, uncompleted, or at another
    venue/surface/day are strictly excluded."""
    as_of = _jst(11, 0)

    # 1. Eligible: exact 30-min boundary (post 10:30, as_of 11:00), inside front winner
    r_elig = _completed_race_rows(
        _rid("NAK", 1),
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        post_utc=_jst(10, 30, 0),
        winner_draw=1,
        completed=True,
    )
    # 2. Too recent: 29m59s post-off (10:30:01) with opposite outside closer -> MUST EXCLUDE
    r_too_recent = _completed_race_rows(
        _rid("NAK", 2),
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        post_utc=_jst(10, 30, 1),
        winner_draw=8,
        completed=True,
    )
    # 3. Uncompleted: 45 min post-off but completed=False -> MUST EXCLUDE
    r_incomplete = _completed_race_rows(
        _rid("NAK", 3),
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        post_utc=_jst(10, 15, 0),
        winner_draw=8,
        completed=False,
    )
    # 4. Different venue (HSN, turf), different surface (NAK, dirt), previous day -> MUST EXCLUDE
    r_other_venue = _completed_race_rows(
        _rid("HSN", 1),
        race_date=RACE_DAY,
        venue="HSN",
        surface="turf",
        post_utc=_jst(10, 0, 0),
        winner_draw=8,
        completed=True,
    )
    r_other_surface = _completed_race_rows(
        _rid("NAK", 4),
        race_date=RACE_DAY,
        venue="NAK",
        surface="dirt",
        post_utc=_jst(10, 0, 0),
        winner_draw=8,
        completed=True,
    )
    prev_day = RACE_DAY - timedelta(days=1)
    r_prev_day = _completed_race_rows(
        _rid("NAK", 1, day=prev_day),
        race_date=prev_day,
        venue="NAK",
        surface="turf",
        post_utc=_jst(10, 0, 0, day=prev_day),
        winner_draw=8,
        completed=True,
    )

    all_res = pd.DataFrame(
        r_elig + r_too_recent + r_incomplete + r_other_venue + r_other_surface + r_prev_day
    )
    bias_full = pl.compute_intraday_track_bias(
        all_res,
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        as_of_utc=as_of,
    )
    bias_elig_only = pl.compute_intraday_track_bias(
        pd.DataFrame(r_elig),
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        as_of_utc=as_of,
    )
    assert bias_full.prior_races == 1
    assert bias_full.draw_bias > 0.0
    assert bias_full.front_bias > 0.0
    assert bias_full.draw_bias == pytest.approx(bias_elig_only.draw_bias, abs=1e-9)
    assert bias_full.front_bias == pytest.approx(bias_elig_only.front_bias, abs=1e-9)

    # Without eligible races (only <30 min / incomplete / other venue), bias is exact zero
    bias_none = pl.compute_intraday_track_bias(
        pd.DataFrame(r_too_recent + r_incomplete + r_other_venue + r_other_surface),
        race_date=RACE_DAY,
        venue="NAK",
        surface="turf",
        as_of_utc=as_of,
    )
    assert bias_none.prior_races == 0
    assert bias_none.draw_bias == 0.0
    assert bias_none.front_bias == 0.0

    # End-to-end check inside score_live_race: eligible >=30 min inside-rail bias lifts draw #1 EV
    bundle = pl.load_playbook_bundle(_write_synthetic_bundle(data_dir))
    post_r5 = _jst(11, 3)
    rid_r5 = _rid("NAK", 5)
    rows_r5 = _build_race_odds_rows(rid_r5, post_r5 - timedelta(seconds=185))
    meta_r5 = _default_race_meta(rid_r5, surface="turf")
    scores = _strong_runner_scores()

    slips_with_bias = pl.score_live_race(
        rid_r5,
        post_utc=post_r5,
        odds_rows=rows_r5,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=as_of,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta_r5,
        completed_results=pd.DataFrame(r_elig),
    )
    slips_too_recent = pl.score_live_race(
        rid_r5,
        post_utc=post_r5,
        odds_rows=rows_r5,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=as_of,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta_r5,
        completed_results=pd.DataFrame(r_too_recent),
    )
    slips_no_res = pl.score_live_race(
        rid_r5,
        post_utc=post_r5,
        odds_rows=rows_r5,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=as_of,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta_r5,
        completed_results=None,
    )
    ev_bias = next(
        s["ev_meta_post"] for s in slips_with_bias if s["pool"] == "WIN" and s["combination"] == "1"
    )
    ev_recent = next(
        s["ev_meta_post"]
        for s in slips_too_recent
        if s["pool"] == "WIN" and s["combination"] == "1"
    )
    ev_none = next(
        s["ev_meta_post"] for s in slips_no_res if s["pool"] == "WIN" and s["combination"] == "1"
    )
    assert ev_recent == pytest.approx(ev_none, abs=1e-9), "<30 min race leaked into live EV"
    assert ev_bias > ev_none, ">=30 min inside-rail bias should lift inside runner #1 EV"


# --------------------------------------------------------------------------- 7. 3-venue day


def test_score_live_day_three_venues_chronological_two_pass(data_dir: Path) -> None:
    """Scores NAK, HSN, CKY chronologically across `T-3` -> `BET` and writes valid shadow log."""
    _write_synthetic_bundle(data_dir)
    day_dir, posts = _setup_three_venue_day(data_dir)
    scores_by_race = {_rid(v, no): _strong_runner_scores() for v, no in posts}

    # Poll 1 at 10:03 JST: NAK R1 (10:05) is in T-3 (<=180s), not yet BET; HSN/CKY not due yet
    res_p1 = pl.score_live_day(
        RACE_DAY,
        as_of_utc=_jst(10, 3),
        day_dir=day_dir,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores_by_race,
    )
    assert res_p1["appended_count"] > 0
    assert {t["race_id"] for t in res_p1["tickets"]} == {_rid("NAK", 1)}
    assert {t["pass_horizon"] for t in res_p1["tickets"]} == {"T-3"}

    # Poll 2 at 11:00 JST: all 6 races across NAK, HSN, CKY have passed both T-3 and BET cutoffs
    res_p2 = pl.score_live_day(
        RACE_DAY,
        as_of_utc=_jst(11, 0),
        day_dir=day_dir,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores_by_race,
    )
    log_path = pl.playbook_log_path(RACE_DAY)
    assert log_path == data_dir / "shadow" / "playbook" / f"{RACE_DAY.isoformat()}.jsonl"
    verified = pl.verify_playbook_log(log_path)

    venues_logged = {r["venue"] for r in verified}
    horizons_logged = {r["pass_horizon"] for r in verified}
    pools_logged = {r["pool"] for r in verified}
    assert venues_logged == set(THREE_VENUES)
    assert horizons_logged == {"T-3", "BET"}
    assert pools_logged <= LOCKED_POOLS
    assert not (pools_logged & EXCLUDED_POOLS)
    assert res_p2["appended_count"] > 0

    # Re-polling at the exact same timestamp is 100% idempotent
    res_p3 = pl.score_live_day(
        RACE_DAY,
        as_of_utc=_jst(11, 0),
        day_dir=day_dir,
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores_by_race,
    )
    assert res_p3["appended_count"] == 0
    assert len(pl.verify_playbook_log(log_path)) == len(verified)


# ------------------------------------------------------------------ 8. Shadow log chain & D21


def _sample_record(
    *,
    race_id: str,
    pass_horizon: str = "T-3",
    pool: str = "WIN",
    ticket_key: str = "h01",
    stake_yen: int = 2_500,
) -> dict[str, Any]:
    return {
        "race_id": race_id,
        "race_date": RACE_DAY.isoformat(),
        "venue": race_id.split(":")[2],
        "race_no": int(race_id.split(":")[3]),
        "pass_horizon": pass_horizon,
        "pool": pool,
        "ticket_key": ticket_key,
        "combination": "1" if pool in ("WIN", "PLACE") else "1,2",
        "stake_yen": stake_yen,
        "odds": 4.2,
        "ev_meta_post": 1.18,
        "se_meta_est": 0.02,
        "r_lcb": 1.18,
        "payout_rate_race": 0.80 if pool in ("WIN", "PLACE") else 0.775,
        "v_hat_pool": 200_000_000.0,
        "policy": "aggressive",
        "max_stake_yen": 10_000,
        "as_of_utc": _jst(10, 2).isoformat(),
        "board_timestamp_utc": _jst(10, 2).isoformat(),
    }


def test_shadow_log_hash_chain_idempotency_and_tamper_detection(data_dir: Path) -> None:
    """Hash-chained shadow log links `prev_sha256` -> `record_sha256`, deduplicates re-polls
    idempotently, and detects payload, link, hash, and deletion tampering."""
    log_path = pl.playbook_log_path(RACE_DAY)
    assert log_path == data_dir / "shadow" / "playbook" / f"{RACE_DAY.isoformat()}.jsonl"

    r1 = _sample_record(race_id=_rid("NAK", 1), pass_horizon="T-3", pool="WIN", ticket_key="h01")
    r2 = _sample_record(
        race_id=_rid("NAK", 1),
        pass_horizon="T-3",
        pool="BRACKET_QUINELLA",
        ticket_key="b1-2",
        stake_yen=1_200,
    )
    r3 = _sample_record(
        race_id=_rid("NAK", 1),
        pass_horizon="BET",
        pool="QUINELLA",
        ticket_key="h01-h02",
        stake_yen=800,
    )

    added_1 = pl.append_playbook_records(log_path, [r1, r2])
    assert len(added_1) == 2

    # Idempotent re-poll with duplicate r1, r2 + one new r3 appends ONLY r3
    added_2 = pl.append_playbook_records(log_path, [r1, r2, r3])
    assert len(added_2) == 1
    assert added_2[0]["ticket_key"] == "h01-h02"

    # Full duplicate re-poll writes nothing
    raw_before = log_path.read_bytes()
    added_3 = pl.append_playbook_records(log_path, [r1, r2, r3])
    assert added_3 == []
    assert log_path.read_bytes() == raw_before

    # Verify chain structure directly from JSONL lines
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert lines[0]["prev_sha256"] == ZERO_SHA
    for i, entry in enumerate(lines):
        assert len(entry["record_sha256"]) == 64
        int(entry["record_sha256"], 16)
        if i > 0:
            assert entry["prev_sha256"] == lines[i - 1]["record_sha256"]

    verified = pl.verify_playbook_log(log_path)
    assert len(verified) == 3

    # Tamper detection cases
    tamper_cases = ("payload_stake", "broken_prev_sha", "modified_record_sha", "deleted_middle")
    for mode in tamper_cases:
        tampered_path = data_dir / "shadow" / "playbook" / f"tampered-{mode}.jsonl"
        mod_lines = copy.deepcopy(lines)
        if mode == "payload_stake":
            mod_lines[1]["stake_yen"] = 9_900
        elif mode == "broken_prev_sha":
            mod_lines[2]["prev_sha256"] = "f" * 64
        elif mode == "modified_record_sha":
            bad = "0" if mod_lines[0]["record_sha256"][0] != "0" else "1"
            mod_lines[0]["record_sha256"] = bad + mod_lines[0]["record_sha256"][1:]
        elif mode == "deleted_middle":
            mod_lines = [mod_lines[0], mod_lines[2]]
        tampered_path.write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in mod_lines) + "\n",
            encoding="utf-8",
        )
        with pytest.raises((pl.PlaybookLogTampered, ValueError)):
            pl.verify_playbook_log(tampered_path)


def test_shadow_log_refuses_in_repo_path_d21(data_dir: Path) -> None:
    """D21 repository guard: writing or targeting a shadow log inside the git repo raises
    `LicensedOutputInRepo` and writes no file."""
    repo = env.repo_root()
    in_repo_direct = repo / "shadow_playbook_should_not_exist.jsonl"
    in_repo_traversal = data_dir / ".." / ".." / repo.name / "shadow_traversal_test.jsonl"
    rec = _sample_record(race_id=_rid("NAK", 1))

    for bad_path in (in_repo_direct, in_repo_traversal):
        if bad_path.resolve().is_relative_to(repo.resolve()):
            with pytest.raises(LicensedOutputInRepo):
                pl.append_playbook_records(bad_path, [rec])
            assert not bad_path.exists()

    # Also verified via score_live_day
    _write_synthetic_bundle(data_dir)
    day_dir, _ = _setup_three_venue_day(data_dir)
    with pytest.raises(LicensedOutputInRepo):
        pl.score_live_day(
            RACE_DAY,
            as_of_utc=_jst(10, 3),
            day_dir=day_dir,
            log_path=in_repo_direct,
        )
    assert not in_repo_direct.exists()


# ------------------------------------------------------------------ 9. /best-bets integration


def test_best_bets_attaches_playbook_tickets_and_stays_compatible_when_absent(
    data_dir: Path,
) -> None:
    """`best_bets.build_best_bets` preserves 100% backward compatibility when no playbook bundle
    exists, and attaches `playbook_tickets` across NAK/HSN/CKY when configured/present."""
    day_dir, posts = _setup_three_venue_day(data_dir)

    # 1. Backward compatibility: no bundle exists -> no error, all standard keys intact
    now_nak = posts[("NAK", 1)] - timedelta(seconds=60)  # upcoming (post > now), past T-3 & BET
    payload_absent = best_bets.build_best_bets(
        RACE_DAY,
        venue="NAK",
        leaderboard=[],
        models=None,
        now=lambda: now_nak,
        day_dir=day_dir,
    )
    for expected_key in (
        "race_date",
        "venue",
        "race",
        "checkpoint_min",
        "frozen",
        "measured_at",
        "best_bets",
        "unmatched",
        "by_pool",
        "plans",
    ):
        assert expected_key in payload_absent
    assert payload_absent["race"]["race_id"] == _rid("NAK", 1)
    assert payload_absent.get("playbook_tickets", []) == []

    # 2. Bundle present (both default env discovery and explicit playbook_bundle= argument)
    bundle_dir = _write_synthetic_bundle(data_dir)

    for venue in THREE_VENUES:
        now_v = posts[(venue, 1)] - timedelta(seconds=60)
        payload = best_bets.build_best_bets(
            RACE_DAY,
            venue=venue,
            leaderboard=[],
            models=None,
            now=lambda t=now_v: t,
            day_dir=day_dir,
            playbook_bundle=bundle_dir,
        )
        assert "playbook_tickets" in payload
        tickets = payload["playbook_tickets"]
        assert isinstance(tickets, list)
        assert tickets, f"expected upcoming playbook_tickets for venue {venue}"
        for ticket in tickets:
            assert ticket["venue"] == venue
            assert ticket["pass_horizon"] in {"T-3", "BET"}
            assert ticket["pool"] in LOCKED_POOLS
            assert ticket["pool"] not in EXCLUDED_POOLS
            assert 100 <= int(ticket["stake_yen"]) <= 20_000
            assert int(ticket["stake_yen"]) % 100 == 0
        # Existing payload structure stays intact
        assert payload["race"]["race_id"] == _rid(venue, 1)
        assert isinstance(payload["best_bets"], list)
        assert isinstance(payload["plans"], list)

    # Default auto-discovery from $HORSETRACK_DATA_DIR without passing playbook_bundle=
    auto_payload = best_bets.build_best_bets(
        RACE_DAY,
        venue="NAK",
        leaderboard=[],
        models=None,
        now=lambda: now_nak,
        day_dir=day_dir,
    )
    assert auto_payload.get("playbook_tickets"), (
        "expected default $HORSETRACK_DATA_DIR playbook bundle to populate playbook_tickets"
    )


# --------------------------------------------------------------------------- 10. CLI & D19


def test_cli_playbook_live_dry_run_shadow_log_caps_and_d19_immutability(data_dir: Path) -> None:
    """CLI `horsetrack japan playbook-live` supports `--dry-run`, `--policy`, `--max-stake-yen`
    10000/20000, shadow log chaining + idempotency, D21 repo guard, and leaves `betting.yaml`
    and `pat.py` untouched (D19)."""
    repo = env.repo_root()
    betting_yaml = repo / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
    pat_py = repo / "src" / "horsetrack" / "countries" / "japan" / "bets" / "pat.py"
    betting_sha_before = _sha256_file(betting_yaml)
    pat_sha_before = _sha256_file(pat_py)

    _write_synthetic_bundle(data_dir)
    day_dir, _ = _setup_three_venue_day(data_dir)
    runner = CliRunner()
    as_of_iso = _jst(11, 0).isoformat()
    default_log = data_dir / "shadow" / "playbook" / f"{RACE_DAY.isoformat()}.jsonl"

    # 1. Dry run: exit 0, valid JSON tickets across 3 venues, writes NO shadow log file
    r_dry = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "aggressive",
            "--max-stake-yen",
            "10000",
            "--day-dir",
            str(day_dir),
            "--dry-run",
        ],
    )
    assert r_dry.exit_code == 0, r_dry.output
    dry_payload = json.loads(r_dry.output)
    assert dry_payload["dry_run"] is True
    assert dry_payload["tickets"]
    assert {t["venue"] for t in dry_payload["tickets"]} == set(THREE_VENUES)
    assert not default_log.exists()

    # 2. Live shadow-log write at ¥10,000 cap
    r_10k = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "aggressive",
            "--max-stake-yen",
            "10000",
            "--day-dir",
            str(day_dir),
        ],
    )
    assert r_10k.exit_code == 0, r_10k.output
    assert default_log.is_file()
    chain_10k = pl.verify_playbook_log(default_log)
    assert chain_10k
    assert all(100 <= r["stake_yen"] <= 10_000 and r["stake_yen"] % 100 == 0 for r in chain_10k)
    assert {r["pool"] for r in chain_10k} <= LOCKED_POOLS

    # 3. Idempotent re-poll writes zero duplicates
    r_repoll = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "aggressive",
            "--max-stake-yen",
            "10000",
            "--day-dir",
            str(day_dir),
        ],
    )
    assert r_repoll.exit_code == 0, r_repoll.output
    assert json.loads(r_repoll.output)["appended_count"] == 0
    assert len(pl.verify_playbook_log(default_log)) == len(chain_10k)

    # 4. Separate log at ¥20,000 cap + flat_1000 policy smoke check
    log_20k = data_dir / "shadow" / "playbook" / f"{RACE_DAY.isoformat()}-20k.jsonl"
    r_20k = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "aggressive",
            "--max-stake-yen",
            "20000",
            "--day-dir",
            str(day_dir),
            "--log-path",
            str(log_20k),
        ],
    )
    assert r_20k.exit_code == 0, r_20k.output
    chain_20k = pl.verify_playbook_log(log_20k)
    assert chain_20k
    assert all(100 <= r["stake_yen"] <= 20_000 and r["stake_yen"] % 100 == 0 for r in chain_20k)

    r_flat = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "flat_1000",
            "--max-stake-yen",
            "10000",
            "--day-dir",
            str(day_dir),
            "--dry-run",
        ],
    )
    assert r_flat.exit_code == 0, r_flat.output
    flat_tickets = json.loads(r_flat.output)["tickets"]
    assert flat_tickets and all(t["stake_yen"] == 1_000 for t in flat_tickets)

    # 5. D21 guard on CLI `--log-path` inside repository
    bad_log = repo / "cli_playbook_in_repo_forbidden.jsonl"
    r_bad = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--day-dir",
            str(day_dir),
            "--log-path",
            str(bad_log),
        ],
    )
    assert r_bad.exit_code != 0
    assert not bad_log.exists()

    # 6. D19 immutability: betting.yaml and pat.py untouched
    assert _sha256_file(betting_yaml) == betting_sha_before
    assert _sha256_file(pat_py) == pat_sha_before


def test_kappa_lcb_override_race_day_board_and_cli(data_dir: Path) -> None:
    """`kappa_lcb` / `--kappa-lcb` overrides bundle `live_spec['recommended']['kappa_lcb']` across
    `score_live_race`, `score_live_day`, `best_bets.build_best_bets`, and `playbook-live` CLI,
    remaining 100% backward-compatible when omitted and rejecting negative/non-finite values."""
    bundle_dir = _write_synthetic_bundle(data_dir)
    bundle = pl.load_playbook_bundle(bundle_dir)
    day_dir, posts = _setup_three_venue_day(data_dir)
    post = posts[("NAK", 1)]
    rid = _rid("NAK", 1)
    meta = _default_race_meta(rid)
    rows = _build_race_odds_rows(rid, post - timedelta(seconds=185))
    scores = _strong_runner_scores()

    slips_default = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        policy="aggressive",
        max_stake_yen=10_000,
        runner_scores=scores,
        race_meta=meta,
    )
    slips_k05 = pl.score_live_race(
        rid,
        post_utc=post,
        odds_rows=rows,
        bundle=bundle,
        pass_horizon="T-3",
        as_of_utc=post - timedelta(seconds=180),
        policy="aggressive",
        max_stake_yen=10_000,
        kappa_lcb=0.5,
        runner_scores=scores,
        race_meta=meta,
    )
    assert slips_default and slips_k05
    assert all(s["kappa_lcb"] == pytest.approx(0.0) for s in slips_default)
    assert all(s["kappa_lcb"] == pytest.approx(0.5) for s in slips_k05)

    for s0, s5 in zip(
        sorted(slips_k05, key=lambda x: (x["pool"], x["ticket_key"])),
        sorted(
            [
                x
                for x in slips_default
                if (x["pool"], x["ticket_key"]) in {(y["pool"], y["ticket_key"]) for y in slips_k05}
            ],
            key=lambda x: (x["pool"], x["ticket_key"]),
        ),
        strict=True,
    ):
        assert s0["r_lcb"] < s5["r_lcb"]
        assert s0["r_lcb"] == pytest.approx(s0["ev_meta_post"] - 0.5 * s0["se_meta_est"], abs=2e-5)
    assert sum(s["stake_yen"] for s in slips_k05) <= sum(s["stake_yen"] for s in slips_default)

    for bad_k in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            pl.score_live_race(
                rid,
                post_utc=post,
                odds_rows=rows,
                bundle=bundle,
                pass_horizon="T-3",
                as_of_utc=post - timedelta(seconds=180),
                kappa_lcb=bad_k,  # type: ignore[arg-type]
                runner_scores=scores,
                race_meta=meta,
            )

    # Board pass-through
    now_nak = post - timedelta(seconds=60)
    board_k05 = best_bets.build_best_bets(
        RACE_DAY,
        venue="NAK",
        leaderboard=[],
        models=None,
        now=lambda: now_nak,
        day_dir=day_dir,
        playbook_bundle=bundle_dir,
        playbook_kappa_lcb=0.5,
    )
    assert board_k05["playbook_tickets"]
    assert all(t["kappa_lcb"] == pytest.approx(0.5) for t in board_k05["playbook_tickets"])

    # CLI `--kappa-lcb 0.5` & invalid negative rejection
    runner = CliRunner()
    as_of_iso = _jst(11, 0).isoformat()
    r_cli = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--policy",
            "aggressive",
            "--max-stake-yen",
            "10000",
            "--kappa-lcb",
            "0.5",
            "--day-dir",
            str(day_dir),
            "--dry-run",
        ],
    )
    assert r_cli.exit_code == 0, r_cli.output
    cli_payload = json.loads(r_cli.output)
    assert cli_payload["kappa_lcb"] == pytest.approx(0.5)
    assert cli_payload["tickets"]
    assert all(t["kappa_lcb"] == pytest.approx(0.5) for t in cli_payload["tickets"])

    r_bad_cli = runner.invoke(
        cli_app,
        [
            "japan",
            "playbook-live",
            "--date",
            RACE_DAY.isoformat(),
            "--as-of",
            as_of_iso,
            "--kappa-lcb",
            "-0.5",
            "--day-dir",
            str(day_dir),
            "--dry-run",
        ],
    )
    assert r_bad_cli.exit_code != 0
