"""Tests for ultra-low-latency PAT dual-deadline math, 1Hz 4-pool sentinel board reader, and
strictly paper-only 4-pool / multi-tab PAT benchmark harness (`pat bench`)."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from horsetrack.core import paths
from horsetrack.countries.japan.bets import pat
from horsetrack.countries.japan.jra import capture
from horsetrack.countries.japan.jra import official_pages as op

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pat_fakes import (  # noqa: E402
    SECRETS,
    SERVICES,
    FakeKeychain,
    jst,
)

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
DAY = date(2026, 12, 12)


def test_compute_dual_deadlines_steps_refill_back_from_fire_deadline() -> None:
    """Astra finding: D_refill must subtract refill_s from D_fire (not from C), so a refill
    completing at D_refill still leaves the full fire_s + safety_s budget before C."""
    post_utc = jst(DAY, 10, 0, 0)
    dl = pat.compute_dual_deadlines(
        post_utc,
        close_s=60,
        margin_s=8,
        fire_s=4.5,
        refill_s=6.0,
        safety_s=5.5,
    )
    assert dl.close_utc == jst(DAY, 9, 59, 0)
    # max(margin_s=8, fire_s + safety_s = 10.0) = 10.0s before C -> 09:58:50
    assert dl.fire_deadline_utc == jst(DAY, 9, 58, 50)
    # D_refill = D_fire - 6.0s -> 09:58:44 (NOT C - 6.0s!)
    assert dl.refill_deadline_utc == jst(DAY, 9, 58, 44)
    assert dl.refill_deadline_utc < dl.fire_deadline_utc < dl.close_utc < post_utc

    # Configured margin_s=20 dominates when fire_s + safety_s = 7.0 < 20
    dl_default = pat.compute_dual_deadlines(
        post_utc,
        close_s=60,
        margin_s=20,
        fire_s=3.0,
        refill_s=5.0,
        safety_s=4.0,
    )
    assert dl_default.fire_deadline_utc == jst(DAY, 9, 58, 40)
    assert dl_default.refill_deadline_utc == jst(DAY, 9, 58, 35)

    with pytest.raises(ValueError, match="aware"):
        pat.compute_dual_deadlines(datetime(2026, 12, 12, 1, 0))


def test_basket_ticket_canonicalizes_locked_4_pools_and_rejects_exotics() -> None:
    rid = "jra:2026-12-12:NAK:01"
    t_win = pat.BasketTicket(rid, "WIN", "07", 500)
    assert (t_win.pool, t_win.combination, t_win.stake_yen) == ("WIN", "7", 500)

    t_pl = pat.BasketTicket(rid, "PLACE", "12", 1200)
    assert (t_pl.pool, t_pl.combination, t_pl.stake_yen) == ("PLACE", "12", 1200)

    # Same-bracket ゾロ目 (2-2) is legal in BRACKET_QUINELLA, reversed brackets canonicalize
    t_wk_same = pat.BasketTicket(rid, "BRACKET_QUINELLA", "2,2", 300)
    assert t_wk_same.combination == "2-2"
    t_wk_rev = pat.BasketTicket(rid, "BRACKET_QUINELLA", "7－3", 400)
    assert t_wk_rev.combination == "3-7"

    # QUINELLA canonicalizes distinct horses and refuses same-horse pairs
    t_qn = pat.BasketTicket(rid, "QUINELLA", "14,05", 1000)
    assert t_qn.combination == "5-14"
    with pytest.raises(pat.PatError, match="distinct"):
        pat.BasketTicket(rid, "QUINELLA", "5-5", 100)

    # Disallowed high-variance pools fail closed
    for bad_pool in ("WIDE", "QUINELLA_PLACE", "TRIO", "FORECAST", "TIERCE"):
        with pytest.raises(pat.PatError, match="pool"):
            pat.BasketTicket(rid, bad_pool, "1-2", 100)

    # Invalid stake grid fails closed
    with pytest.raises(pat.PatError, match="stake"):
        pat.BasketTicket(rid, "WIN", "1", 150)


def test_parse_basket_row_and_multiset_mismatch_verification() -> None:
    rid = "jra:2026-12-12:NAK:11"
    close = jst(DAY, 15, 24)
    rows = [
        ("1 / 通常 中山（土）11R 単勝 07 締切時刻：15:24", 15),
        ("2 / 通常 中山（土）11R 複勝 12 締切時刻：15:24", 8),
        ("3 / 通常 中山（土）11R 枠連 2－2 締切時刻：15:24", 5),
        ("4 / 通常 中山（土）11R 馬連 05 - 14 締切時刻：15:24", 10),
    ]
    parsed = tuple(pat._parse_basket_row(text, units, DAY) for text, units in rows)
    assert [(line.race_id, line.pool, line.combination, line.stake_yen) for line in parsed] == [
        (rid, "WIN", "7", 1500),
        (rid, "PLACE", "12", 800),
        (rid, "BRACKET_QUINELLA", "2-2", 500),
        (rid, "QUINELLA", "5-14", 1000),
    ]
    assert all(line.close_utc == close for line in parsed)

    shown = pat.BasketShown(lines=parsed, total_yen=3800, close_utc=close)
    # Reversed ticket order still matches exact multiset
    intended = [
        pat.BasketTicket(rid, "QUINELLA", "5-14", 1000),
        pat.BasketTicket(rid, "BRACKET_QUINELLA", "2-2", 500),
        pat.BasketTicket(rid, "PLACE", "12", 800),
        pat.BasketTicket(rid, "WIN", "7", 1500),
    ]
    assert pat._basket_mismatch(shown, intended, close_utc=close) is None

    # Wrong total fails closed
    bad_total = pat.BasketShown(lines=parsed, total_yen=3700, close_utc=close)
    assert "total" in (pat._basket_mismatch(bad_total, intended, close_utc=close) or "")

    # Missing or altered line fails closed
    wrong_ticket = [*intended[:-1], pat.BasketTicket(rid, "WIN", "8", 1500)]
    assert "lines" in (pat._basket_mismatch(shown, wrong_ticket, close_utc=close) or "")

    # Close time mismatch (>30s) fails closed
    assert "締切時刻" in (pat._basket_mismatch(shown, intended, close_utc=jst(DAY, 15, 20)) or "")


def test_paper_basket_driver_is_structurally_unable_to_submit_even_when_armed(
    tmp_path, monkeypatch
) -> None:
    """Astra & Fable safety rule: PaperBasketDriver must not expose submit() or reference
    purchase/purchase_ok selectors, and pat bench stays paper-only even if an arm file exists."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    # Write a real arm file for DAY to prove paper benchmark ignores arming and cannot buy
    pat.arm_day(DAY, now=jst(DAY, 8, 0))
    assert pat.is_armed(DAY, now=jst(DAY, 8, 5))

    assert not hasattr(pat.PaperBasketDriver, "submit")
    src = inspect.getsource(pat.PaperBasketDriver)
    assert 'SELECTORS["purchase"]' not in src
    assert "SELECTORS['purchase']" not in src
    assert 'SELECTORS["purchase_ok"]' not in src
    assert "SELECTORS['purchase_ok']" not in src


def test_jra_multipool_sentinel_polls_1hz_win_place_and_fetches_pairs_only_on_new_stamp(
    monkeypatch,
) -> None:
    """Verify sentinel reader fetches all 4 pools on cold start, then polls ONLY WIN+PLACE (1 req)
    when the minute stamp has not changed, and fetches BRACKET_QUINELLA+QUINELLA (+2 reqs) the
    instant WIN+PLACE advances to a newer minute stamp (or if a pair pool lagged behind)."""
    calls: list[tuple[str, ...]] = []
    stamp_t4 = jst(DAY, 9, 46)
    stamp_t3 = jst(DAY, 9, 47)
    state = {"wp_stamp": stamp_t4, "pair_stamp": stamp_t4}

    class DummyFetcher:
        requests_sent = 0

    def fake_capture_meeting(
        fetcher: Any,
        race_date: date,
        venue: str,
        pools: tuple[str, ...],
        *,
        races: list[int] | None = None,
        links: Any = None,
        raw_pages: str | None = None,
        **_: Any,
    ) -> capture.MeetingCapture:
        pool_tup = tuple(pools)
        calls.append(pool_tup)
        if links is not None and (race_date, venue, 1) not in links:
            links[(race_date, venue, 1)] = {
                p: op.Link("/JRADB/accessO.html", f" mock_{p}/AA") for p in pat.BENCH_POOLS
            }
        rid = capture.race_id(race_date, venue, 1)
        now_utc = jst(DAY, 9, 48, 30)
        rows: list[dict[str, Any]] = []
        n_reqs = 1 if set(pool_tup) <= {"WIN", "PLACE"} else (2 if len(pool_tup) == 2 else 3)
        fetcher.requests_sent += n_reqs
        for p in pool_tup:
            st = state["wp_stamp"] if p in ("WIN", "PLACE") else state["pair_stamp"]
            rows.append(
                {
                    "race_id": rid,
                    "pool": p,
                    "combination": "1" if p in ("WIN", "PLACE") else "1-2",
                    "odds": 3.5,
                    "odds_hi": 1.8 if p == "PLACE" else None,
                    "source_update_utc": st,
                    "fetched_utc": now_utc,
                    "snapshot_utc": now_utc,
                    "status_raw": None,
                }
            )
        return capture.MeetingCapture(rows=rows, snapshot_utc=now_utc, requests=n_reqs)

    monkeypatch.setattr(capture, "capture_meeting", fake_capture_meeting)
    reader = pat.jra_multipool_sentinel(DummyFetcher(), DAY, "NAK", 1)

    # 1) Cold start: fetches all 4 locked pools at once
    b1 = reader()
    assert b1.stamp_utc == stamp_t4
    assert b1.pair_refreshed is True
    assert {r["pool"] for r in b1.rows} == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}
    assert len(calls) == 1

    # 2) Next 1Hz poll with unchanged stamp_t4: ONLY polls ("WIN", "PLACE"), zero pair fetches!
    b2 = reader()
    assert b2.stamp_utc == stamp_t4
    assert b2.pair_refreshed is False
    assert calls[-1] == ("WIN", "PLACE")
    assert len(calls) == 2
    assert {r["pool"] for r in b2.rows} == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}

    # 3) WIN+PLACE stamp advances to stamp_t3, while pair_stamp lags by 1 tick at stamp_t4:
    state["wp_stamp"] = stamp_t3
    b3 = reader()
    assert calls[-2:] == [("WIN", "PLACE"), ("BRACKET_QUINELLA", "QUINELLA")]
    assert b3.pair_refreshed is True
    # Effective synchronized 4-pool stamp stays conservative (min across pools = stamp_t4)
    assert b3.stamp_utc == stamp_t4

    # 4) Next tick: pair_stamp catches up to stamp_t3 -> sentinel detects pair lag and refreshes!
    state["pair_stamp"] = stamp_t3
    b4 = reader()
    assert calls[-2:] == [("WIN", "PLACE"), ("BRACKET_QUINELLA", "QUINELLA")]
    assert b4.pair_refreshed is True
    assert b4.stamp_utc == stamp_t3


def test_pat_bench_cli_runs_paper_suite_masks_secrets_and_writes_report(
    tmp_path, monkeypatch
) -> None:
    """Verify `horsetrack japan bets pat bench` runs paper-only basket & multi-tab trials, scrubs
    any echoed credentials, writes JSON under $HORSETRACK_DATA_DIR/bets/pat-bench/, and never
    submits."""
    data_dir = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)

    cancelled_tabs: list[int] = []

    class FakeBenchDriver:
        def __init__(self, base_url: str = pat.PAT_BASE_URL, *, headless: bool = False):
            self.headless = headless
            self._credentials: pat.Credentials | None = None
            self.tabs = 1
            self._baskets: dict[int, list[pat.BasketTicket]] = {0: []}

        def __enter__(self) -> FakeBenchDriver:
            return self

        def __exit__(self, *exc: object) -> None:
            self.close()

        def close(self) -> None:
            self._credentials = None

        def login(self, credentials: pat.Credentials) -> None:
            self._credentials = credentials

        def new_tab(self) -> int:
            idx = self.tabs
            self.tabs += 1
            self._baskets[idx] = []
            return idx

        def probe_pool_shapes(self, race_id: str, *, tab: int = 0) -> dict[str, str]:
            assert self._credentials is not None
            raw = f"pool inputs for {race_id} user={SECRETS['inet_id']} pin={SECRETS['pin']}"
            return {p: pat._scrub(raw, self._credentials) for p in pat.BENCH_POOLS}

        def open_race_card(self, race_id: str, *, tab: int = 0) -> None:
            self._baskets.setdefault(tab, [])

        def fill_ticket(self, ticket: pat.BasketTicket, *, tab: int = 0) -> None:
            self._baskets.setdefault(tab, []).append(ticket)

        def reach_basket_confirm(self, total_yen: int, *, tab: int = 0) -> pat.BasketShown:
            close = jst(DAY, 9, 59)
            lines = tuple(
                pat.BasketLineShown(
                    race_id=t.race_id,
                    pool=t.pool,
                    combination=t.combination,
                    stake_yen=t.stake_yen,
                    close_utc=close,
                )
                for t in self._baskets.get(tab, [])
            )
            return pat.BasketShown(lines=lines, total_yen=total_yen, close_utc=close)

        def reload_tab(self, *, tab: int = 0) -> None:
            pass

        def cancel_basket(self, *, tab: int = 0) -> None:
            self._baskets[tab] = []
            cancelled_tabs.append(tab)

    monkeypatch.setattr(pat, "PaperBasketDriver", FakeBenchDriver)

    runner = CliRunner()
    res = runner.invoke(
        pat.pat_app,
        [
            "bench",
            "--day",
            DAY.isoformat(),
            "--venue",
            "NAK",
            "--venue",
            "HSN",
            "--race",
            "1",
            "--reps",
            "2",
            "--headless",
        ],
    )
    assert res.exit_code == 0, res.output
    bench_files = sorted((data_dir / "bets" / "pat-bench").glob(f"{DAY.isoformat()}*.json"))
    assert len(bench_files) == 1
    payload = json.loads(bench_files[0].read_text(encoding="utf-8"))
    dumped = json.dumps(payload, ensure_ascii=False)
    for sec in SECRETS.values():
        assert sec not in dumped
        assert sec not in res.output
    assert payload["paper_only"] is True
    assert set(payload["pool_shapes"]) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}
    assert set(payload["basket_latencies_ms"]) >= {"K1", "K2", "K4", "K6"}
    assert payload["multi_tab"]["tabs_tested"] == 2
    assert payload["multi_tab"]["isolation"] == "tab_isolated"
    assert len(cancelled_tabs) >= 8
