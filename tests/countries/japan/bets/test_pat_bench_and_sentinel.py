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

    # TRIO canonicalizes 3 distinct horses in ascending order and refuses duplicates
    t_tr = pat.BasketTicket(rid, "TRIO", "12, 03, 07", 200)
    assert (t_tr.pool, t_tr.combination, t_tr.stake_yen) == ("TRIO", "3-7-12", 200)
    assert pat.basket_to_log_combination(t_tr.combination) == "3,7,12"
    with pytest.raises(pat.PatError, match="distinct"):
        pat.BasketTicket(rid, "TRIO", "3-3-7", 100)

    # Disallowed / unwired exotic pools fail closed
    for bad_pool in ("WIDE", "QUINELLA_PLACE", "FORECAST", "TIERCE"):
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
        ("5 / 通常 中山（土）11R ３連複 03－07－12 締切時刻：15:24", 3),
    ]
    parsed = tuple(pat._parse_basket_row(text, units, DAY) for text, units in rows)
    assert [(line.race_id, line.pool, line.combination, line.stake_yen) for line in parsed] == [
        (rid, "WIN", "7", 1500),
        (rid, "PLACE", "12", 800),
        (rid, "BRACKET_QUINELLA", "2-2", 500),
        (rid, "QUINELLA", "5-14", 1000),
        (rid, "TRIO", "3-7-12", 300),
    ]
    assert all(line.close_utc == close for line in parsed)

    # Half-width 3連複 and kanji 三連複 also parse identically
    row_hw = pat._parse_basket_row("中山11R 3連複 12-3-7 締切時刻：15:24", 2, DAY)
    row_kj = pat._parse_basket_row("中山11R 三連複 12-3-7 締切時刻：15:24", 2, DAY)
    assert row_hw.combination == "3-7-12"
    assert row_kj.combination == "3-7-12"

    shown = pat.BasketShown(lines=parsed, total_yen=4100, close_utc=close)
    # Reversed ticket order still matches exact multiset
    intended = [
        pat.BasketTicket(rid, "TRIO", "3-7-12", 300),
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

    # 1) Cold start: fetches the default 4 tier-1 locked pools at once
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
    assert set(payload["pool_shapes"]) == {
        "WIN",
        "PLACE",
        "BRACKET_QUINELLA",
        "QUINELLA",
        "TRIO",
    }
    assert set(payload["basket_latencies_ms"]) >= {"K1", "K2", "K4", "K6"}
    assert payload["multi_tab"]["tabs_tested"] == 2
    assert payload["multi_tab"]["isolation"] == "tab_isolated"
    assert len(cancelled_tabs) >= 8


def test_placer_attempt_basket_5pool_paper_armed_guardrails_and_history(
    tmp_path, monkeypatch
) -> None:
    """`Placer.attempt_basket` executes 5-pool (`WIN`, `PLACE`, `BRACKET_QUINELLA`, `QUINELLA`,
    `TRIO`) baskets with full D19 guardrails:
    1. Multi-pool `parse_history` parses multi-line single-receipt `投票内容照会` blocks across all
       5 pools in canonical store comma format.
    2. Unarmed day: fills basket to confirm screen, verifies multiset + total + `締切時刻`, cancels
       without calling `submit()`, logs `paper` lines (`stake_deltas == 0`).
    3. Armed day without `placer_whitelist`: refuses before opening browser.
    4. Armed day with `placer_whitelist=('playbook_v4',)` writes durable `prepared` + `submitting`
       before `submit()`, verifies every line in `history()`, records `placed`, and trips the kill
       switch (`unconfirmed`) if any line is missing from `history()`."""
    from horsetrack.countries.japan.bets.log import PLACED, UNCONFIRMED, stake_deltas

    data_dir = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)

    # 1. Verify multi-line 5-pool parse_history
    hist_text = (
        "受付番号：0492 中山（土）9R\n"
        "  1. 単勝 07 1,500円\n"
        "  2. 複勝 12 800円\n"
        "  3. 枠連 2－2 500円\n"
        "  4. 馬連 05－14 1,000円\n"
        "  5. ３連複 03－07－12 300円\n"
    )
    parsed_hist = pat.parse_history(hist_text, DAY)
    rid = "jra:2026-12-12:NAK:09"
    assert [(p.receipt_no, p.race_id, p.pool, p.combination, p.stake_yen) for p in parsed_hist] == [
        ("0492", rid, "WIN", "7", 1500),
        ("0492", rid, "PLACE", "12", 800),
        ("0492", rid, "BRACKET_QUINELLA", "2,2", 500),
        ("0492", rid, "QUINELLA", "5,14", 1000),
        ("0492", rid, "TRIO", "3,7,12", 300),
    ]

    post_utc = jst(DAY, 14, 25, 0)
    close_utc = jst(DAY, 14, 24, 0)
    tickets = [
        pat.BasketTicket(rid, "WIN", "7", 1500),
        pat.BasketTicket(rid, "PLACE", "12", 800),
        pat.BasketTicket(rid, "BRACKET_QUINELLA", "2-2", 500),
        pat.BasketTicket(rid, "QUINELLA", "5-14", 1000),
        pat.BasketTicket(rid, "TRIO", "3-7-12", 300),
    ]

    class FakeClock:
        def __init__(self, at: datetime) -> None:
            self._now = at

        def now(self) -> datetime:
            return self._now

        def sleep(self, seconds: float) -> None:
            self._now = self._now + timedelta(seconds=float(seconds))

    class FakeArmedBasketDriver:
        def __init__(self) -> None:
            self.logged_in = False
            self.submitted = 0
            self.cancelled = 0
            self.staged: list[pat.BasketTicket] = []
            self.drop_last_in_history = False
            self.close_shown = close_utc

        def login(self, credentials: pat.Credentials) -> None:
            self.logged_in = True

        def open_race_card(self, race_id: str) -> None:
            self.staged = []

        def fill_basket_ticket(self, ticket: pat.BasketTicket) -> None:
            self.staged.append(ticket)

        def reach_basket_confirm(self, total_yen: int) -> pat.BasketShown:
            return pat.BasketShown(
                lines=tuple(
                    pat.BasketLineShown(
                        t.race_id, t.pool, t.combination, t.stake_yen, close_utc=self.close_shown
                    )
                    for t in self.staged
                ),
                total_yen=total_yen,
                close_utc=self.close_shown,
            )

        def submit(self) -> str:
            self.submitted += 1
            return "0492"

        def cancel(self) -> None:
            self.cancelled += 1
            self.staged = []

        def history(self) -> list[pat.Purchase]:
            items = list(parsed_hist)
            return items[:-1] if self.drop_last_in_history else items

        def close(self) -> None:
            pass

    clk = FakeClock(jst(DAY, 14, 22, 15))
    drv = FakeArmedBasketDriver()
    limits_unwhitelisted = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=(),
        min_stake_yen=100,
        max_stake_yen=4_000,
    )
    limits_whitelisted = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=("playbook_v4",),
        min_stake_yen=100,
        max_stake_yen=4_000,
    )

    # 2. Unarmed + whitelisted -> paper execution up to confirm screen, cancelled, zero stake
    placer_paper = pat.Placer(DAY, driver=drv, clock=clk, limits=limits_whitelisted)
    res_paper = placer_paper.attempt_basket(
        tickets, post_utc=post_utc, decision="playbook_v4", test=False
    )
    assert res_paper.outcome == "paper"
    assert drv.submitted == 0
    assert drv.cancelled == 1
    recs_after_paper = placer_paper._log().read()
    assert len(recs_after_paper) == 5
    assert sum(stake_deltas(recs_after_paper)) == 0

    # 3. Armed without whitelist -> refused before browser fill
    pat.arm_day(DAY, now=clk.now())
    placer_no_wl = pat.Placer(DAY, driver=drv, clock=clk, limits=limits_unwhitelisted)
    res_refused = placer_no_wl.attempt_basket(
        tickets, post_utc=post_utc, decision="playbook_v4", test=False
    )
    assert res_refused.outcome == "refused"
    assert "placer_whitelist" in (res_refused.reason or "")
    assert drv.submitted == 0

    # 4. Armed + whitelisted -> durable intent + submit + 5-line history verification -> placed
    placer_armed = pat.Placer(DAY, driver=drv, clock=clk, limits=limits_whitelisted)
    res_placed = placer_armed.attempt_basket(
        tickets, post_utc=post_utc, decision="playbook_v4", test=False
    )
    assert res_placed.outcome == PLACED
    assert res_placed.receipt_no == "0492"
    assert drv.submitted == 1
    recs_placed = placer_armed._log().read()
    assert sum(stake_deltas(recs_placed)) == 4100
    placed_lines = [r for r in recs_placed if r.get("attempt") == PLACED]
    assert len(placed_lines) == 5
    assert {r["pool"] for r in placed_lines} == {
        "WIN",
        "PLACE",
        "BRACKET_QUINELLA",
        "QUINELLA",
        "TRIO",
    }

    # Duplicate submission of already-placed basket is refused
    res_dup = placer_armed.attempt_basket(
        tickets, post_utc=post_utc, decision="playbook_v4", test=False
    )
    assert res_dup.outcome == "refused"
    assert drv.submitted == 1

    # 5. Missing line in 投票内容照会 trips kill switch and records unconfirmed
    rid2 = "jra:2026-12-12:NAK:10"
    drv.close_shown = jst(DAY, 14, 59, 0)
    drv.drop_last_in_history = True
    tickets_r10 = [pat.BasketTicket(rid2, "TRIO", "1-2-3", 200)]
    res_unconf = placer_armed.attempt_basket(
        tickets_r10, post_utc=jst(DAY, 15, 0, 0), decision="playbook_v4", test=False
    )
    assert res_unconf.outcome == UNCONFIRMED
    assert pat.kill_switch_path(DAY).exists()


def test_remote_arm_disarm_hot_switch_and_real_site_card_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify remote phone `pat arm --yes` / `pat disarm` lifecycle, per-race dynamic limit reload
    (`resolve_playbook_limits` enforcing on-disk `placer_whitelist` the instant a running unarmed
    loop is remotely armed, and reverting cleanly on remote disarm), and real-site `pw_890_i.cgi`
    course/race/method selectors."""
    from typer.testing import CliRunner

    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data_root))

    # 1. Real-site pw_890_i.cgi selectors & inline-close row parsing
    assert "vm.cSelectedCourseId" in pat.SELECTORS["venue_select"]
    assert "vm.oSelectedJgRn" in pat.SELECTORS["race_select"]
    assert "select#bet-basic-method" in pat.METHOD_SELECT
    assert "投票メニュー" in pat.SELECTORS["home"]
    assert "bBasicFlg" in pat._CLEAR_BOXES_JS

    # Real-site 購入予定リスト row places `締切時刻：HH:MM` between 式別 and zero-padded combination
    real_shape_win = pat._parse_basket_row(
        "1 中山（土）1R単勝 締切時刻：09:54 01 12.3 00円", 1, DAY
    )
    assert real_shape_win.race_id == "jra:2026-12-12:NAK:01"
    assert real_shape_win.pool == "WIN"
    assert real_shape_win.combination == "1"
    assert real_shape_win.stake_yen == 100
    assert real_shape_win.close_utc == jst(DAY, 9, 54, 0)

    real_shape_trio = pat._parse_basket_row(
        "2 阪神（土）1R３連複 締切時刻：10:04 02－07－11 45.0 00円", 3, DAY
    )
    assert real_shape_trio.race_id == "jra:2026-12-12:HSN:01"
    assert real_shape_trio.pool == "TRIO"
    assert real_shape_trio.combination == "2-7-11"
    assert real_shape_trio.stake_yen == 300

    # 2. Unarmed startup: paper rehearsal temporarily allows `playbook_v4` only while unarmed
    base_empty_wl = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        min_stake_yen=100,
        max_stake_yen=4_000,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=(),
        pools=pat.BENCH_POOLS,
    )
    monkeypatch.setattr(pat, "load_placer_limits", lambda: base_empty_wl)
    now_morning = jst(DAY, 9, 30, 0)
    lim_unarmed, armed_flag = pat.resolve_playbook_limits(
        DAY, decision="playbook_v4", now=now_morning
    )
    assert armed_flag is False
    assert "playbook_v4" in lim_unarmed.whitelist

    # 3. Remote phone `pat arm --yes`: hot-reloads on-disk whitelist (no paper leak!)
    runner = CliRunner()
    res_arm = runner.invoke(pat.pat_app, ["arm", "--day", DAY.isoformat(), "--yes"])
    assert res_arm.exit_code == 0, res_arm.output
    assert pat.is_armed(DAY, now=now_morning) is True

    lim_armed_empty, armed_flag2 = pat.resolve_playbook_limits(
        DAY, decision="playbook_v4", now=now_morning
    )
    assert armed_flag2 is True
    assert lim_armed_empty.whitelist == ()

    # Owner whitelists `playbook_v4` -> picked up dynamically without restarting process
    base_whitelisted = pat.replace(base_empty_wl, whitelist=("playbook_v4",))
    monkeypatch.setattr(pat, "load_placer_limits", lambda: base_whitelisted)
    lim_armed_ok, armed_flag3 = pat.resolve_playbook_limits(
        DAY, decision="playbook_v4", now=now_morning
    )
    assert armed_flag3 is True
    assert lim_armed_ok.whitelist == ("playbook_v4",)

    # 4. Remote phone `pat disarm --day 2026-12-12`: drops back to paper mode without kill switch
    res_disarm = runner.invoke(pat.pat_app, ["disarm", "--day", DAY.isoformat()])
    assert res_disarm.exit_code == 0, res_disarm.output
    assert pat.is_armed(DAY, now=now_morning) is False
    assert not pat.kill_switch_path(DAY).exists()

    # Idempotent second disarm
    res_disarm2 = runner.invoke(pat.pat_app, ["disarm", "--day", DAY.isoformat()])
    assert res_disarm2.exit_code == 0, res_disarm2.output


def test_live_ticket_and_result_board_parses_dividends_and_renders_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `parse_jra_official_dividends` (<dl> and <table> `払戻金` blocks across single, pair,
    and TRIO pools) and `refresh_live_board` / `pat board` rendering of placed vs paper tickets,
    settled payouts, pending exposure, and realized net P&L."""
    from typer.testing import CliRunner

    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data_root))

    rid_r1 = "jra:2026-12-12:NAK:01"
    rid_r2 = "jra:2026-12-12:NAK:02"
    synthetic_html = (
        '<div class="refund_area">'
        '<dl><dt>単勝</dt><dd><div class="line">'
        '<div class="num">5</div><div class="yen">420円</div></div></dd></dl>'
        "<dl><dt>複勝</dt><dd>"
        '<div class="line"><div class="num">5</div><div class="yen">170円</div></div>'
        '<div class="line"><div class="num">2</div><div class="yen">290円</div></div>'
        "</dd></dl>"
        '<dl><dt>枠連</dt><dd><div class="line">'
        '<div class="num">2 - 4</div><div class="yen">910円</div></div></dd></dl>'
        '<dl><dt>馬連</dt><dd><div class="line">'
        '<div class="num">5 - 2</div><div class="yen">1,580円</div></div></dd></dl>'
        '<dl><dt>3連複</dt><dd><div class="line">'
        '<div class="num">11 - 2 - 5</div><div class="yen">4,350円</div></div></dd></dl>'
        "</div>"
    )
    divs_r1 = pat.parse_jra_official_dividends(synthetic_html, rid_r1)
    by_pool = {(r["pool"], r["combination"]): r["dividend"] for r in divs_r1}
    assert by_pool[("WIN", "5")] == 420.0
    assert by_pool[("PLACE", "2")] == 290.0
    assert by_pool[("BRACKET_QUINELLA", "2,4")] == 910.0
    assert by_pool[("QUINELLA", "2,5")] == 1580.0
    assert by_pool[("TRIO", "2,5,11")] == 4350.0

    # Also verify Shift_JIS (cp932) raw JRADB bytes AND UTF-8 raw bytes parse identically
    divs_cp932 = pat.parse_jra_official_dividends(synthetic_html.encode("cp932"), rid_r1)
    divs_utf8 = pat.parse_jra_official_dividends(synthetic_html.encode("utf-8"), rid_r1)
    assert {(r["pool"], r["combination"]): r["dividend"] for r in divs_cp932} == by_pool
    assert {(r["pool"], r["combination"]): r["dividend"] for r in divs_utf8} == by_pool

    # Record 1 paper ticket, 2 placed R1 tickets (1 WON TRIO, 1 LOST WIN), and 1 pending R2 ticket
    limits = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        min_stake_yen=100,
        max_stake_yen=4_000,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=("playbook_v4",),
        pools=pat.BENCH_POOLS,
    )
    monkeypatch.setattr(pat, "load_placer_limits", lambda: limits)
    blog = pat.BetLog(
        pat.bet_log_path(DAY),
        day=DAY,
        limits=pat.Limits(
            day_cap_yen=None, flat_stake_yen=None, min_stake_yen=100, max_stake_yen=4_000
        ),
    )
    t_iso = jst(DAY, 9, 47, 0).isoformat()
    blog.record(
        {
            "race_id": rid_r1,
            "pool": "WIN",
            "combination": "5",
            "stake_yen": 300,
            "placed_utc": t_iso,
            "source": "placer",
            "attempt": "paper",
            "decision": "playbook_v4",
            "test": False,
        }
    )
    blog.record(
        {
            "race_id": rid_r1,
            "pool": "TRIO",
            "combination": "2,5,11",
            "stake_yen": 200,
            "placed_utc": t_iso,
            "source": "placer",
            "attempt": "placed",
            "decision": "playbook_v4",
            "test": False,
            "note": "受付番号 0912",
        }
    )
    blog.record(
        {
            "race_id": rid_r1,
            "pool": "WIN",
            "combination": "1",
            "stake_yen": 500,
            "placed_utc": t_iso,
            "source": "placer",
            "attempt": "placed",
            "decision": "playbook_v4",
            "test": False,
            "note": "受付番号 0912",
        }
    )
    blog.record(
        {
            "race_id": rid_r2,
            "pool": "BRACKET_QUINELLA",
            "combination": "1,3",
            "stake_yen": 400,
            "placed_utc": t_iso,
            "source": "placer",
            "attempt": "placed",
            "decision": "playbook_v4",
            "test": False,
            "note": "受付番号 0944",
        }
    )

    mirror = tmp_path / "mirror" / "board.md"
    payload, md_path = pat.refresh_live_board(
        DAY,
        dividends_rows=divs_r1,
        fetch_live_results=False,
        mirror_path=mirror,
        now=jst(DAY, 10, 10, 0),
    )
    ps = payload["placed_summary"]
    assert ps["n_tickets"] == 3
    assert ps["n_settled"] == 2
    assert ps["n_won"] == 1
    assert ps["n_pending"] == 1
    assert ps["total_staked_yen"] == 1_100
    assert ps["settled_staked_yen"] == 700
    assert ps["settled_paid_yen"] == 8_700  # 200 / 100 * 4350
    assert ps["realized_net_yen"] == 8_000
    assert md_path.is_file() and mirror.is_file()
    md_txt = md_path.read_text("utf-8")
    assert "PLACED #0912" in md_txt
    assert "**WON**" in md_txt and "**LOST**" in md_txt and "**PENDING**" in md_txt
    assert "+¥8,000" in md_txt

    runner = CliRunner()
    res_cli = runner.invoke(pat.pat_app, ["board", "--day", DAY.isoformat(), "--no-fetch-results"])
    assert res_cli.exit_code == 0, res_cli.output
    assert "HorseTrack Live Board" in res_cli.output


def test_adaptive_pass2_schedule_and_two_pass_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `compute_adaptive_pass2_schedule` (accounting for measured model compute p95, JRA
    sentinel HTTP p95, open-card PAT fill+confirm p95, submit click-to-receipt transmission, and
    strict `<= post - 66s` BET causality) and `execute_two_pass_race` (Pass 1 at T-3 for
    WIN/BRACKET_QUINELLA/TRIO + Pass 2 pre-positioned 1Hz polling with early T-2 fire or D_score
    deadline fire conditioned on Pass 1 `prior_t3_slips`)."""
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data_root))

    rid = "jra:2026-12-12:NAK:05"
    post_utc = jst(DAY, 12, 15, 0)
    sched_fast = pat.compute_adaptive_pass2_schedule(
        post_utc,
        close_s=60.0,
        t_model_compute_p95_s=0.35,
        t_sentinel_http_p95_s=0.45,
        t_pat_fill_confirm_p95_s=0.55,
        t_pat_submit_s=1.80,
        t_safety_s=3.65,
    )
    assert sched_fast.close_utc == post_utc - timedelta(seconds=60)
    assert (
        sched_fast.last_poll_deadline_utc
        < sched_fast.score_deadline_utc
        < sched_fast.fill_deadline_utc
        < sched_fast.click_deadline_utc
        <= post_utc - timedelta(seconds=66)
        < sched_fast.close_utc
    )

    # Slower model compute + PAT fill steps back score_deadline_utc and last_poll_deadline_utc
    sched_slow = pat.compute_adaptive_pass2_schedule(
        post_utc,
        close_s=60.0,
        t_model_compute_p95_s=1.80,
        t_sentinel_http_p95_s=0.90,
        t_pat_fill_confirm_p95_s=1.60,
        t_pat_submit_s=2.00,
        t_safety_s=3.50,
    )
    assert sched_slow.fill_deadline_utc < sched_fast.fill_deadline_utc
    assert sched_slow.score_deadline_utc < sched_fast.score_deadline_utc
    assert sched_slow.last_poll_deadline_utc < sched_fast.last_poll_deadline_utc

    # Two-pass live execution with pre-positioned card & early T-2 sentinel short-circuit
    from pat_fakes import FakeClock

    from horsetrack.countries.japan.bets.log import PLACED

    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)

    class FakeBasketDriver:
        def __init__(self, *, close_shown: datetime) -> None:
            self.close_shown = close_shown
            self._race_id: str | None = None
            self.staged: list[pat.BasketTicket] = []
            self._seq = 500
            self._purchases: list[pat.Purchase] = []

        def login(self, credentials: pat.Credentials) -> None:
            pass

        def open_race_card(self, race_id: str) -> None:
            self._race_id = race_id
            self.staged = []

        def fill_basket_ticket(self, ticket: pat.BasketTicket) -> None:
            self.staged.append(ticket)

        def reach_basket_confirm(self, total_yen: int) -> pat.BasketShown:
            return pat.BasketShown(
                lines=tuple(
                    pat.BasketLineShown(
                        t.race_id, t.pool, t.combination, t.stake_yen, close_utc=self.close_shown
                    )
                    for t in self.staged
                ),
                total_yen=total_yen,
                close_utc=self.close_shown,
            )

        def submit(self) -> str:
            self._seq += 1
            rec_no = f"{self._seq:04d}"
            for t in self.staged:
                self._purchases.append(
                    pat.Purchase(
                        t.race_id,
                        t.pool,
                        pat.basket_to_log_combination(t.combination),
                        t.stake_yen,
                        rec_no,
                    )
                )
            self.staged = []
            return rec_no

        def cancel(self) -> None:
            self.staged = []

        def history(self) -> list[pat.Purchase]:
            return list(self._purchases)

        def close(self) -> None:
            pass

    clk = FakeClock(jst(DAY, 12, 11, 50))
    drv = FakeBasketDriver(close_shown=jst(DAY, 12, 14, 0))
    limits = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        min_stake_yen=100,
        max_stake_yen=4_000,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=("playbook_v4",),
        pools=pat.BENCH_POOLS,
    )
    pat.arm_day(DAY, now=clk.now())
    placer = pat.Placer(DAY, driver=drv, clock=clk, limits=limits)

    open_calls: list[str] = []
    orig_open = drv.open_race_card

    def _tracked_open(r_id: str) -> None:
        open_calls.append(r_id)
        orig_open(r_id)

    drv.open_race_card = _tracked_open  # type: ignore[method-assign]

    seen_calls: list[tuple[str, int, int]] = []

    def _fake_scorer(
        r_id: str,
        *,
        pass_horizon: str,
        as_of_utc: datetime,
        odds_rows: list[dict[str, object]],
        prior_t3_slips: list[dict[str, object]] | None = None,
    ) -> list[dict[str, object]]:
        seen_calls.append((pass_horizon, len(odds_rows), len(prior_t3_slips or ())))
        if pass_horizon == "T-3":
            return [
                {
                    "race_id": r_id,
                    "pool": "WIN",
                    "ticket_key": "h01",
                    "combination": "1",
                    "horse_ids": "h01",
                    "stake_yen": 500,
                    "sd_ticket": 2.1,
                    "se_meta_est": 0.05,
                    "payout_rate_race": 0.80,
                },
                {
                    "race_id": r_id,
                    "pool": "TRIO",
                    "ticket_key": "1,2,3",
                    "combination": "1,2,3",
                    "horse_ids": "h01|h02|h03",
                    "stake_yen": 300,
                    "sd_ticket": 6.5,
                    "se_meta_est": 0.12,
                    "payout_rate_race": 0.75,
                },
            ]
        assert as_of_utc >= jst(DAY, 12, 13, 10)
        return [
            {
                "race_id": r_id,
                "pool": "QUINELLA",
                "ticket_key": "1,2",
                "combination": "1,2",
                "horse_ids": "h01|h02",
                "stake_yen": 400,
                "sd_ticket": 3.2,
                "se_meta_est": 0.07,
                "payout_rate_race": 0.775,
            }
        ]

    # Poll 1 sees T-3 stamp (12:12); Poll 2 lands T-2 stamp (12:13) -> instant fire!
    polls_seq = [
        pat.MultiPoolBoard(
            stamp_utc=jst(DAY, 12, 12, 0),
            rows=(
                {
                    "race_id": rid,
                    "pool": "QUINELLA",
                    "combination": "1,2",
                    "odds": 9.5,
                    "fetched_utc": jst(DAY, 12, 13, 5).isoformat(),
                    "source_update_utc": jst(DAY, 12, 12, 0).isoformat(),
                },
            ),
            requests=1,
            pair_refreshed=False,
        ),
        pat.MultiPoolBoard(
            stamp_utc=jst(DAY, 12, 13, 0),
            rows=(
                {
                    "race_id": rid,
                    "pool": "QUINELLA",
                    "combination": "1,2",
                    "odds": 10.4,
                    "fetched_utc": jst(DAY, 12, 13, 48).isoformat(),
                    "source_update_utc": jst(DAY, 12, 13, 0).isoformat(),
                },
            ),
            requests=3,
            pair_refreshed=True,
        ),
    ]
    poll_idx = [0]

    def _fake_sentinel() -> pat.MultiPoolBoard:
        clk.sleep(0.20)
        i = min(poll_idx[0], len(polls_seq) - 1)
        poll_idx[0] += 1
        if i == 0:
            clk.sleep(
                41.8
            )  # advance to 12:13:48 JST (T-1:12, past static T-1:20 but before D_click!)
        return polls_seq[i]

    attempts = pat.execute_two_pass_race(
        placer,
        race_id=rid,
        post_utc=post_utc,
        decision="playbook_v4",
        has_pass2=True,
        load_race_odds=lambda: [
            {
                "race_id": rid,
                "pool": "WIN",
                "combination": "1",
                "odds": 3.4,
                "fetched_utc": jst(DAY, 12, 11, 55).isoformat(),
                "source_update_utc": jst(DAY, 12, 11, 0).isoformat(),
            }
        ],
        score_pass=_fake_scorer,
        sentinel_reader=_fake_sentinel,
        tracker=pat.AdaptiveLatencyTracker(),
    )
    assert len(attempts) == 2
    assert attempts[0].outcome == PLACED and attempts[0].total_yen == 800
    assert attempts[1].outcome == PLACED and attempts[1].total_yen == 400
    # Pass 1 passed 0 prior slips; Pass 2 received the 2 committed T-3 slips + merged sentinel rows!
    assert seen_calls[0] == ("T-3", 1, 0)
    assert seen_calls[1][0] == "BET" and seen_calls[1][1] >= 2 and seen_calls[1][2] == 2
    # Pass 2 reused the pre-positioned race card instead of redundant cold open during D_fill!
    assert len(open_calls) <= 2


def test_council_remediation_whitelist_toctou_restart_lock_reconcile_and_d14(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Council remediation suite (Astra #1, #2, #3, #5, #9, #10, #12 + Fable H3, M1, M4, M5):
    1. Remote arming between `resolve_playbook_limits` (unarmed) and `attempt_basket` with an empty
       on-disk `placer_whitelist` reloads on-disk limits and refuses submission (no TOCTOU leak).
    2. Durable Pass-1 restart recovery (`recover_pass1_slips_from_logs`) separates paper rehearsal
       from real money exposure and restores committed Pass-1 tickets across mid-race restarts.
    3. Exclusive single-placer file lock (`_acquire_placer_lock`) rejects competing placer sessions.
    4. Multi-line single-receipt `投票内容照会` reconciliation (`_reconcile`) reconciles every line
       sharing one `受付番号` instead of stranding lines 2..K.
    5. D14 holdout gate (`2026-12-13`) suppresses all live dividend fetching and board settlement.
    6. Sentinel early-fire requires all 4 pools (`all_pools_ready`), `AdaptiveLatencyTracker`
       records true `slip_ready - prefill_start` and `receipt - submit`, and per-race pre-click
       driver faults are isolated without crashing the loop."""
    from pat_fakes import FakeClock

    from horsetrack.countries.japan.bets.log import PLACED, SUBMITTING

    data_root = tmp_path / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data_root))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)

    empty_disk_limits = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        min_stake_yen=100,
        max_stake_yen=4_000,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=(),
        pools=pat.BENCH_POOLS,
    )
    monkeypatch.setattr(pat, "load_placer_limits", lambda: empty_disk_limits)

    # 1. Whitelist TOCTOU: unarmed limits resolved, then owner arms before attempt_basket
    clk = FakeClock(jst(DAY, 10, 12, 0))
    lim_paper, armed0 = pat.resolve_playbook_limits(DAY, decision="playbook_v4", now=clk.now())
    assert armed0 is False and lim_paper.paper_only_whitelist is True

    class MiniDriver:
        def __init__(self, close_shown: datetime, clock_ref: FakeClock | None = None) -> None:
            self.close_shown = close_shown
            self._clk = clk if clock_ref is None else clock_ref
            self._race_id: str | None = None
            self.submitted = 0
            self.staged: list[pat.BasketTicket] = []
            self.fail_fill_once = False
            self.hist_items: list[pat.Purchase] = []

        def login(self, credentials: pat.Credentials) -> None:
            self._clk.sleep(0.05)

        def open_race_card(self, race_id: str) -> None:
            self._race_id = race_id
            self.staged = []

        def fill_basket_ticket(self, ticket: pat.BasketTicket) -> None:
            if self.fail_fill_once:
                self.fail_fill_once = False
                raise pat.PatError("transient ticket fill timeout")
            self._clk.sleep(0.12)
            self.staged.append(ticket)

        def reach_basket_confirm(self, total_yen: int) -> pat.BasketShown:
            self._clk.sleep(0.08)
            return pat.BasketShown(
                lines=tuple(
                    pat.BasketLineShown(
                        t.race_id, t.pool, t.combination, t.stake_yen, close_utc=self.close_shown
                    )
                    for t in self.staged
                ),
                total_yen=total_yen,
                close_utc=self.close_shown,
            )

        def submit(self) -> str:
            self._clk.sleep(1.35)
            self.submitted += 1
            rec = f"08{self.submitted:02d}"
            for t in self.staged:
                self.hist_items.append(
                    pat.Purchase(
                        t.race_id,
                        t.pool,
                        pat.basket_to_log_combination(t.combination),
                        t.stake_yen,
                        rec,
                    )
                )
            self.staged = []
            return rec

        def cancel(self) -> None:
            self._clk.sleep(0.90)
            self.staged = []

        def history(self) -> list[pat.Purchase]:
            return list(self.hist_items)

    rid1 = "jra:2026-12-12:NAK:02"
    post1 = jst(DAY, 10, 15, 0)
    drv = MiniDriver(close_shown=jst(DAY, 10, 14, 0))
    placer = pat.Placer(DAY, driver=drv, clock=clk, limits=lim_paper)

    # Owner remotely arms while on-disk whitelist is STILL empty!
    pat.arm_day(DAY, now=clk.now())
    res_toctou = placer.attempt_basket(
        [pat.BasketTicket(rid1, "WIN", "3", 300)],
        post_utc=post1,
        decision="playbook_v4",
        test=False,
    )
    assert res_toctou.outcome == "refused"
    assert drv.submitted == 0

    # 2. Exclusive day lock rejects competing placer process
    with pat._acquire_placer_lock(DAY):
        with pytest.raises(pat.PatError, match="lock"):
            with pat._acquire_placer_lock(DAY):
                pass

    # 3. Paper T-3 is NOT counted as real money exposure if owner arms + whitelists before BET
    pat.disarm_day(DAY)
    placer_p = pat.Placer(DAY, driver=drv, clock=clk, limits=lim_paper)
    att_paper = placer_p.attempt_basket(
        [pat.BasketTicket(rid1, "WIN", "3", 300)],
        post_utc=post1,
        decision="playbook_v4",
        test=False,
    )
    assert att_paper.outcome == "paper"
    whitelisted_disk = pat.replace(empty_disk_limits, whitelist=("playbook_v4",))
    monkeypatch.setattr(pat, "load_placer_limits", lambda: whitelisted_disk)
    pat.arm_day(DAY, now=clk.now())
    rec_armed_after_paper, had_real = pat.recover_pass1_slips_from_logs(
        DAY, rid1, armed_now=True, limits=whitelisted_disk
    )
    assert had_real is False and rec_armed_after_paper == []

    # 4. Multi-line single-receipt reconciliation (`_reconcile`) recovers ALL lines sharing 0955
    rid_rec = "jra:2026-12-12:NAK:03"
    blog = pat.BetLog(
        pat.bet_log_path(DAY),
        day=DAY,
        limits=pat.Limits(None, None, min_stake_yen=100, max_stake_yen=4_000),
    )
    for pool_r, comb_r, st_r in (("WIN", "4", 400), ("TRIO", "1,4,7", 200)):
        blog.record(
            {
                "race_id": rid_rec,
                "pool": pool_r,
                "combination": comb_r,
                "stake_yen": st_r,
                "placed_utc": clk.now().isoformat(),
                "source": "placer",
                "attempt": SUBMITTING,
                "decision": "playbook_v4",
                "test": False,
                "note": "受付番号 0955",
            }
        )
    drv.hist_items.extend(
        [
            pat.Purchase(rid_rec, "WIN", "4", 400, "0955"),
            pat.Purchase(rid_rec, "TRIO", "1,4,7", 200, "0955"),
        ]
    )
    placer_rec = pat.Placer(DAY, driver=drv, clock=clk, limits=whitelisted_disk)
    placer_rec._reconcile()
    assert not pat.kill_switch_path(DAY).exists()
    rec_after, had_real_rec = pat.recover_pass1_slips_from_logs(
        DAY, rid_rec, armed_now=True, limits=whitelisted_disk
    )
    assert had_real_rec is True and len(rec_after) == 2

    # Restart at T-2 on rid_rec skips re-betting Pass 1 and passes the 2 recovered T-3 slips to BET!
    clk_restart = FakeClock(jst(DAY, 10, 43, 5))
    post_rec = jst(DAY, 10, 45, 0)
    drv_restart = MiniDriver(close_shown=jst(DAY, 10, 44, 0), clock_ref=clk_restart)
    placer_restart = pat.Placer(DAY, driver=drv_restart, clock=clk_restart, limits=whitelisted_disk)
    seen_restart: list[tuple[str, int]] = []
    tracker_r = pat.AdaptiveLatencyTracker()

    # Incomplete sentinel board (missing QUINELLA -> all_pools_ready=False) must NOT early-fire!
    incomplete_board = pat.MultiPoolBoard(
        stamp_utc=jst(DAY, 10, 43, 0),
        rows=(
            {
                "race_id": rid_rec,
                "pool": "WIN",
                "combination": "4",
                "odds": 3.1,
                "fetched_utc": jst(DAY, 10, 43, 10).isoformat(),
                "source_update_utc": jst(DAY, 10, 43, 0).isoformat(),
            },
        ),
        requests=1,
        pair_refreshed=False,
        all_pools_ready=False,
    )
    complete_board = pat.MultiPoolBoard(
        stamp_utc=jst(DAY, 10, 43, 0),
        rows=(
            {
                "race_id": rid_rec,
                "pool": "QUINELLA",
                "combination": "1,4",
                "odds": 8.2,
                "fetched_utc": jst(DAY, 10, 43, 25).isoformat(),
                "source_update_utc": jst(DAY, 10, 43, 0).isoformat(),
            },
        ),
        requests=3,
        pair_refreshed=True,
        all_pools_ready=True,
    )
    s_calls = [0]

    def _sentinel_restart() -> pat.MultiPoolBoard:
        s_calls[0] += 1
        clk_restart.sleep(0.15)
        return incomplete_board if s_calls[0] == 1 else complete_board

    atts_r = pat.execute_two_pass_race(
        placer_restart,
        race_id=rid_rec,
        post_utc=post_rec,
        decision="playbook_v4",
        has_pass2=True,
        load_race_odds=lambda: [],
        score_pass=lambda r_id, *, pass_horizon, as_of_utc, odds_rows, prior_t3_slips=None: (
            seen_restart.append((pass_horizon, len(prior_t3_slips or ())))
            or [
                {
                    "race_id": r_id,
                    "pool": "QUINELLA",
                    "ticket_key": "1,4",
                    "combination": "1,4",
                    "horse_ids": "h01|h04",
                    "stake_yen": 300,
                }
            ]
        ),
        sentinel_reader=_sentinel_restart,
        tracker=tracker_r,
    )
    assert s_calls[0] == 2  # poll 1 did not early-fire because all_pools_ready was False!
    assert seen_restart == [("BET", 2)]
    assert len(atts_r) == 1 and atts_r[0].outcome == PLACED
    # True fill+confirm latency (~0.20s) was recorded separately from submit (~1.35s)!
    assert max(tracker_r._fill_s[-1], 0.0) < 0.60
    assert tracker_r._submit_s[-1] >= 1.20

    # 5. Pre-click transient driver error on Pass 1 is isolated without crashing two-pass loop
    rid_fault = "jra:2026-12-12:NAK:04"
    post_fault = jst(DAY, 11, 15, 0)
    clk_fault = FakeClock(jst(DAY, 11, 11, 55))
    drv_fault = MiniDriver(close_shown=jst(DAY, 11, 14, 0), clock_ref=clk_fault)
    drv_fault.fail_fill_once = True
    placer_fault = pat.Placer(DAY, driver=drv_fault, clock=clk_fault, limits=whitelisted_disk)
    atts_fault = pat.execute_two_pass_race(
        placer_fault,
        race_id=rid_fault,
        post_utc=post_fault,
        decision="playbook_v4",
        has_pass2=False,
        load_race_odds=lambda: [],
        score_pass=lambda r_id, **_: [
            {
                "race_id": r_id,
                "pool": "WIN",
                "ticket_key": "h02",
                "combination": "2",
                "stake_yen": 200,
            }
        ],
    )
    assert len(atts_fault) == 1 and atts_fault[0].outcome == "refused"

    # 6. D14 holdout day (`2026-12-13`) never settles dividends on live board
    hold_day = date(2026, 12, 13)
    rid_hold = "jra:2026-12-13:NAK:01"
    blog_hold = pat.BetLog(
        pat.bet_log_path(hold_day),
        day=hold_day,
        limits=pat.Limits(None, None, min_stake_yen=100, max_stake_yen=4_000),
    )
    blog_hold.record(
        {
            "race_id": rid_hold,
            "pool": "WIN",
            "combination": "1",
            "stake_yen": 500,
            "placed_utc": jst(hold_day, 9, 50, 0).isoformat(),
            "source": "placer",
            "attempt": PLACED,
            "decision": "playbook_v4",
            "test": False,
        }
    )
    hold_payload = pat.build_live_board_payload(
        hold_day,
        dividends_rows=[
            {
                "race_id": rid_hold,
                "pool": "WIN",
                "combination": "1",
                "dividend": 350.0,
                "is_refund": False,
            }
        ],
        now=jst(hold_day, 10, 30, 0),
    )
    assert hold_payload["placed_summary"]["n_settled"] == 0
    assert hold_payload["tickets"][0]["outcome"] == "UNSETTLED"
