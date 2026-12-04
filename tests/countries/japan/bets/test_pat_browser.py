"""Ticket #1111: the Playwright 即PAT driver runs a paper attempt end to end on a synthetic
即PAT-like site. Marked `local`: it needs playwright and its Chromium, and skips cleanly when either
is missing (CI has no browser).

The site is tests/fixtures/synthetic/pat/, served from 127.0.0.1 by a small server that records
every request: ``login.html`` at the base URL (INET-ID, POST /member.html), ``member.html``
(加入者番号, 暗証番号, P-ARS番号, POST /menu.html), ``menu.html`` (通常投票 -> /slip.html),
``slip.html`` (競馬場 by name, レース as 11R, 式別 単勝, 馬番, 金額（円）; 入力終了 -> GET
/confirm.html?venue&race&pool&horse&amount), ``confirm.html`` (the bet, 合計金額 in ``#total``,
合計金額入力; 購入する -> POST /purchase; 取消 -> /cancel.html). Every control has a label or a
button name to find it by.

Pinned: ``PlaywrightDriver(base_url=..., headless=True)``, a context manager, under a ``Placer``
on an unarmed day: it logs in with the Keychain's values (in POST bodies only, never in a URL),
opens race 11 at 中山 (the jra config's name of NAK), 単勝, horse 7, ¥100, reaches the confirm
screen, cancels there, and never posts to /purchase. The attempt is ``paper``: the confirm screen
the driver read back (``ConfirmShown``: the race, 単勝, horse 7, ¥100; #1146) was the bet.
"""

from __future__ import annotations

import subprocess
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from horsetrack.core import paths

# isort: split
from horsetrack.countries.japan.bets import pat

# isort: split
from pat_fakes import SECRETS, SERVICES, FakeBoards, FakeClock, FakeKeychain, jst

pytestmark = pytest.mark.local

REPO = Path(__file__).resolve().parents[4]
SITE = REPO / "tests" / "fixtures" / "synthetic" / "pat"
DAY = date(2026, 12, 5)
RACE = f"jra:{DAY.isoformat()}:NAK:11"


@pytest.fixture
def site():
    """The synthetic site on a free local port: (base URL, every request as (method, path, query,
    form))."""
    seen: list[tuple[str, str, dict, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def _serve(self, path: str) -> None:
            name = "login.html" if path in ("", "/") else path.lstrip("/")
            page = SITE / name
            if "/" in name or not name.endswith(".html") or not page.is_file():
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            seen.append(("GET", url.path, parse_qs(url.query), {}))
            self._serve(url.path)

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(self.rfile.read(size).decode("utf-8"))
            seen.append(("POST", url.path, parse_qs(url.query), form))
            self._serve(url.path)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/", seen
    finally:
        server.shutdown()
        server.server_close()


def browser_or_skip() -> None:
    sync_api = pytest.importorskip("playwright.sync_api")
    try:
        with sync_api.sync_playwright() as p:
            p.chromium.launch(headless=True).close()
    except Exception as exc:  # no browser installed: `playwright install chromium`
        pytest.skip(f"no Playwright Chromium: {type(exc).__name__}")


def test_the_playwright_driver_runs_a_paper_attempt_on_the_synthetic_site(
    site, tmp_path, monkeypatch
):
    browser_or_skip()
    base_url, seen = site
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)
    post_utc = jst(DAY, 15, 25)
    clock = FakeClock(post_utc - timedelta(minutes=3))
    boards = FakeBoards(clock, post_utc, lag_s=45.0)

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        result = placer.attempt(  # flagged: kept on 7 whatever the boards' favourite (#1146)
            pat.Selection(race_id=RACE, horse_no=7, reason="flagged"),
            post_utc=post_utc,
            read_board=boards,
            stake_yen=100,
            test=True,
        )

    assert result.outcome == "paper"
    posts = [(path, form) for method, path, _, form in seen if method == "POST"]
    assert ("/member.html", {"inetid": [SECRETS["inet_id"]]}) in posts
    assert [form for path, form in posts if path == "/menu.html"] == [
        {
            "subscriber_no": [SECRETS["subscriber_no"]],
            "pin": [SECRETS["pin"]],
            "pars": [SECRETS["pars"]],
        }
    ]
    paths_seen = [path for _, path, _, _ in seen]
    confirms = [query for _, path, query, _ in seen if path == "/confirm.html"]
    assert confirms == [
        {"venue": ["06"], "race": ["11"], "pool": ["1"], "horse": ["7"], "amount": ["100"]}
    ]
    assert "/cancel.html" in paths_seen
    assert paths_seen.index("/cancel.html") > paths_seen.index("/confirm.html")
    assert "/purchase" not in paths_seen, "paper mode clicked 購入する"
    for _, path, query, _ in seen:
        for secret in SECRETS.values():
            assert secret not in path and secret not in str(query), "a credential in a URL"


def test_the_driver_reads_the_purchase_lists_close_time_back(site, tmp_path, monkeypatch):
    """#1158: ``reach_confirm`` returns the 締切時刻 the synthetic purchase list shows for the
    slip's race (中山 1R `締切時刻：09:59`, 11R `15:24`) as ``ConfirmShown.close_utc``, an aware
    datetime on the race day, and None for a race whose list shows none (東京's)."""
    browser_or_skip()
    base_url, seen = site
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    cases = [  # (race, horse, the 締切時刻 the list shows)
        (RACE, 7, jst(DAY, 15, 24)),
        (f"jra:{DAY.isoformat()}:NAK:01", 3, jst(DAY, 9, 59)),
        (f"jra:{DAY.isoformat()}:TOK:11", 2, None),
    ]

    shown = []
    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        driver.login(pat.Credentials(**SECRETS))
        for race_id, horse, _ in cases:
            driver.open_win_slip(race_id)
            driver.fill(horse, 100)
            shown.append(driver.reach_confirm(100))
            driver.cancel()

    for (race_id, horse, expected), screen in zip(cases, shown, strict=True):
        assert (screen.race_id, screen.horse_no, screen.total_yen) == (race_id, horse, 100)
        assert screen.close_utc == expected, (race_id, screen.close_utc)
        if expected is not None:
            assert screen.close_utc.utcoffset() is not None
    assert "/purchase" not in [path for _, path, _, _ in seen]
