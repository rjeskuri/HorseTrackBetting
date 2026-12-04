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

The real 即PAT's shapes (#1156, the owner's run of 2026-12-04), on synthetic pages of their own:
``login-image.html`` (INET-ID; its login control a text-less link titled ログイン whose script
posts the form to /member-title.html), ``member-title.html`` (its way on a text-less link titled
ネット投票メニューへ, POST /menu.html), ``menu-title.html`` (通常投票 a text-less link titled
出馬表から馬を選択する方式です。 behind a hidden OK button; 投票履歴 to /history.html),
``history.html`` (投票内容照会 with no bet; メニューへ), ``member-nonext.html`` (no control the
driver knows; it echoes the posted INET-ID in its title and a hidden input). The test server
serves a path's file, or the file a test's ``routes`` names for that path.

Pinned (#1156): `pat check --headless`, with ``PAT_BASE_URL`` at login-image.html and the menu
routed to menu-title.html, logs in, reads 投票内容照会 and exits 0. Stuck on a member page with
no way on, it stops naming the step ``member login button`` and the page's title, path, input
names and visible link titles, with no credential in its output. The login waits read
``pat.TIMEOUT_MS`` when the driver opens (these tests shorten it).
"""

from __future__ import annotations

import html
import re
import subprocess
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths

# isort: split
from horsetrack.countries.japan.bets import pat

# isort: split
from pat_fakes import (
    SECRETS,
    SERVICES,
    FakeBoards,
    FakeClock,
    FakeKeychain,
    jst,
    names_shown,
    stage_problem,
)

pytestmark = pytest.mark.local

REPO = Path(__file__).resolve().parents[4]
SITE = REPO / "tests" / "fixtures" / "synthetic" / "pat"
DAY = date(2026, 12, 5)
RACE = f"jra:{DAY.isoformat()}:NAK:11"
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@pytest.fixture
def routes() -> dict[str, str]:
    """A URL path -> the synthetic file served there instead of the path's own."""
    return {}


@pytest.fixture
def site(routes):
    """The synthetic site on a free local port: (base URL, every request as (method, path, query,
    form)). A page's ``{{inetid}}`` is the INET-ID last posted to the site."""
    seen: list[tuple[str, str, dict, dict]] = []
    posted: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def _serve(self, path: str) -> None:
            name = routes.get(path) or ("login.html" if path in ("", "/") else path.lstrip("/"))
            page = SITE / name
            if "/" in name or not name.endswith(".html") or not page.is_file():
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            text = page.read_text(encoding="utf-8")
            body = text.replace("{{inetid}}", html.escape(posted.get("inetid", ""))).encode()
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
            if form.get("inetid"):
                posted["inetid"] = form["inetid"][0]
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


def check_on(site_url: str, tmp_path, monkeypatch, timeout_ms: int) -> tuple[int, str]:
    """`horsetrack japan bets pat check --headless` against ``site_url``: its exit code and plain
    output (stdout and stderr). The Keychain is the fake's; the driver's waits ``timeout_ms``."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)
    monkeypatch.setattr(pat, "PAT_BASE_URL", site_url)
    monkeypatch.setattr(pat, "TIMEOUT_MS", timeout_ms)
    result = CliRunner().invoke(app, ["japan", "bets", "pat", "check", "--headless"])
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result.exit_code, _ANSI.sub("", result.output)


def test_pat_check_logs_in_by_title_only_controls_past_a_hidden_ok_and_reads_the_history(
    site, routes, tmp_path, monkeypatch
):
    browser_or_skip()
    base_url, seen = site
    routes["/menu.html"] = "menu-title.html"

    code, out = check_on(f"{base_url}login-image.html", tmp_path, monkeypatch, 5_000)

    assert code == 0, out
    assert "login ok" in out and "投票内容照会: 0 Win bets read" in out, out
    posts = [(path, form) for method, path, _, form in seen if method == "POST"]
    assert posts == [
        ("/member-title.html", {"inetid": [SECRETS["inet_id"]]}),
        (
            "/menu.html",
            {
                "subscriber_no": [SECRETS["subscriber_no"]],
                "pin": [SECRETS["pin"]],
                "pars": [SECRETS["pars"]],
            },
        ),
    ]
    assert "/history.html" in [path for method, path, _, _ in seen if method == "GET"]
    for secret in SECRETS.values():
        assert secret not in out


def test_a_login_stuck_on_the_member_page_names_its_step_and_fields_and_no_credential(
    site, routes, tmp_path, monkeypatch
):
    browser_or_skip()
    base_url, seen = site
    routes["/member.html"] = "member-nonext.html"  # it echoes the posted INET-ID

    code, out = check_on(base_url, tmp_path, monkeypatch, 2_000)

    assert code != 0, out
    posts = [(path, form) for method, path, _, form in seen if method == "POST"]
    assert posts == [("/member.html", {"inetid": [SECRETS["inet_id"]]})]
    for secret in SECRETS.values():
        assert secret not in out, "the login error holds a credential"
    assert stage_problem(out, "member login button") is None, (
        stage_problem(out, "member login button"),
        out,
    )
    for name in ("inetid", "subscriber_no", "pin", "pars"):
        assert names_shown(out, name), (name, out)
    for shown in ("/member.html", "会員確認", "次へ", "ヘルプ"):
        assert shown in out, (shown, out)
