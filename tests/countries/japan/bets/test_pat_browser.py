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

The slip and the purchase list in the real 即PAT's shapes (#1156, the owner's second run of
2026-12-04, `pat check --venue NAK --race 1 --horse 1`, never submitted), on synthetic pages
(合成) the tests route ``/slip.html`` to:

- ``card.html``, the race card after 通常投票: a notice covering the page with 戻る (to
  /back.html) and このまま進む; the selects ``select-course-race-course`` (named ``venue``),
  ``select-course-race-race`` (``race``) and ``bet-basic-type`` (no name); each horse an
  ``<input type="checkbox" id="no{n}" name="racer{n}" ng-model=...>`` hidden by its style inside
  ``<label for="no{n}">`` with a styled ``span.check``, under a cover that takes every pointer
  click on the labels; horse 9 scratched (its box does not stay checked); the stake
  ``input[ng-model="vm.nUnit"]`` in units of ¥100; a disabled 展開セット before セット; 入力終了 to
  ``/purchase-list.html?venue&race&pool&horses&units`` with the lines セット set (none, none).
- ``purchase-list.html``, the 購入予定リスト: per line a row reading ``1 / 通常``, ``中山（土）1R``,
  the 式別 and the horse, the race's ``締切時刻：09:59`` (an invented schedule: ``CLOSES``), then
  the stake as an unnamed, unlabelled text input
  holding the units followed by ``00円``, a calculator button, 修正 and 削除; below the rows
  ``合計金額： 100円`` (a full-width colon; a total over 999 with a comma), ``合計金額入力：``
  with ``input[ng-model="vm.cAmountTotal"]`` outside the row, 購入する (an in-page modal asks
  「投票内容と金額を送信してもよろしいですか？」 with OK / キャンセル; OK posts /purchase), 取消 (to
  list-cancelled.html, whose first メニューへ is hidden). Earlier in the page a hidden お知らせ
  with its own OK and 取消, and other 金額 text (ご利用可能金額：5,000円) a reader of the page's
  text would take for the stake.
- ``receipt.html`` (受付番号：0718) or ``purchase-error.html`` (no 受付番号) at /purchase.

The test server fills a page's ``{{name}}`` from ``page_vars`` (``notice``: "1" shows the notice;
``venue_name``: the venue select's name; ``list_total``: "1" shows the 合計金額 line) and from the
credentials last posted (``{{inetid}}``, ``{{subscriber_no}}``, ``{{pin}}``, ``{{pars}}``), which
the new pages echo: in their title, in an alert on load, in the text before their 合計 and in
horse 9's row.

Pinned (#1156, the owner's second patch):
- ``open_win_slip`` presses このまま進む when the notice shows (never 戻る) and goes on without it.
- ``fill`` checks horse n's ``racer{n}`` box in-page and only it, and checks it stayed checked;
  else its ``PatError`` holds ``[at horse]`` and ``row:`` then horse n's row as HTML, at most
  1200 characters. It presses セット by its exact text, never the disabled 展開セット.
- ``reach_confirm`` on the purchase list returns ``ConfirmShown`` with the race (the venue's name
  and ``{race}R`` on the page), 単勝, the horse read from the row's text, the stake read from the
  row's stake input (its value in units of ¥100: ``3`` is ¥300) and the total from ``合計金額：``.
  UNVERIFIED on the real site: the stake input has no name or ng-model known (the owner saw a
  screenshot only, and the race card's text inputs were unnamed); it is matched by its place in
  the purchase-list row (the input followed by ``00円``), not by an invented name; the horse's
  place in the row (after the 式別) is a guess too. The synthetic confirm.html (馬番, 金額, 合計金額
  as text) still reads as before.
- ``submit`` presses 購入する, then the modal's visible OK (never a hidden one), and returns the
  受付番号; ``cancel``'s waits see visible elements only. A paper attempt never asks to buy
  (no /purchase-asked.html, which 購入する fetches) and never posts /purchase.
- A failed step's ``PatError`` ends with the page's shape: its path, each input as
  ``type:name|ng-model`` with ``(hidden)`` when not shown, no ``type=hidden`` input, the body text
  from 300 characters before its first 合計 to 200 after, the last JavaScript dialog's message;
  and no credential, there or in the bet log, the timing file or the log records.
- ``pat check --hold N``: when ``reach_confirm`` fails, prints the error and
  ``holding N s: the browser is yours``, sleeps N seconds through its clock (``pat.SystemClock()``,
  replaced here), prints ``page after the hold: <shape>`` and exits non-zero; without ``--hold``
  it sleeps nothing. Neither asks to buy.

Pinned (#1156, the owner's revise of the round-2 review, before he arms on 2026-12-05):
- Finding 1: `pat check` whose read-back is not the bet (its horse, stake, race or total None, or
  a field that differs) exits non-zero and prints the page's shape (each input as
  ``type:name|ng-model``, the line's row text), no credential in it; with ``--hold N`` it holds
  on that read-back as on an exception. A read-back that is the bet exits 0 and never holds.
- Finding 2: the race is read from the line's own row (its venue name and ``{race}R``), never
  from the rest of the page: ``list-over-card.html`` shows every venue and race elsewhere.
- Finding 3: ``submit`` presses the visible 購入する; the list holds a hidden one earlier in the
  page (to ``/hidden-buy.html``), never clicked.
- Finding 4: ``list-over-card.html``, the list as an in-page modal over the card whose
  ``vm.nUnit`` stake input (holding 5) sits in a table row followed by ``00円``, reads its one
  line. Finding 5: a list of two lines reads no horse and no stake, or fails: never the bet.
The list's row is varied by ``page_vars`` (``row_place``, ``row_horse``, ``row_units``,
``row_note``, ``extra_line``, ``second_total``, ``row_close``: purchase-list.html's comment).

Pinned (#1158): ``ConfirmShown.close_utc``, the 締切時刻 the list shows for the slip's race (JST
HH:MM on the race day, either colon full-width or ASCII) as an aware instant, read from the line's
own row, never the page around it (list-over-card.html's card shows a 締切時刻 of its own); None
when the row shows no time of day, or the list holds two lines. On confirm.html, the screen's.
The placer refuses a paper attempt whose list shows a 締切時刻 that is not C (post - 60 s).
"""

from __future__ import annotations

import html
import logging
import re
import subprocess
import threading
import traceback
from datetime import date, datetime, timedelta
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
CREDENTIAL_FIELDS = ("inetid", "subscriber_no", "pin", "pars")  # as posted; echoed as {{name}}
TIMEOUT_OK = 5_000  # the driver's waits in a test whose pages are right
TIMEOUT_FAIL = 2_000  # in a test where a step is meant to fail
SCRATCHED = 9  # card.html's horse whose box does not stay checked
CLOSES = {  # (venue, race): the 締切時刻 (JST) the synthetic purchase lists show for it (#1158)
    ("NAK", 1): (9, 59),
    ("NAK", 11): (15, 24),
    ("HSN", 3): (11, 9),
    ("HSN", 11): (15, 44),
    ("CKY", 3): (10, 49),
}


def close_of(race_id: str) -> datetime:
    """The 締切時刻 the synthetic purchase lists show for ``race_id``, as an aware instant."""
    _, day, venue, race = race_id.split(":")
    return jst(date.fromisoformat(day), *CLOSES[(venue, int(race))])


def close_text(venue: str, race: int) -> str:
    """The row's 締切時刻 cell as the synthetic purchase lists show it."""
    return "締切時刻：{:02d}:{:02d}".format(*CLOSES[(venue, race)])


@pytest.fixture(autouse=True)
def private_data(tmp_path, monkeypatch) -> Path:
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    return data


@pytest.fixture(autouse=True)
def keychain(monkeypatch) -> FakeKeychain:
    """The Keychain holds the four invented secrets, for any read of it; never the real one."""
    fake = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@pytest.fixture
def routes() -> dict[str, str]:
    """A URL path -> the synthetic file served there instead of the path's own."""
    return {}


@pytest.fixture
def page_vars() -> dict[str, str]:
    """A page's ``{{name}}`` -> its text, read at each request (a test may change it midway)."""
    return {"notice": "1", "venue_name": "venue", "list_total": "1"}


@pytest.fixture
def site(routes, page_vars):
    """The synthetic site on a free local port: (base URL, every request as (method, path, query,
    form)). A page's ``{{name}}`` is ``page_vars``' text, or the credential field last posted to
    the site."""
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
            for key, value in page_vars.items():
                text = text.replace("{{" + key + "}}", value)
            for key in CREDENTIAL_FIELDS:
                text = text.replace("{{" + key + "}}", html.escape(posted.get(key, "")))
            body = text.encode()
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
            for key in CREDENTIAL_FIELDS:
                if form.get(key):
                    posted[key] = form[key][0]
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


def check_on(site_url: str, tmp_path, monkeypatch, timeout_ms: int, *args: str) -> tuple[int, str]:
    """`horsetrack japan bets pat check --headless [args]` against ``site_url``: its exit code and
    plain output (stdout and stderr). The Keychain is the fake's; the driver's waits
    ``timeout_ms``."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str((tmp_path / "data").resolve()))
    keychain = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", keychain)
    monkeypatch.setattr(pat, "PAT_BASE_URL", site_url)
    monkeypatch.setattr(pat, "TIMEOUT_MS", timeout_ms)
    result = CliRunner().invoke(app, ["japan", "bets", "pat", "check", "--headless", *args])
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
    # The echoing ``inetid`` input is type=hidden, which the owner's second patch leaves out of
    # the page's inputs (#1156); its value never showed and still must not.
    for name in ("subscriber_no", "pin", "pars"):
        assert names_shown(out, name), (name, out)
    for shown in ("/member.html", "会員確認", "次へ", "ヘルプ"):
        assert shown in out, (shown, out)


# ------------------------------------------- the slip and the purchase list (#1156, patch 2)


def every_exception(error: BaseException) -> list[BaseException]:
    """``error`` and every exception chained to it, as cause or context."""
    out: list[BaseException] = []
    todo: list[BaseException | None] = [error]
    while todo:
        e = todo.pop()
        if e is not None and not any(e is seen for seen in out):
            out.append(e)
            todo += [e.__cause__, e.__context__]
    return out


def secrets_in(texts: dict[str, str]) -> list[str]:
    return [
        f"{where}: {k}" for where, text in texts.items() for k, s in SECRETS.items() if s in text
    ]


def left_behind(data: Path, caplog, error: BaseException | None = None) -> dict[str, str]:
    """Every text a run leaves: the log records, every file under the data directory, and the
    error's traceback and chained exceptions."""
    texts = {"log records": caplog.text}
    if error is not None:
        texts["the traceback"] = "".join(traceback.format_exception(error))
        for n, e in enumerate(every_exception(error)):
            texts[f"exception {n}"] = f"{e}\n{e!r}\n{e.args!r}"
    for file in data.rglob("*"):
        if file.is_file():
            texts[str(file)] = file.read_bytes().decode("utf-8", "replace")
    return texts


def visited(seen) -> list[str]:
    return [path for _, path, _, _ in seen]


def lists_shown(seen) -> list[dict]:
    """The query of each 購入予定リスト loaded: the lines セット set on the card."""
    return [
        query for method, path, query, _ in seen if (method, path) == ("GET", "/purchase-list.html")
    ]


def line(venue_code: str, race: int, horse: int, stake_yen: int) -> dict:
    """The 購入予定リスト's query for one Win line: horse ``horse``, the stake in units of ¥100."""
    return {
        "venue": [venue_code],
        "race": [str(race)],
        "pool": ["1"],
        "horses": [str(horse)],
        "units": [str(stake_yen // 100)],
    }


NEVER_ASKED = ("/purchase", "/purchase-asked.html")  # 購入する's fetch, the modal OK's post
HIDDEN_TARGETS = (
    "/hidden-ok.html",
    "/hidden-cancel.html",
    "/hidden-buy.html",
    "/hidden-menu.html",
    "/back.html",
)
PURCHASE_CASES = [  # (venue, its code, race, horse, stake in yen, the notice shown)
    ("NAK", "06", 1, 1, 100, "1"),
    ("HSN", "09", 11, 7, 300, "0"),
    ("CKY", "07", 3, 12, 1_200, "1"),
]


def test_the_driver_reads_each_purchase_list_from_its_row_and_its_total(
    site, routes, page_vars, monkeypatch
):
    """#1156: このまま進む when the notice shows (never 戻る) and on without it; the horse's hidden
    box checked in-page past the cover, and no other; セット, never 展開セット; the purchase list's
    race, 単勝, the horse from the row, the stake from the row's input in units of ¥100 (never
    the 合計金額入力 input or other 金額 text), the total after a full-width colon; 取消 past a
    hidden 取消 and a hidden メニューへ. Each case varies the venue, race, horse and stake."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_OK)

    got, expected = [], []
    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        driver.login(pat.Credentials(**SECRETS))
        for venue, _, race, horse, stake, notice in PURCHASE_CASES:
            page_vars["notice"] = notice
            race_id = f"jra:{DAY.isoformat()}:{venue}:{race:02d}"
            closes = close_of(race_id)  # the row's 締切時刻 (#1158)
            expected.append(pat.ConfirmShown(race_id, "WIN", horse, stake, stake, closes))
            try:
                driver.open_win_slip(race_id)
                driver.fill(horse, stake)
                got.append(driver.reach_confirm(stake))
                driver.cancel()
            except pat.PatError as exc:
                got.append(f"PatError: {exc}")
                break

    assert got == expected
    assert lists_shown(seen) == [line(c, r, h, s) for _, c, r, h, s, _ in PURCHASE_CASES]
    assert visited(seen).count("/list-cancelled.html") == len(PURCHASE_CASES)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


def test_an_unarmed_attempt_on_the_purchase_list_is_paper_and_never_asks_to_buy(
    site, routes, monkeypatch
):
    """#1156: the placer's paper attempt through the notice, the card and the purchase list reads
    the purchase list as the bet, cancels, and never presses 購入する or posts /purchase."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_OK)
    post_utc = jst(DAY, 15, 25)
    clock = FakeClock(post_utc - timedelta(minutes=3))

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        try:
            result = placer.attempt(
                pat.Selection(race_id=RACE, horse_no=7, reason="flagged"),
                post_utc=post_utc,
                read_board=FakeBoards(clock, post_utc, lag_s=45.0),
                stake_yen=100,
                test=True,
            )
            outcome = (result.outcome, result.horse_no)
        except pat.PatError as exc:
            outcome = (f"PatError: {exc}", None)

    assert outcome == ("paper", 7)
    assert lists_shown(seen) == [line("06", 11, 7, 100)]
    assert "/list-cancelled.html" in visited(seen)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


def test_a_horse_whose_box_does_not_stay_checked_stops_the_fill_at_the_horse_stage(
    site, routes, private_data, caplog, monkeypatch
):
    """#1156: horse 9's box does not stay checked: the fill stops naming the horse stage and
    showing horse 9's row (at most 1200 characters), which echoes the subscriber number; no
    credential is in the error, the bet log, the timing file or the log records."""
    browser_or_skip()
    caplog.set_level(logging.DEBUG)
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_FAIL)
    post_utc = jst(DAY, 15, 25)
    clock = FakeClock(post_utc - timedelta(minutes=3))

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        with pytest.raises(pat.PatError) as info:
            placer.attempt(
                pat.Selection(race_id=RACE, horse_no=SCRATCHED, reason="flagged"),
                post_utc=post_utc,
                read_board=FakeBoards(clock, post_utc, lag_s=45.0),
                stake_yen=100,
                test=True,
            )

    text = str(info.value)
    _, _, row = text.partition("row:")
    assert "[at horse]" in text and f'name="racer{SCRATCHED}"' in row, text
    assert len(row.strip()) <= 1200, len(row.strip())
    assert lists_shown(seen) == []
    assert secrets_in({"the error": text, **left_behind(private_data, caplog, info.value)}) == []


def test_submit_presses_the_visible_buy_then_the_modals_ok_and_reads_the_receipt(
    site, routes, monkeypatch
):
    """#1156: a hidden 購入する and a hidden OK sit earlier in the purchase list than the visible
    ones (finding 3 of the round-2 review): ``submit`` presses the visible 購入する within the
    driver's wait, then the in-page modal's OK (OK / キャンセル), which posts the line and the
    total entered, and returns the 受付番号; neither hidden control is clicked. The synthetic
    site only: no money moves."""
    browser_or_skip()
    base_url, seen = site
    routes.update({"/slip.html": "card.html", "/purchase": "receipt.html"})
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_OK)

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        try:
            driver.login(pat.Credentials(**SECRETS))
            driver.open_win_slip(RACE)
            driver.fill(7, 300)
            shown = driver.reach_confirm(300)
            receipt = driver.submit()
        except pat.PatError as exc:
            shown, receipt = None, f"PatError: {exc}"

    assert receipt == "0718"
    assert shown == pat.ConfirmShown(RACE, "WIN", 7, 300, 300, close_of(RACE))
    posts = [form for method, path, _, form in seen if (method, path) == ("POST", "/purchase")]
    assert posts == [{**line("06", 11, 7, 300), "total": ["300"]}]
    assert [p for p in visited(seen) if p in HIDDEN_TARGETS] == []


STEP_FAILURES = {  # the step: (page_vars set, routes added, the failing page's path, its marks)
    "open_win_slip": ({"venue_name": "venue_h"}, {}, "/slip.html", ("合成メモ",)),
    "reach_confirm": ({"list_total": "0"}, {}, "/purchase-list.html", ("合成直前メモ",)),
    "submit": ({}, {"/purchase": "purchase-error.html"}, "/purchase", ("合成直前メモ",)),
}


@pytest.mark.parametrize("step", list(STEP_FAILURES))
def test_a_failed_step_shows_the_page_and_its_last_dialog_and_never_a_credential(
    step, site, routes, page_vars, private_data, caplog, monkeypatch
):
    """#1156, the owner's second patch: a failure at open_win_slip, reach_confirm or submit (the
    fill's: the test above) ends with the page's shape, read in Chromium: its path, the text from
    300 characters before its 合計 (not further), the last JavaScript dialog's message, each input
    as type:name|ng-model with (hidden) when not shown and no type=hidden input; the page echoes
    every credential (its title, the text before 合計, the dialog) and none is in the error, the
    bet log, the timing file or the log records. open_win_slip and reach_confirm run under the
    placer (paper), submit on the driver alone (the synthetic site: no money moves)."""
    browser_or_skip()
    caplog.set_level(logging.DEBUG)
    base_url, seen = site
    set_vars, more_routes, path, marks = STEP_FAILURES[step]
    page_vars.update(set_vars)
    routes.update({"/slip.html": "card.html", **more_routes})
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_FAIL)
    post_utc = jst(DAY, 15, 25)
    clock = FakeClock(post_utc - timedelta(minutes=3))

    error: BaseException | None = None
    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        try:
            if step == "submit":
                driver.login(pat.Credentials(**SECRETS))
                driver.open_win_slip(RACE)
                driver.fill(7, 100)
                driver.reach_confirm(100)
                driver.submit()
            else:
                pat.Placer(DAY, driver=driver, clock=clock).attempt(
                    pat.Selection(race_id=RACE, horse_no=7, reason="flagged"),
                    post_utc=post_utc,
                    read_board=FakeBoards(clock, post_utc, lag_s=45.0),
                    stake_yen=100,
                    test=True,
                )
        except pat.PatError as exc:
            error = exc

    assert error is not None, f"{step} did not fail"
    text = str(error)
    wanted = ("合成お知らせ", *marks)  # the dialog's text, the text before 合計
    assert names_shown(text, path) and [x for x in wanted if x not in text] == [], text
    assert "合成遠方マーカー" not in text, "more than the text around 合計"
    if step == "open_win_slip":  # the card's inputs, as the browser lists them
        assert "racer1|vm.oHorseNoSelectInfo.horse1[1](hidden)" in text, text
        assert "vm.nUnit" in text and not names_shown(text, "card_token"), text
    posts = [p for m, p, _, _ in seen if (m, p) == ("POST", "/purchase")]
    assert len(posts) == (1 if step == "submit" else 0)
    assert secrets_in({"the error": text, **left_behind(private_data, caplog, error)}) == []


def test_pat_check_hold_leaves_the_browser_to_the_owner_then_prints_the_page_and_fails(
    site, routes, page_vars, tmp_path, monkeypatch
):
    """#1156: `pat check --hold N`, the owner's diagnostic: when the purchase list cannot be read
    (no 合計金額 line) it prints the error, then `holding N s: the browser is yours`, sleeps N
    seconds on its clock, prints `page after the hold: <shape>` and exits non-zero. Without
    --hold it sleeps nothing. Neither presses 購入する; no credential is printed."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    page_vars["list_total"] = "0"
    clocks: list[FakeClock] = []

    class CheckClock(FakeClock):
        """`pat check`'s clock: its sleeps recorded, none real."""

        def __init__(self) -> None:
            super().__init__(jst(DAY, 9, 0))
            clocks.append(self)

    monkeypatch.setattr(pat, "SystemClock", CheckClock)
    race = ("--day", DAY.isoformat(), "--venue", "NAK", "--race", "1", "--horse", "1")

    code, out = check_on(base_url, tmp_path, monkeypatch, TIMEOUT_FAIL, *race, "--hold", "7")
    held = [s for c in clocks for s in c.slept]
    clocks.clear()
    plain_code, plain_out = check_on(base_url, tmp_path, monkeypatch, TIMEOUT_FAIL, *race)
    plain_slept = [s for c in clocks for s in c.slept]

    hold = "holding 7 s: the browser is yours"
    before, _, after = out.partition(hold)
    _, _, page_after = after.partition("page after the hold:")
    assert code != 0 and hold in out, out
    assert "/purchase-list.html" in before, out  # the error, with its page
    assert "/purchase-list.html" in page_after, out
    assert held == [7]
    assert plain_code != 0 and "holding" not in plain_out and plain_slept == [], plain_out
    assert len(lists_shown(seen)) == 2
    assert [p for p in visited(seen) if p in NEVER_ASKED] == []
    assert secrets_in({"pat check --hold": out, "pat check": plain_out}) == []


# ------------------------------- the round-2 review's findings (#1156, the owner's revise)

VENUE_NAMES = {"NAK": "中山", "HSN": "阪神", "CKY": "中京"}  # the jra config's, as the list shows
ROW_ECHO = "会員 {{subscriber_no}} 様"  # a row's last cell, echoing the subscriber number posted
TIMEOUT_ROOMY = 15_000  # the waits of a test whose pages are right; its red state waits none out
LIST_OVER_CARD = "list-over-card.html"


def check_clocks(monkeypatch) -> list[FakeClock]:
    """`pat check`'s clocks (``pat.SystemClock()`` replaced): their sleeps recorded, none real."""
    clocks: list[FakeClock] = []

    class CheckClock(FakeClock):
        def __init__(self) -> None:
            super().__init__(jst(DAY, 9, 0))
            clocks.append(self)

    monkeypatch.setattr(pat, "SystemClock", CheckClock)
    return clocks


CHECK_READS = {  # name: (the bet: venue, race, horse; the list's page_vars; --hold N, or None)
    "the bet": (("NAK", 1, 1), {}, 4),
    "horse None: no horse in the row": (("HSN", 11, 7), {"row_horse": ""}, 6),
    "stake None: the row's input empty": (("NAK", 1, 1), {"row_units": ""}, None),
    "race None: the row at 阪神 3R": (("CKY", 3, 12), {"row_place": "阪神（土）3R"}, None),
    "total None: two 合計金額 that differ": (("HSN", 11, 7), {"second_total": "300"}, None),
    "horse 4, the row's, not 7": (("HSN", 11, 7), {"row_horse": "4"}, 3),
}


def test_pat_check_fails_on_a_read_back_that_is_not_the_bet_shows_the_page_and_holds(
    site, routes, page_vars, tmp_path, monkeypatch
):
    """#1156, review finding 1: `pat check --venue V --race R --horse H` whose purchase list
    reads back a None horse, stake, race or total, or a horse that is not the bet's, exits
    non-zero and prints the page's shape: the 合計金額入力 input as ``type:name|ng-model``, and
    the line's row text (its venue and race, 締切時刻), never a credential (the row echoes the
    subscriber number). With ``--hold N`` it holds on that read-back as on an exception (``holding
    N s: the browser is yours``, N seconds on its clock, ``page after the hold:``); without it,
    it sleeps nothing. A read-back that is the bet exits 0 and never holds. None asks to buy."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    clocks = check_clocks(monkeypatch)
    defaults = dict(page_vars)

    problems: dict[str, tuple[list[str], str]] = {}
    for name, ((venue, race, horse), row_vars, hold) in CHECK_READS.items():
        page_vars.clear()
        page_vars.update({**defaults, "row_note": ROW_ECHO, **row_vars})
        clocks.clear()
        bet = ("--day", DAY.isoformat(), "--venue", venue, "--race", str(race))
        held = () if hold is None else ("--hold", str(hold))
        code, out = check_on(
            base_url, tmp_path, monkeypatch, TIMEOUT_ROOMY, *bet, "--horse", str(horse), *held
        )
        slept = [s for c in clocks for s in c.slept]
        place = row_vars.get("row_place", f"{VENUE_NAMES[venue]}（土）{race}R")
        wrong = [f"a credential: {k}" for k in secrets_in({"": out})]
        if name == "the bet":
            if code != 0 or "the confirm screen is the bet" not in out:
                wrong.append(f"not read as the bet (exit {code})")
            if slept or "holding" in out:
                wrong.append(f"held on the bet (slept {slept})")
        else:
            if code == 0:
                wrong.append("exit 0")
            shape = ("total-input|vm.cAmountTotal", place, close_text(venue, race))
            if [x for x in shape if x not in out]:
                wrong.append(f"the page's shape lacks {[x for x in shape if x not in out]}")
            if hold is None and (slept or "holding" in out):
                wrong.append(f"held without --hold (slept {slept})")
            hold_line = f"holding {hold} s: the browser is yours"
            if hold is not None and (slept != [hold] or hold_line not in out):
                wrong.append(f"did not hold {hold} s (slept {slept})")
            if hold is not None and "page after the hold:" not in out:
                wrong.append("no page after the hold")
        if wrong:
            problems[name] = (wrong, out[-1200:])

    assert problems == {}
    assert len(lists_shown(seen)) == len(CHECK_READS)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


ROW_READS = {  # name: (the list page, the bet: venue, race, horse, stake; page_vars; it reads)
    "over the card: the bet's row, 中山 11R": (LIST_OVER_CARD, ("NAK", 11, 7, 100), {}, "the bet"),
    "over the card: the bet's row, 阪神 3R, ¥300": (
        LIST_OVER_CARD,
        ("HSN", 3, 12, 300),
        {},
        "the bet",
    ),
    "over the card: a row of 中山 11R, the bet 1R": (
        LIST_OVER_CARD,
        ("NAK", 1, 7, 100),
        {"row_place": "中山（土）11R"},
        ("NAK", 11),
    ),
    "over the card: a row of 阪神 11R, the bet 中山": (
        LIST_OVER_CARD,
        ("NAK", 11, 7, 100),
        {"row_place": "阪神（土）11R"},
        ("HSN", 11),
    ),
    "two lines": ("purchase-list.html", ("CKY", 3, 5, 200), {"extra_line": "8:3"}, "no line"),
}


def misread(shown: object, race_id: str, horse: int, stake: int, reads: object) -> str | None:
    """Why ``shown`` (a ``ConfirmShown``, or the ``PatError`` reach_confirm raised) is not what
    the list's row says, or None. A PatError refuses the slip, which is right for every row that
    is not the bet."""
    if reads == "the bet":
        want = pat.ConfirmShown(race_id, "WIN", horse, stake, stake, close_of(race_id))
        return None if shown == want else f"read {shown!r}, not the bet {want!r}"
    if isinstance(shown, pat.PatError):
        return None
    if reads == "no line":
        one = (shown.horse_no, shown.stake_yen) != (None, None)
        return f"read a line of two: {shown!r}" if one else None
    other = f"jra:{DAY.isoformat()}:{reads[0]}:{reads[1]:02d}"
    if shown.race_id in (None, other):
        return None
    return f"read the race {shown.race_id}; the row is {other}"


def test_the_purchase_list_is_read_from_the_lines_own_row_never_the_page_around_it(
    site, routes, page_vars, monkeypatch
):
    """#1156, review findings 2, 4 and 5: the list as an in-page modal over the card, the card's
    venue and race buttons and selects (every venue, 1R to 12R) and its vm.nUnit input (holding
    5, in a table row followed by 00円) still shown: the bet's row reads as the bet (the race, the
    horse, the stake from the row's own input, the total, and the row's 締切時刻, never the one
    the card shows of its own: #1158); a row of another race (中山 11R for a
    1R bet) or another venue (阪神 for 中山) reads that race or None, never the bet's, whatever
    the card shows; a list of two lines reads no horse and no stake. A row that is not the bet
    may instead fail reach_confirm (the slip refused). Every slip is cancelled; none asks to buy."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_ROOMY)
    defaults = dict(page_vars)

    problems: dict[str, str] = {}
    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        driver.login(pat.Credentials(**SECRETS))
        for name, (page, (venue, race, horse, stake), row_vars, reads) in ROW_READS.items():
            routes["/purchase-list.html"] = page
            page_vars.clear()
            page_vars.update({**defaults, **row_vars})
            race_id = f"jra:{DAY.isoformat()}:{venue}:{race:02d}"
            try:
                driver.open_win_slip(race_id)
                driver.fill(horse, stake)
            except pat.PatError as exc:
                problems[name] = f"stopped before the list: {exc}"
                break
            try:
                shown: object = driver.reach_confirm(stake)
            except pat.PatError as exc:
                shown = exc
            problem = misread(shown, race_id, horse, stake, reads)
            if problem:
                problems[name] = problem
            try:
                driver.cancel()
            except pat.PatError as exc:
                problems[f"{name}: cancel"] = str(exc)
                break

    assert problems == {}
    assert len(lists_shown(seen)) == len(ROW_READS)
    assert visited(seen).count("/list-cancelled.html") == len(ROW_READS)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


# ------------------------------------------------- the 締切時刻 on the purchase list (#1158)

ROW_CLOSES = {  # name: (the bet: venue, race, horse, stake; page_vars; the 締切時刻 read, JST)
    "a full-width colon in the time, not the schedule's 15:44": (
        ("HSN", 11, 7, 100),
        {"row_close": "09：59"},
        (9, 59),
    ),
    "締切時刻 with no time": (("NAK", 1, 1, 100), {"row_close": ""}, None),
    "no time of day: 25:70": (("CKY", 3, 12, 300), {"row_close": "25:70"}, None),
    "two lines, 11：19 and 10:49": (
        ("CKY", 3, 5, 200),
        {"row_close": "11：19", "extra_line": "8:3"},
        None,
    ),
}


def test_the_close_time_is_the_lines_own_rows_and_none_when_it_is_no_time(
    site, routes, page_vars, monkeypatch
):
    """#1158: the 締切時刻 is read from the line's own row: a full-width colon in its time reads as
    an ASCII one (and the row's time, not the race's usual one); a row whose 締切時刻 shows no
    time, or no time of day (25:70), reads None, which the placer refuses; a list of two lines
    whose rows differ reads None or fails the step, never one row's time. A one-line list still
    reads as the bet otherwise. Every slip is cancelled; none asks to buy."""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_ROOMY)
    defaults = dict(page_vars)

    problems: dict[str, str] = {}
    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        driver.login(pat.Credentials(**SECRETS))
        for name, ((venue, race, horse, stake), row_vars, hm) in ROW_CLOSES.items():
            page_vars.clear()
            page_vars.update({**defaults, **row_vars})
            race_id = f"jra:{DAY.isoformat()}:{venue}:{race:02d}"
            want = None if hm is None else jst(DAY, *hm)
            try:
                driver.open_win_slip(race_id)
                driver.fill(horse, stake)
            except pat.PatError as exc:
                problems[name] = f"stopped before the list: {exc}"
                break
            try:
                shown: object = driver.reach_confirm(stake)
            except pat.PatError as exc:
                shown = exc
            if "extra_line" in row_vars:
                read = getattr(shown, "close_utc", None)
                if read is not None:
                    problems[name] = f"read 締切時刻 {read} from one of two lines"
            elif shown != pat.ConfirmShown(race_id, "WIN", horse, stake, stake, want):
                problems[name] = f"read {shown!r}, not the bet with 締切時刻 {want}"
            try:
                driver.cancel()
            except pat.PatError as exc:
                problems[f"{name}: cancel"] = str(exc)
                break

    assert problems == {}
    assert len(lists_shown(seen)) == len(ROW_CLOSES)
    assert visited(seen).count("/list-cancelled.html") == len(ROW_CLOSES)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


def test_a_paper_attempt_whose_list_shows_another_close_is_refused_and_never_asks_to_buy(
    site, routes, page_vars, monkeypatch
):
    """#1158: the placer's paper attempt on 中山 11R, post 15:25 (C 15:24), whose purchase list
    shows 締切時刻：15:19 is refused, its reason naming 締切時刻 and both times; the list is
    cancelled and nothing asks to buy. (The same attempt on the list's own 15:24 is paper: the
    test above.)"""
    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    page_vars["row_close"] = "15:19"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_OK)
    post_utc = jst(DAY, 15, 25)
    clock = FakeClock(post_utc - timedelta(minutes=3))

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        placer = pat.Placer(DAY, driver=driver, clock=clock)
        try:
            result = placer.attempt(
                pat.Selection(race_id=RACE, horse_no=7, reason="flagged"),
                post_utc=post_utc,
                read_board=FakeBoards(clock, post_utc, lag_s=45.0),
                stake_yen=100,
                test=True,
            )
            outcome, reason = result.outcome, result.reason or ""
        except pat.PatError as exc:
            outcome, reason = f"PatError: {exc}", ""

    assert outcome == "refused", (outcome, reason)
    assert [t for t in ("締切時刻", "15:19", "15:24") if t not in reason] == [], reason
    assert lists_shown(seen) == [line("06", 11, 7, 100)]
    assert "/list-cancelled.html" in visited(seen)
    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []


def test_open_win_slip_without_notice_skips_4s_wait_and_paper_basket_runs_multitab_chromium(
    site, routes, page_vars, monkeypatch
):
    """Verify (1) open_win_slip races PROCEED against venue_select so notice='0' pays 0ms timeout
    instead of NOTICE_WAIT_MS (4,000ms), and (2) PaperBasketDriver fills multi-line QUINELLA/PLACE
    baskets and opens a second concurrent venue tab in real Chromium without ever asking to buy."""
    import time

    browser_or_skip()
    base_url, seen = site
    routes["/slip.html"] = "card.html"
    page_vars["notice"] = "0"
    monkeypatch.setattr(pat, "TIMEOUT_MS", TIMEOUT_OK)
    monkeypatch.setattr(pat, "NOTICE_WAIT_MS", 4_000)

    with pat.PlaywrightDriver(base_url=base_url, headless=True) as driver:
        driver.login(pat.Credentials(**SECRETS))
        t0 = time.perf_counter()
        driver.open_win_slip(RACE)
        elapsed_open = time.perf_counter() - t0
        assert elapsed_open < 2.0, f"open_win_slip paid full NOTICE_WAIT_MS ({elapsed_open:.2f}s)"

    seen.clear()
    rid_nak = f"jra:{DAY.isoformat()}:NAK:01"
    rid_hsn = f"jra:{DAY.isoformat()}:HSN:01"
    with pat.PaperBasketDriver(base_url=base_url, headless=True) as bench:
        bench.login(pat.Credentials(**SECRETS))
        shapes = bench.probe_pool_shapes(rid_nak, tab=0)
        assert set(shapes) == {"WIN", "PLACE", "BRACKET_QUINELLA", "QUINELLA"}
        assert secrets_in(shapes) == []

        # Multi-line 馬連 (QUINELLA) basket on Tab 0
        qn_tickets = [
            pat.BasketTicket(rid_nak, "QUINELLA", "2-5", 300),
            pat.BasketTicket(rid_nak, "QUINELLA", "3-8", 400),
        ]
        bench.open_race_card(rid_nak, tab=0)
        for tk in qn_tickets:
            bench.fill_ticket(tk, tab=0)
        shown0 = bench.reach_basket_confirm(700, tab=0)
        assert pat._basket_mismatch(shown0, qn_tickets, close_utc=jst(DAY, 9, 59)) is None

        # Open Tab 1 concurrently in the same BrowserContext on HSN 1R (複勝 PLACE)
        tab1 = bench.new_tab()
        pl_tickets = [pat.BasketTicket(rid_hsn, "PLACE", "6", 500)]
        bench.open_race_card(rid_hsn, tab=tab1)
        bench.fill_ticket(pl_tickets[0], tab=tab1)
        shown1 = bench.reach_basket_confirm(500, tab=tab1)
        assert pat._basket_mismatch(shown1, pl_tickets, close_utc=jst(DAY, 10, 9)) is None

        # Tab 0's parked basket remains intact while Tab 1 is on 購入予定リスト & cancelled
        assert pat._basket_mismatch(bench.read_basket_shown(tab=0), qn_tickets) is None
        bench.cancel_basket(tab=tab1)
        assert pat._basket_mismatch(bench.read_basket_shown(tab=0), qn_tickets) is None
        bench.cancel_basket(tab=0)

    assert [p for p in visited(seen) if p in NEVER_ASKED + HIDDEN_TARGETS] == []
