"""The page tests' node runs are cached per session (ticket #863).

`run_js` in test_shadow_page.py (also used by test_shadow_page_pools.py and
test_best_bets_page.py) launches node once per call. Many tests render identical inputs, so a
pure render is cached for the test session and every caller gets a fresh copy.

Contract pinned here (the implementation goes where `run_js` lives, see "Where" below):

- `sp.NODE_LAUNCHES`: a module-level int on test_shadow_page, incremented by exactly one for
  every node subprocess `run_js` actually starts (a cache hit adds nothing; a run that fails adds
  one). Tests read it at call time and compare differences, never absolute values (the cache is
  per process and other tests fill it first).
- `sp.run_js(steps, tmp_path, *, servers=None, browser=False, hash_="", live_dom=False)`: the
  signature and the returned dict (`{"results": [...], "timers": [...]}`) are unchanged.
- A run is cacheable only when `browser` is false, `servers` is falsy and no step is a
  `poll` or `fire` step (the polling and timer lifecycle). Browser runs, runs with servers and
  runs with a poll/fire step always launch node and are never stored or served.
- The cache key is the content of the run, never its location: the text of `sp.HARNESS`, the
  bytes of the files `sp.SCRIPT` and `sp.BOARD_JS` point to (read at call time, so
  monkeypatching either module attribute takes effect), and the payload (steps, servers,
  browser, now, hash, liveDom). `tmp_path` is not part of it: the same run from two
  directories launches node once.
- Every call returns an independent object: a deep copy of the stored parsed JSON (also for the
  call that filled the cache), so mutating a result never reaches another call.
- A failing node run raises the same AssertionError as today and is not cached.

Where: `run_js`, `HARNESS`, `SCRIPT` and `BOARD_JS` stay attributes of test_shadow_page (other
files monkeypatch `sp.HARNESS` and `sp.run_js`); the cache and the counter may live in a helper
module beside it that `run_js` delegates to, but `sp.NODE_LAUNCHES` must be readable on `sp`
itself. Everything under tests/ counts as a test file to the role hook, so the coder cannot
edit it; this ticket's implementation belongs to whoever may edit tests/.
"""

from __future__ import annotations

import copy
import json
import shutil
import uuid
from pathlib import Path

import pytest
import test_shadow_page as sp

pytestmark = sp.needs_node

KEYS = sp.race_keys(sp.FEED)
V0, R0 = KEYS[0]
V1, R1 = KEYS[1]
assert R0 != R1


def render_steps(venue: str, race: str, nonce: str | None = None) -> list[dict]:
    """One renderShadow step; a fresh `nonce` (an ignored option) makes the run never seen
    before in this session, whatever other tests cached."""
    opts = {"now": sp.ms(sp.NOW), "venue": venue, "race": race}
    if nonce is not None:
        opts["_nonce"] = nonce
    return [sp.call("renderShadow", sp.FEED, sp.SHADOW, opts)]


def fresh() -> str:
    return uuid.uuid4().hex


def launches_during(fn) -> tuple[int, object]:
    before = sp.NODE_LAUNCHES
    out = fn()
    return sp.NODE_LAUNCHES - before, out


def html_of(out: dict) -> str:
    return out["results"][1]["result"]


def web_copy(tmp_path: Path, monkeypatch, *, shadow_tail: str = "", board_tail: str = "") -> Path:
    """Copies of shadow.js and board.js side by side in tmp_path/web (shadow.js requires
    ./board.js), the tails appended, and sp.SCRIPT / sp.BOARD_JS pointed at them."""
    web = tmp_path / "web"
    web.mkdir()
    shutil.copy(sp.SCRIPT, web / "shadow.js")
    shutil.copy(sp.BOARD_JS, web / "board.js")
    for name, tail in (("shadow.js", shadow_tail), ("board.js", board_tail)):
        if tail:
            with (web / name).open("a", encoding="utf-8") as fh:
                fh.write(tail)
    monkeypatch.setattr(sp, "SCRIPT", web / "shadow.js")
    monkeypatch.setattr(sp, "BOARD_JS", web / "board.js")
    return web


PATCH_RENDER = (
    '\nif (typeof module !== "undefined" && module.exports) {'
    " const o = module.exports.renderShadow;"
    " module.exports.renderShadow = function () {"
    ' return "<!--patched-->" + o.apply(this, arguments); };'
    "}\n"
)


# ------------------------------------------------------------------ the counter and the cache


def test_the_launch_counter_counts_real_node_launches(tmp_path):
    assert isinstance(sp.NODE_LAUNCHES, int)
    steps = render_steps(V0, R0, fresh())
    n, first = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    assert "data-race" in html_of(first)


def test_rendering_the_same_inputs_twice_launches_node_once(tmp_path):
    steps = render_steps(V0, R0, fresh())
    n, outs = launches_during(lambda: [sp.run_js(steps, tmp_path) for _ in range(4)])
    assert n == 1
    assert all(o == outs[0] for o in outs)
    assert R0 in html_of(outs[0])


def test_the_same_inputs_from_another_directory_hit_the_cache(tmp_path):
    steps = render_steps(V0, R0, fresh())
    other = tmp_path / "elsewhere"
    other.mkdir()
    n, (a, b) = launches_during(lambda: (sp.run_js(steps, tmp_path), sp.run_js(steps, other)))
    assert n == 1
    assert a == b


def test_render_all_twice_launches_node_once_and_gives_independent_pages(tmp_path):
    first = sp.render_all(tmp_path)
    n, second = launches_during(lambda: sp.render_all(tmp_path))
    assert n == 0
    assert list(first) == list(second)
    assert [str(p) for p in first.values()] == [str(p) for p in second.values()]
    # pages are fresh parses: editing one leaves the other whole
    page_a, page_b = first[R0], second[R0]
    assert page_a is not page_b
    before = len(page_b.find_all(attrs={"data-pool": True}))
    assert before > 0
    for node in page_a.find_all(attrs={"data-pool": True}):
        node.decompose()
    assert len(page_b.find_all(attrs={"data-pool": True})) == before
    assert len(sp.render_all(tmp_path)[R0].find_all(attrs={"data-pool": True})) == before


def test_different_payloads_launch_again_and_show_their_own_output(tmp_path):
    nonce = fresh()
    n, (a, b) = launches_during(
        lambda: (
            sp.run_js(render_steps(V0, R0, nonce), tmp_path),
            sp.run_js(render_steps(V1, R1, nonce), tmp_path),
        )
    )
    assert n == 2
    assert f'data-race="{R0}"' in html_of(a) and f'data-race="{R1}"' not in html_of(a)
    assert f'data-race="{R1}"' in html_of(b) and f'data-race="{R0}"' not in html_of(b)
    # both stay cached afterwards, each under its own key
    n, (a2, b2) = launches_during(
        lambda: (
            sp.run_js(render_steps(V0, R0, nonce), tmp_path),
            sp.run_js(render_steps(V1, R1, nonce), tmp_path),
        )
    )
    assert n == 0
    assert (a2, b2) == (a, b)


@pytest.mark.parametrize(
    "variant",
    [
        {"steps_extra": [sp.call("renderShadow", sp.FEED, None, {"now": sp.ms(sp.NOW)})]},
        {"hash_": "#" + R1},
        {"live_dom": True},
    ],
    ids=["extra step", "hash", "live dom"],
)
def test_every_part_of_the_payload_is_in_the_key(tmp_path, variant):
    steps = render_steps(V0, R0, fresh())
    extra = variant.get("steps_extra", [])
    kwargs = {k: v for k, v in variant.items() if k != "steps_extra"}
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    n, out = launches_during(lambda: sp.run_js(steps + extra, tmp_path, **kwargs))
    assert n == 1, "a changed payload must launch node again"
    n, again = launches_during(lambda: sp.run_js(steps + extra, tmp_path, **kwargs))
    assert n == 0
    assert again == out


def test_a_changed_payload_value_inside_a_step_is_a_new_run(tmp_path):
    nonce = fresh()
    steps = render_steps(V0, R0, nonce)
    changed = copy.deepcopy(steps)
    changed[0]["args"][2]["now"] += 60_000  # one minute later
    n, _ = launches_during(lambda: [sp.run_js(steps, tmp_path), sp.run_js(changed, tmp_path)])
    assert n == 2


# ------------------------------------------------------------------ the key includes the scripts


def test_identical_script_bytes_at_another_path_hit_the_cache(tmp_path, monkeypatch):
    steps = render_steps(V0, R0, fresh())
    n, orig = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    web_copy(tmp_path, monkeypatch)
    n, copied = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0
    assert copied == orig


def test_changed_shadow_js_bytes_launch_again_and_show_the_change(tmp_path, monkeypatch):
    steps = render_steps(V0, R0, fresh())
    n, orig = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    assert "<!--patched-->" not in html_of(orig)
    web_copy(tmp_path, monkeypatch, shadow_tail=PATCH_RENDER)
    n, patched = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    assert html_of(patched).startswith("<!--patched-->")
    assert html_of(patched).removeprefix("<!--patched-->") == html_of(orig)
    n, again = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0
    assert again == patched
    monkeypatch.undo()
    n, back = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0
    assert back == orig  # the original is still served for the original bytes


def test_changed_board_js_bytes_launch_again(tmp_path, monkeypatch):
    steps = render_steps(V0, R0, fresh())
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    web_copy(tmp_path, monkeypatch, board_tail="\n// changed\n")
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0


def test_changed_harness_text_launches_again(tmp_path, monkeypatch):
    steps = render_steps(V0, R0, fresh())
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    monkeypatch.setattr(sp, "HARNESS", sp.HARNESS + "\n// changed\n")
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    n, _ = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0


def test_a_failing_run_raises_each_time_and_is_never_cached(tmp_path, monkeypatch):
    web = web_copy(tmp_path, monkeypatch)
    (web / "shadow.js").write_text('throw new Error("boom");\n', encoding="utf-8")
    steps = render_steps(V0, R0, fresh())
    for _ in range(2):
        before = sp.NODE_LAUNCHES
        with pytest.raises(AssertionError):
            sp.run_js(steps, tmp_path)
        assert sp.NODE_LAUNCHES - before == 1


# ------------------------------------------------------------------ no state leaks


def test_mutating_a_result_does_not_leak_into_the_next_call(tmp_path):
    steps = render_steps(V0, R0, fresh())
    first = sp.run_js(steps, tmp_path)  # the call that fills the cache
    pristine = json.loads(json.dumps(first))
    first["results"][1]["result"] = "POISONED"
    first["results"][0]["requests"].append({"url": "x"})
    first["results"].append({"extra": 1})
    first["timers"].append(123)
    first["new_key"] = True
    n, second = launches_during(lambda: sp.run_js(steps, tmp_path))  # served from the cache
    assert n == 0
    assert second == pristine
    second["results"].clear()
    second["timers"].clear()
    second["results"] = None
    n, third = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0
    assert third == pristine


def test_every_call_gets_its_own_objects(tmp_path):
    steps = render_steps(V0, R0, fresh())
    n, (a, b) = launches_during(lambda: (sp.run_js(steps, tmp_path), sp.run_js(steps, tmp_path)))
    assert n == 1
    assert a == b
    assert a is not b
    assert a["results"] is not b["results"]
    assert a["timers"] is not b["timers"]
    for x, y in zip(a["results"], b["results"], strict=True):
        assert x is not y
        if "requests" in x:
            assert x["requests"] is not y["requests"]


def test_results_helper_lists_are_independent_too(tmp_path):
    steps = render_steps(V0, R0, fresh())
    a = sp.results(steps, tmp_path)
    a[0] = "POISONED"
    n, b = launches_during(lambda: sp.results(steps, tmp_path))
    assert n == 0
    assert b[0] != "POISONED"
    assert R0 in b[0]


# ------------------------------------------------------------------ lifecycle runs stay isolated


def test_identical_browser_runs_each_launch_node(tmp_path):
    steps = [{"fire": 5000}]
    servers = {"plain": {"feed": sp.FEED, "etag": '"p"'}}
    n, (a, b) = launches_during(
        lambda: (
            sp.run_js(steps, tmp_path, servers=servers, browser=True),
            sp.run_js(steps, tmp_path, servers=servers, browser=True),
        )
    )
    assert n == 2
    assert a is not b


def test_identical_browser_runs_without_servers_each_launch_node(tmp_path):
    steps = [{"fire": 5000}]
    n, _ = launches_during(lambda: [sp.run_js(steps, tmp_path, browser=True) for _ in range(3)])
    assert n == 3


def test_identical_runs_with_servers_each_launch_node(tmp_path):
    steps = [{"poll": True}]
    servers = {"plain": {"feed": sp.FEED, "etag": '"p"'}}
    n, (a, b) = launches_during(
        lambda: (
            sp.run_js(steps, tmp_path, servers=servers),
            sp.run_js(steps, tmp_path, servers=servers),
        )
    )
    assert n == 2
    for out in (a, b):  # the poll really ran against the fake servers
        assert any(r["url"] == "feed" for r in out["results"][1]["requests"])


def test_a_browser_run_does_not_poison_or_use_the_render_cache(tmp_path):
    steps = render_steps(V0, R0, fresh())
    n, cached = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 1
    # same steps as a browser run: a different key, and never stored
    n, _ = launches_during(lambda: [sp.run_js([], tmp_path, browser=True) for _ in range(2)])
    assert n == 2
    n, again = launches_during(lambda: sp.run_js(steps, tmp_path))
    assert n == 0
    assert again == cached
