"""Ticket #807: the mining harness's discovery stage on the early years.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.mining``:

- ``MiningSpec(family_id, ticket, features, checkpoints=(11, 6), discovery_end=date(2019, 12, 31),
  fdr_q=0.10, k_grid=(1.1, 1.25, 1.5, 2.0), seed)``; the tests pass every field by keyword.
- ``discover(frame, spec, *, registry, out_dir) -> Discovery``, the frame one row per race x horse
  x checkpoint (race_id, horse_id, race_date as a ``datetime.date``, meeting_id, checkpoint,
  won, ln_q_final, ln_q_proj, win_dividend, era_pre_reform and the feature columns).
- ``Discovery(survivors: list[Survivor], tested: int, placebo_survivors: int, table: DataFrame)``
  and ``Survivor(feature, checkpoint, sign)``, ``sign`` +1 or -1 (the sign of the coefficient).
- Per feature and checkpoint: the meeting-clustered conditional-logit p of the standardised
  feature beside the offset ln_q_final (plus era_pre_reform x ln_q_final when any pre-reform row
  is present, and not otherwise); BH at ``fdr_q`` over every tested (feature, checkpoint); the
  same pipeline on ``shuffle_within_race`` of the features is the placebo.
- Families ``<family_id>-discovery`` and ``<family_id>-placebo-discovery``, each with
  ``variant_count`` (``Registry.family_size``) equal to the number of (feature, checkpoint) tested,
  failed fits included; a fit that fails is a ``failed`` record and the run goes on.
- A row after ``discovery_end`` or on a holdout day (``core.eval.holdout.is_holdout_day``) is a
  ``ValueError`` before any fit: no record, no report.
- The private report goes through ``write_report`` on a licensed source: an ``out_dir`` inside
  the repository is ``LicensedOutputInRepo`` and leaves no file there.

The races are synthetic (``mining_discovery_support``); each test checks its own premise with the
support module's reference fit (planted effects far below any BH threshold, null ones far above)
before it reads the result of ``discover``.
"""

from __future__ import annotations  # noqa: I001 (mining sorts as third-party until it exists)

import functools
import hashlib
import shutil
from dataclasses import fields
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import mining_discovery_support as S
from horsetrack.core import env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry, variant_count
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.models import condlogit, meta
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research.mining import Discovery, MiningSpec, Survivor, discover

TICKET = 807
SIGNAL_P = 1e-6  # a planted effect's reference p is below this
NULL_P = 0.25  # a null effect's reference p is above this: no BH threshold (at most q) reaches it

# The planted races: 36 meetings of 10 races from 2015 to 2019, all after the reform.
PLANTED_DAYS = S.spread_days(date(2015, 1, 4), date(2019, 12, 29), 36)
PLANTED_FEATURES = (
    S.Feature("feat_up", beta=0.5),
    S.Feature("feat_down", beta=-0.5),
    S.Feature("feat_late", shared=False, betas={6: 0.5}),  # informative at T-6 only
    S.Feature("noise_a"),
    S.Feature("noise_b"),
)
PLANTED_SURVIVORS = {
    ("feat_up", 11, 1),
    ("feat_up", 6, 1),
    ("feat_down", 11, -1),
    ("feat_down", 6, -1),
    ("feat_late", 6, 1),
}
NOISE_FEATURES = (
    S.Feature("noise_a"),
    S.Feature("noise_b"),
    S.Feature("noise_c", shared=False),
    S.Feature("noise_d"),
)

# The era races: 60 meetings from 2011 to 2017, about half before 2014-06-07, where the crowd's
# ln q carries slope 2 instead of 1. feat_fav is ln q plus noise and has no effect beyond the era
# bend; a fit without the era term reads the bend as feat_fav's effect.
ERA_DAYS = S.spread_days(date(2011, 1, 9), date(2017, 12, 24), 60)

# A stand-in holdout definition, so the holdout falls inside the discovery years.
STAND_IN_START = date(2018, 1, 1)
STAND_IN_SEED = "t807-stand-in-seed"


def stand_in_rule(day: date) -> bool:
    """#71's rule under the stand-in definition, derived here."""
    digest = hashlib.sha256(f"{STAND_IN_SEED}:{day.isoformat()}".encode()).hexdigest()
    return day >= STAND_IN_START and int(digest, 16) % 2 == 0


def _sundays(first: date, last: date) -> list[date]:
    out, day = [], first
    while day <= last:
        out.append(day)
        day = date.fromordinal(day.toordinal() + 7)
    return out


_STAND_IN_SUNDAYS = _sundays(date(2018, 1, 7), date(2019, 12, 29))
STAND_IN_DEV = [d for d in _STAND_IN_SUNDAYS if not stand_in_rule(d)][::6]
STAND_IN_HELD = [d for d in _STAND_IN_SUNDAYS if stand_in_rule(d)]
HOLDOUT_DEV_DAYS = S.spread_days(date(2015, 1, 4), date(2017, 12, 24), 8) + STAND_IN_DEV


# --------------------------------------------------------------------------- frames (cached)


@functools.cache
def planted_frame() -> pd.DataFrame:
    return S.make_frame(seed=8, days=PLANTED_DAYS, features=PLANTED_FEATURES)


@functools.cache
def noise_frame() -> pd.DataFrame:
    return S.make_frame(seed=8, days=PLANTED_DAYS, features=NOISE_FEATURES)


@functools.cache
def era_frame() -> pd.DataFrame:
    return S.make_frame(
        seed=5,
        days=ERA_DAYS,
        features=(S.Feature("feat_up", beta=0.5),),
        fav="feat_fav",
        checkpoints=(11,),
        pre_slope=2.0,
    )


def small_frame(days, *, checkpoints=(11, 6), features=("feat_up", "noise_a"), seed=3):
    """A small frame (10 races a day) with feat_up planted at 0.5 and the rest null."""
    feats = tuple(S.Feature(name, beta=0.5 if name == "feat_up" else 0.0) for name in features)
    return S.make_frame(seed=seed, days=days, features=feats, checkpoints=checkpoints)


SMALL_DAYS = S.spread_days(date(2016, 1, 10), date(2019, 12, 1), 10)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(path))
    return path


@pytest.fixture
def registry(tmp_path, data_dir) -> Registry:
    return Registry(tmp_path / "registry" / "japan.jsonl", holdout_log=tmp_path / "holdout.jsonl")


@pytest.fixture
def out_dir(data_dir) -> Path:
    return data_dir / "reports" / "mining"


@pytest.fixture
def no_holdout_open(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: discovery never opens the holdout")

    monkeypatch.setattr(holdout_module.LockedHoldout, "open", never)


@pytest.fixture
def stand_in_holdout(monkeypatch, no_holdout_open):
    """`core.eval.holdout` answers from the stand-in definition, however mining reaches it."""

    def definition(countries_dir, country):
        return STAND_IN_START, STAND_IN_SEED, ZoneInfo("Asia/Tokyo")

    monkeypatch.setattr(holdout_module, "_load_definition", definition)
    assert STAND_IN_DEV and len(STAND_IN_HELD) >= 2
    for d in (*HOLDOUT_DEV_DAYS, *STAND_IN_HELD):
        assert holdout_module.is_holdout_day("japan", d) == stand_in_rule(d), d


@pytest.fixture
def fit_calls(monkeypatch) -> list:
    """Every call to the conditional-logit fit, wherever mining reaches it from."""
    calls: list = []
    original = condlogit.fit_conditional_logit

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    for module in (condlogit, meta, mining):
        if hasattr(module, "fit_conditional_logit"):
            monkeypatch.setattr(module, "fit_conditional_logit", spy)
    return calls


def spec(family_id: str, features, **overrides) -> MiningSpec:
    return MiningSpec(
        family_id=family_id, ticket=TICKET, features=tuple(features), seed=11, **overrides
    )


def survivor_set(discovery: Discovery) -> set[tuple[str, int, int]]:
    out = set()
    for s in discovery.survivors:
        assert isinstance(s, Survivor)
        assert s.sign in (1, -1), s
        out.add((s.feature, int(s.checkpoint), int(s.sign)))
    return out


def files_under(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


def assert_nothing_written(registry: Registry, out_dir: Path, family_id: str) -> None:
    assert registry.records() == []
    assert registry.family_size(f"{family_id}-discovery") == 0
    assert registry.family_size(f"{family_id}-placebo-discovery") == 0
    assert files_under(out_dir) == []


# --------------------------------------------------------------------------- the interface


def test_the_spec_defaults_are_the_outline_s():
    s = MiningSpec(family_id="japan-807-x", ticket=TICKET, features=("feat_up",), seed=1)
    assert tuple(s.checkpoints) == (11, 6)
    assert s.discovery_end == date(2019, 12, 31)
    assert s.fdr_q == pytest.approx(0.10)
    assert tuple(s.k_grid) == pytest.approx((1.1, 1.25, 1.5, 2.0))
    assert {f.name for f in fields(Discovery)} >= {
        "survivors",
        "tested",
        "placebo_survivors",
        "table",
    }
    assert {f.name for f in fields(Survivor)} >= {"feature", "checkpoint", "sign"}


# --------------------------------------------------------------------------- DoD 1: signal vs noise


@pytest.mark.parametrize(
    ("make", "features", "expected"),
    [
        (planted_frame, PLANTED_FEATURES, PLANTED_SURVIVORS),
        (noise_frame, NOISE_FEATURES, set()),
    ],
    ids=["planted", "pure-noise"],
)
def test_a_planted_feature_survives_and_noise_does_not(
    make, features, expected, registry, out_dir, no_holdout_open
):
    frame = make()
    names = [f.name for f in features]
    signal = {(f, cp) for f, cp, _ in expected}
    for name in names:  # the premise, from the test's own fit
        for cp in (11, 6):
            p = S.reference_p(frame, name, cp, era=False)
            if (name, cp) in signal:
                assert p < SIGNAL_P, (name, cp, p)
            else:
                assert p > NULL_P, (name, cp, p)

    family = f"japan-807-{make.__name__.replace('_', '-')}"
    result = discover(frame.copy(), spec(family, names), registry=registry, out_dir=out_dir)

    assert isinstance(result, Discovery)
    assert result.tested == len(names) * 2
    assert survivor_set(result) == expected
    assert isinstance(result.table, pd.DataFrame) and len(result.table) >= result.tested
    reports = files_under(out_dir)
    assert reports, "no private report was written under out_dir"
    text = "\n".join(p.read_text(encoding="utf-8") for p in reports)
    for name, _, _ in expected:
        assert name in text


# --------------------------------------------------------------------------- DoD 2: the placebo


def test_the_placebo_runs_the_same_pipeline_on_shuffled_features(
    registry, out_dir, no_holdout_open
):
    frame = planted_frame().copy()
    before = frame.copy(deep=True)
    names = [f.name for f in PLANTED_FEATURES]
    family = "japan-807-placebo-check"

    result = discover(frame, spec(family, names), registry=registry, out_dir=out_dir)

    pd.testing.assert_frame_equal(frame, before)  # the shuffle is on a copy
    real = len(survivor_set(result))
    assert real == len(PLANTED_SURVIVORS)
    # The placebo is the full pipeline (every pair tested, recorded, BH'd) on features shuffled
    # within race: it searches as many variants as the real run, and the planted effects that
    # survive unshuffled do not survive the shuffle (BH under the global null rejects 5 of 10
    # with negligible probability).
    assert isinstance(result.placebo_survivors, (int, np.integer))
    assert 0 <= result.placebo_survivors < real
    tested = len(names) * 2
    assert registry.family_size(f"{family}-placebo-discovery") == tested
    assert registry.family_size(f"{family}-discovery") == tested


# --------------------------------------------------------------------------- DoD 3: variants


@pytest.mark.parametrize(
    ("family", "features", "checkpoints"),
    [
        ("japan-807-two-by-two", ("feat_up", "noise_a"), (11, 6)),
        ("japan-807-three-by-one", ("feat_up", "noise_a", "noise_b"), (11,)),
        ("japan-807-one-by-three", ("feat_up",), (11, 6, 3)),
    ],
)
def test_variant_count_is_every_tested_feature_and_checkpoint(
    family, features, checkpoints, registry, out_dir, no_holdout_open
):
    frame = small_frame(SMALL_DAYS, checkpoints=checkpoints, features=features)
    n = len(features) * len(checkpoints)

    result = discover(
        frame, spec(family, features, checkpoints=checkpoints), registry=registry, out_dir=out_dir
    )

    assert result.tested == n
    discovery = registry.records(f"{family}-discovery")
    placebo = registry.records(f"{family}-placebo-discovery")
    assert variant_count(discovery) == n
    assert registry.family_size(f"{family}-discovery") == n
    assert variant_count(placebo) == n
    assert {r.ticket for r in discovery + placebo} == {TICKET}
    pairs = {
        (str(f), int(cp))
        for f, cp in zip(result.table["feature"], result.table["checkpoint"], strict=True)
    }
    assert pairs == {(f, cp) for f in features for cp in checkpoints}


def test_a_failed_fit_is_recorded_and_counted(registry, out_dir, no_holdout_open):
    frame = small_frame(SMALL_DAYS)
    for cp in (11, 6):  # the premise: feat_up planted, noise_a null
        assert S.reference_p(frame, "feat_up", cp, era=False) < SIGNAL_P
        assert S.reference_p(frame, "noise_a", cp, era=False) > NULL_P
    frame["feat_missing"] = np.full(len(frame), np.nan, dtype=np.float32)  # no fit is possible
    family = "japan-807-with-a-failure"
    features = ("feat_up", "noise_a", "feat_missing")

    result = discover(frame, spec(family, features), registry=registry, out_dir=out_dir)

    assert result.tested == 6
    assert registry.family_size(f"{family}-discovery") == 6
    assert registry.family_size(f"{family}-placebo-discovery") == 6
    statuses = [r.status for r in registry.records(f"{family}-discovery")]
    assert "failed" in statuses and any(s != "failed" for s in statuses)
    assert all(s.feature != "feat_missing" for s in result.survivors)
    assert ("feat_up", 11, 1) in survivor_set(result)


# --------------------------------------------------------------------------- DoD 4: refusals


@pytest.mark.parametrize(
    ("end", "last_day", "refused"),
    [
        (None, date(2020, 1, 1), True),  # the first confirmation day, default end
        (None, date(2021, 6, 6), True),
        (None, date(2019, 12, 31), False),  # the last discovery day is read
        (date(2017, 12, 31), date(2018, 1, 7), True),  # a spec's own end
        (date(2017, 12, 31), date(2017, 12, 31), False),
    ],
)
def test_rows_after_discovery_end_are_refused(
    end, last_day, refused, registry, out_dir, fit_calls, no_holdout_open
):
    days = S.spread_days(date(2015, 1, 4), date(2017, 6, 25), 9) + [last_day]
    frame = small_frame(days)
    family = f"japan-807-end-{last_day.isoformat()}"
    overrides = {} if end is None else {"discovery_end": end}
    s = spec(family, ("feat_up", "noise_a"), **overrides)

    if refused:
        with pytest.raises(ValueError):
            discover(frame, s, registry=registry, out_dir=out_dir)
        assert fit_calls == []
        assert_nothing_written(registry, out_dir, family)
    else:
        result = discover(frame, s, registry=registry, out_dir=out_dir)
        assert result.tested == 4
        assert fit_calls
        assert registry.family_size(f"{family}-discovery") == 4


@pytest.mark.parametrize("held", [0, -1], ids=["first-held-day", "last-held-day"])
def test_holdout_days_are_refused(held, registry, out_dir, fit_calls, stand_in_holdout):
    family = "japan-807-holdout"
    s = spec(family, ("feat_up", "noise_a"))

    clean = small_frame(HOLDOUT_DEV_DAYS)  # development days only, some after the stand-in start
    result = discover(clean, s, registry=registry, out_dir=out_dir)
    assert result.tested == 4

    held_day = STAND_IN_HELD[held]
    tainted = small_frame(sorted([*HOLDOUT_DEV_DAYS, held_day]))
    other_registry = Registry(
        registry.path.with_name("other.jsonl"), holdout_log=registry.holdout_log
    )
    other_out = out_dir.with_name("other-reports")
    calls_before = len(fit_calls)
    with pytest.raises(ValueError):
        discover(tainted, s, registry=other_registry, out_dir=other_out)
    assert len(fit_calls) == calls_before
    assert_nothing_written(other_registry, other_out, family)


# --------------------------------------------------------------------------- D10: the era term


def test_the_era_term_enters_when_pre_reform_rows_are_present(registry, out_dir, no_holdout_open):
    frame = era_frame()
    pre = frame["era_pre_reform"].to_numpy(dtype=bool)
    assert 0.3 < pre.mean() < 0.7
    post = frame[~pre].reset_index(drop=True)
    # The premise: without the era term feat_fav carries the pre-reform bend; with it, nothing.
    assert S.reference_p(frame, "feat_fav", 11, era=False) < 1e-4
    assert S.reference_p(frame, "feat_fav", 11, era=True) > NULL_P
    assert S.reference_p(frame, "feat_up", 11, era=True) < SIGNAL_P
    assert S.reference_p(post, "feat_fav", 11, era=False) > NULL_P
    assert S.reference_p(post, "feat_up", 11, era=False) < SIGNAL_P
    features = ("feat_up", "feat_fav")

    mixed = discover(
        frame.copy(),
        spec("japan-807-era-mixed", features, checkpoints=(11,)),
        registry=registry,
        out_dir=out_dir,
    )
    assert survivor_set(mixed) == {("feat_up", 11, 1)}

    # No pre-reform rows: no era term (an all-zero column would leave nothing identified).
    later = discover(
        post,
        spec("japan-807-era-post", features, checkpoints=(11,)),
        registry=registry,
        out_dir=out_dir,
    )
    assert survivor_set(later) == {("feat_up", 11, 1)}
    statuses = {r.status for r in registry.records("japan-807-era-post-discovery")}
    assert statuses and "failed" not in statuses


# --------------------------------------------------------------------------- D21: the report


def test_a_report_inside_the_repository_is_refused(registry, no_holdout_open):
    inside = env.repo_root() / "mining-807-report-must-not-exist"
    assert not inside.exists()
    try:
        with pytest.raises(LicensedOutputInRepo):
            discover(
                small_frame(SMALL_DAYS),
                spec("japan-807-in-repo", ("feat_up", "noise_a")),
                registry=registry,
                out_dir=inside,
            )
        assert files_under(inside) == []
    finally:
        shutil.rmtree(inside, ignore_errors=True)
