"""The competition member's out-of-fold export for #98's meld (ticket #751; #531's study, #94).

Contract pinned here (`horsetrack.countries.japan.studies.competition`, `cs` below):

- `variant_members(level1, members, states, outer, selection, log=print) -> (u, se, errors)`:
  as before (each VARIANTS member's u on the outer folds' test rows, NaN elsewhere; a failed
  variant left out of u and named in errors), and `se`, keyed like u: each fold fit's
  `AbilityModel.predict` se_u on the same rows, NaN elsewhere.
- `member_export(level1, u, se, outer) -> pd.DataFrame`, the per-runner file the meld reads (the
  form of `studies.ability.level1_export` and `studies.interactions.level1_export`): one row per
  level-1 row in some outer fold's test rows (`outer` holds positions into level1) and no other;
  columns race_id, horse_id, race_date, oof_fold (the string `fold.test_start.isoformat()` of the
  fold whose test rows hold the row, so the fit that predicted it never trained on it) and, for
  each name in u (and no other), `u_<name>` and `se_u_<name>`.
- `compute_study(inputs, spec, scheme, log=print) -> (Study, export)`: the export is
  `member_export` over the study's outer level-1 quarters (#92's `level1_quarters` from
  `LEVEL1_FROM`) with every fitted VARIANTS member's u and se.
- `run_study` writes the export to `$HORSETRACK_DATA_DIR/features/japan/<artifact_stem>.parquet`
  (the stem names the spec hash and the data builds), returns its path as `export_path`, and every
  record of the run carries the export file's sha256 (its first 16 hex digits at least) in its
  data_builds or params.

The meld's side: `models.meld.member_frame` takes the export as a member (logp = u_<variant>
log-softmaxed within the race, as `studies.meld.read_members` reads interactions' u) beside
another member on a base whose `fold` is D9's quarter label, with no `InvalidProvenance`.

Not pinned: the export's row order, extra columns (the pooled member, the fold's selection),
dtypes beyond oof_fold's strings, the file's layout on disk. Expected values come from the inputs
handed in, from `AbilityModel` fitted here by hand (library code not under test) and from
`walk_forward`; every RNG is seeded and every path is under tmp_path.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import dataclasses
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import env
from horsetrack.core.eval import holdout
from horsetrack.core.eval.folds import Fold, FoldScheme, walk_forward
from horsetrack.core.eval.registry import FoldMetric, default_registry
from horsetrack.countries.japan.models import competition, meld
from horsetrack.countries.japan.models.ability import AbilityModel
from horsetrack.countries.japan.models.stacking import InvalidProvenance
from horsetrack.countries.japan.studies import ability
from horsetrack.countries.japan.studies import competition as cs
from horsetrack.countries.japan.studies import rating as c2_rating
from horsetrack.countries.japan.studies.calibration import Study, Variant

# isort: split
from competition_synth import study_frames

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMITTED_SUMMARY = REPO_ROOT / "docs" / "experiments" / "registry"
REAL_COUNTRIES = REPO_ROOT / "src" / "horsetrack" / "countries"
DATA_DIR_VAR = "HORSETRACK_DATA_DIR"
SCHEME = FoldScheme(
    unit="quarter",
    test_length=1,
    step=1,
    min_train=2,
    window="expanding",
    embargo_days=7,
    anchor_month=1,
)
BOOT = {"cluster_unit": "meeting", "sided": "one-sided", "level": 0.95, "n_boot": 40, "seed": 751}
TERMS = ("field_mean", "field_max", "field_x_rating")
KEY = ["race_id", "horse_id"]


def quiet(message) -> None:
    pass


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The data directory and the repository root are under tmp_path; the holdout is never
    opened; no test changes the real committed summary or a holdout log."""
    monkeypatch.setenv(DATA_DIR_VAR, str(tmp_path / "data"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(env, "repo_root", lambda: repo)
    opened = []

    def refuse(self, *args, **kwargs):
        opened.append(kwargs)
        raise AssertionError("the locked holdout was opened")

    monkeypatch.setattr(holdout.LockedHoldout, "open", refuse)

    def snapshot() -> dict[Path, bytes]:
        files = [*COMMITTED_SUMMARY.rglob("*"), *REAL_COUNTRIES.glob("*/holdout_log.jsonl")]
        return {p: p.read_bytes() for p in files if p.is_file()}

    before = snapshot()
    yield repo
    assert opened == [], "the locked holdout was opened"
    assert snapshot() == before, "a test changed the committed registry summary or a holdout log"


# --------------------------------------------------------------------------- synthetic level 1


def level1_frame(seed: int, weeks: int, *, first: date = date(2015, 1, 3)) -> pd.DataFrame:
    """A level-1 frame: each weekend day from `first`, two races of 6-8 starters from a pool of 70
    horses, with jockey, trainer and sire keys and one winner per race (finish_pos 1..n). Its
    index is not a RangeIndex: folds hold positions."""
    rng = np.random.default_rng(seed)
    parts = []
    for week in range(weeks):
        for d in (first + timedelta(days=7 * week), first + timedelta(days=7 * week + 1)):
            for race_no in (1, 2):
                n = int(rng.integers(6, 9))
                horses = rng.choice(70, size=n, replace=False)
                parts.append(
                    pd.DataFrame(
                        {
                            "race_id": f"jra:{d:%Y%m%d}:v1:{race_no:02d}",
                            "race_date": pd.Timestamp(d),
                            "meeting_id": f"{d:%Y%m%d}:v1",
                            "horse_id": [f"jra:h{h:04d}" for h in horses],
                            "finish_pos": rng.permutation(n) + 1,
                            "jockey_key": [f"j{h % 9}" for h in rng.integers(0, 90, n)],
                            "trainer_key": [f"t{h % 6}" for h in horses],
                            "sire_id": [f"jravan:s{h % 5}" for h in horses],
                        }
                    )
                )
    out = pd.concat(parts, ignore_index=True)
    out["won"] = out["finish_pos"].eq(1)
    out.index = 9000 - np.arange(len(out))  # positions, not labels
    return out


def date_folds(level1: pd.DataFrame, windows: list[tuple[date, date, date]]) -> list[Fold]:
    """Folds by hand: per (label, first, last), the test rows dated first..last and the training
    rows dated more than a week before `first`. The label is the fold's test_start: it need not be
    a calendar quarter's first day, so an export cannot read it off the race date."""
    dates = level1["race_date"].dt.date.to_numpy()
    folds = []
    for label, first, last in windows:
        test = np.flatnonzero((dates >= first) & (dates <= last))
        train = np.flatnonzero(dates < first - timedelta(days=7))
        folds.append(Fold(train, test, first - timedelta(days=8), label, last))
    return folds


def planted(n: int, folds: list[Fold], names, seed: int) -> tuple[dict, dict]:
    """Per name a u and an se on the folds' test rows, NaN elsewhere, all distinct values."""
    rng = np.random.default_rng(seed)
    test = np.zeros(n, dtype=bool)
    for f in folds:
        test[f.test_idx] = True
    u, se = {}, {}
    for name in names:
        u[name] = np.where(test, rng.normal(0.0, 1.0, n), np.nan)
        se[name] = np.where(test, rng.uniform(0.05, 0.9, n), np.nan)
    return u, se


def positions(level1: pd.DataFrame, export: pd.DataFrame) -> np.ndarray:
    """Each export row's position in level1, by (race_id, horse_id); -1 where absent."""
    keys = pd.MultiIndex.from_frame(level1[KEY].reset_index(drop=True))
    assert keys.is_unique
    return keys.get_indexer(pd.MultiIndex.from_frame(export[KEY]))


def assert_out_of_fold(level1: pd.DataFrame, export: pd.DataFrame, folds: list[Fold]) -> np.ndarray:
    """Every export row is a level-1 row in its oof_fold's test rows and not in its training
    rows; exactly the folds' test rows are exported, once each. Returns the rows' positions."""
    for col in ("race_id", "horse_id", "race_date", "oof_fold"):
        assert col in export.columns, sorted(export.columns)
    at = positions(level1, export)
    assert (at >= 0).all(), "an exported runner is not a level-1 row"
    assert len(np.unique(at)) == len(at), "a runner is exported twice"
    tested = np.unique(np.concatenate([f.test_idx for f in folds]))
    assert sorted(at) == list(tested), "the export holds exactly the outer folds' test rows"
    by_label = {f.test_start.isoformat(): f for f in folds}
    labels = export["oof_fold"].tolist()
    assert all(isinstance(x, str) for x in labels), "oof_fold is the fold's label as a string"
    for pos, label in zip(at, labels, strict=True):
        assert label in by_label, f"oof_fold {label!r} names no outer fold"
        fold = by_label[label]
        assert pos in set(fold.test_idx), (pos, label, "the row is in its fold's test rows")
        assert pos not in set(fold.train_idx), (pos, label, "its fold never trained on it")
    want = level1["race_date"].to_numpy()[at]
    got = pd.to_datetime(export["race_date"]).to_numpy()
    np.testing.assert_array_equal(got, want.astype(got.dtype))
    return at


# --------------------------------------------------------------------------- member_export

LAYOUTS = {
    # (label = test_start, first day, last day); gaps between folds and a lead-in before them
    "three_folds": (
        11,
        26,
        [
            (date(2015, 2, 11), date(2015, 2, 14), date(2015, 3, 29)),
            (date(2015, 4, 20), date(2015, 4, 25), date(2015, 5, 24)),
            (date(2015, 6, 1), date(2015, 6, 6), date(2015, 6, 28)),
        ],
        ("field_mean", "field_max", "field_x_rating", "field_all"),
    ),
    "two_folds": (
        12,
        20,
        [
            (date(2015, 3, 5), date(2015, 3, 7), date(2015, 4, 12)),
            (date(2015, 4, 30), date(2015, 5, 2), date(2015, 5, 17)),
        ],
        ("field_max", "field_all"),
    ),
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_each_exported_row_is_labelled_by_the_fold_whose_fit_did_not_train_on_it(layout):
    seed, weeks, windows, names = LAYOUTS[layout]
    level1 = level1_frame(seed, weeks)
    folds = date_folds(level1, windows)
    assert all(len(f.test_idx) for f in folds)
    outside = np.setdiff1d(np.arange(len(level1)), np.concatenate([f.test_idx for f in folds]))
    assert len(outside), "some runners lie outside every fold's test rows"
    u, se = planted(len(level1), folds, names, seed + 100)

    export = cs.member_export(level1, u, se, folds)

    at = assert_out_of_fold(level1, export, folds)
    assert not set(at) & set(outside), "no runner outside every test quarter is exported"
    wanted_u = {f"u_{n}" for n in names}
    wanted_se = {f"se_u_{n}" for n in names}
    assert {c for c in export.columns if c.startswith("u_")} == wanted_u, sorted(export.columns)
    assert {c for c in export.columns if c.startswith("se_u_")} == wanted_se
    for name in names:
        np.testing.assert_array_equal(export[f"u_{name}"].to_numpy(float), u[name][at])
        np.testing.assert_array_equal(export[f"se_u_{name}"].to_numpy(float), se[name][at])


# --------------------------------------------------------------------------- variant_members


def reference_fit(level1, members, states, fold, pick, terms) -> pd.DataFrame:
    """The variant's fit by hand: #92's pooled AbilityModel(k=3) at the fold's pick with the
    rating and #94's field columns of the pick's mu_before, on the fold's training rows."""
    drift, scale = pick["drift_var_per_day"], pick["scale"]
    mu = pd.DataFrame(
        {
            "race_id": level1["race_id"].to_numpy(),
            "rating": states[drift]["mu_before"].to_numpy(dtype=float),
        }
    )
    field = competition.interaction_columns(mu, rating_col="rating")[list(TERMS)].fillna(0.0)
    frame = pd.DataFrame(
        {col: level1[col].to_numpy() for col in ("race_id", "horse_id", "finish_pos")}
        | {col: level1[col].to_numpy(dtype=object) for col in ability.ENTITIES}
        | {ability.RATING: members[(drift, scale)].to_numpy(dtype=float)}
        | {t: field[t].to_numpy() for t in TERMS}
    )
    model = AbilityModel(
        k=3,
        discounts=(1.0, pick["pooled w2"], pick["pooled w3"]),
        entity_cols=ability.ENTITIES,
        features=[ability.RATING, *terms],
    )
    return model.fit(frame.iloc[fold.train_idx]).predict(frame.iloc[fold.test_idx])


def test_variant_members_returns_each_folds_se_u_beside_its_u():
    level1 = level1_frame(7511, 22)
    rng = np.random.default_rng(7512)
    n = len(level1)
    pairs = [(0.002, 1.0), (0.006, 0.5)]
    members = {p: pd.Series(rng.normal(0.0, 1.0, n), index=level1.index) for p in pairs}
    states = {
        p[0]: pd.DataFrame({"mu_before": rng.normal(0.0, 1.0, n)}, index=level1.index)
        for p in pairs
    }
    folds = date_folds(
        level1,
        [
            (date(2015, 4, 1), date(2015, 4, 4), date(2015, 4, 26)),
            (date(2015, 5, 2), date(2015, 5, 2), date(2015, 5, 31)),
        ],
    )
    selection = [
        {"fold": f.test_start.isoformat(), "drift_var_per_day": d, "scale": s}
        | {"pooled w2": w2, "pooled w3": w3}
        for f, (d, s), (w2, w3) in zip(folds, pairs, [(0.5, 0.25), (0.7, 0.3)], strict=True)
    ]

    u, se, errors = cs.variant_members(level1, members, states, folds, selection, log=quiet)

    assert errors == {}, errors
    assert set(u) == set(se) == set(cs.VARIANTS)
    tested = np.zeros(n, dtype=bool)
    for f in folds:
        tested[f.test_idx] = True
    for name, terms in cs.VARIANTS.items():
        assert np.isnan(se[name][~tested]).all(), name
        for fold, pick in zip(folds, selection, strict=True):
            want = reference_fit(level1, members, states, fold, pick, terms)
            np.testing.assert_allclose(
                u[name][fold.test_idx], want["u"].to_numpy(), rtol=0, atol=1e-8, err_msg=name
            )
            np.testing.assert_allclose(
                se[name][fold.test_idx], want["se_u"].to_numpy(), rtol=0, atol=1e-8, err_msg=name
            )
            assert (want["se_u"].to_numpy() > 0).all()
    gap = np.nanmax(np.abs(se["field_mean"] - se[cs.COMBINED]))
    assert gap > 1e-6, "each variant's se is its own fit's"


# --------------------------------------------------------------------------- compute_study

PAIR = (0.004, 1.0)


def stub_level1(mp, frames: dict, se: dict) -> None:
    """#92's level 1 and the variant fits stood in for (one rating pair, fixed discounts, the
    planted u and se); the R_eff stage fails, which fails the REFF record alone."""
    u = frames["u"]

    def member_grid(results, frame, *args, **kwargs):
        states = pd.DataFrame({"mu_before": 0.0, "sigma_before": 1.0}, index=frame.index)
        return {PAIR: pd.Series(0.0, index=frame.index)}, {PAIR[0]: states}

    def select_pairs(frame, members, outer, *args, **kwargs):
        return [
            {"fold": f.test_start.isoformat(), "drift_var_per_day": PAIR[0], "scale": PAIR[1]}
            for f in outer
        ]

    def select_discounts(frame, grid, outer, picks, *args, **kwargs):
        return [p | {"pooled w2": 0.5, "pooled w3": 0.25} for p in picks]

    def level1_members(frame, *args, **kwargs):
        n = len(frame)
        return {ability.POOLED: u[ability.POOLED].copy()}, np.full(n, np.nan), np.full(n, None)

    def variant_members(*args, **kwargs):
        return {n: u[n].copy() for n in cs.VARIANTS}, {n: se[n].copy() for n in cs.VARIANTS}, {}

    def no_graph(*args, **kwargs):
        raise MemoryError("synthetic: no comparison graph in this test")

    mp.setattr(c2_rating, "member_grid", member_grid)
    mp.setattr(ability, "select_pairs", select_pairs)
    mp.setattr(ability, "level1_grid", lambda *args, **kwargs: object())
    mp.setattr(ability, "select_discounts", select_discounts)
    mp.setattr(ability, "level1_members", level1_members)
    mp.setattr(cs, "variant_members", variant_members)
    mp.setattr(cs, "fold_comparability", no_graph)


@pytest.fixture(scope="module")
def computed():
    frames = study_frames(7513, [ability.POOLED, *cs.VARIANTS])
    rng = np.random.default_rng(7514)
    se = {
        n: np.where(np.isnan(frames["u"][n]), np.nan, rng.uniform(0.05, 0.9, len(frames["level1"])))
        for n in cs.VARIANTS
    }
    inputs = ability.Inputs(
        level1=frames["level1"], results=frames["results"], price=frames["price"], counts={}
    )
    with pytest.MonkeyPatch.context() as mp:
        stub_level1(mp, frames, se)
        out = cs.compute_study(inputs, cs.build_spec(SCHEME, BOOT), SCHEME, log=quiet)
    assert isinstance(out, tuple) and len(out) == 2, "compute_study returns (study, export)"
    study, export = out
    level1 = frames["level1"]
    quarters = ability.level1_quarters(level1["race_date"], SCHEME)
    outer = [q for q in quarters if q.test_start >= ability.LEVEL1_FROM]
    return {"frames": frames, "se": se, "study": study, "export": export, "outer": outer}


def test_compute_study_exports_every_variants_u_and_se_out_of_fold(computed):
    frames, export, outer = computed["frames"], computed["export"], computed["outer"]
    level1 = frames["level1"]
    assert len(outer) >= 4

    at = assert_out_of_fold(level1, export, outer)

    assert len(at) == int(level1["race_date"].ge(pd.Timestamp(ability.LEVEL1_FROM)).sum())
    for name in cs.VARIANTS:
        np.testing.assert_array_equal(
            export[f"u_{name}"].to_numpy(float), frames["u"][name][at], err_msg=name
        )
        np.testing.assert_array_equal(
            export[f"se_u_{name}"].to_numpy(float), computed["se"][name][at], err_msg=name
        )
    scored = {v.name for v in computed["study"].variants if v.error is None}
    assert set(cs.VARIANTS) <= scored, "the export leaves the scoring as it was"


def log_softmax_within(v: np.ndarray, race: np.ndarray) -> np.ndarray:
    s = pd.Series(v)
    top = s.groupby(race).transform("max").to_numpy()
    total = pd.Series(np.exp(v - top)).groupby(race).transform("sum").to_numpy()
    return v - top - np.log(total)


def test_the_export_is_a_meld_member_beside_another_with_no_invalid_provenance(computed):
    frames, export, outer = computed["frames"], computed["export"], computed["outer"]
    level1, price = frames["level1"], frames["price"]
    # #98's base: the priced starters, `fold` their D9 quarter (studies.meld.quarters' rule).
    quarters = walk_forward(price["race_date"], scheme=dataclasses.replace(SCHEME, min_train=1))
    fold = np.full(len(price), None, dtype=object)
    for q in quarters:
        fold[q.test_idx] = q.test_start.isoformat()
    base = price.loc[fold != None, KEY].assign(fold=fold[fold != None])  # noqa: E711
    assert base["fold"].nunique() >= 3

    race = pd.factorize(export["race_id"].to_numpy(dtype=object))[0]
    members = {
        f"competition_{name}": pd.DataFrame(
            {
                "race_id": export["race_id"].to_numpy(dtype=object),
                "horse_id": export["horse_id"].to_numpy(dtype=object),
                "logp": log_softmax_within(export[f"u_{name}"].to_numpy(float), race),
                "oof_fold": export["oof_fold"].to_numpy(dtype=object),
            }
        )
        for name in cs.VARIANTS
    }
    # Another member (#92's pooled stand-in), its fold labels from the quarters directly.
    own = np.full(len(level1), None, dtype=object)
    for q in outer:
        own[q.test_idx] = q.test_start.isoformat()
    keep = own != None  # noqa: E711
    pooled = frames["u"][ability.POOLED][keep]
    members["ability"] = level1.loc[keep, KEY].assign(
        logp=log_softmax_within(pooled, pd.factorize(level1.loc[keep, "race_id"])[0]),
        oof_fold=own[keep],
    )

    try:
        out = meld.member_frame(members, base)
    except InvalidProvenance as exc:
        pytest.fail(f"the competition export is not out of fold for the meld's folds: {exc}")

    assert len(out) == len(base), "every priced starter in a fold has every member"
    for name in members:
        assert np.isfinite(out[name].to_numpy(float)).all(), name


# --------------------------------------------------------------------------- run_study


def fake_store(data: Path) -> None:
    """The store files whose bytes name the run's data builds (never parsed: reads are stubbed)."""
    for path, content in (
        (data / "processed" / "jra" / "runners.parquet", b"synthetic runners"),
        (data / "processed" / "jra" / "races.parquet", b"synthetic races"),
        (data / "processed" / "jravan" / "horse_pedigree.parquet", b"synthetic pedigree"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def handmade_study() -> Study:
    study = Study(counts={"level1_races": 321})
    for hypothesis, name in cs.PLANNED:
        metric = FoldMetric("all_folds", "delta_ll_standalone", 0.001, -0.002, 0.004, 100)
        study.variants.append(
            Variant(hypothesis, name, "walk_forward:synthetic", {}, {}, metrics=(metric,))
        )
    return study


def handmade_export(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 12 + seed % 7
    out = pd.DataFrame(
        {
            "race_id": [f"jra:20150110:v1:{k // 6 + 1:02d}" for k in range(n)],
            "horse_id": [f"jra:h{seed % 100:02d}{k:03d}" for k in range(n)],
            "race_date": pd.Timestamp("2015-01-10"),
            "oof_fold": pd.Series(["2015-01-01"] * n, dtype="string"),
        }
    )
    for name in cs.VARIANTS:
        out[f"u_{name}"] = rng.normal(0.0, 1.0, n)
        out[f"se_u_{name}"] = rng.uniform(0.05, 0.9, n)
    return out


@pytest.mark.parametrize("seed", [7515, 7522])
def test_run_study_writes_the_export_by_spec_and_builds_and_records_its_digest(
    tmp_path, monkeypatch, isolated, seed
):
    data = tmp_path / "data"
    fake_store(data)
    export = handmade_export(seed)

    def compute_study(inputs, spec, scheme, log=print):
        return handmade_study(), export.copy()

    monkeypatch.setattr(cs, "load_inputs", lambda log=print: object())
    monkeypatch.setattr(cs, "compute_study", compute_study)

    result = cs.run_study(out_dir=tmp_path / "reports", log=quiet)

    path = Path(result["export_path"])
    stem = result["artifact_stem"]
    assert stem.startswith(f"competition-japan-{result['spec_hash'][:12]}-"), stem
    assert path == data / "features" / "japan" / f"{stem}.parquet"
    assert path.is_file()
    assert not path.resolve().is_relative_to(isolated.resolve()), "never inside the repository"
    back = pd.read_parquet(path)
    pd.testing.assert_frame_equal(
        back.reset_index(drop=True).astype({"oof_fold": str}),
        export.reset_index(drop=True).astype({"oof_fold": str}),
        check_dtype=False,
    )

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records = default_registry("japan").records(cs.FAMILY_ID)
    assert len(records) == len(cs.PLANNED)
    for r in records:
        cited = json.dumps({"data_builds": r.data_builds, "params": r.params})
        assert digest[:16] in cited, (r.variant, "the record cites the export's sha256")
