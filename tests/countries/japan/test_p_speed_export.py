"""The p_speed member's out-of-fold export for #98's meld (ticket #753; #347's study, #97).

Contract pinned here (`horsetrack.countries.japan.studies.p_speed`, `ps` below):

- `compute_study(runs, table, market, *, spec, scheme) -> (Study, export)`: the study as before
  (pinned in test_p_speed_study.py) and the per-runner out-of-fold export, built from the study's
  own fold loop (no second HorseSpeed fit: each fitted grid point's HorseSpeed is fitted once per
  fold, as before). The export's columns:
  - race_id, horse_id, race_date (the market's race day);
  - oof_fold: the string `fold.test_start.isoformat()` of the #70 fold (`walk_forward` over the
    race table's days under `scheme`) whose test races hold the runner, so neither its HorseSpeed
    fit nor its scale trained on the runner's race;
  - for each grid point under the normal error (t_df None) that fitted, and each method in
    METHODS, `logp_<method>:drift=<drift:g>:t_df=none`: ln of the p_speed `score_folds` gives
    the runner (the fold's scale from the earlier folds' rows, p_speed within the race). The
    Student-t points' slow fit stays out of the export (no logp column names a t_df other than
    none); a grid point whose fit failed has no column.
  Its rows: one per runner of every scored fold (every fold but the first, which only trains the
  scale) of the races predicted whole.
- `run_study` writes the export to `$HORSETRACK_DATA_DIR/features/japan/` as a parquet file whose
  name starts `p-speed-japan-<spec_hash[:12]>` and changes with the data builds, returns its path
  as `export_path`, and every record of the run cites the file's sha256 (its first 16 hex digits
  at least) in its data_builds or params.

The meld's side: `models.meld.member_frame` takes each logp column as a member (race_id, horse_id,
logp, oof_fold) beside another member, on a base whose `fold` is the market's own #70 label, with
no `InvalidProvenance`.

Not pinned: row order, extra columns (scales, sd_s), dtypes beyond oof_fold's strings. Expected
values come from #96's SpeedModel (at the frozen spec's speed model) and #97's HorseSpeed fitted
by hand (`p_speed_synth.expected_predictions`), #87's condlogit and `speed_horse.p_speed`
(library code not under test) and `walk_forward`; every RNG is seeded and every path is under
tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from horsetrack.core.eval import registry as registry_mod
from horsetrack.core.eval.folds import FoldScheme, walk_forward
from horsetrack.core.eval.registry import FoldMetric, default_registry
from horsetrack.countries.japan.models import meld
from horsetrack.countries.japan.models.speed import SpeedSpec
from horsetrack.countries.japan.models.speed_horse import HorseSpeed, p_speed
from horsetrack.countries.japan.models.stacking import InvalidProvenance
from horsetrack.countries.japan.studies import p_speed as ps
from horsetrack.countries.japan.studies.calibration import Study, Variant

# isort: split
import p_speed_synth as syn

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMITTED_SUMMARY = REPO_ROOT / "docs" / "experiments" / "registry"
REAL_COUNTRIES = REPO_ROOT / "src" / "horsetrack" / "countries"
DATA_DIR_VAR = "HORSETRACK_DATA_DIR"
WEEKLY = FoldScheme(unit="week", test_length=1, step=1, min_train=2, window="expanding",
                    embargo_days=1, anchor_month=1)  # fmt: skip
BOOT = {"cluster_unit": "meeting", "sided": "one-sided", "level": 0.95, "n_boot": 50, "seed": 753}
# two normal points (exported), a Student-t one (fitted by the study, not exported) and one the
# model refuses (a failed point: no column)
GRID = {"drift_var_per_day": [0.0, 0.004, -1.0], "t_df": [None, 6.0]}
FITTED = [(0.0, None), (0.004, None), (0.0, 6.0), (0.004, 6.0)]
NORMAL = [(0.0, None), (0.004, None)]
METHODS = ("pl", "henery")
KEY = ["race_id", "horse_id"]
DAYS = syn.weekends(date(2025, 1, 4), 8)  # every day a development day: five weekly folds


def column(method: str, drift: float) -> str:
    return f"logp_{method}:drift={drift:g}:t_df=none"


def snapshot() -> dict[Path, bytes]:
    files = [*COMMITTED_SUMMARY.rglob("*"), *REAL_COUNTRIES.glob("*/holdout_log.jsonl")]
    return {p: p.read_bytes() for p in files if p.is_file()}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The data directory is under tmp_path; no test changes the committed summary or a log."""
    monkeypatch.setenv(DATA_DIR_VAR, str(tmp_path / "data"))
    before = snapshot()
    yield
    assert snapshot() == before, "a test changed the committed registry summary or a holdout log"


# --------------------------------------------------------------------------- compute_study


@pytest.fixture(scope="module")
def computed(tmp_path_factory):
    """compute_study on a small synthetic world, every HorseSpeed fit counted by grid point."""
    w = syn.world(DAYS, seed=753, n_horses=60, races_per_venue=3)
    fits: dict[tuple, int] = {}
    real_fit = HorseSpeed.fit

    def counted(self, *args, **kwargs):
        point = (self.drift_var_per_day, self.t_df)
        fits[point] = fits.get(point, 0) + 1
        return real_fit(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(DATA_DIR_VAR, str(tmp_path_factory.mktemp("data")))
        mp.setattr(HorseSpeed, "fit", counted)
        spec = ps.build_spec(scheme=WEEKLY, bootstrap=BOOT, grid=GRID)
        out = ps.compute_study(
            w.runs.copy(), w.table.copy(), w.market.copy(), spec=spec, scheme=WEEKLY
        )
    assert isinstance(out, tuple) and len(out) == 2, "compute_study returns (study, export)"
    study, export = out
    assert isinstance(study, Study) and isinstance(export, pd.DataFrame)
    folds = walk_forward(w.table["race_date"], scheme=WEEKLY)
    return {"world": w, "study": study, "export": export, "fits": fits, "folds": folds}


def study_speed_spec() -> SpeedSpec:
    """#96's race-level model as the frozen spec names it (#305's keys and Student-t error)."""
    model = ps.build_spec(scheme=WEEKLY, bootstrap=BOOT, grid=GRID)["speed_model"]
    return SpeedSpec(
        tuple(model["par_keys"]),
        tuple(model["variant_keys"]),
        same_day_variant=bool(model["same_day_variant"]),
        t_df=model["t_df"],
    )


def expected_rows(w: syn.World, drift: float) -> pd.DataFrame:
    """The normal point's predictions by hand, with the market's outcome and race day."""
    pred = syn.expected_predictions(
        w, scheme=WEEKLY, drift=drift, t_df=None, decision_min=0.0, spec=study_speed_spec()
    )
    rows = pred.merge(
        w.market[[*KEY, "race_date", "won"]], on=KEY, how="inner", validate="one_to_one"
    )
    assert len(rows) == len(pred), "every predicted runner is priced in the synthetic world"
    rows["race_date"] = pd.to_datetime(rows["race_date"])
    rows["train_end"] = pd.to_datetime(rows["train_end"])
    return rows


def training(rows: pd.DataFrame, k: int) -> pd.DataFrame:
    end = rows.loc[rows["fold"] == k, "train_end"].iloc[0]
    return rows[(rows["fold"] < k) & (rows["race_date"] <= end)]


def logsoftmax(x: np.ndarray) -> np.ndarray:
    top = x.max()
    return x - top - math.log(np.exp(x - top).sum())


def henery_logp(fold_rows: pd.DataFrame, scale: float) -> np.ndarray:
    out = np.empty(len(fold_rows))
    pos = np.arange(len(fold_rows))
    for _, idx in fold_rows.groupby("race_id", sort=False).indices.items():
        mu = fold_rows["mu_s"].to_numpy(dtype=float)[idx]
        out[pos[idx]] = np.log(p_speed(mu, scale=scale, method="henery"))
    return out


def test_compute_study_exports_each_normal_points_scored_ln_p_speed_out_of_fold(computed):
    w, export, folds = computed["world"], computed["export"], computed["folds"]
    assert len(folds) == 5, "the fixture has five weekly folds"
    for col in ("race_id", "horse_id", "race_date", "oof_fold"):
        assert col in export.columns, sorted(export.columns)
    assert not export.duplicated(KEY).any(), "one row per runner"

    # exactly the normal points that fitted, under each method: no Student-t, no failed point
    wanted = {column(m, drift) for drift, _ in NORMAL for m in METHODS}
    got_cols = {c for c in export.columns if c.startswith("logp_")}
    assert got_cols == wanted, sorted(got_cols)

    # rows: every runner of every fold but the first (which only trains the scale)
    reference = expected_rows(w, NORMAL[0][0])
    scored = reference[reference["fold"] >= 1]
    assert sorted(set(scored["fold"])) == [1, 2, 3, 4]
    keys = pd.MultiIndex.from_frame(export[KEY].astype(object))
    want_keys = pd.MultiIndex.from_frame(scored[KEY].astype(object))
    assert keys.sort_values().equals(want_keys.sort_values()), "the scored folds' runners only"

    # oof_fold: the label of the fold whose test races hold the runner; that fold never trained
    # on the runner's race
    labels = export["oof_fold"].tolist()
    assert all(isinstance(x, str) for x in labels), "oof_fold is the fold's label as a string"
    by_label = {f.test_start.isoformat(): (k, f) for k, f in enumerate(folds)}
    runners = zip(scored["race_id"], scored["horse_id"], strict=True)
    fold_of = dict(zip(runners, scored["fold"], strict=True))
    day = w.day_of()
    for rid, hid, label in zip(export["race_id"], export["horse_id"], labels, strict=True):
        assert label in by_label, f"oof_fold {label!r} names no fold"
        k, fold = by_label[label]
        assert k == fold_of[(rid, hid)], (rid, hid, label)
        assert day[rid] > fold.train_end, (rid, label, "its fold never trained on its race")
    # four labels, none of them a race day: the label is the fold's, not read off the date
    assert len(set(labels)) == 4
    race_day = export["race_id"].map(day)
    assert not (pd.Series(labels) == race_day.map(lambda d: d.isoformat())).any()
    np.testing.assert_array_equal(
        pd.to_datetime(export["race_date"]).dt.normalize().to_numpy(),
        pd.to_datetime(race_day).to_numpy(),
    )

    # values: ln p_speed of the fold's own scale, from the earlier folds' rows to its train_end
    columns = {}
    for drift, _ in NORMAL:
        rows = expected_rows(w, drift)
        merged = rows.merge(
            export[[*KEY, column("pl", drift), column("henery", drift)]],
            on=KEY,
            how="inner",
            validate="one_to_one",
        )
        assert len(merged) == len(rows[rows["fold"] >= 1])
        for k in (1, 2, 3, 4):
            train = training(rows, k)
            mine = merged[merged["fold"] == k].reset_index(drop=True)
            # PL: softmax(-mu / s), s = 1 / the condlogit coefficient on -mu
            s = syn.pl_scale(train)
            for _, race in mine.groupby("race_id"):
                want = logsoftmax(-race["mu_s"].to_numpy(dtype=float) / s)
                np.testing.assert_allclose(
                    race[column("pl", drift)].to_numpy(dtype=float), want, rtol=0, atol=1e-7
                )
            # Henery: ln p_speed(mu, s) at one scale per fold, the ML scale on the same rows
            got = mine[column("henery", drift)].to_numpy(dtype=float)
            ref = syn.henery_mle(train)
            found = minimize_scalar(
                lambda x, mine=mine, got=got: float(
                    ((henery_logp(mine, math.exp(x)) - got) ** 2).sum()
                ),
                bounds=(math.log(0.5 * ref), math.log(2.0 * ref)),
                method="bounded",
                options={"xatol": 1e-10},
            )
            s_hat = math.exp(found.x)
            residual = np.abs(henery_logp(mine, s_hat) - got).max()
            assert residual < 1e-6, (drift, k, "ln of Henery's p_speed at the fold's one scale")
            assert s_hat == pytest.approx(ref, rel=2e-3), (drift, k, "Henery's ML scale")
        for m in METHODS:
            columns[(m, drift)] = merged.sort_values(KEY)[column(m, drift)].to_numpy(dtype=float)
    # each point and method has its own figures
    assert np.abs(columns[("pl", 0.0)] - columns[("pl", 0.004)]).max() > 1e-3
    assert np.abs(columns[("pl", 0.0)] - columns[("henery", 0.0)]).max() > 1e-3


def test_the_export_reuses_the_studys_fits_and_leaves_its_scoring_as_it_was(computed):
    folds = computed["folds"]
    # one HorseSpeed fit per fitted grid point per fold: the export fits nothing of its own
    assert computed["fits"] == {point: len(folds) for point in FITTED}, computed["fits"]
    study = computed["study"]
    for drift in GRID["drift_var_per_day"]:
        for t_df in GRID["t_df"]:
            for method in METHODS:
                mine = [
                    v
                    for v in study.variants
                    if v.params.get("drift_var_per_day") == drift
                    and v.params.get("t_df") == t_df
                    and v.params.get("method") == method
                ]
                assert len(mine) == 2, (drift, t_df, method)
                if drift < 0:
                    assert all(v.error for v in mine)
                else:
                    assert not any(v.error for v in mine), [v.error for v in mine]


def test_the_export_is_a_meld_member_beside_another_with_no_invalid_provenance(computed):
    w, export = computed["world"], computed["export"]
    market = w.market.reset_index(drop=True)
    # #98's base: the priced starters, `fold` the market's own #70 label
    label = np.full(len(market), None, dtype=object)
    for f in walk_forward(market["race_date"], scheme=WEEKLY):
        label[f.test_idx] = f.test_start.isoformat()
    exported = set(export["race_id"])
    keep = market["race_id"].isin(exported).to_numpy()
    base = market.loc[keep, KEY].assign(fold=label[keep])
    assert base["fold"].notna().all() and base["fold"].nunique() == 4

    members = {
        f"p_speed_{m}_{drift:g}": pd.DataFrame(
            {
                "race_id": export["race_id"].to_numpy(dtype=object),
                "horse_id": export["horse_id"].to_numpy(dtype=object),
                "logp": export[column(m, drift)].to_numpy(dtype=float),
                "oof_fold": export["oof_fold"].to_numpy(dtype=object),
            }
        )
        for drift, _ in NORMAL
        for m in METHODS
    }
    # another member: the market's own ln q within race, labelled by its folds
    q = market.loc[keep, "q"].to_numpy(dtype=float)
    race = market.loc[keep, "race_id"].to_numpy(dtype=object)
    norm = pd.Series(q).groupby(race).transform("sum").to_numpy()
    members["market_q"] = base[KEY].assign(logp=np.log(q / norm), oof_fold=base["fold"].to_numpy())

    try:
        out = meld.member_frame(members, base)
    except InvalidProvenance as exc:
        pytest.fail(f"the p_speed export is not out of fold for the meld's folds: {exc}")

    assert len(out) == len(base), "every priced starter of an exported race has every member"
    for name in members:
        assert np.isfinite(out[name].to_numpy(dtype=float)).all(), name
    # the member is the export's logp, aligned by runner
    name = f"p_speed_pl_{NORMAL[0][0]:g}"
    aligned = out[[*KEY, name]].merge(export[[*KEY, column("pl", NORMAL[0][0])]], on=KEY)
    np.testing.assert_allclose(aligned[name], aligned[column("pl", NORMAL[0][0])], rtol=0, atol=0)


# --------------------------------------------------------------------------- run_study


def fake_store(data: Path, tag: str) -> None:
    """The store files whose bytes name the run's data builds (never parsed: reads are stubbed)."""
    for name in ("runners", "races"):
        path = data / "processed" / "jra" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic {name} {tag}".encode())


def handmade_study() -> Study:
    study = Study(counts={"races": 40})
    metric = FoldMetric("all_folds", "delta_ll_vs_calibrated_market", -0.05, -0.07, -0.03, 40)
    for method in METHODS:
        study.variants.append(
            Variant(
                "E39",
                f"{method}:drift=0.004:t_df=none:standalone",
                "walk_forward:synthetic",
                {"study": "studies/p_speed.py"},
                {"drift_var_per_day": 0.004, "t_df": None, "method": method},
                metrics=(metric,),
            )
        )
    return study


def handmade_export(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 16 + seed % 5
    out = pd.DataFrame(
        {
            "race_id": [f"syn-20250125-TOK-{k // 8 + 1:02d}" for k in range(n)],
            "horse_id": [f"syn-h{seed % 100:02d}{k:03d}" for k in range(n)],
            "race_date": pd.Timestamp("2025-01-25"),
            "oof_fold": pd.Series(["2025-01-20"] * n, dtype="string"),
        }
    )
    for drift, _ in NORMAL:
        for m in METHODS:
            out[column(m, drift)] = np.log(rng.uniform(0.01, 0.6, n))
    return out


def test_run_study_writes_the_export_by_spec_and_builds_and_records_its_digest(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    w = syn.world(DAYS[:2], seed=7531, n_horses=20, races_per_venue=1)
    monkeypatch.setattr(ps, "load_inputs", lambda *a, **k: (w.runs, w.table, w.market))
    summary = tmp_path / "summary"
    monkeypatch.setattr(registry_mod, "summary_dir", lambda country: summary)
    monkeypatch.setattr(ps, "summary_dir", lambda country: summary, raising=False)

    paths_seen, digests = [], []
    for seed, tag in ((7533, "a"), (7534, "b")):
        fake_store(data, tag)
        export = handmade_export(seed)
        monkeypatch.setattr(
            ps, "compute_study", lambda *a, export=export, **k: (handmade_study(), export.copy())
        )
        before = default_registry("japan").records(ps.FAMILY_ID)

        result = ps.run_study(out_dir=tmp_path / "reports")

        path = Path(result["export_path"])
        assert path.parent == data / "features" / "japan", path
        assert path.suffix == ".parquet" and path.is_file()
        assert path.name.startswith(f"p-speed-japan-{result['spec_hash'][:12]}"), path.name
        assert not path.resolve().is_relative_to(REPO_ROOT.resolve()), "never inside the repo"
        back = pd.read_parquet(path)
        pd.testing.assert_frame_equal(
            back.reset_index(drop=True).astype({"oof_fold": str}),
            export.reset_index(drop=True).astype({"oof_fold": str}),
            check_dtype=False,
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records = default_registry("japan").records(ps.FAMILY_ID)
        new = [r for r in records if r not in before]
        assert len(new) == len(handmade_study().variants), "one record per variant of this run"
        for r in new:
            cited = json.dumps({"data_builds": r.data_builds, "params": r.params}, default=str)
            assert digest[:16] in cited, (r.variant, "the record cites the export's sha256")
        paths_seen.append(path)
        digests.append(digest)

    assert paths_seen[0] != paths_seen[1], "the export's name changes with the data builds"
    assert paths_seen[0].is_file(), "an earlier build's export is kept"
    assert digests[0] != digests[1]
