"""Ticket #813, review fix: the GBM family's real input frame and its command.

Contract pinned here, in ``horsetrack.countries.japan.research.ensemble_gbm``:

- ``joined_frame(flow, form) -> pd.DataFrame``: ``flow`` is a money-flow harness frame
  (``money_flow.harness_frame``'s layout: ``HARNESS_COLUMNS`` then ``money_flow.FEATURE_COLUMNS``;
  race_date a ``datetime.date``, won bool) and ``form`` a market-form mining frame
  (``market_form_run.build_frame``'s layout: race_id, horse_id, race_date, meeting_id, won,
  era_pre_reform, ``market_form.FEATURES``, checkpoint, ln_q_final, ln_q_proj, win_dividend;
  race_date a datetime64, won int8). It returns one row per (race_id, horse_id, checkpoint) of
  the union of both frames' keys, each once, with every ``feature_union()`` column and every
  ``run`` input column (``mining.CONFIRM_REQUIRED``):
  - a family's features are its own values; a row that family lacks keeps NaN there (it is not
    dropped: the trees route NaN, and only a race with a missing price is left out by ``run``);
  - the prices (ln_q_final, ln_q_proj, win_dividend) come from the form side where it has the
    row (its every-starter spine, ln_q_proj null over a race with an unpriced starter), else from
    the flow side;
  - won and race_date are facts both sides carry: a disagreement on a shared row is a
    ValueError, as is a repeated (race_id, horse_id, checkpoint) in either input;
  - a holdout day is not dropped quietly: it stays refused (by the joiner or by ``run``).
- ``ensemble_gbm_app``, a typer app registered on the ``japan`` group as ``ensemble-gbm``, with
  the commands ``freeze`` (freezes ``family_spec(GbmSpec(features=feature_union()))`` on
  ``FAMILY`` in the data directory's registry, fitting and reading nothing; again is a no-op;
  another spec frozen there refuses) and ``run`` (the real frame through ``run``; only its
  existence is tested here).

Every frame is synthetic (``ensemble_gbm_support``); the data directory is a temp directory.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble._hist_gradient_boosting import gradient_boosting as hgb

import ensemble_gbm_support as E
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, default_registry
from horsetrack.countries.japan.research import ensemble_gbm as G
from horsetrack.countries.japan.research import market_form, market_form_run, money_flow

FLOW = tuple(money_flow.FEATURE_COLUMNS)
FORM = tuple(market_form.FEATURES)
KEY = ["race_id", "horse_id", "checkpoint"]
PRICES = ("ln_q_final", "ln_q_proj", "win_dividend")
RUN_COLUMNS = (
    "race_id",
    "horse_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "won",
    "ln_q_final",
    "ln_q_proj",
    "win_dividend",
    "era_pre_reform",
)


# --------------------------------------------------------------------------- the two frames


def _renormalise(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    frame = pd.DataFrame({f"g{i}": g for i, g in enumerate(groups)}).assign(e=np.exp(values))
    total = frame.groupby([f"g{i}" for i in range(len(groups))], sort=False)["e"].transform("sum")
    return values - np.log(total.to_numpy(dtype=float))


def family_frames(
    *,
    seed: int,
    checkpoints=(11, 6),
    races_per_meeting: int = 3,
    days=E.DAYS,
):
    """(base, flow, form, flow_missing, form_missing): `base` the full synthetic frame with
    every feature of both families; `flow` and `form` its two family frames in their real
    layouts, `flow` without horse H00 of every fifth race (`flow_missing`, its (race, horse)
    pairs) and with its own, slightly different, prices; `form` without every race whose index
    ends in 3 (`form_missing`, their race ids)."""
    effects = dict.fromkeys((*FLOW, *FORM), 0.0) | {"win_flow_share_15": 0.6, "jockey_ae_90": -0.6}
    base = E.make_frame(
        seed=seed,
        effects=effects,
        checkpoints=checkpoints,
        races_per_meeting=races_per_meeting,
        days=days,
    )
    races = list(dict.fromkeys(base["race_id"]))
    flow_missing = {(r, f"{r}-H00") for i, r in enumerate(races) if i % 5 == 0}
    form_missing = {r for i, r in enumerate(races) if i % 10 == 3}

    rng = np.random.default_rng(seed + 1)
    race = base["race_id"].to_numpy()
    cp = base["checkpoint"].to_numpy()
    flow_final = _renormalise(
        base["ln_q_final"].to_numpy(dtype=float) + rng.normal(0.0, 0.05, len(base)), [race, cp]
    )
    flow_proj = _renormalise(
        base["ln_q_proj"].to_numpy(dtype=float) + rng.normal(0.0, 0.05, len(base)), [race, cp]
    )
    horse_no = base.groupby(["race_id", "checkpoint"], sort=False).cumcount() + 1
    flow = pd.DataFrame(
        {
            "race_id": base["race_id"].astype(str),
            "horse_id": base["horse_id"].astype(str),
            "race_date": list(base["race_date"]),  # datetime.date, as harness_frame's labels
            "meeting_id": base["meeting_id"].astype(str),
            "checkpoint": base["checkpoint"].astype("int64"),
            "won": base["won"].astype(bool),
            "ln_q_final": flow_final,
            "ln_q_proj": flow_proj,
            "win_dividend": base["win_dividend"].astype("float64"),
            "era_pre_reform": base["era_pre_reform"].astype(bool),
            "horse_no": horse_no.astype("int64").to_numpy(),
            "starter": base["starter"].astype(bool),  # #1067: harness_frame's starter column
        }
    )
    for name in FLOW:
        flow[name] = base[name].astype(np.float32).to_numpy()
    pairs = list(zip(flow["race_id"], flow["horse_id"], strict=True))
    flow = flow.loc[[p not in flow_missing for p in pairs]].reset_index(drop=True)

    form = pd.DataFrame(
        {
            "race_id": base["race_id"].astype(str),
            "horse_id": base["horse_id"].astype(str),
            "race_date": pd.to_datetime(pd.Series([d.isoformat() for d in base["race_date"]])),
            "meeting_id": base["meeting_id"].astype(str),
            "won": base["won"].astype("int8"),
            "era_pre_reform": base["era_pre_reform"].astype(bool),
        }
    )
    for name in FORM:
        form[name] = base[name].astype(np.float32).to_numpy()
    form = form.assign(
        checkpoint=base["checkpoint"].astype("int64").to_numpy(),
        ln_q_final=base["ln_q_final"].to_numpy(dtype=float),
        ln_q_proj=base["ln_q_proj"].to_numpy(dtype=float),
        win_dividend=base["win_dividend"].to_numpy(dtype=float),
        starter=base["starter"].astype(bool).to_numpy(),  # #1067: build_frame's starter column
    )
    form = form.loc[~form["race_id"].isin(form_missing)].reset_index(drop=True)
    return base, flow, form, flow_missing, form_missing


def keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with plain keys, sorted by (race_id, horse_id, checkpoint)."""
    out = frame.assign(
        race_id=frame["race_id"].astype(str),
        horse_id=frame["horse_id"].astype(str),
        checkpoint=frame["checkpoint"].astype("int64"),
    )
    return out.sort_values(KEY, kind="stable").reset_index(drop=True)


def keys_of(frame: pd.DataFrame) -> set[tuple[str, str, int]]:
    return set(
        zip(
            frame["race_id"].astype(str),
            frame["horse_id"].astype(str),
            frame["checkpoint"].astype("int64").tolist(),
            strict=True,
        )
    )


def as_day(value) -> date:
    return pd.Timestamp(value).date()


@pytest.fixture(scope="module")
def frames():
    return family_frames(seed=8131)


# --------------------------------------------------------------------------- the joined frame


def test_the_joined_frame_has_every_feature_and_run_column_once_per_starter(frames):
    """One row per (race_id, horse_id, checkpoint) of the union of both frames, each once, with
    every feature_union() column and every column run reads."""
    base, flow, form, _, _ = frames
    out = G.joined_frame(flow.copy(), form.copy())
    missing = [c for c in (*RUN_COLUMNS, *G.REQUIRED, *G.feature_union()) if c not in out.columns]
    assert not missing, f"the joined frame lacks {missing}"
    assert set(FLOW) | set(FORM) <= set(G.feature_union())
    got = keys_of(out)
    assert len(got) == len(out), "a (race_id, horse_id, checkpoint) is repeated"
    assert got == keys_of(flow) | keys_of(form) == keys_of(base)
    assert len(out) == len(base)


def test_each_familys_features_are_its_own_and_nan_where_it_lacks_the_starter(frames):
    """Flow features from the flow frame, form features from the form frame, value for value;
    a starter the flow frame lacks keeps NaN flow features (and its form features), a race the
    form frame lacks keeps NaN form features (and its flow features): neither is dropped."""
    base, flow, form, flow_missing, form_missing = frames
    out = keyed(G.joined_frame(flow.copy(), form.copy()))
    ref = keyed(base)
    assert list(zip(out["race_id"], out["horse_id"], out["checkpoint"], strict=True)) == list(
        zip(ref["race_id"], ref["horse_id"], ref["checkpoint"], strict=True)
    )
    pairs = list(zip(ref["race_id"], ref["horse_id"], strict=True))
    in_flow = np.array([p not in flow_missing for p in pairs])
    in_form = ~ref["race_id"].isin(form_missing).to_numpy()
    assert (~in_flow).sum() > 0 and (~in_form).sum() > 0, "premise: both families miss rows"
    for name in FLOW:
        want = np.where(in_flow, ref[name].to_numpy(dtype=float), np.nan)
        np.testing.assert_array_equal(out[name].to_numpy(dtype=float), want, err_msg=name)
    for name in FORM:
        want = np.where(in_form, ref[name].to_numpy(dtype=float), np.nan)
        np.testing.assert_array_equal(out[name].to_numpy(dtype=float), want, err_msg=name)
    # the rows each family lacks are there, with the other family's features
    lacks_flow = out.loc[~in_flow]
    assert lacks_flow[list(FLOW)].isna().all().all()
    assert lacks_flow[list(FORM)].notna().all().all()
    lacks_form = out.loc[~in_form]
    assert lacks_form[list(FORM)].isna().all().all()
    assert lacks_form[list(FLOW)].notna().all().all()


def test_prices_come_from_the_form_side_else_the_flow_side_and_facts_carry_over(frames):
    """ln_q_final, ln_q_proj and win_dividend are the form frame's where it has the row (the two
    families price slightly differently), the flow frame's where only it has the row; won,
    race_date, meeting_id and era_pre_reform are the starter's."""
    base, flow, form, _, form_missing = frames
    out = keyed(G.joined_frame(flow.copy(), form.copy()))
    ref = keyed(base)
    flow_ref = keyed(flow).set_index(KEY)
    in_form = ~ref["race_id"].isin(form_missing).to_numpy()
    at = pd.MultiIndex.from_frame(ref[KEY])
    for price in PRICES:
        from_flow = flow_ref[price].reindex(at).to_numpy(dtype=float)
        want = np.where(in_form, ref[price].to_numpy(dtype=float), from_flow)
        np.testing.assert_allclose(
            out[price].to_numpy(dtype=float), want, rtol=0, atol=1e-12, err_msg=price
        )
    differs = np.abs(flow_ref["ln_q_proj"].reindex(at).to_numpy(float) - ref["ln_q_proj"]) > 1e-6
    assert (differs & in_form).any(), "premise: the flow side's prices differ from the form side's"
    assert out["won"].astype(bool).tolist() == ref["won"].astype(bool).tolist()
    assert [as_day(v) for v in out["race_date"]] == list(ref["race_date"])
    assert out["meeting_id"].astype(str).tolist() == ref["meeting_id"].astype(str).tolist()
    assert out["era_pre_reform"].astype(bool).tolist() == ref["era_pre_reform"].tolist()


@pytest.mark.parametrize("side", ["flow", "form"])
def test_a_repeated_key_in_either_frame_refuses(frames, side):
    _, flow, form, _, _ = frames
    frame = flow if side == "flow" else form
    repeated = pd.concat([frame, frame.iloc[[7]]], ignore_index=True)
    args = (repeated, form) if side == "flow" else (flow, repeated)
    with pytest.raises(ValueError):
        G.joined_frame(args[0].copy(), args[1].copy())


@pytest.mark.parametrize("fact", ["won", "race_date"])
def test_a_shared_starter_whose_facts_disagree_refuses(frames, fact):
    """won and race_date are facts: the two frames disagreeing on one is a ValueError, not a
    silent pick."""
    _, flow, form, _, form_missing = frames
    flow = flow.copy()
    race = next(r for r in flow["race_id"] if r not in form_missing)
    rows = flow["race_id"].eq(race).to_numpy()
    if fact == "won":
        flow.loc[rows, "won"] = ~flow.loc[rows, "won"].astype(bool)
    else:
        flow.loc[rows, "race_date"] = [d + timedelta(days=1) for d in flow.loc[rows, "race_date"]]
    with pytest.raises(ValueError):
        G.joined_frame(flow, form.copy())


# --------------------------------------------------------------------------- the joined frame runs


def _registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def _small_spec() -> G.GbmSpec:
    return G.GbmSpec(
        features=G.feature_union(),
        checkpoints=(11,),
        forms=("offset",),
        max_depths=(3,),
        learning_rates=(0.1,),
        max_iter=20,
        k_grid=(1.1, 1.5),
        seed=813,
    )


def test_run_scores_the_joined_frame_and_predicts_rows_with_nan_features(tmp_path, monkeypatch):
    """The joined frame is run's input: every scored starter is predicted, those with one
    family's features missing included, and the real member's records are scored."""
    base, flow, form, flow_missing, form_missing = family_frames(seed=8133, checkpoints=(11,))
    frame = G.joined_frame(flow, form)
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    spec = _small_spec()
    result = G.run(
        frame, spec, registry=_registry(tmp_path), out_dir=data_dir / "reports", n_boot=20
    )
    (variant,) = G.variants(spec)
    name = G.member_name(variant, "real", 11)
    preds = pd.read_parquet(result.members[name]).astype({"race_id": str, "horse_id": str})
    got = set(zip(preds["race_id"], preds["horse_id"], strict=True))
    scored = E.scored_rows(base, 11)
    assert got == E.keys(scored), "every scored starter of the joined frame is predicted"
    assert any(p in got for p in flow_missing), "a starter without flow features is predicted"
    assert any(r in set(preds["race_id"]) for r in form_missing), (
        "a race without form features is predicted"
    )
    real = result.table.loc[result.table["run"] == "real"]
    assert len(real) == len(spec.k_grid)
    assert set(real["status"]) == {"scored"}, real[["status", "error"]].to_dict("records")


def _a_holdout_day() -> date:
    day = date(2026, 11, 28)
    for _ in range(400):
        if is_holdout_day("japan", day):
            return day
        day += timedelta(days=1)
    raise AssertionError("no holdout day found in the year after the holdout start")


def test_a_holdout_day_in_either_frame_stays_refused(tmp_path, monkeypatch):
    """A race on a holdout day reaches no fit: the joiner or run refuses it (ValueError naming
    the holdout), never drops it quietly."""
    held = _a_holdout_day()
    _, flow, form, _, _ = family_frames(
        seed=8134, checkpoints=(11,), races_per_meeting=1, days=[*E.DAYS, held]
    )

    def no_fit(*args, **kwargs):
        raise AssertionError("a model was fitted on a frame with a holdout day")

    monkeypatch.setattr(hgb.BaseHistGradientBoosting, "fit", no_fit)
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    registry = _registry(tmp_path)
    with pytest.raises(ValueError, match="holdout"):
        G.run(
            G.joined_frame(flow, form),
            _small_spec(),
            registry=registry,
            out_dir=data_dir / "reports",
            n_boot=20,
        )
    assert registry.records(G.FAMILY) == []


# --------------------------------------------------------------------------- #1067: late scratches
#
# Both family frames carry ``starter`` (``mining.CONFIRM_REQUIRED``), and so does the joined frame:
# False for a runner on the T-k field scratched after T-k (won False, ln_q_final and win_dividend
# NaN). ``run`` fits each fold on the starters, a race with a late scratch staying in the fit,
# predicts every decision row, and settles a bet on a late scratch as a refund (the table's
# ``n_refunds``).

Q_LATE = 0.08  # the late scratch's share of its race's projected board


def _with_late_scratches(frame: pd.DataFrame, every: int = 4) -> pd.DataFrame:
    """The joined frame with one runner ``<race>-HX`` added to every `every`-th race at each
    checkpoint, scratched after T-k: starter False, won False, ln_q_final and win_dividend NaN,
    ln_q_proj ln 0.08 with the race's others scaled by 0.92, and the planted features at values
    the model rates highly (win_flow_share_15 3, jockey_ae_90 -3)."""
    races = list(dict.fromkeys(frame["race_id"]))[::every]
    hit = frame["race_id"].isin(races).to_numpy()
    proj = frame["ln_q_proj"].to_numpy(dtype=float).copy()
    proj[hit] = proj[hit] + np.log1p(-Q_LATE)
    first = frame.loc[hit].drop_duplicates(["race_id", "checkpoint"])
    n = len(first)
    extra = first.assign(
        horse_id=(first["race_id"].astype(str) + "-HX").to_numpy(),
        won=np.zeros(n, dtype=bool),
        ln_q_final=np.full(n, np.nan),
        ln_q_proj=np.full(n, np.log(Q_LATE)),
        win_dividend=np.full(n, np.nan),
        starter=np.zeros(n, dtype=bool),
        win_flow_share_15=np.full(n, 3.0, dtype=np.float32),
        jockey_ae_90=np.full(n, -3.0, dtype=np.float32),
    )
    out = pd.concat([frame.assign(ln_q_proj=proj), extra], ignore_index=True)
    return out.sort_values(KEY, kind="stable").reset_index(drop=True)


def _own_settle(rows: pd.DataFrame, k: float) -> tuple[int, int, float]:
    """(bets, refunds, return per 100 yen) of Win 100 yen at p / exp(ln_q_proj) >= k: a winner
    pays win_dividend, a late scratch its stake back, any other runner 0."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bet = ratio >= k
    n = int(bet.sum())
    if n == 0:
        return 0, 0, float("nan")
    refund = bet & ~rows["starter"].to_numpy(dtype=bool)
    won = bet & rows["won"].to_numpy(dtype=bool)
    paid = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won]))
    return n, int(refund.sum()), 100.0 * (paid + 100.0 * int(refund.sum())) / (100.0 * n)


def test_a_late_scratch_stays_in_its_race_for_the_gbm_and_is_refunded(tmp_path):
    """The joined frame carries starter. With late scratches added to a quarter of the races, the
    real member's fit is the base frame's (it reads the starters, their races kept), so p is
    unchanged on every scored race without one; a scored race with one predicts it too, p summing
    to 1 over the decision rows; and the bets on it are refunds, counted in the table."""
    _, flow, form, _, _ = family_frames(seed=8135, checkpoints=(11,))
    frame = G.joined_frame(flow, form)
    assert "starter" in frame.columns, "the joined frame carries starter"
    assert frame["starter"].astype(bool).all()
    late = _with_late_scratches(frame)
    touched = set(late.loc[~late["starter"].to_numpy(dtype=bool), "race_id"])

    spec = _small_spec()
    (variant,) = G.variants(spec)
    name = G.member_name(variant, "real", 11)
    runs = {}
    for label, the_frame in (("base", frame), ("late", late)):
        data_dir = tmp_path / label / "data"
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
            _forbid_holdout(mp)
            result = G.run(
                the_frame,
                spec,
                registry=_registry(tmp_path / label),
                out_dir=data_dir / "reports",
                n_boot=20,
            )
        preds = pd.read_parquet(result.members[name]).astype({"race_id": str, "horse_id": str})
        runs[label] = (result, preds)
    base_p, late_p = runs["base"][1], runs["late"][1]

    scored_touched = touched & set(base_p["race_id"])
    assert scored_touched and touched - set(base_p["race_id"]), "premise: train and scored"
    hx = late_p.loc[late_p["horse_id"].str.endswith("-HX")]
    assert set(hx["race_id"]) == scored_touched, "each scored late scratch is predicted"
    sums = late_p.groupby("race_id")["p"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(sums, 1.0, atol=1e-9)
    plain = base_p.loc[~base_p["race_id"].isin(touched)].merge(
        late_p.loc[~late_p["race_id"].isin(touched)],
        on=["race_id", "horse_id"],
        suffixes=("_base", "_late"),
        validate="1:1",
    )
    assert len(plain) == int((~base_p["race_id"].isin(touched)).sum()) > 0
    np.testing.assert_allclose(
        plain["p_late"].to_numpy(float),
        plain["p_base"].to_numpy(float),
        rtol=1e-6,
        atol=1e-9,
        err_msg="a late scratch elsewhere moved the fit",
    )

    table = runs["late"][0].table
    assert "n_refunds" in table.columns, "the table counts the refunds"
    rows = late.loc[late["checkpoint"].astype(int) == 11].merge(
        late_p[["race_id", "horse_id", "p"]], on=["race_id", "horse_id"], validate="1:1"
    )
    refunds = 0
    for row in table.loc[table["run"] == "real"].itertuples(index=False):
        n, refunded, per_100 = _own_settle(rows, float(row.k))
        assert int(row.n_bets) == n and int(row.n_refunds) == refunded, row.k
        if n:
            assert float(row.return_per_100) == pytest.approx(per_100, rel=1e-9), row.k
        refunds += refunded
    assert refunds > 0, "premise: the late scratches the model rates highly are bet"


# --------------------------------------------------------------------------- the command


def test_the_ensemble_gbm_command_has_freeze_and_run():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "ensemble-gbm"]
    top = runner.invoke(app, [*group, "--help"])
    assert top.exit_code == 0, top.output
    assert "freeze" in top.output and "run" in top.output
    for sub in ("freeze", "run"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
    assert G.ensemble_gbm_app is not None


def _forbid_work(mp: pytest.MonkeyPatch) -> None:
    def refuse(what):
        def fail(*args, **kwargs):
            raise AssertionError(f"freeze called {what}")

        return fail

    mp.setattr(hgb.BaseHistGradientBoosting, "fit", refuse("a model fit"))
    mp.setattr(G, "run", refuse("ensemble_gbm.run"))
    mp.setattr(money_flow, "real_frame", refuse("money_flow.real_frame"))
    mp.setattr(market_form_run, "load_frame", refuse("market_form_run.load_frame"))
    mp.setattr(market_form, "load_runs", refuse("market_form.load_runs"))


def test_freeze_freezes_the_family_spec_without_fitting(tmp_path, monkeypatch):
    """`freeze` freezes family_spec(GbmSpec(features=feature_union())) on FAMILY in the data
    directory's registry and reads or fits nothing; freezing again is a no-op."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    _forbid_work(monkeypatch)
    runner = CliRunner()
    first = runner.invoke(app, ["japan", "ensemble-gbm", "freeze"])
    assert first.exit_code == 0, (first.output, first.exception)
    want = json.loads(json.dumps(G.family_spec(G.GbmSpec(features=G.feature_union()))))
    registry = default_registry("japan")
    assert registry.frozen_spec(G.FAMILY) == want
    assert want["features"] == list(G.feature_union())
    again = runner.invoke(app, ["japan", "ensemble-gbm", "freeze"])
    assert again.exit_code == 0, (again.output, again.exception)
    assert registry.frozen_spec(G.FAMILY) == want
    assert registry.records(G.FAMILY) == []


def test_freeze_refuses_when_another_spec_is_frozen(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    _forbid_work(monkeypatch)
    registry = default_registry("japan")
    registry.freeze_family(G.FAMILY, {"another": "spec"})
    runner = CliRunner()
    assert runner.invoke(app, ["japan", "ensemble-gbm", "freeze", "--help"]).exit_code == 0
    result = runner.invoke(app, ["japan", "ensemble-gbm", "freeze"])
    assert result.exit_code == 1, (result.output, result.exception)  # refused, not a usage error
    assert registry.frozen_spec(G.FAMILY) == {"another": "spec"}
