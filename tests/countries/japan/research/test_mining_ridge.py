"""Ticket #1042: the confirmation stage's ridge as a field of the mining spec.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.mining``:

- ``MiningSpec`` gains ``ridge: float = RIDGE`` (``RIDGE`` stays 0.0, the unpenalised fit).
- ``confirmation_spec(spec, discovery)`` records ``"ridge": float(spec.ridge)``. With the default
  ridge the body, and so its ``_spec_hash``, is byte-identical to the one before this ticket for
  any spec (the frozen v1 confirmation hashes must not move): the hashes below were computed from
  the code before the change.
- ``confirm`` fits every fold with ``fit_conditional_logit(..., ridge=spec.ridge)``; discovery
  stays unpenalised whatever ``spec.ridge`` is.
- A negative or non-finite ridge is refused with a ValueError (never ``FamilyNotFrozen``) before
  any fit, record or file.

The races are synthetic (``mining_confirm_support``); registries are temp files and the data
directory a temp directory. Every value is made up (D21).
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from day_cap_support import legacy_hash
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-ridge-test"
N_BOOT = 200
# _spec_hash(confirmation_spec(C.spec(FAMILY, ...), DISCOVERY, n_boot=200)) before #1042
HASH_BEFORE = {
    None: "b26d6a2bf9c833582fddb7542103eecca65cfbbf926b3406d2aa4d37275c5da2",
    "ridge_m": "e2f76dce08c5af489a450aa3c26ad2233abb25fe3de55fda5f7cf5458ff32b0e",
}


def discovery() -> mining.Discovery:
    """#808's synthetic survivors (feat_up +, feat_down -, at T-11 and T-6), built by hand."""
    return mining.Discovery(
        survivors=[mining.Survivor(f, c, s) for f, c, s in sorted(C.SURVIVORS)],
        tested=6,
        placebo_survivors=0,
        table=pd.DataFrame(),
    )


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return C.make_frame()


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def _setup(tmp_path: Path, monkeypatch) -> tuple[Registry, Path]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    return registry, data_dir


def _spy(monkeypatch) -> list:
    """Every ridge mining's fit_conditional_logit is called with (0.0 when not passed)."""
    calls: list = []
    real = mining.fit_conditional_logit

    def spy(*args, **kwargs):
        calls.append(kwargs.get("ridge", 0.0))
        return real(*args, **kwargs)

    monkeypatch.setattr(mining, "fit_conditional_logit", spy)
    return calls


def _confirm(frame, spec, registry, data_dir) -> mining.Confirmation:
    body = mining.confirmation_spec(spec, discovery(), n_boot=N_BOOT)
    registry.freeze_family(f"{spec.family_id}-{mining.CONFIRMATION}", body)
    return mining.confirm(
        frame,
        spec,
        discovery(),
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=N_BOOT,
    )


def _files(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file()) if path.exists() else []


# --------------------------------------------------------------------------- the spec


@pytest.mark.parametrize("member", [None, "ridge_m"])
def test_the_default_ridge_keeps_the_confirmation_spec_hash(member):
    """MiningSpec's ridge defaults to RIDGE = 0.0, and a default spec's confirmation body, less
    the research cap it records since #1162, is the one before #1042 (same hash); an explicit
    ridge of 0 (an int) writes the float 0.0, the same body."""
    assert mining.RIDGE == 0.0
    spec = C.spec(FAMILY, member=member)
    assert spec.ridge == 0.0
    body = mining.confirmation_spec(spec, discovery(), n_boot=N_BOOT)
    assert body["ridge"] == 0.0 and isinstance(body["ridge"], float)
    assert legacy_hash(body) == HASH_BEFORE[member]
    explicit = mining.confirmation_spec(
        dataclasses.replace(spec, ridge=0), discovery(), n_boot=N_BOOT
    )
    assert isinstance(explicit["ridge"], float)
    assert legacy_hash(explicit) == HASH_BEFORE[member]


@pytest.mark.parametrize("ridge", [0.5, 10.0, 250.0, 3])
def test_the_ridge_is_recorded_in_the_confirmation_spec(ridge):
    """A spec's ridge is its confirmation body's "ridge" (a float), the one key it changes, so a
    family frozen at one ridge refuses another."""
    spec = C.spec(FAMILY, ridge=ridge)
    body = mining.confirmation_spec(spec, discovery(), n_boot=N_BOOT)
    base = mining.confirmation_spec(C.spec(FAMILY), discovery(), n_boot=N_BOOT)
    assert body["ridge"] == float(ridge) and isinstance(body["ridge"], float)
    assert {k: v for k, v in body.items() if k != "ridge"} == {
        k: v for k, v in base.items() if k != "ridge"
    }
    assert _spec_hash(body) != _spec_hash(base)


# --------------------------------------------------------------------------- the fit


@pytest.mark.parametrize("ridge", [0.0, 3.5, 10.0])
def test_confirm_fits_every_fold_with_the_spec_ridge(ridge, frame, tmp_path, monkeypatch):
    """Every confirmation fit gets the spec's ridge, and the members are scored."""
    registry, data_dir = _setup(tmp_path, monkeypatch)
    calls = _spy(monkeypatch)
    result = _confirm(frame, C.spec(FAMILY, ridge=ridge), registry, data_dir)
    assert calls, "no fit"
    assert all(np.all(np.asarray(r, dtype=float) == ridge) for r in calls), calls
    assert (result.table["status"] == "scored").all(), result.table[["member", "error"]]


def test_a_huge_ridge_shrinks_the_member_to_the_crowd_projection(frame, tmp_path, monkeypatch):
    """At ridge 1e8 every survivor's coefficient is ~0, so each scored race's p is the softmax of
    ln_q_proj over its rows (the test rows are after the reform, no era term); at ridge 0 the
    planted effects move p well away from it."""

    def deviation(ridge: float, root: Path) -> tuple[float, int]:
        registry, data_dir = _setup(root, monkeypatch)
        result = _confirm(frame, C.spec(FAMILY, ridge=ridge), registry, data_dir)
        preds = pd.read_parquet(result.members[f"{FAMILY}-real-t11"])
        at = frame.loc[frame["checkpoint"] == 11, ["race_id", "horse_id", "ln_q_proj"]]
        at = at.astype({"race_id": str, "horse_id": str})
        got = preds.astype({"race_id": str, "horse_id": str}).merge(
            at, on=["race_id", "horse_id"], how="left", validate="1:1"
        )
        assert got["ln_q_proj"].notna().all()
        e = np.exp(got["ln_q_proj"].to_numpy(dtype=float))
        ref = e / got.assign(e=e).groupby("race_id")["e"].transform("sum").to_numpy()
        return float(np.max(np.abs(got["p"].to_numpy(dtype=float) - ref))), len(got)

    shrunk, n = deviation(1e8, tmp_path / "huge")
    free, m = deviation(0.0, tmp_path / "zero")
    assert n == m > 0
    assert free > 0.01, "premise: the unpenalised fit moves p off the projection"
    assert shrunk < 1e-3, f"ridge 1e8 left p {shrunk} off the crowd's projection"


def test_discovery_stays_unpenalised(frame, tmp_path, monkeypatch):
    """discover fits at ridge 0 whatever the spec's ridge, and keeps the planted survivors."""
    registry, data_dir = _setup(tmp_path, monkeypatch)
    calls = _spy(monkeypatch)
    found = mining.discover(
        C.early(frame),
        C.spec(FAMILY, ridge=10.0),
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
    )
    assert calls and all(np.all(np.asarray(r, dtype=float) == 0.0) for r in calls), calls
    assert C.survivor_set(found) == C.SURVIVORS


@pytest.mark.parametrize("ridge", [-1.0, -1e-9, math.nan, math.inf, -math.inf])
def test_a_negative_or_non_finite_ridge_is_refused(ridge, frame, tmp_path, monkeypatch):
    """The spec, its confirmation body or confirm refuses the ridge with a ValueError that is not
    FamilyNotFrozen (a finite ridge's body is frozen first), before any fit, record or file."""
    registry, data_dir = _setup(tmp_path, monkeypatch)
    calls = _spy(monkeypatch)
    family = f"{FAMILY}-{mining.CONFIRMATION}"
    with pytest.raises(ValueError) as err:
        spec = C.spec(FAMILY, ridge=ridge)
        body = mining.confirmation_spec(spec, discovery(), n_boot=N_BOOT)
        if math.isfinite(ridge):
            registry.freeze_family(family, body)
        mining.confirm(
            frame,
            spec,
            discovery(),
            registry=registry,
            out_dir=data_dir / "reports" / "mining",
            n_boot=N_BOOT,
        )
    assert not isinstance(err.value, mining.FamilyNotFrozen), err.value
    assert calls == [], "a fit ran before the refusal"
    assert not [r for r in registry.records() if r.family_id == family]
    assert _files(data_dir) == []
