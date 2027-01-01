import numpy as np
import pandas as pd
import pytest

import monitoring as m
from check_drift import main as check_main


def rng(seed=0):
    return np.random.default_rng(seed)


def test_same_distribution_is_stable():
    r = rng()
    assert m.psi_numeric(r.normal(0, 1, 5000), r.normal(0, 1, 5000)) < m.STABLE


def test_shifted_distribution_is_flagged():
    r = rng()
    assert m.psi_numeric(r.normal(0, 1, 5000), r.normal(1.5, 1, 5000)) > m.MODERATE


def test_psi_is_zero_for_identical_data():
    x = rng().normal(size=1000)
    assert m.psi_numeric(x, x) == pytest.approx(0, abs=1e-9)


def test_values_outside_reference_range_are_counted():
    ref = np.arange(100.0)
    assert m.psi_numeric(ref, ref + 1000) > m.MODERATE   # all current values fall in the top bin


def test_constant_reference_does_not_crash():
    assert m.psi_numeric(np.ones(100), np.ones(100)) == pytest.approx(0, abs=1e-6)
    assert m.psi_numeric(np.ones(100), np.full(100, 5.0)) > m.MODERATE


def test_nulls_are_ignored_for_numeric():
    ref = pd.Series([1, 2, 3, None, 4, 5] * 50)
    assert m.psi_numeric(ref, ref) == pytest.approx(0, abs=1e-9)


def test_empty_input_raises():
    with pytest.raises(ValueError):
        m.psi_numeric([], [1, 2, 3])
    with pytest.raises(ValueError):
        m.psi_categorical([], ["a"])


def test_categorical_shift_and_new_category():
    ref = ["a"] * 70 + ["b"] * 30
    assert m.psi_categorical(ref, ref) == pytest.approx(0, abs=1e-9)
    assert m.psi_categorical(ref, ["a"] * 20 + ["b"] * 80) > m.MODERATE
    assert m.psi_categorical(ref, ["c"] * 100) > m.MODERATE       # unseen category


def test_status_thresholds():
    assert [m.status(v) for v in (0.05, 0.15, 0.4)] == ["stable", "moderate", "drift"]


def test_drift_report_ranks_the_drifted_column_first():
    r = rng()
    ref = pd.DataFrame({"los": r.normal(5, 1, 3000), "gender": r.choice(["F", "M"], 3000)})
    cur = pd.DataFrame({"los": r.normal(8, 1, 3000), "gender": r.choice(["F", "M"], 3000)})
    rep = m.drift_report(ref, cur)
    assert rep.iloc[0]["column"] == "los" and rep.iloc[0]["status"] == "drift"
    assert rep.set_index("column").loc["gender", "status"] == "stable"
    assert set(rep["kind"]) == {"numeric", "categorical"}


def test_drift_report_rejects_unknown_column():
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(KeyError):
        m.drift_report(df, df, columns=["nope"])


def test_cli_exit_codes(tmp_path):
    r = rng()
    ref = pd.DataFrame({"x": r.normal(0, 1, 2000)})
    ok, bad = tmp_path / "ok.csv", tmp_path / "bad.csv"
    ref.to_csv(tmp_path / "ref.csv", index=False)
    pd.DataFrame({"x": r.normal(0, 1, 2000)}).to_csv(ok, index=False)
    pd.DataFrame({"x": r.normal(3, 1, 2000)}).to_csv(bad, index=False)
    assert check_main([str(tmp_path / "ref.csv"), str(ok)]) == 0
    assert check_main([str(tmp_path / "ref.csv"), str(bad)]) == 1
