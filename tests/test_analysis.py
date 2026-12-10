from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from auxiliary.indicators import build, any_yes, LABELS
from auxiliary.weighted_stats import estimate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data/public2023.csv", low_memory=False)


def test_unknown_union():
    x = pd.DataFrame({"a": ["No", "Yes", None, "No"], "b": [None, None, None, "No"]})
    r = any_yes(x)
    assert r.isna().tolist() == [True, False, True, False]
    assert r.dropna().tolist() == [1.0, 0.0]


def test_skips_and_refusals(raw):
    x = raw.iloc[:5].copy().reset_index(drop=True)
    x.loc[:, "A0"] = "No"
    x.loc[:, ["A1_a", "A1_b"]] = np.nan
    x.loc[:, "C2A"] = "No"
    x.loc[:, "C4A"] = np.nan
    x.loc[:, "BK1"] = "No"
    x.loc[:, "BK2_f"] = np.nan
    x.loc[:, "EF1"] = "Yes"
    x.loc[:, "EF2"] = np.nan
    d = build(x)
    for c in [
        "denied_or_less_credit",
        "credit_card_balance",
        "overdraft_fee",
        "cannot_cover_3months",
    ]:
        assert d[c].eq(0).all()
    x.loc[0, ["A0", "C2A", "BK1", "EF1"]] = np.nan
    d = build(x)
    for c in [
        "denied_or_less_credit",
        "credit_card_balance",
        "overdraft_fee",
        "cannot_cover_3months",
    ]:
        assert pd.isna(d.loc[0, c])


def test_assistance_and_emergency(raw):
    x = raw.iloc[:4].copy().reset_index(drop=True)
    x.loc[:, ["I0_d", "I41_b", "I41_c", "I41_d"]] = "No"
    x.loc[:, "I41_e"] = np.nan
    x.loc[:, "L0_b"] = "No"
    x.loc[0, "I0_d"] = "Yes"
    x.loc[2, "L0_b"] = "Yes"
    x.loc[:, "EF3_a"] = "No, did not do this"
    x.loc[:, "EF3_c"] = "No, did not do this"
    x.loc[0, "EF3_a"] = (
        "Put it on my credit card and pay it off in full at the next statement"
    )
    x.loc[2, "EF3_a"] = np.nan
    d = build(x)
    assert d.loc[:1, "government_assistance"].tolist() == [1, 0]
    assert pd.isna(d.loc[2, "government_assistance"])
    assert d.loc[:1, "cannot_cover_400"].tolist() == [0, 1]
    assert pd.isna(d.loc[2, "cannot_cover_400"])
    assert pd.isna(d.loc[2, "constraint_index"])


def test_denominators():
    x = pd.DataFrame(
        {"weight": [1, 3, 0, -1, np.inf, 2], "outcome": [0, 1, 1, 1, 1, np.nan]}
    )
    r = estimate(x, "outcome")
    assert r["n"] == 2
    assert r["percent"] == 75


def test_real_data(raw):
    d = build(raw)
    assert d.shape[0] == 11400
    for c in LABELS:
        assert d[c].dropna().isin([0, 1]).all()
    assert d.constraint_index.dropna().between(0, 11).all()
    assert d.loc[d.bnpl_user.eq(0), "bnpl_late"].isna().all()
    assert abs(estimate(d, "bnpl_user")["percent"] - 14) < 1
    assert abs(estimate(d.loc[d.bnpl_user.eq(1)], "bnpl_late")["percent"] - 18) < 1


def test_outputs():
    for i in range(1, 5):
        p = ROOT / f".generated/tables/chart{i}.csv"
        t = pd.read_csv(p)
        assert t.percent.between(0, 100).all()
        assert (ROOT / f"files/chart{i}.png").exists()
        if i in [1, 3]:
            assert np.allclose(t.groupby("group").percent.sum(), 100)

    labels = pd.read_csv(ROOT / ".generated/tables/chart_label_comparison.csv")
    assert len(labels) == 92
    assert labels.groupby("chart").size().to_dict() == {1: 24, 2: 22, 3: 24, 4: 22}
    assert labels.difference_pp.abs().le(0.5).all()


def test_weight_scale_and_unweighted_covariance():
    # Independent reference: unweighted logit's built-in robust covariance.
    from auxiliary.models import fit_logit
    import statsmodels.api as sm

    rng = np.random.default_rng(481)
    z = rng.normal(size=250)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.2 + 0.6 * z))))
    d = pd.DataFrame({"y": y, "x": z, "weight": np.ones(250)})
    t, _, f = fit_logit(d, "y ~ x")
    u, _, g = fit_logit(d, "y ~ x", weight_scale=7)
    np.testing.assert_allclose(t.coefficient, u.coefficient, rtol=1e-8)
    np.testing.assert_allclose(f[1], g[1], rtol=1e-8)
    reference = sm.Logit(y, sm.add_constant(z)).fit(disp=False, cov_type="HC0")
    np.testing.assert_allclose(t.coefficient, reference.params, atol=1e-8)
    np.testing.assert_allclose(f[1], reference.cov_params() * 250 / 248, rtol=1e-8)


def test_response_vocabulary(raw):
    from auxiliary.indicators import SOURCES

    categorical = {"I20", "C4A", "EF3_a", "EF3_c"}
    for c in set(sum(SOURCES.values(), []) + ["BNPL1", "BNPL3"]) - categorical:
        assert set(raw[c].dropna().unique()) <= {"Yes", "No"}, c
    assert set(raw.I20.dropna()) <= {
        "More than your income",
        "Less than your income",
        "The same as your income",
    }
    assert raw.loc[raw.L0_b.eq("No"), "I41_e"].isna().all()


def test_nonuniform_weight_rescaling():
    """Survey-weight rescaling cannot change logit estimates or respondent covariance."""
    from auxiliary.models import fit_logit

    rng = np.random.default_rng(4811)
    z = rng.normal(size=300)
    d = pd.DataFrame(
        {
            "x": z,
            "y": rng.binomial(1, 1 / (1 + np.exp(-z))),
            "weight": rng.uniform(0.2, 3.8, size=300),
        }
    )
    a, _, fit_a = fit_logit(d, "y ~ x")
    b, _, fit_b = fit_logit(d, "y ~ x", weight_scale=100)
    np.testing.assert_allclose(a.coefficient, b.coefficient, rtol=1e-8)
    np.testing.assert_allclose(fit_a[1], fit_b[1], rtol=1e-8)


def test_standardized_contrast_covariance():
    """Validate the contrast delta-method gradient by independent finite differences."""
    from auxiliary.models import fit_logit
    from auxiliary.extended_analysis import standardized_contrast
    from scipy.special import expit

    rng = np.random.default_rng(4812)
    d = pd.DataFrame(
        {
            "constraint_index": rng.integers(0, 12, size=400),
            "x": rng.normal(size=400),
            "weight": rng.uniform(0.4, 2, size=400),
        }
    )
    d["y"] = rng.binomial(1, expit(-2 + 0.25 * d.constraint_index + 0.1 * d.x))
    _, _, fitted = fit_logit(d, "y ~ constraint_index + x")
    result = standardized_contrast(d, fitted)

    def contrast(beta):
        low = expit(beta[0] + beta[1] * 2 + beta[2] * d.x.to_numpy())
        high = expit(beta[0] + beta[1] * 6 + beta[2] * d.x.to_numpy())
        return np.average(high - low, weights=d.weight)

    steps = np.eye(len(fitted[0])) * 1e-5
    gradient = np.array(
        [
            (contrast(fitted[0] + step) - contrast(fitted[0] - step)) / 2e-5
            for step in steps
        ]
    )
    se = np.sqrt(gradient @ fitted[1] @ gradient)
    np.testing.assert_allclose(result["difference_pp"], 100 * contrast(fitted[0]))
    np.testing.assert_allclose(
        result["ci_high_pp"], 100 * (contrast(fitted[0]) + 1.96 * se), rtol=1e-6
    )


def test_lpm_against_independent_wls(raw):
    """Validate the probability-scale robustness result against statsmodels WLS."""
    import statsmodels.formula.api as smf

    d = build(raw)
    d = d.loc[d.bnpl_user.eq(1)].assign(age_decades=lambda x: x.ppage / 10)
    fit = smf.wls(
        "bnpl_late ~ constraint_index + age_decades + C(inc_4cat_50k) + C(educ_4cat)",
        data=d,
        weights=d.weight,
    ).fit(cov_type="HC1")
    stored = pd.read_csv(
        ROOT / ".generated/models/linear_probability_sensitivity.csv"
    ).iloc[0]
    np.testing.assert_allclose(
        stored.effect_pp, 100 * fit.params["constraint_index"], rtol=1e-7
    )
    se = (stored.ci_high_pp - stored.effect_pp) / 1.96
    np.testing.assert_allclose(se, 100 * fit.bse["constraint_index"], rtol=1e-7)


def test_native_notebook_content():
    """The research explanation must remain available when code outputs are cleared."""
    import nbformat

    notebook = nbformat.read(ROOT / "project.ipynb", as_version=4)
    prose = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    for required in [
        "1. Introduction",
        "2. Literature Review and Research Contribution",
        "3. Theoretical Background",
        "4. Identification",
        "5. Empirical Strategy",
        "6. Replication of Hayashi and Routh (2025)",
        "7. Extension: Late Payment Analysis",
        "8. Discussion and Policy Relevance",
        "9. Conclusion",
        "References",
    ]:
        assert required in prose
    assert "Table 2. Selected published and reproduced results" in prose
    assert not any("display(section(" in c.source for c in notebook.cells)


def test_curvature_against_independent_glm(raw):
    """Check new curvature coefficient and respondent covariance independently."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = build(raw)
    d = d.loc[d.bnpl_user.eq(1)].assign(age_decades=lambda x: x.ppage / 10)
    fit = smf.glm(
        "bnpl_late ~ constraint_index + I(constraint_index ** 2) + age_decades"
        " + C(inc_4cat_50k) + C(educ_4cat)",
        data=d,
        family=sm.families.Binomial(),
        var_weights=d.weight,
    ).fit(cov_type="HC0")
    term = "I(constraint_index ** 2)"
    stored = pd.read_csv(ROOT / ".generated/models/curvature_test.csv").iloc[0]
    adjustment = np.sqrt(len(d) / (len(d) - len(fit.params)))
    np.testing.assert_allclose(stored.coefficient, fit.params[term], rtol=1e-7)
    np.testing.assert_allclose(stored.robust_se, fit.bse[term] * adjustment, rtol=1e-7)
