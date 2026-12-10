"""Weighted logit with an independent-respondent sandwich covariance.

GLM frequency weights implement the weighted score only. Inference uses one
score per respondent, not fictitious replicated observations. No survey-design
variance or imputation uncertainty is claimed.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices, build_design_matrices
from scipy.special import expit
from scipy.stats import norm, chi2
from auxiliary.weighted_stats import valid_weights, estimate


def fit_logit(data, formula, weight_scale=1.0):
    y, x = dmatrices(formula, data, return_type="dataframe", NA_action="raise")
    a = x.to_numpy()
    target = y.to_numpy().ravel()
    w = data.loc[x.index, "weight"].to_numpy()
    w = w / w.mean() * weight_scale
    if np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError("Rank-deficient model")
    fit = sm.GLM(target, a, family=sm.families.Binomial(), freq_weights=w).fit()
    if not fit.converged:
        raise ValueError("Logit failed to converge")
    p = fit.predict()
    h = a.T @ ((w * p * (1 - p))[:, None] * a)
    scores = a * (w * (target - p))[:, None]
    inv = np.linalg.inv(h)
    cov = inv @ (scores.T @ scores) @ inv * len(a) / (len(a) - a.shape[1])
    se = np.sqrt(np.diag(cov))
    beta = np.asarray(fit.params)
    result = pd.DataFrame(
        {
            "term": x.columns,
            "coefficient": beta,
            "robust_se": se,
            "p_value": 2 * norm.sf(abs(beta / se)),
            "odds_ratio": np.exp(beta),
            "or_ci_low": np.exp(beta - 1.96 * se),
            "or_ci_high": np.exp(beta + 1.96 * se),
        }
    )
    meta = dict(
        n=len(a),
        events=int(target.sum()),
        parameters=a.shape[1],
        effective_n=w.sum() ** 2 / (w @ w),
        converged=bool(fit.converged),
        min_fitted=float(p.min()),
        max_fitted=float(p.max()),
    )
    return result, meta, (beta, cov, x.design_info)


def predictions(data, fitted):
    beta, cov, design = fitted
    w = data.weight.to_numpy()
    w = w / w.sum()
    rows = []
    for score in [0, 2, 4, 6, 8, 10]:
        counter = data.copy()
        counter["constraint_index"] = score
        x = np.asarray(build_design_matrices([design], counter)[0])
        p = expit(x @ beta)
        avg = w @ p
        gradient = (w * p * (1 - p)) @ x
        se = np.sqrt(gradient @ cov @ gradient)
        rows.append(
            dict(
                constraint_index=score,
                probability=avg,
                ci_low=max(0, avg - 1.96 * se),
                ci_high=min(1, avg + 1.96 * se),
            )
        )
    return pd.DataFrame(rows)


def run_models(d, root):
    out = root / ".generated/models"
    out.mkdir(parents=True, exist_ok=True)
    s = d.loc[d.bnpl_user.eq(1) & d.bnpl_late.notna() & valid_weights(d)].copy()
    s["age_decades"] = pd.to_numeric(s.ppage, errors="coerce") / 10
    controls = ["constraint_index", "age_decades", "inc_4cat_50k", "educ_4cat"]
    flow = [
        dict(
            stage="BNPL users, observed late payment, valid weight",
            n=len(s),
            events=int(s.bnpl_late.sum()),
        )
    ]
    s = s.dropna(subset=controls).copy()
    flow.append(
        dict(
            stage="Complete primary predictor and controls",
            n=len(s),
            events=int(s.bnpl_late.sum()),
        )
    )
    pd.DataFrame(flow).to_csv(out / "sample_flow.csv", index=False)
    s["constraint_bin"] = pd.cut(
        s.constraint_index, [-1, 0, 3, 6, 11], labels=["0", "1–3", "4–6", "7–11"]
    )
    s.groupby("constraint_bin", observed=False).bnpl_late.agg(["size", "sum"]).to_csv(
        out / "index_bin_counts.csv"
    )
    forms = {
        "A_baseline": "bnpl_late ~ constraint_index",
        "B_adjusted": "bnpl_late ~ constraint_index + age_decades + C(inc_4cat_50k) + C(educ_4cat)",
        "C_categorical": "bnpl_late ~ C(constraint_bin) + age_decades + C(inc_4cat_50k) + C(educ_4cat)",
    }
    tables = []
    metadata = []
    for name, formula in forms.items():
        t, m, f = fit_logit(s, formula)
        t.insert(0, "model", name)
        tables.append(t)
        metadata.append(dict(model=name, formula=formula, **m))
        if name == "B_adjusted":
            predictions(s, f).to_csv(out / "adjusted_probabilities.csv", index=False)
    # Descriptive income heterogeneity with denominator/event counts; no interaction claims.
    income = []
    for label, sub in s.groupby("inc_4cat_50k"):
        income.append(
            dict(
                income=label,
                events=int(sub.bnpl_late.sum()),
                **estimate(sub, "bnpl_late"),
            )
        )
    pd.DataFrame(income).to_csv(out / "income_descriptives.csv", index=False)
    # Index-slope differences by income are exploratory and reported with uncertainty.
    interaction = forms["B_adjusted"] + " + constraint_index:C(inc_4cat_50k)"
    t, m, fitted = fit_logit(s, interaction)
    beta, cov, design = fitted
    terms = list(design.column_names)
    interaction_positions = [
        j for j, term in enumerate(terms) if "constraint_index:C(" in term
    ]
    b_inter = beta[interaction_positions]
    v_inter = cov[np.ix_(interaction_positions, interaction_positions)]
    wald = float(b_inter @ np.linalg.solve(v_inter, b_inter))
    pd.DataFrame(
        [
            dict(
                test="Joint income-by-index interaction",
                statistic=wald,
                df=len(interaction_positions),
                p_value=chi2.sf(wald, len(interaction_positions)),
            )
        ]
    ).to_csv(out / "income_interaction_test.csv", index=False)
    slopes = []
    for income_label in sorted(s.inc_4cat_50k.unique()):
        contrast = np.zeros(len(terms))
        contrast[terms.index("constraint_index")] = 1
        term = f"constraint_index:C(inc_4cat_50k)[T.{income_label}]"
        if term in terms:
            contrast[terms.index(term)] = 1
        slope = float(contrast @ beta)
        se = float(np.sqrt(contrast @ cov @ contrast))
        slopes.append(
            dict(
                income=income_label,
                odds_ratio=np.exp(slope),
                or_ci_low=np.exp(slope - 1.96 * se),
                or_ci_high=np.exp(slope + 1.96 * se),
            )
        )
    pd.DataFrame(slopes).to_csv(out / "income_slopes.csv", index=False)
    t.insert(0, "model", "D_income_interaction")
    tables.append(t)
    metadata.append(dict(model="D_income_interaction", formula=interaction, **m))
    # Exclude respondents whose relevant source answers or main controls were imputed.
    from auxiliary.indicators import SOURCES

    flags = [
        c + "_iflag"
        for c in set(sum(SOURCES.values(), []) + ["BNPL1", "BNPL3", "I40", "ED0"])
        if c + "_iflag" in s
    ]
    clean = s.loc[~s[flags].eq(1).any(axis=1)].copy()
    t, m, _ = fit_logit(clean, forms["B_adjusted"])
    t.insert(0, "model", "E_nonimputed_sensitivity")
    tables.append(t)
    metadata.append(
        dict(model="E_nonimputed_sensitivity", formula=forms["B_adjusted"], **m)
    )
    pd.concat(tables, ignore_index=True).to_csv(out / "regression.csv", index=False)
    pd.DataFrame(metadata).to_csv(out / "model_diagnostics.csv", index=False)
    return pd.concat(tables, ignore_index=True)
