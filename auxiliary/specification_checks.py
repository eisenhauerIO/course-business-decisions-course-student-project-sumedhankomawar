"""A nested curvature diagnostic on the primary estimation sample."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.special import expit
from patsy import build_design_matrices
from auxiliary.models import fit_logit
from auxiliary.extended_analysis import standardized_contrast, CONTROLS
from auxiliary.weighted_stats import valid_weights


def curvature_check(data, root):
    sample = data.loc[
        data.bnpl_user.eq(1) & data.bnpl_late.notna() & valid_weights(data)
    ].copy()
    sample["age_decades"] = sample.ppage / 10
    sample = sample.dropna(
        subset=["constraint_index", "age_decades", "inc_4cat_50k", "educ_4cat"]
    )
    formulas = {
        "Linear count": "bnpl_late ~ constraint_index + " + CONTROLS,
        "Quadratic count": "bnpl_late ~ constraint_index + I(constraint_index ** 2) + "
        + CONTROLS,
    }
    curves, contrasts, coefficients, diagnostics = [], [], [], []
    for name, formula in formulas.items():
        estimates, metadata, fitted = fit_logit(sample, formula)
        beta, cov, design = fitted
        coefficients.append(estimates.assign(specification=name))
        diagnostics.append(dict(specification=name, formula=formula, **metadata))
        contrasts.append(
            dict(specification=name, **standardized_contrast(sample, fitted))
        )
        if name == "Quadratic count":
            term = estimates.loc[estimates.term.eq("I(constraint_index ** 2)")].iloc[0]
            statistic = (term.coefficient / term.robust_se) ** 2
            test = pd.DataFrame(
                [
                    dict(
                        test="Quadratic index coefficient equals zero",
                        coefficient=term.coefficient,
                        robust_se=term.robust_se,
                        statistic=statistic,
                        df=1,
                        p_value=chi2.sf(statistic, 1),
                        n=metadata["n"],
                        events=metadata["events"],
                    )
                ]
            )
        w = sample.weight.to_numpy()
        w = w / w.sum()
        for score in range(12):
            counter = sample.assign(constraint_index=score)
            x = np.asarray(build_design_matrices([design], counter)[0])
            p = expit(x @ beta)
            gradient = (w * p * (1 - p)) @ x
            mean = w @ p
            se = np.sqrt(gradient @ cov @ gradient)
            curves.append(
                dict(
                    specification=name,
                    score=score,
                    probability=mean,
                    ci_low=max(0, mean - 1.96 * se),
                    ci_high=min(1, mean + 1.96 * se),
                )
            )
    out = root / ".generated/models"
    test.to_csv(out / "curvature_test.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "functional_form_contrasts.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "functional_form_curves.csv", index=False)
    pd.concat(coefficients).to_csv(
        out / "functional_form_coefficients.csv", index=False
    )
    pd.DataFrame(diagnostics).to_csv(
        out / "functional_form_diagnostics.csv", index=False
    )
    plot_curvature(pd.DataFrame(curves), root)


def plot_curvature(curves, root):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (name, group), color in zip(
        curves.groupby("specification", sort=False), ["#166b8a", "#a96c9d"]
    ):
        ax.plot(
            group.score, 100 * group.probability, label=name, color=color, marker="o"
        )
        ax.fill_between(
            group.score,
            100 * group.ci_low,
            100 * group.ci_high,
            color=color,
            alpha=0.12,
        )
    ax.set(
        xlabel="Number of financial constraints",
        ylabel="Standardized late-payment probability (%)",
        title="Extension Figure 3: Sensitivity to curvature",
        xticks=range(12),
        ylim=(0, 100),
    )
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.02,
        0.01,
        "Same 1,455 users and controls; 95% respondent-sandwich intervals. Extreme scores have sparse support.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(root / "files/extension_curvature.png", dpi=300)
    plt.close(fig)
