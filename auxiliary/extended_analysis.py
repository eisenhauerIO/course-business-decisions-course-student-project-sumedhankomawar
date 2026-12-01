"""Additional replication checks, sample descriptions and focused robustness analysis."""

import numpy as np
import pandas as pd
from patsy import dmatrices, build_design_matrices
from scipy.special import expit
from auxiliary.indicators import LABELS, SOURCES, binary
from auxiliary.models import fit_logit
from auxiliary.weighted_stats import valid_weights

CONTROLS = "age_decades + C(inc_4cat_50k) + C(educ_4cat)"
REPAYMENT_ITEMS = ["overdraft_fee", "unpaid_bills", "credit_card_balance"]
INCOME_ORDER = [
    "Less than $25,000",
    "$25,000-$49,999",
    "$50,000-$99,999",
    "$100,000 or more",
]


def weighted_summary(values, weights):
    """Ratio mean and independent-respondent linearization; not design based."""
    v, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    keep = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[keep], w[keep]
    n = len(v)
    if n < 2:
        raise ValueError("At least two valid respondents required")
    mean = np.average(v, weights=w)
    se = np.sqrt(n / (n - 1) * np.sum((w * (v - mean)) ** 2) / w.sum() ** 2)
    return dict(
        n=n, mean=mean, se=se, ci_low=mean - 1.96 * se, ci_high=mean + 1.96 * se
    )


def standardized_contrast(data, fitted, low=2, high=6):
    """Difference of two standardized probabilities with their joint covariance."""
    beta, cov, design = fitted
    w = data.weight.to_numpy()
    w = w / w.sum()
    predictions, gradients = [], []
    for value in [low, high]:
        counter = data.assign(constraint_index=value)
        x = np.asarray(build_design_matrices([design], counter)[0])
        p = expit(x @ beta)
        predictions.append(w @ p)
        gradients.append((w * p * (1 - p)) @ x)
    gradient = gradients[1] - gradients[0]
    difference = predictions[1] - predictions[0]
    se = np.sqrt(gradient @ cov @ gradient)
    return dict(
        low_score=low,
        high_score=high,
        low_probability=predictions[0],
        high_probability=predictions[1],
        difference_pp=100 * difference,
        ci_low_pp=100 * (difference - 1.96 * se),
        ci_high_pp=100 * (difference + 1.96 * se),
    )


def run_extended(d, root):
    tables = root / ".generated/tables"
    models = root / ".generated/models"
    tables.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    groups = {
        "Nonusers": d.bnpl_user.eq(0),
        "BNPL users": d.bnpl_user.eq(1),
        "No late payment": d.bnpl_user.eq(1) & d.bnpl_late.eq(0),
        "Late payment": d.bnpl_user.eq(1) & d.bnpl_late.eq(1),
    }
    d = d.copy()
    d["card_owner"] = binary(d.C2A)
    descriptions = []
    for label, mask in groups.items():
        s = d.loc[mask & valid_weights(d)].copy()
        row = dict(
            group=label,
            n=len(s),
            mean_age=np.average(s.ppage, weights=s.weight),
            mean_constraints=np.average(s.constraint_index, weights=s.weight),
            card_owner_percent=100 * np.average(s.card_owner, weights=s.weight),
            income_below_50k_percent=100
            * np.average(s.inc_4cat_50k.isin(INCOME_ORDER[:2]), weights=s.weight),
            degree_percent=100
            * np.average(s.educ_4cat.eq("Bachelor's degree or more"), weights=s.weight),
        )
        descriptions.append(row)
    pd.DataFrame(descriptions).to_csv(
        tables / "sample_characteristics.csv", index=False
    )
    # Weighted and unweighted headline comparisons expose the role of weights.
    rows = []
    for label, sub, outcome in [
        ("BNPL use", d, "bnpl_user"),
        ("Late payment among users", d.loc[d.bnpl_user.eq(1)], "bnpl_late"),
    ]:
        r = weighted_summary(sub[outcome], sub.weight)
        rows.append(
            dict(
                measure=label,
                n=r["n"],
                weighted_percent=100 * r["mean"],
                unweighted_percent=100 * sub[outcome].mean(),
                ci_low_percent=100 * r["ci_low"],
                ci_high_percent=100 * r["ci_high"],
            )
        )
    pd.DataFrame(rows).to_csv(tables / "headline_uncertainty.csv", index=False)
    differences = []
    for name, first, second in [
        ("Use comparison", "BNPL users", "Nonusers"),
        ("Late-payment comparison", "Late payment", "No late payment"),
    ]:
        for col in LABELS:
            a = weighted_summary(
                d.loc[groups[first], col], d.loc[groups[first], "weight"]
            )
            b = weighted_summary(
                d.loc[groups[second], col], d.loc[groups[second], "weight"]
            )
            gap = 100 * (a["mean"] - b["mean"])
            se = 100 * np.hypot(a["se"], b["se"])
            differences.append(
                dict(
                    comparison=name,
                    indicator=col,
                    label=LABELS[col],
                    first=first,
                    second=second,
                    first_n=a["n"],
                    second_n=b["n"],
                    first_percent=100 * a["mean"],
                    second_percent=100 * b["mean"],
                    difference_pp=gap,
                    ci_low_pp=gap - 1.96 * se,
                    ci_high_pp=gap + 1.96 * se,
                )
            )
    pd.DataFrame(differences).to_csv(tables / "indicator_differences.csv", index=False)
    # Replicate the paper's conditional credit-card explanation, not just Chart 4 bars.
    cards = []
    for label in ["Late payment", "No late payment"]:
        s = d.loc[groups[label]].copy()
        for measure, sub, col in [
            ("Ownership", s, "card_owner"),
            ("Regular balance: all users in group", s, "credit_card_balance"),
            (
                "Regular balance: cardholders only",
                s.loc[s.card_owner.eq(1)],
                "credit_card_balance",
            ),
        ]:
            r = weighted_summary(sub[col], sub.weight)
            cards.append(
                dict(group=label, measure=measure, n=r["n"], percent=100 * r["mean"])
            )
    cards = pd.DataFrame(cards)
    cards.to_csv(tables / "credit_card_denominators.csv", index=False)
    benchmarks = []

    def benchmark(
        measure, group, value, published, source, n, kind="Printed rounded percentage"
    ):
        benchmarks.append(
            dict(
                measure=measure,
                group=group,
                published_percent=published,
                reproduced_percent=value,
                difference_pp=value - published,
                n=n,
                source=source,
                benchmark_type=kind,
            )
        )

    for label, sub, col, published in [
        ("All adults", d, "bnpl_user", 14),
        ("BNPL users", d.loc[d.bnpl_user.eq(1)], "bnpl_late", 18),
    ]:
        r = weighted_summary(sub[col], sub.weight)
        benchmark(
            "BNPL use" if col == "bnpl_user" else "Late payment",
            label,
            100 * r["mean"],
            published,
            "Paper pp. 7, 11",
            r["n"],
        )
    for label, published in [
        ("BNPL users", 12),
        ("Nonusers", 40),
        ("Late payment", 4),
        ("No late payment", 14),
    ]:
        sub = d.loc[groups[label] & d.constraint_index.notna()]
        r = weighted_summary(sub.constraint_index.eq(0), sub.weight)
        benchmark(
            "Zero constraints",
            label,
            100 * r["mean"],
            published,
            "Paper pp. 9, 12",
            r["n"],
        )
    for col, label, published in [
        ("cannot_cover_3months", "BNPL users", 51),
        ("cannot_cover_3months", "Nonusers", 28),
        ("alternative_credit", "BNPL users", 17),
        ("alternative_credit", "Nonusers", 4),
    ]:
        sub = d.loc[groups[label]]
        r = weighted_summary(sub[col], sub.weight)
        benchmark(LABELS[col], label, 100 * r["mean"], published, "Paper p. 10", r["n"])
    for label, published in [("Late payment", 15), ("No late payment", 2)]:
        sub = d.loc[groups[label] & d.constraint_index.notna()]
        r = weighted_summary(sub.constraint_index.ge(9), sub.weight)
        benchmark(
            "Nine or more constraints",
            label,
            100 * r["mean"],
            published,
            "Paper conclusion p. 15; p. 12 uses inequalities",
            r["n"],
            "Approximate narrative percentage",
        )
    for measure, label, published in [
        ("Ownership", "Late payment", 72),
        ("Ownership", "No late payment", 85),
        ("Regular balance: cardholders only", "Late payment", 49),
        ("Regular balance: cardholders only", "No late payment", 43),
    ]:
        r = cards.loc[cards.measure.eq(measure) & cards.group.eq(label)].iloc[0]
        benchmark(
            measure, label, r.percent, published, "Paper p. 13 and endnote 13", int(r.n)
        )
    pd.DataFrame(benchmarks).to_csv(tables / "replication_comparison.csv", index=False)
    # Exact transcription of printed integer labels, never bar-height digitization.
    published = pd.read_csv(
        root / "files/docs/published_chart_labels.csv", dtype={"item": str}
    )
    reproduced = pd.concat(
        [
            pd.read_csv(tables / f"chart{number}.csv", dtype={"item": str}).assign(
                chart=number
            )
            for number in range(1, 5)
        ],
        ignore_index=True,
    )
    check = published.merge(
        reproduced, on=["chart", "item", "group"], validate="one_to_one", how="left"
    )
    if check.percent.isna().any():
        raise ValueError("Missing reproduced estimate for a published chart label")
    check = check.rename(columns={"percent": "reproduced_percent"})
    check["difference_pp"] = check.reproduced_percent - check.published_percent
    check["within_half_pp"] = check.difference_pp.abs().le(0.5)
    check.to_csv(tables / "chart_label_comparison.csv", index=False)
    # Model and nonimputation selection audit, with explicit denominators at each step.
    s = d.loc[d.bnpl_user.eq(1) & d.bnpl_late.notna() & valid_weights(d)].copy()
    s["age_decades"] = s.ppage / 10
    s = s.dropna(
        subset=["constraint_index", "age_decades", "inc_4cat_50k", "educ_4cat"]
    )
    flag_names = sorted(
        c + "_iflag"
        for c in set(sum(SOURCES.values(), []) + ["BNPL1", "BNPL3", "I40", "ED0"])
        if c + "_iflag" in s
    )
    imputed = s[flag_names].eq(1).any(axis=1)
    rows = []
    for label, sub in [
        ("All primary users", s),
        ("No relevant input flagged", s.loc[~imputed]),
        ("At least one relevant input flagged", s.loc[imputed]),
    ]:
        rows.append(
            dict(
                sample=label,
                n=len(sub),
                events=int(sub.bnpl_late.sum()),
                late_percent=100 * np.average(sub.bnpl_late, weights=sub.weight),
                mean_constraints=np.average(sub.constraint_index, weights=sub.weight),
            )
        )
    pd.DataFrame(rows).to_csv(models / "imputation_selection.csv", index=False)
    # Focused robustness: remove the three items closest to repayment behavior.
    remaining = [c for c in LABELS if c not in REPAYMENT_ITEMS]
    s["nonpayment_index"] = s[remaining].sum(axis=1, min_count=len(remaining))
    formula = "bnpl_late ~ constraint_index + " + CONTROLS
    _, _, fitted = fit_logit(s, formula)
    pd.DataFrame([standardized_contrast(s, fitted)]).to_csv(
        models / "adjusted_contrast.csv", index=False
    )
    sensitivities = []
    for label, predictor in [
        ("Full 11-item index", "constraint_index"),
        ("Exclude repayment-related items (8 items)", "nonpayment_index"),
    ]:
        result, meta, _ = fit_logit(s, f"bnpl_late ~ {predictor} + " + CONTROLS)
        term = result.loc[result.term.eq(predictor)].iloc[0]
        mean = np.average(s[predictor], weights=s.weight)
        sd = np.sqrt(np.average((s[predictor] - mean) ** 2, weights=s.weight))
        sensitivities.append(
            dict(
                specification=label,
                n=meta["n"],
                events=meta["events"],
                weighted_sd=sd,
                odds_ratio=term.odds_ratio,
                ci_low=term.or_ci_low,
                ci_high=term.or_ci_high,
                or_per_sd=np.exp(term.coefficient * sd),
                sd_ci_low=np.exp((term.coefficient - 1.96 * term.robust_se) * sd),
                sd_ci_high=np.exp((term.coefficient + 1.96 * term.robust_se) * sd),
            )
        )
    pd.DataFrame(sensitivities).to_csv(
        models / "index_overlap_sensitivity.csv", index=False
    )
    # Weighted linear probability model: same sample/controls, different link.
    y, x = dmatrices(formula, s, return_type="dataframe", NA_action="raise")
    a = x.to_numpy()
    yv = y.to_numpy().ravel()
    w = s.weight.to_numpy()
    w = w / w.mean()
    bread = np.linalg.inv(a.T @ (w[:, None] * a))
    beta = bread @ (a.T @ (w * yv))
    residual = yv - a @ beta
    score = a * (w * residual)[:, None]
    cov = len(a) / (len(a) - a.shape[1]) * bread @ (score.T @ score) @ bread
    pos = list(x.columns).index("constraint_index")
    se = np.sqrt(cov[pos, pos])
    pd.DataFrame(
        [
            dict(
                model="Weighted linear probability",
                n=len(s),
                events=int(s.bnpl_late.sum()),
                effect_pp=100 * beta[pos],
                ci_low_pp=100 * (beta[pos] - 1.96 * se),
                ci_high_pp=100 * (beta[pos] + 1.96 * se),
                predictions_outside_0_1=int(((a @ beta < 0) | (a @ beta > 1)).sum()),
            )
        ]
    ).to_csv(models / "linear_probability_sensitivity.csv", index=False)
    # Grouped empirical late rates with a model curve and visible uncertainty.
    by_score = []
    for score, sub in s.groupby("constraint_index"):
        r = weighted_summary(sub.bnpl_late, sub.weight)
        by_score.append(
            dict(
                score=int(score),
                n=len(sub),
                events=int(sub.bnpl_late.sum()),
                percent=100 * r["mean"],
                ci_low=max(0, 100 * r["ci_low"]),
                ci_high=min(100, 100 * r["ci_high"]),
            )
        )
    pd.DataFrame(by_score).to_csv(models / "late_rates_by_score.csv", index=False)
    # Compare standardized predictions under the categorical specification.
    s["constraint_bin"] = pd.cut(
        s.constraint_index, [-1, 0, 3, 6, 11], labels=["0", "1–3", "4–6", "7–11"]
    )
    _, _, catfit = fit_logit(s, "bnpl_late ~ C(constraint_bin) + " + CONTROLS)
    cb, cv, design = catfit
    weights = s.weight.to_numpy()
    weights = weights / weights.sum()
    catrows = []
    for category in s.constraint_bin.cat.categories:
        c = s.copy()
        c["constraint_bin"] = pd.Categorical(
            [category] * len(s), categories=s.constraint_bin.cat.categories
        )
        xx = np.asarray(build_design_matrices([design], c)[0])
        p = expit(xx @ cb)
        g = (weights * p * (1 - p)) @ xx
        se = np.sqrt(g @ cv @ g)
        catrows.append(
            dict(
                category=category,
                probability=weights @ p,
                ci_low=max(0, weights @ p - 1.96 * se),
                ci_high=min(1, weights @ p + 1.96 * se),
                n=int(s.constraint_bin.eq(category).sum()),
                events=int(s.loc[s.constraint_bin.eq(category), "bnpl_late"].sum()),
            )
        )
    pd.DataFrame(catrows).to_csv(models / "categorical_probabilities.csv", index=False)
    plot_extensions(root)


def plot_extensions(root):
    import matplotlib.pyplot as plt

    models = root / ".generated/models"
    figures = root / "files"
    p = pd.read_csv(models / "adjusted_probabilities.csv")
    observed = pd.read_csv(models / "late_rates_by_score.csv")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(
        observed.score,
        observed.percent,
        yerr=[observed.percent - observed.ci_low, observed.ci_high - observed.percent],
        fmt="o",
        color="#a96c9d",
        alpha=0.8,
        label="Observed weighted rate",
    )
    ax.plot(
        p.constraint_index,
        100 * p.probability,
        color="#166b8a",
        marker="s",
        label="Adjusted logit probability",
    )
    ax.fill_between(
        p.constraint_index, 100 * p.ci_low, 100 * p.ci_high, color="#166b8a", alpha=0.15
    )
    ax.set(
        xlabel="Number of financial constraints",
        ylabel="Late BNPL payment (%)",
        title="Extension Figure 1: Repayment and the constraint count",
        xticks=range(12),
        ylim=(0, 100),
    )
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.text(
        0.02,
        0.01,
        "95% independent-respondent intervals; adjusted for age, income and education. Tail cells are small.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figures / "extension_probability.png", dpi=300)
    plt.close(fig)
    inc = (
        pd.read_csv(models / "income_slopes.csv")
        .set_index("income")
        .loc[INCOME_ORDER]
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(inc))
    ax.errorbar(
        inc.odds_ratio,
        y,
        xerr=[inc.odds_ratio - inc.or_ci_low, inc.or_ci_high - inc.odds_ratio],
        fmt="o",
        color="#166b8a",
        capsize=4,
    )
    ax.axvline(1, color="gray", linestyle="--")
    # Use display labels and escape dollar signs so Matplotlib does not treat
    # adjacent labels as math.
    income_labels = inc.income.replace(
        {
            "$25,000-$49,999": "$25,000–$49,999",
            "$50,000-$99,999": "$50,000–$99,999",
        }
    ).str.replace("$", r"\$", regex=False)
    ax.set_yticks(y, income_labels)
    ax.invert_yaxis()
    ax.set(
        xlabel="Odds ratio per additional constraint (95% CI)",
        title="Extension Figure 2: Exploratory income heterogeneity",
    )
    fig.text(
        0.02,
        0.01,
        "Weighted logit with income interactions; independent-respondent sandwich intervals.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(figures / "extension_income.png", dpi=300)
    plt.close(fig)
