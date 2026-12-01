"""Create the concise report that follows the supplied course template."""

from pathlib import Path

import pandas as pd


PAPER = "https://www.kansascityfed.org/research/economic-review/financial-constraints-among-buy-now-pay-later-users/"
SHED = "https://www.federalreserve.gov/consumerscommunities/shed_data.htm"
CODEBOOK = (
    "https://www.federalreserve.gov/consumerscommunities/files/SHED_2023codebook.pdf"
)
QUESTIONNAIRE = "https://www.federalreserve.gov/publications/2024-supplemental-appendixes-report-economic-well-being-us-households-2023-appendix-a.htm"
CFPB = "https://www.consumerfinance.gov/data-research/research-reports/consumer-use-of-buy-now-pay-later-insights-from-the-cfpb-making-ends-meet-survey/"
NYFED = "https://libertystreeteconomics.newyorkfed.org/2024/02/how-and-why-do-consumers-use-buy-now-pay-later/"
FEDS = "https://www.federalreserve.gov/econres/notes/feds-notes/the-only-way-i-could-afford-it-who-uses-bnpl-and-why-20241220.html"
DIMAGGIO = "https://www.nber.org/papers/w30508"
DEHAAN = "https://doi.org/10.1287/mnsc.2022.03266"
CFPB_MARKET = "https://www.consumerfinance.gov/data-research/research-reports/the-buy-now-pay-later-market/"
CFPB_DEBT = "https://files.consumerfinance.gov/f/documents/cfpb_BNPL_Report_2025_01.pdf"
PHILLY = "https://www.philadelphiafed.org/consumer-finance/4-in-6-payment-products"
BIS = "https://www.bis.org/publications/qr-202312/buy-now-pay-later-cross-country-analysis"
NYFED_DEMAND = "https://www.newyorkfed.org/research/staff_reports/sr1167"
FED_CONTEXT = "https://www.federalreserve.gov/publications/2026-august-consumer-community-context.htm"


def markdown_table(frame, decimals=2):
    """Render a small dataframe without requiring the tabulate package."""

    def show(value):
        if isinstance(value, float):
            return f"{value:,.{decimals}f}"
        return str(value).replace("|", "/").replace("\n", " ").replace("$", r"\$")

    frame = frame.copy().map(show)
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in frame.to_numpy()]
    return "\n".join([header, rule, *rows])


def build_template_report(root):
    """Return a simple report in the same order as the course example."""

    root = Path(root)
    tables = root / ".generated/tables"
    models = root / ".generated/models"

    sample = pd.read_csv(tables / "sample_characteristics.csv")
    headline = pd.read_csv(tables / "headline.csv")
    comparison = pd.read_csv(tables / "replication_comparison.csv")
    labels = pd.read_csv(tables / "chart_label_comparison.csv")
    regression = pd.read_csv(models / "regression.csv")
    diagnostics = pd.read_csv(models / "model_diagnostics.csv")
    contrast = pd.read_csv(models / "adjusted_contrast.csv").iloc[0]
    overlap = pd.read_csv(models / "index_overlap_sensitivity.csv")
    functional = pd.read_csv(models / "functional_form_contrasts.csv")
    curvature = pd.read_csv(models / "curvature_test.csv").iloc[0]
    lpm = pd.read_csv(models / "linear_probability_sensitivity.csv").iloc[0]
    interaction = pd.read_csv(models / "income_interaction_test.csv").iloc[0]
    income = pd.read_csv(models / "income_descriptives.csv")
    chart1 = pd.read_csv(tables / "chart1.csv")
    chart3 = pd.read_csv(tables / "chart3.csv")
    differences = pd.read_csv(tables / "indicator_differences.csv")

    sample_show = sample.rename(
        columns={
            "group": "Group",
            "n": "N",
            "mean_age": "Mean age",
            "mean_constraints": "Mean constraints",
            "income_below_50k_percent": "Income below $50k (%)",
        }
    )[["Group", "N", "Mean age", "Mean constraints", "Income below $50k (%)"]]

    main = regression.loc[
        regression.model.eq("B_adjusted") & regression.term.eq("constraint_index")
    ].iloc[0]
    baseline = regression.loc[
        regression.model.eq("A_baseline") & regression.term.eq("constraint_index")
    ].iloc[0]
    no_flag = regression.loc[
        regression.model.eq("E_nonimputed_sensitivity")
        & regression.term.eq("constraint_index")
    ].iloc[0]
    diag = diagnostics.set_index("model").loc["B_adjusted"]

    checks = comparison.iloc[:6][
        ["measure", "group", "published_percent", "reproduced_percent"]
    ].rename(
        columns={
            "measure": "Measure",
            "group": "Group",
            "published_percent": "Paper (%)",
            "reproduced_percent": "This project (%)",
        }
    )

    robust = pd.DataFrame(
        [
            [
                "Index only",
                baseline.odds_ratio,
                baseline.or_ci_low,
                baseline.or_ci_high,
            ],
            ["Adjusted main model", main.odds_ratio, main.or_ci_low, main.or_ci_high],
            [
                "No flagged input values",
                no_flag.odds_ratio,
                no_flag.or_ci_low,
                no_flag.or_ci_high,
            ],
            [
                "Eight-item index",
                overlap.iloc[1].odds_ratio,
                overlap.iloc[1].ci_low,
                overlap.iloc[1].ci_high,
            ],
        ],
        columns=["Model", "Odds ratio", "95% lower", "95% upper"],
    )

    primary = regression.loc[
        regression.model.eq("B_adjusted") & ~regression.term.eq("Intercept")
    ].copy()
    term_labels = {
        "constraint_index": "Constraint index (one item)",
        "age_decades": "Age (10 years)",
        "C(inc_4cat_50k)[T.Less than $25,000]": "Income below $25,000",
        "C(inc_4cat_50k)[T.$25,000-$49,999]": "Income $25,000–$49,999",
        "C(inc_4cat_50k)[T.$50,000-$99,999]": "Income $50,000–$99,999",
        "C(educ_4cat)[T.Less than a high school degree]": "Less than high school",
        "C(educ_4cat)[T.High school degree or GED]": "High school or GED",
        "C(educ_4cat)[T.Some college/technical or associates degree]": "Some college or associate degree",
    }
    primary["Variable"] = primary.term.map(term_labels)
    term_order = [
        "constraint_index",
        "age_decades",
        "C(inc_4cat_50k)[T.Less than $25,000]",
        "C(inc_4cat_50k)[T.$25,000-$49,999]",
        "C(inc_4cat_50k)[T.$50,000-$99,999]",
        "C(educ_4cat)[T.Less than a high school degree]",
        "C(educ_4cat)[T.High school degree or GED]",
        "C(educ_4cat)[T.Some college/technical or associates degree]",
    ]
    primary["term"] = pd.Categorical(primary.term, categories=term_order, ordered=True)
    primary = primary.sort_values("term")
    primary["95% CI"] = primary.apply(
        lambda row: f"{row.or_ci_low:.3f}–{row.or_ci_high:.3f}", axis=1
    )
    primary_show = primary.rename(
        columns={"odds_ratio": "Odds ratio", "p_value": "p-value"}
    )[["Variable", "Odds ratio", "95% CI", "p-value"]]
    primary_show["p-value"] = primary_show["p-value"].map(
        lambda value: "<0.001" if value < 0.001 else f"{value:.3f}"
    )

    income_order = [
        "Less than $25,000",
        "$25,000-$49,999",
        "$50,000-$99,999",
        "$100,000 or more",
    ]
    income_show = (
        income.set_index("income")
        .loc[income_order]
        .reset_index()
        .rename(
            columns={
                "income": "Income",
                "n": "N",
                "events": "Late payments",
                "percent": "Weighted late-payment rate (%)",
            }
        )[["Income", "N", "Late payments", "Weighted late-payment rate (%)"]]
    )
    income_show["Income"] = income_show["Income"].replace(
        {
            "$25,000-$49,999": "$25,000–$49,999",
            "$50,000-$99,999": "$50,000–$99,999",
        }
    )

    use_rate = headline.loc[headline.measure.eq("BNPL use"), "percent"].iloc[0]
    late_rate = headline.loc[
        headline.measure.eq("Late payment among BNPL users"), "percent"
    ].iloc[0]
    max_gap = labels.difference_pp.abs().max()
    quadratic = functional.loc[functional.specification.eq("Quadratic count")].iloc[0]

    def distribution_share(frame, group, lower):
        rows = frame.loc[(frame.group.eq(group)) & (frame.item.ge(lower))]
        return rows.percent.sum()

    users_four_plus = distribution_share(chart1, "BNPL users", 4)
    nonusers_four_plus = distribution_share(chart1, "Nonusers", 4)
    late_six_plus = distribution_share(chart3, "Late payment", 6)
    ontime_six_plus = distribution_share(chart3, "No late payment", 6)
    late_nine_plus = distribution_share(chart3, "Late payment", 9)
    ontime_nine_plus = distribution_share(chart3, "No late payment", 9)

    late_differences = differences.loc[
        differences.comparison.eq("Late-payment comparison")
    ].set_index("indicator")
    unpaid_gap = late_differences.loc["unpaid_bills"]
    credit_gap = late_differences.loc["credit_card_balance"]

    return rf"""# Replication of Hayashi and Routh (2025): Financial Constraints Among Buy Now, Pay Later Users

**Project by Sumedha Komawar — ECON 481**

**Abstract.** This project replicates Hayashi and Routh's (2025) analysis of financial constraints among Buy Now, Pay Later users and extends it by estimating the relationship between accumulated constraints and late payment. Using 11,400 respondents from the public 2023 Survey of Household Economics and Decisionmaking, I reproduce all four published charts and check 92 printed percentages. BNPL users average 3.68 constraints compared with 1.77 among nonusers; among users, the average is 5.63 for late payers and 3.24 for other users. A survey-weighted logistic model finds that one additional constraint is associated with {100 * (main.odds_ratio - 1):.1f}% higher odds of late payment after adjusting for age, income, and education. Standardized predictions rise from {100 * contrast.low_probability:.1f}% at two constraints to {100 * contrast.high_probability:.1f}% at six. The relationship survives alternative index definitions, functional forms, and exclusions. Because the data are cross-sectional and lack detailed BNPL balances and payment schedules, the estimates describe repayment vulnerability rather than a causal effect of BNPL.

**Replication and individual contribution.** Sections 1–6 explain the literature, methods, and replication. Section 7 is my extension. It studies whether the number of financial constraints is related to late BNPL payment after accounting for age, income, and education. This is an association, not a causal effect.

## 1. Introduction

Buy Now, Pay Later (BNPL) lets a consumer split a purchase into several payments. This can help when money is tight today but income will arrive later. It can also create problems when several payments overlap or income falls.

[Hayashi and Routh (2025)]({PAPER}) ask whether BNPL users face more financial constraints than people who do not use BNPL. They also compare BNPL users who made a late payment with users who did not. Their study uses eleven measures, such as trouble covering a $400 expense, unpaid bills, medical debt, and credit denial.

This project asks three questions:

1. Can the paper's four main charts be reproduced with the public SHED data?
2. Are BNPL users more financially constrained than nonusers?
3. Among BNPL users, is a higher number of constraints related to late payment after adjusting for age, income, and education?

The first two questions are replications. The third question is my extension. Financial vulnerability is not just slightly more common among BNPL users; the entire distribution is shifted toward a larger number of constraints. The shift is even stronger among users who report a late payment. In the adjusted model, each additional constraint is linked to higher odds of late payment. Because the data are cross-sectional, the analysis cannot show whether BNPL creates hardship, hardship leads people to BNPL, or both occur together.

## 2. Literature Review and Research Contribution

Past research makes two main points. First, BNPL can help people manage the timing of payments when cash is limited. Second, BNPL users often have more financial problems than nonusers even before using BNPL. It is therefore difficult to tell whether BNPL causes financial problems or whether people who already face such problems are more likely to use it.

### 2.1 Market Growth and Product Design

BNPL is usually a small, interest-free loan. A customer makes one payment at the time of purchase and three payments later. The [CFPB's market study]({CFPB_MARKET}) shows rapid growth in the United States. Across six large companies, BNPL lending rose from 19.8 million loans worth $2.7 billion in 2019 to 335.8 million loans worth $45.2 billion in 2023, measured in inflation-adjusted dollars. Customers may choose BNPL because approval is quick, the payment schedule is simple, and there is often no interest when payments are made on time.

BNPL also differs from a credit card. Each loan may be small and short, but one person can have several BNPL loans from different companies at the same time. The [BIS cross-country study]({BIS}) explains that BNPL loans have typically not been reported to credit bureaus. Several small loans may therefore create a large total payment that other lenders cannot see. Information about the number and timing of loans would improve this analysis, but the public 2023 SHED does not include it.

### 2.2 Who Uses BNPL?

Several studies show that BNPL users differ from nonusers. The [CFPB Making Ends Meet study]({CFPB}) combines survey answers with credit records. It finds that BNPL borrowers are more likely to have high debt, carry credit-card balances, miss payments, and use payday loans, pawn loans, or overdraft services. Many of these differences existed before they used BNPL. This suggests that existing financial problems may lead people to use BNPL. The product may not be the only cause of those problems.

Using the SHED, [Larrimore and coauthors]({FEDS}) find that younger adults and people with fewer financial resources use BNPL more often. A [Philadelphia Fed survey]({PHILLY}) shows that people choose BNPL for both convenience and financial need. A newer [New York Fed study]({NYFED_DEMAND}) finds that the average consumer does not want to pay extra for BNPL. However, demand is higher among younger and lower-income consumers and people with weaker credit. These differences mean that a simple comparison of users and nonusers cannot show the effect of BNPL itself.

### 2.3 What Does BNPL Access Change?

Studies of BNPL's effects reach different conclusions because they examine different people and outcomes. [Di Maggio, Williams, and Katz]({DIMAGGIO}) study what happens when consumers gain access to BNPL. They find that access increases total spending, especially retail spending. This suggests that BNPL can change what people buy, rather than simply changing when they pay for a purchase.

[deHaan, Kim, Lourie, and Zhu]({DEHAAN}) use bank data from millions of U.S. consumers. Compared with nonusers, new BNPL users have larger increases in overdraft charges and credit-card interest and fees. This suggests that some consumers may borrow too much. It does not mean that BNPL harms every user. CFPB evidence shows that many users do not show clear financial distress and may save money by choosing a zero-interest product instead of a high-interest credit card.

### 2.4 Gap Addressed by This Project

Hayashi and Routh measure eleven kinds of financial difficulty in one national survey. Their charts show that BNPL users face more financial constraints than nonusers. They also show that users who pay late face more constraints than users who do not pay late. This project first checks whether the public data reproduce those main results.

The extension goes beyond the charts. It estimates how late-payment probability changes as the number of constraints rises, while accounting for age, income, and education. It also checks the result after removing repayment-related measures, changing the model, excluding uncertain responses, and allowing the relationship to differ by income. These tests cannot prove cause and effect, but they show whether the main relationship remains under different choices.

## 3. Theoretical Background

BNPL changes when a purchase must be paid for. Suppose a purchase costs $P$ and is split into four payments. The first payment is $P/4$. Each later payment must be covered by money available at that time.

Let available money in period $t$ be

$$R_t = A_t + Y_t - C_t - D_t,$$

where $A_t$ is liquid savings, $Y_t$ is income, $C_t$ is necessary spending, and $D_t$ is other debt payments. A payment is hard to make when $R_t < P/4$ and the consumer cannot borrow or reduce spending.

This simple framework explains why annual income is not enough to measure financial health. A person can have a reasonable income but little cash when a payment is due. Savings, access to credit, bills, and debt also matter. The paper therefore counts eleven different constraints instead of using income alone.

The framework gives three expected patterns:

1. BNPL users will have more constraints than nonusers.
2. Late payers will have more constraints than other BNPL users.
3. The link between constraints and late payment will remain after basic adjustment.

These are expectations, not proof of cause and effect.

## 4. Identification

This project does not have a natural experiment, a policy cutoff, or random assignment. People choose whether to use BNPL. That choice may depend on income, access to credit, spending needs, or financial stress. The same factors may also affect late payment.

For that reason, the charts are descriptive. The regression in Section 7 compares similar respondents on a few observed traits, but it cannot control for everything. For example, the public data do not show the number of BNPL loans or the total amount owed. A person with more loans has more chances to make a late payment.

The direction of cause is also unclear. Financial hardship may lead people to use BNPL, while BNPL payments may add pressure to a tight budget. Both may be caused by the same income shock. The results should therefore be read as associations.

This differs from the regression-discontinuity design in the course example. That method needs a treatment cutoff. There is no similar cutoff in these BNPL data, so copying that estimator would not be appropriate.

## 5. Empirical Strategy

The replication uses the survey weight supplied in the 2023 SHED. For each group, a weighted percentage is

$$\widehat p = \frac{{\sum_i w_i Z_i}}{{\sum_i w_i}},$$

where $Z_i$ is an outcome and $w_i$ is the survey weight. Unweighted sample sizes are reported next to weighted results.

The constraint index is the sum of eleven yes/no measures:

$$K_i = \sum_{{j=1}}^{{11}} Z_{{ij}}.$$

The index ranges from 0 to 11. A larger value means that the respondent reports more kinds of financial difficulty. The same coding is used in every chart and model.

For the extension, the sample contains BNPL users with an observed late-payment answer. The main model is a weighted logistic regression:

$$\Pr(Late_i=1)=\operatorname{{logit}}^{{-1}}(\beta_0+\beta_1K_i+\gamma X_i).$$

$X_i$ includes age, income group, and education group. Results are shown as odds ratios with 95% confidence intervals. The standard errors treat respondents as independent and do not reproduce every part of the survey design. This is a limitation.

## 6. Replication of Hayashi and Routh (2025)

### 6.1 Data and Descriptive Statistics

The analysis uses the [2023 SHED public-use data]({SHED}), the official [questionnaire]({QUESTIONNAIRE}), and the official [codebook]({CODEBOOK}). `BNPL1` records BNPL use in the past year. `BNPL3` records whether a BNPL user made a late payment. Nonusers were not asked `BNPL3`, so they are excluded from the late-payment comparison.

The file contains 11,400 adults. There are 1,455 BNPL users, including 244 people who reported a late payment. The weighted BNPL-use rate is {use_rate:.2f}%. Among users, the weighted late-payment rate is {late_rate:.2f}%.

**Table 1. Sample description**

{markdown_table(sample_show)}

BNPL users have an average of 3.68 constraints, compared with 1.77 among nonusers. Within the user group, late payers have an average of 5.63 constraints, compared with 3.24 among users without a late payment. These are large descriptive differences, but the groups also differ in age and income.

The eleven indicators were checked against the questionnaire and codebook. The government-assistance measure includes SSI, TANF, and cash welfare, as required by the paper's definition. The exact source questions and missing-value rules are documented in `files/docs/codebook_mapping.csv`.

### 6.2 Results

#### 6.2.1 BNPL users and nonusers

![Chart 1](../chart1.png)

Chart 1 shows the number of constraints. About 12.39% of BNPL users report no constraints, compared with 39.55% of nonusers. The full distribution for users is shifted toward higher values.

The difference is clearer on the right side of the distribution. About {users_four_plus:.1f}% of BNPL users have at least four constraints, compared with {nonusers_four_plus:.1f}% of nonusers. The weighted mean is 3.68 constraints for users and 1.77 for nonusers. This means the result is not produced only by a small group of unusually distressed users: financial constraints are more common across much of the BNPL-user distribution.

Two economic explanations are consistent with this pattern. Consumers may turn to BNPL because limited savings or access to traditional credit makes installment payments useful. Alternatively, managing several installment obligations may add pressure to an already tight budget. The chart establishes a strong difference between groups, but it cannot tell us which explanation is more important.

![Chart 2](../chart2.png)

Chart 2 shows that the gap is broad rather than limited to one definition of hardship. About half of BNPL users cannot cover three months of expenses, 45.43% cannot cover a $400 expense with cash or its equivalent, and 44.08% report skipping needed medical care. The corresponding rates among nonusers are 27.85%, 25.58%, and 24.15%.

The largest difference is credit denial or receiving less credit than requested: 31.46% of users versus 8.36% of nonusers, a gap of 23.10 percentage points. This is especially relevant because BNPL is easier to access than many traditional credit products. Large gaps also appear for emergency savings, overdraft fees, carried credit-card balances, and skipped medical care. Together, the items point to both limited access to conventional credit and limited ability to absorb an unexpected expense.

These measures overlap. For example, a person without emergency savings may also miss bills or use alternative credit. Chart 2 should therefore be read as a profile of related financial pressures, not as eleven independent causes of BNPL use.

#### 6.2.2 BNPL users with and without a late payment

![Chart 3](../chart3.png)

Chart 3 compares BNPL users. Only 4.03% of late payers report no constraints, compared with 14.27% of users without a late payment. Late payers are much more common at the high end of the index.

The difference changes the shape of the distribution. The average rises from 3.24 constraints among users without a late payment to 5.63 among late payers. About {late_six_plus:.1f}% of late payers have six or more constraints, compared with {ontime_six_plus:.1f}% of users who paid on time. At the most severe end, {late_nine_plus:.1f}% of late payers have nine or more constraints, versus only {ontime_nine_plus:.1f}% of other users.

The pattern suggests accumulation: late payment is most common when several forms of financial pressure occur together. The bars at scores 9–11 should not be treated as precise population estimates because those cells contain relatively few respondents. The broad movement toward higher scores is more informative than any one extreme bar.

![Chart 4](../chart4.png)

Chart 4 identifies which constraints account for the separation. The largest gap is not paying bills in full: {unpaid_gap.first_percent:.2f}% of late payers versus {unpaid_gap.second_percent:.2f}% of users without a late payment, a difference of {unpaid_gap.difference_pp:.2f} percentage points. Credit denial and inability to cover three months of expenses each differ by about 28 percentage points. These are direct signs that late payers have less room to handle scheduled payments or an unexpected loss of income.

One item is an important exception. Regularly carrying a credit-card balance is {credit_gap.first_percent:.2f}% among late payers and {credit_gap.second_percent:.2f}% among users without a late payment. The estimated difference is {credit_gap.difference_pp:.2f} percentage points, and its 95% interval ({credit_gap.ci_low_pp:.2f} to {credit_gap.ci_high_pp:.2f}) includes zero. The late-payment difference is therefore not universal across all forms of borrowing. It is strongest for missed bills, weak emergency resources, denied credit, and alternative credit use.

This exception changes the interpretation of the index. The evidence does not say that late payers use every type of credit more often. Instead, they are more likely to show measures of immediate cash-flow stress and difficulty meeting obligations.

#### 6.2.3 Comparison with the paper

**Table 2. Selected published and reproduced results**

{markdown_table(checks)}

The project checked all 92 rounded percentages printed in the paper's four charts. Every reproduced estimate is within 0.5 percentage points of the printed value; the largest absolute difference is {max_gap:.3f} percentage points. The complete comparison is recreated when the analysis runs.

Small differences are expected because the paper prints whole-number percentages. The close match supports the replication. It does not replace the codebook audit, which is why the indicator rules are documented separately.

## 7. Extension: Late Payment Analysis

The paper's charts show that late payers have more constraints. My extension asks whether this pattern remains after accounting for age, income, and education.

### 7.1 Main Result

The adjusted model uses {int(diag.n):,} BNPL users and {int(diag.events):,} late-payment events. The odds ratio for one additional constraint is **{main.odds_ratio:.3f}** with a 95% confidence interval of **{main.or_ci_low:.3f} to {main.or_ci_high:.3f}**.

**Table 3. Adjusted weighted logistic regression**

{markdown_table(primary_show, 3)}

*Notes:* The outcome equals one when a BNPL user reports a late payment. The omitted income group is $100,000 or more, and the omitted education group is a bachelor's degree or more. The model uses the SHED cross-sectional weight and respondent-level robust standard errors. The intercept is omitted from the table.

In simple terms, a one-point increase in the index is associated with about **{100 * (main.odds_ratio - 1):.1f}% higher odds** of late payment, holding age, income, and education fixed. This is a change in odds, not a percentage-point change in probability.

![Adjusted probability](../extension_probability.png)

For a clearer probability comparison, the adjusted late-payment probability is {100 * contrast.low_probability:.1f}% at two constraints and {100 * contrast.high_probability:.1f}% at six constraints. The difference is {contrast.difference_pp:.2f} percentage points, with a 95% interval from {contrast.ci_low_pp:.2f} to {contrast.ci_high_pp:.2f} points.

The probability comparison is easier to interpret than the odds ratio. For otherwise similar users in the model, moving from two to six observed constraints is associated with an adjusted late-payment probability that is almost three times as large. The interval excludes zero by a wide margin, so sampling uncertainty alone is unlikely to explain the estimated difference under the model's assumptions.

Adjustment does not create a causal design. Income is measured in broad categories, age enters linearly, and the data do not measure the number, size, or timing of a respondent's BNPL loans. The coefficient may still capture unobserved financial stress.

### 7.2 Robustness Checks

**Table 4. Main robustness checks**

{markdown_table(robust, 3)}

The result is similar when the model has no controls and when respondents with flagged input values are removed. It also remains when overdraft fees, unpaid bills, and credit-card balances are removed from the index. The full index gives an odds ratio of {overlap.iloc[0].odds_ratio:.3f} per item, while the shorter index gives {overlap.iloc[1].odds_ratio:.3f}. This matters because the three removed items are especially close to repayment behavior. The main association is therefore not mechanically created by putting missed-payment-like outcomes in the predictor.

The quadratic model gives a two-to-six contrast of {quadratic.difference_pp:.2f} percentage points, close to the main estimate of {contrast.difference_pp:.2f}. The quadratic term is not statistically significant ($p={curvature.p_value:.3f}$).

![Functional-form check](../extension_curvature.png)

A weighted linear probability model gives {lpm.effect_pp:.2f} percentage points per added constraint. However, it predicts {int(lpm.predictions_outside_0_1)} values outside the possible 0-to-1 range, so the logistic model is the better main model. Across these checks, the size and direction of the relationship remain similar; the conclusion does not depend on one convenient specification.

### 7.3 Income Differences

**Table 5. Late payment by income among BNPL users**

{markdown_table(income_show)}

Late payment is strongly patterned by income. The weighted rate is 30.57% among users with income below $25,000, compared with 9.26% among users with income of $100,000 or more. The middle groups fall between these values. Income therefore identifies an important difference in the overall level of repayment risk.

The income interaction asks a different question: whether one additional constraint has a different relationship with late payment in different income groups. The estimated odds ratios range from 1.32 to 1.48, and the joint interaction test has $p={interaction.p_value:.3f}$. The data do not provide evidence that the slope differs across income groups. Financial constraints are associated with late payment at every income level, even though low-income users begin from a higher average risk.

![Income results](../extension_income.png)

### 7.4 What the Extension Adds

The replicated charts establish two descriptive facts: BNPL users have more constraints than nonusers, and late payers have more constraints than other users. The extension translates the second fact into a conditional relationship. After adjusting for age, income, and education, the difference between two and six constraints is {contrast.difference_pp:.2f} percentage points in predicted late-payment probability.

The robustness checks narrow the interpretation. Removing repayment-related items shows that the association is not merely a restatement of missed bills or overdrafts. The functional-form check shows that it is not driven by forcing a straight-line relationship through the count. The income analysis shows that low-income users have higher late-payment rates, but the constraint gradient is not statistically different across income groups.

The evidence is consistent with the financial-constraint index acting as a summary of repayment vulnerability. It is useful for identifying which users are more likely to report late payment, but it should not be interpreted as a policy lever. Reducing the index by one item would not necessarily cause the probability of late payment to fall by the model's estimated amount.

## 8. Discussion and Policy Relevance

The findings fit the selection patterns in the earlier literature. The constraint gap between users and nonusers appears before this project estimates any repayment model, and the CFPB evidence shows that many differences in traditional credit outcomes predate BNPL use. It would therefore be a mistake to read Chart 1 as proof that BNPL caused the additional constraints.

At the same time, the within-user results matter. Late payers are not simply a random subset of BNPL users. They have substantially weaker emergency resources and are more likely to report unpaid bills, credit denial, alternative-credit use, and overdraft fees. These patterns are consistent with the concern raised by deHaan and coauthors that a short, apparently inexpensive loan can interact with other obligations and produce costs elsewhere in a household's finances.

The credit-card-balance exception is useful. Late payers are not more likely to report every form of borrowing, and their rate of regularly carrying a card balance is statistically indistinguishable from that of other BNPL users. The strongest differences involve immediate payment capacity rather than credit use by itself. This suggests that liquidity and payment timing may be more informative than a simple indicator for whether a person borrows.

For lenders, the result suggests a visibility problem. If several providers assess each small loan separately, none may observe the consumer's full schedule of short-term payments. Better information about simultaneous obligations could improve affordability assessments. For consumers, a list of future payment dates and the combined amount due across providers may be more useful than viewing each purchase separately.

For policymakers, the findings support attention to clear disclosures, payment reminders, overdraft risk, dispute procedures, and the visibility of concurrent loans. They do not establish the optimal regulation or show that restricting BNPL would improve consumer welfare. Some users value BNPL precisely because it offers interest-free credit when a credit card would be expensive. Policy evaluation therefore has to consider both access benefits and repayment risks.

The newer [Federal Reserve consumer analysis]({FED_CONTEXT}) reaches a similar balanced conclusion using later SHED data: many consumers use BNPL for convenience, while users with the least savings are especially likely to encounter repayment problems such as overdraft or non-sufficient funds fees. That later evidence is not used in this project's estimates, but it shows that the question remains relevant beyond the 2023 sample.

## 9. Conclusion

The replication is successful. BNPL users report more financial constraints than nonusers, and BNPL users who made a late payment report the most constraints. The four charts closely match the published paper.

The extension quantifies the within-user relationship. Each additional constraint is associated with higher odds of late payment, and the adjusted probability rises from 9.1% at two constraints to 26.5% at six. The result remains under several reasonable checks, including a shorter index, removal of flagged values, and a different functional form.

The project does not show that BNPL causes hardship. It also does not show that removing one constraint would reduce late payment by a known amount. The survey measures many items over similar periods, and important factors such as the number and size of BNPL loans are not available in the public file.

The results suggest that the economic issue is broader than access to a convenient payment product. BNPL use is concentrated among respondents with multiple, overlapping signs of weak liquidity and limited credit access. Among users, late payment is particularly connected to missed bills, limited emergency resources, and denied credit; it is not meaningfully higher for every type of borrowing, as the credit-card-balance exception shows.

The main contribution is therefore careful measurement: a reproducible public-data replication, a documented eleven-item index, and a clear estimate of the within-user association. A stronger causal study would need data that measure financial conditions before BNPL use, the amount and timing of BNPL obligations, or a credible source of outside variation in access to BNPL.

## 10. References

- Aidala, F., Mangrum, D., and van der Klaauw, W. (2024). [How and Why Do Consumers Use Buy Now, Pay Later?]({NYFED}) Federal Reserve Bank of New York.
- Aidala, F., Koşar, G., Mangrum, D., and van der Klaauw, W. (2025, revised 2026). [Understanding Consumer Demand for Buy Now, Pay Later.]({NYFED_DEMAND}) Federal Reserve Bank of New York Staff Report 1167.
- Akana, T., and Zeballos Doubinko, V. (2025). [4-in-6 Payment Products: Buy Now, Pay Later Data from the LIFE Survey.]({PHILLY}) Federal Reserve Bank of Philadelphia.
- Aldasoro, I., Gambacorta, L., Korinek, A., Shreeti, V., and Stein, M. (2023). [Buy Now, Pay Later: A Cross-Country Analysis.]({BIS}) *BIS Quarterly Review*.
- Consumer Financial Protection Bureau. (2025). [The Buy Now, Pay Later Market.]({CFPB_MARKET}) Office of Markets.
- Consumer Financial Protection Bureau. (2025). [Consumer Use of Buy Now, Pay Later and Other Unsecured Debt.]({CFPB_DEBT}) Office of Research.
- deHaan, E., Kim, J., Lourie, B., and Zhu, C. (2024). [Buy Now, Pay (Pain?) Later.]({DEHAAN}) *Management Science*.
- Di Maggio, M., Williams, E., and Katz, J. (2022). [Buy Now, Pay Later Credit: User Characteristics and Effects on Spending Patterns.]({DIMAGGIO}) NBER Working Paper 30508.
- Federal Reserve Board. (2024). [2023 SHED public-use data]({SHED}), [questionnaire]({QUESTIONNAIRE}), and [codebook]({CODEBOOK}).
- Federal Reserve Board. (2026). [Consumer & Community Context: Buy Now, Pay Later.]({FED_CONTEXT})
- Hayashi, F., and Routh, A. (2025). [Financial Constraints Among Buy Now, Pay Later Users.]({PAPER}) *Economic Review*, Federal Reserve Bank of Kansas City.
- Larrimore, J., Lloro, A., Merchant, S., and Tranfaglia, A. (2024). [The Only Way I Could Afford It: Who Uses BNPL and Why?]({FEDS}) Federal Reserve Board.
- Shupe, C., Li, G., and Fulford, S. (2023). [Consumer Use of Buy Now, Pay Later.]({CFPB}) Consumer Financial Protection Bureau.
"""
