# Data construction and estimation

The input is the released 2023 SHED CSV, explicitly named `data/public2023.csv`. The pipeline builds all eleven indicators in `auxiliary/indicators.py`; descriptive charts and models use the same definitions. The source dataset contains imputed answers. Retaining these answers reproduces the released cross-section; it does not mean item nonresponse was absent. Detailed generated diagnostics are recreated under the ignored `.generated/` folder.

## Definitions and skips

See `codebook_mapping.csv` for variable identifiers, rules, and official references. Wording is summarized there; exact questions and response options are available from the official questionnaire and codebook linked in `references.md`. `Yes` and `No` are CSV labels for the codebook's 1 and 0. Unknown or unexpected labels become missing, and a composite zero requires every applicable component to be observed as zero. One observed positive component establishes a composite one even when another component is unknown. The index is missing unless all eleven indicators are known.

The documented skip rules imply zero for credit denial when A0 is No, overdraft fees when BK1 is No, and regular unpaid card balances when C2A is No. EF1 Yes establishes three-month coverage without requiring EF2. EF2 Yes also establishes coverage; both EF1 and EF2 No establish inability. The $400 indicator is the complement of choosing cash or a bank account, or a credit card paid in full at the next statement. Unselected checkboxes are explicit `No, did not do this` responses, which differ from missing values.

School lunches (I41_e) are displayed only if L0_b is Yes. L0_b No therefore permits a logical zero. Government assistance includes I0_d (SSI/TANF/welfare cash), SNAP, WIC, housing assistance, and school lunches, matching the programs in Table 1 of the paper. EITC, unemployment insurance, and Social Security retirement income are excluded. This definition follows the source documentation rather than being chosen to optimize agreement with a chart. E2B concerns current medical debt for the respondent or family. Other reference periods vary: spending and bills refer to the preceding month, most credit and assistance questions to the past year, and emergency coverage to current circumstances.

## Descriptive weights and denominators

Use `weight` for cross-sectional percentages, following codebook p. 1. `weight_pop` is for population totals and is unnecessary here. Panel weights target repeat respondents and are inappropriate for the full 2023 cross-section. Include only finite, positive weights and known group/outcome values. Each indicator table includes its own nonmissing unweighted N and weight sum. Index distributions condition on a complete index and must sum to 100% within group. Missing weights or outcomes are never assigned zero. Tables contain estimates; author benchmarks are stored only as comparisons and tests.

## Original extension

The dependent variable is late BNPL payment among users. Model A uses the index alone. Model B adds age in decades, four income categories (`inc_4cat_50k`, derived from I40), and four education categories (`educ_4cat`, based on ED0). These are verified in the official codebook. Age enters linearly, which is a modeling restriction. Model C substitutes categories 0, 1–3, 4–6, and 7–11 for the linear index. Category sizes and events are exported. Model D explores income-by-index interactions. Model E excludes respondents flagged as imputed on the outcome, indicator sources, or I40/ED0. Every model exports N, events, weight-based effective N, convergence, parameter counts, and the fitted probability range. No automatic model selection is performed.

Weighted binomial GLM estimates solve `sum_i w_i x_i (y_i-p_i)=0`. The statsmodels `freq_weights` option supplies this objective, with weights normalized to mean one within the estimation sample. It is not an assertion that survey weights count independent replications. `var_weights` has a different interpretation and is not used. The reported covariance is computed explicitly as `n/(n-k) H^-1 (sum_i s_i s_i') H^-1`, where `s_i=w_i x_i(y_i-p_i)` and `H=sum_i w_i p_i(1-p_i)x_i x_i'`. Thus each respondent supplies one score and the meat contains squared weights. It is invariant to rescaling all weights. Normal-approximation CIs and p-values are conditional on treating respondents as independent and weights as fixed. They do not model survey strata, clusters, weight estimation, or imputation uncertainty. No design-based inference is claimed.

Adjusted probabilities standardize over observed users' weighted covariate distribution, assigning everyone the indicated index value. Delta-method intervals use the same sandwich covariance and hold the covariate distribution fixed. These are model-based summaries; extreme index/covariate combinations can lack support. Do not interpret them as outcomes of interventions.

The effective sample size is `(sum w)^2 / sum(w^2)`, a weight-dispersion diagnostic, not the actual respondent count or a full survey design effect. Income interaction estimates are exploratory. A joint Wald chi-squared test uses the interaction coefficient vector and its sandwich covariance; subgroup slopes use linear contrasts of the baseline and interaction coefficients. The income reference is $100,000 or more, and the education reference is a bachelor’s degree or more (Patsy’s default alphabetic coding). The categorical-index reference is zero constraints. No causal identification strategy is available: selection into BNPL, omitted variables, reverse causation, and overlapping measurement periods limit interpretation.


## Additional replication and sensitivity analyses

Sixteen benchmarks are now checked, including credit-card ownership and regular-balance prevalence conditional on cardholding. Printed rounded percentages are distinguished from the paper's approximate concluding statements about nine or more constraints. Charts 2 and 4 follow their respective source-chart ordering. All 92 printed chart percentages were visually transcribed from the official PDF, recorded in `published_chart_labels.csv`, and independently compared against generated estimates. Bar heights were not digitized. Indicator gap confidence intervals are independent-respondent linearizations, not reconstructed survey-design intervals.

The new sample-characteristics table uses the same cross-sectional weight for mean age, mean index, and category shares. I40 income concerns the respondent and spouse/partner; it is not assumed to aggregate all household members. Counts remain unweighted.

The weighted mean covariance is `n/(n-1) * sum(w_i^2 (z_i-mean)^2)/(sum w_i)^2`. Difference intervals combine variances of disjoint groups under the working independence approximation. Score-specific empirical intervals are normal approximations clipped at 0 and 100 for display; very small cells remain unreliable and are explicitly reported.

The overlap sensitivity removes overdraft fees, unpaid bills, and regular card balances from the predictor, leaving eight items. The original eleven-item index is retained for replication and primary models. Both indices are compared per weighted standard deviation, with odds ratios `exp(beta*SD)` and intervals that condition on the empirical SD. These scaled comparisons do not make the constructs equivalent.

The weighted linear probability check uses the identical primary sample and controls. It solves weighted least squares and uses a respondent HC1 sandwich. It reports out-of-range fitted probabilities instead of concealing them. A separate test validates coefficients and standard errors against statsmodels WLS HC1.

The probability contrast compares index two versus six, standardized over the observed weighted covariate distribution. For each score, the gradient is the weighted average of `p_i(1-p_i)x_i`. The contrast gradient is the difference of these gradients; its covariance is evaluated jointly. A numerical derivative validates this calculation. These intervals condition on the covariate distribution and do not establish causality.

Native notebook prose is built explicitly from the report via `python -m auxiliary.build_notebook`. It is not stored as generated Markdown output. The analysis pipeline does not overwrite the notebook; rebuild it after changing analysis definitions or input data.


## Nested curvature diagnostic

A quadratic-index logit adds `I(constraint_index ** 2)` to the primary formula, holding the sample and controls fixed. A one-parameter Wald statistic tests a zero quadratic coefficient using the same respondent-sandwich covariance. This tests a specific nested departure, not every possible nonlinearity. The primary specification is retained; the diagnostic is not a p-value-based model-selection procedure. Standardized two-versus-six contrasts are recalculated from each design matrix, so the squared term changes along with the count. Full coefficients, diagnostics, curves, and contrasts are recreated under `.generated/models/`.

The curvature coefficient and its standard error are independently checked against statsmodels binomial GLM with analytic weights and HC0 covariance, applying the same n/(n-k) correction. This is a computational cross-check, not a claim that either weighting interface supplies complex-survey inference.
