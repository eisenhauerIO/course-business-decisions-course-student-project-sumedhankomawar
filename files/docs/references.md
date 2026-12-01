# References and source provenance

- Hayashi, Fumiko, and Aditi Routh. 2025. *Financial Constraints Among Buy Now, Pay Later Users*. Federal Reserve Bank of Kansas City, Economic Review 110(4). DOI: [10.18651/ER/v110n4HayashiRouth](https://doi.org/10.18651/ER/v110n4HayashiRouth). [Article](https://www.kansascityfed.org/research/economic-review/financial-constraints-among-buy-now-pay-later-users/). [PDF](https://www.kansascityfed.org/documents/10891/EconomicReviewV110N4HayashiRouth.pdf). Table 1 and Charts 1–4 are the replication targets. Author analysis code was not supplied.
- Board of Governors of the Federal Reserve System. 2024. *Survey of Household Economics and Decisionmaking*, 2023 public-use dataset. [Dataset DOI](https://doi.org/10.17016/datasets.002); [download page](https://www.federalreserve.gov/consumerscommunities/shed_data.htm). Raw microdata remain local and ignored by Git.
- Board of Governors of the Federal Reserve System. *Codebook for the 2023 SHED*. [PDF](https://www.federalreserve.gov/consumerscommunities/files/SHED_2023codebook.pdf). Includes cross-sectional/panel weight guidance and variable response labels.
- Board of Governors of the Federal Reserve System. 2024. *Supplemental Appendixes to the Report on the Economic Well-Being of U.S. Households in 2023*, Appendix A. [Questionnaire](https://www.federalreserve.gov/publications/2024-supplemental-appendixes-report-economic-well-being-us-households-2023-appendix-a.htm). Source for question eligibility and display conditions.
- Board of Governors of the Federal Reserve System. 2024. *Economic Well-Being of U.S. Households in 2023*. [Report](https://www.federalreserve.gov/publications/files/2023-report-economic-well-being-us-households-202405.pdf). Source for survey context and item nonresponse/imputation methods. [SHED FAQs](https://www.federalreserve.gov/consumerscommunities/shed-faqs.htm) explain `_iflag` usage.
- statsmodels. *Weighted Generalized Linear Models*. [Documentation](https://www.statsmodels.org/stable/examples/notebooks/generated/glm_weights.html). Explains frequency versus variance weights; see methods for the separate respondent-level covariance used here.

The official codebook, questionnaire, and paper links above provide the source material used for the variable audit.

Annica Gehlen's 2019 Lindo et al. replication informed the notebook organization and the clear labeling of extensions. Its academic-probation results and regression-discontinuity design are unrelated to the BNPL analysis and are not empirical inputs.


## Related research

- Shupe, Cortnie, Greta Li, and Scott Fulford. 2023. *Consumer Use of Buy Now, Pay Later: Insights from the CFPB Making Ends Meet Survey*. CFPB Office of Research Publication 2023-1. [Report and summary](https://www.consumerfinance.gov/data-research/research-reports/consumer-use-of-buy-now-pay-later-insights-from-the-cfpb-making-ends-meet-survey/).
- Aidala, Felix, Daniel Mangrum, and Wilbert van der Klaauw. 2024. *How and Why Do Consumers Use Buy Now, Pay Later?* Federal Reserve Bank of New York, Liberty Street Economics, February 14. [Article](https://libertystreeteconomics.newyorkfed.org/2024/02/how-and-why-do-consumers-use-buy-now-pay-later/).
- Larrimore, Jeff, Alicia Lloro, Zofsha Merchant, and Anna Tranfaglia. 2024. *The Only Way I Could Afford It: Who Uses BNPL and Why*. Board of Governors of the Federal Reserve System, FEDS Notes, December 20. [Article](https://www.federalreserve.gov/econres/notes/feds-notes/the-only-way-i-could-afford-it-who-uses-bnpl-and-why-20241220.html).
- Aidala, Felix, Gizem Koşar, Daniel Mangrum, and Wilbert van der Klaauw. 2025, revised 2026. *Understanding Consumer Demand for Buy Now, Pay Later*. Federal Reserve Bank of New York Staff Report 1167. [Report](https://www.newyorkfed.org/research/staff_reports/sr1167).
- Akana, Tom, and Valeria Zeballos Doubinko. 2025. *4-in-6 Payment Products: Buy Now, Pay Later Data from the LIFE Survey*. Federal Reserve Bank of Philadelphia. [Project page](https://www.philadelphiafed.org/consumer-finance/4-in-6-payment-products).
- Aldasoro, Iñaki, Leonardo Gambacorta, Anton Korinek, Vatsala Shreeti, and Michael Stein. 2023. *Buy Now, Pay Later: A Cross-Country Analysis*. BIS Quarterly Review. [Article](https://www.bis.org/publications/qr-202312/buy-now-pay-later-cross-country-analysis).
- Consumer Financial Protection Bureau. 2025. *The Buy Now, Pay Later Market*. [Report](https://www.consumerfinance.gov/data-research/research-reports/the-buy-now-pay-later-market/).
- Consumer Financial Protection Bureau. 2025. *Consumer Use of Buy Now, Pay Later and Other Unsecured Debt*. [Report](https://files.consumerfinance.gov/f/documents/cfpb_BNPL_Report_2025_01.pdf).
- deHaan, Ed, Jungbae Kim, Ben Lourie, and Chenqi Zhu. 2024. *Buy Now, Pay (Pain?) Later*. Management Science. [Article](https://doi.org/10.1287/mnsc.2022.03266).
- Di Maggio, Marco, Emily Williams, and Justin Katz. 2022. *Buy Now, Pay Later Credit: User Characteristics and Effects on Spending Patterns*. NBER Working Paper 30508. [Paper](https://www.nber.org/papers/w30508).
- Board of Governors of the Federal Reserve System. 2026. *Consumer & Community Context: Buy Now, Pay Later*. [Article](https://www.federalreserve.gov/publications/2026-august-consumer-community-context.htm).

These sources support the literature review. Their data and research questions differ from the present within-user late-payment analysis. No restricted credit-bureau data are claimed to be available in this repository.
