# Buy Now, Pay Later and Consumer Financial Vulnerability

This is my ECON 481 project. I replicate the main findings of Hayashi and Routh (2025), *Financial Constraints Among Buy Now, Pay Later Users*, using the public 2023 Survey of Household Economics and Decisionmaking (SHED).

## Project notebook

[Open `project.ipynb`](project.ipynb) and select **Preview** on GitHub. This is the main project file. It contains my written analysis, Python code, tables, saved results, and seven charts.

## Research question

I compare the financial constraints of BNPL users and nonusers. I also compare BNPL users who reported a late payment with those who did not. My extension studies whether having more financial constraints is related to a higher chance of late payment after accounting for age, income, and education.

## Data

The public 2023 SHED data used in the project are included in [`data/public2023.csv`](data/public2023.csv). The variable definitions come from the official SHED questionnaire and codebook.

## Main results

I reproduce the four main charts from Hayashi and Routh. BNPL users report more financial constraints than nonusers. Among BNPL users, people who report a late payment also report more constraints than those who do not. The relationship remains after accounting for age, income, and education.

These results describe relationships in the survey data. They do not prove that BNPL causes financial hardship.

## Repository guide

- `project.ipynb`: complete project and main submission
- `data`: public SHED data
- `auxiliary`: Python analysis code
- `files`: charts and supporting documentation
- `tests`: checks for the analysis
