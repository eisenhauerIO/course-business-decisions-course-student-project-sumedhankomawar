# Buy Now, Pay Later and Consumer Financial Vulnerability

This ECON 481 project replicates the main findings of Hayashi and Routh (2025), *Financial Constraints Among Buy Now, Pay Later Users*. It uses the public 2023 Survey of Household Economics and Decisionmaking (SHED).

The replication compares the financial constraints of BNPL users and nonusers. It also compares BNPL users who reported a late payment with those who did not. The extension studies whether having more financial constraints is related to a higher chance of late payment after accounting for age, income, and education.

## Start here

[Read the rendered notebook online](https://nbviewer.org/github/eisenhauerIO/course-business-decisions-course-student-project-sumedhankomawar/blob/main/project.ipynb). This view shows the written report, code, charts, tables, results, and working links.

The submitted notebook is [project.ipynb](project.ipynb). The standalone version is `files/analysis.html`. GitHub displays HTML files as source code, so download that file and open it in a web browser instead of reading it on GitHub.

The data are publicly available from the Federal Reserve. They are not uploaded to GitHub. To download and check the data, run `python -m auxiliary.download_data` from the project folder. The file is saved locally as `data/public2023.csv`.

## Project organization

The notebook follows the organization of the course template: introduction, literature review, theory, identification, empirical strategy, replication, extension, discussion, conclusion, and references.

The main folders have simple purposes:

- `auxiliary` contains the Python code used to build the analysis.
- `data` holds the public SHED data on the local computer.
- `files` contains the charts, HTML report, and supporting documents.
- `tests` contains checks for the data, calculations, and notebook.
- `.github/workflows` runs the same checks on GitHub.

Temporary folders such as `.pytest_cache`, `.ruff_cache`, and `__pycache__` are created when tests run. Git ignores them, and they are not part of the submitted project.

## Main results

The project reproduces the four main charts from Hayashi and Routh. BNPL users report more financial constraints than nonusers. Among BNPL users, people who report a late payment also report more constraints than those who do not. The extension finds that the relationship remains after accounting for age, income, and education.

These results describe relationships in the survey data. They do not prove that BNPL causes financial hardship.

Supporting details are available in the [variable mapping](files/docs/codebook_mapping.csv), [methods notes](files/docs/methods.md), [source list](files/docs/references.md), and [published chart checks](files/docs/published_chart_labels.csv).
