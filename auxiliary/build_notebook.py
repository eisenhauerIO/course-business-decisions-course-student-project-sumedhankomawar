"""Build native research Markdown and inspectable code cells for project.ipynb.

Run after the analysis pipeline. This is explicit: the pipeline never rewrites
an open notebook. Native prose remains readable with all outputs cleared.
"""

import base64
from html import escape
from pathlib import Path
import re
import nbformat

ROOT = Path(__file__).resolve().parents[1]

SETUP = """from pathlib import Path
import sys
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = next(
    (
        p
        for p in [Path.cwd(), *Path.cwd().parents]
        if (p / "auxiliary/indicators.py").exists()
    ),
    None,
)
if ROOT is None:
    raise RuntimeError("Open project.ipynb from the project repository.")
sys.path.insert(0, str(ROOT))
from auxiliary.indicators import build, LABELS
from auxiliary.models import fit_logit

raw_path = ROOT / "data/public2023.csv"
if not raw_path.exists():
    raise FileNotFoundError("Run python -m auxiliary.download_data first.")
raw = pd.read_csv(raw_path, low_memory=False)
print(f"Loaded {len(raw):,} respondents and {len(raw.columns):,} variables.")
"""

CODE = {
    "3. Data and sample": """# Observe the survey routing before recoding: nonusers were not asked BNPL3.
response_counts = (
    raw.groupby(["BNPL1", "BNPL3"], dropna=False)
    .size()
    .rename("Unweighted N")
    .reset_index()
)
display(response_counts)
# Control names and actual labels are available for inspection.
for column in ["inc_4cat_50k", "educ_4cat"]:
    print(column, ":", sorted(raw[column].dropna().unique()))""",
    "4. Variable construction and the replication audit": """# One audited implementation supplies both replication and regression.
df = build(raw)
# Unlike sum(skipna=True), min_count=11 leaves incomplete scores missing.
independent_sum = df[list(LABELS)].sum(axis=1, min_count=11)
assert independent_sum.equals(df["constraint_index"])
assert df.loc[df.bnpl_user.eq(0), "bnpl_late"].isna().all()
display(df[list(LABELS)].isna().sum().rename("Missing constructed indicator"))
# Rebuild every exported estimate from the raw CSV, including the report.
from auxiliary.run_analysis import run

df, replication_tables = run(ROOT)""",
    "5. Estimation and uncertainty": """# Reproduce the weighted late-payment rate directly from its correct sample.
users = df.loc[df.bnpl_user.eq(1) & df.bnpl_late.notna()].copy()
weighted_late = 100 * np.average(users.bnpl_late, weights=users.weight)
unweighted_late = 100 * users.bnpl_late.mean()
print(f"Late payment: weighted {weighted_late:.2f}%; unweighted {unweighted_late:.2f}%.")
print(f"Denominator: {len(users):,} users; events: {int(users.bnpl_late.sum()):,}.")""",
    "6.1 Chart 1: the distribution across users and nonusers": """# Each group's weighted index distribution must sum to 100%.
chart1 = replication_tables[1].pivot(index="item", columns="group", values="percent")
assert np.allclose(chart1.sum(axis=0), 100)
display(chart1.round(2).rename_axis("Constraint count"))""",
    "6.5 Quantitative benchmark assessment": """# Benchmarks are comparisons, never inputs to indicator construction.
comparison = pd.read_csv(ROOT / ".generated/tables/replication_comparison.csv")
printed = comparison.loc[comparison.benchmark_type.eq("Printed rounded percentage")]
print(f"Printed rounded benchmarks checked: {len(printed)}")
print(f"Largest absolute difference: {printed.difference_pp.abs().max():.3f} pp")
assert printed.difference_pp.abs().max() < 0.5
all_labels = pd.read_csv(ROOT / ".generated/tables/chart_label_comparison.csv")
print(
    f"Full chart-label audit: {int(all_labels.within_half_pp.sum())}/{len(all_labels)} within 0.5 pp"
)
assert all_labels.within_half_pp.all()
# Approximate narrative statements remain labeled separately.
display(
    comparison.loc[
        ~comparison.index.isin(printed.index),
        ["measure", "group", "reproduced_percent", "source"],
    ]
)""",
    "7.1 Specification and interpretation": """# The displayed primary model is fitted on the same users as Model A.
model_data = users.assign(age_decades=users.ppage / 10)
model_data = model_data.dropna(
    subset=["constraint_index", "age_decades", "inc_4cat_50k", "educ_4cat"]
)
formula = "bnpl_late ~ constraint_index + age_decades + C(inc_4cat_50k) + C(educ_4cat)"
coefficients, diagnostics, fitted_model = fit_logit(model_data, formula)
display(
    coefficients.loc[
        coefficients.term.eq("constraint_index"),
        ["term", "coefficient", "robust_se", "odds_ratio", "or_ci_low", "or_ci_high"],
    ].round(4)
)
print("Estimation N:", diagnostics["n"], "Late events:", diagnostics["events"])""",
    "8.2 Is the association driven by including repayment-like outcomes in the index?": """# This construction changes only the sensitivity index, not the replication index.
repayment_items = ["overdraft_fee", "unpaid_bills", "credit_card_balance"]
remaining = [c for c in LABELS if c not in repayment_items]
reduced_index = model_data[remaining].sum(axis=1, min_count=8)
assert len(remaining) == 8
print("Retained sensitivity components:", remaining)
print("Reduced-index range:", reduced_index.min(), "to", reduced_index.max())""",
    "9. Original extension: income heterogeneity": """# A joint test addresses slope heterogeneity; subgroup means answer a different question.
display(pd.read_csv(ROOT / ".generated/models/income_interaction_test.csv"))
display(pd.read_csv(ROOT / ".generated/models/income_slopes.csv").round(3))""",
}

# Combine reusable code blocks under the headings used in the current report.
CODE.update(
    {
        "6.1 Data and Descriptive Statistics": (
            CODE["3. Data and sample"]
            + "\n\n"
            + CODE["4. Variable construction and the replication audit"]
            + "\n\n# Define the within-user sample used later in the extension.\n"
            + "users = df.loc[df.bnpl_user.eq(1) & df.bnpl_late.notna()].copy()"
        ),
        "6.2.3 Comparison with the paper": CODE[
            "6.5 Quantitative benchmark assessment"
        ],
        "7.1 Main Result": CODE["7.1 Specification and interpretation"],
        "7.2 Robustness Checks": CODE[
            "8.2 Is the association driven by including repayment-like outcomes in the index?"
        ],
        "7.3 Income Differences": CODE["9. Original extension: income heterogeneity"],
    }
)

FIGURE_CODE = {
    "Chart 1": """# Reproduce the weighted distribution shown in Chart 1.
chart1_values = pd.read_csv(ROOT / ".generated/tables/chart1.csv")
chart1_table = chart1_values.pivot(index="item", columns="group", values="percent")
assert np.allclose(chart1_table.sum(axis=0), 100)
display(chart1_table.round(2).rename_axis("Constraint count"))""",
    "Chart 2": """# Compare each constraint for BNPL users and nonusers.
indicator_gaps = pd.read_csv(ROOT / ".generated/tables/indicator_differences.csv")
use_gaps = indicator_gaps.loc[indicator_gaps.comparison.eq("Use comparison")]
display(
    use_gaps[
        [
            "label",
            "first_percent",
            "second_percent",
            "difference_pp",
            "ci_low_pp",
            "ci_high_pp",
        ]
    ].round(2)
)""",
    "Chart 3": """# Reproduce the within-user distribution shown in Chart 3.
chart3_values = pd.read_csv(ROOT / ".generated/tables/chart3.csv")
chart3_table = chart3_values.pivot(index="item", columns="group", values="percent")
assert np.allclose(chart3_table.sum(axis=0), 100)
display(chart3_table.round(2).rename_axis("Constraint count"))""",
    "Chart 4": """# Compare each constraint by late-payment status.
indicator_gaps = pd.read_csv(ROOT / ".generated/tables/indicator_differences.csv")
late_gaps = indicator_gaps.loc[indicator_gaps.comparison.eq("Late-payment comparison")]
display(
    late_gaps[
        [
            "label",
            "first_percent",
            "second_percent",
            "difference_pp",
            "ci_low_pp",
            "ci_high_pp",
        ]
    ].round(2)
)""",
    "Adjusted probability": """# Display the standardized probabilities behind the extension figure.
adjusted_probabilities = pd.read_csv(
    ROOT / ".generated/models/adjusted_probabilities.csv"
)
adjusted_contrast = pd.read_csv(ROOT / ".generated/models/adjusted_contrast.csv")
display(adjusted_probabilities.round(4))
display(adjusted_contrast.round(4))""",
    "Functional-form check": """# Compare the linear and quadratic probability contrasts.
form_contrasts = pd.read_csv(ROOT / ".generated/models/functional_form_contrasts.csv")
curvature_test = pd.read_csv(ROOT / ".generated/models/curvature_test.csv")
display(form_contrasts.round(4))
display(curvature_test.round(4))""",
    "Income results": """# Show late-payment rates and index slopes by income group.
income_rates = pd.read_csv(ROOT / ".generated/models/income_descriptives.csv")
income_slopes = pd.read_csv(ROOT / ".generated/models/income_slopes.csv")
income_test = pd.read_csv(ROOT / ".generated/models/income_interaction_test.csv")
display(income_rates.round(2))
display(income_slopes.round(3))
display(income_test.round(3))""",
}


def stable_anchor(title):
    """Return a simple anchor that works in GitHub and Jupyter previews."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return f"section-{slug}"


def add_anchor(part):
    """Place an explicit navigation target directly before a section heading."""
    header, separator, remainder = part.partition("\n")
    title = header.lstrip("# ").strip()
    anchor = stable_anchor(title)
    body = f"{header}{separator}{remainder}"
    return f'<a id="{anchor}" name="{anchor}"></a>\n\n{body}'


def build_notebook(root=ROOT):
    report = (root / ".generated/research_report.md").read_text()
    report = report.replace("(../../README.md)", "(README.md)")
    # Use an unambiguous currency label so MathJax cannot join two prices into
    # one inline equation after Markdown removes backslash escapes.
    report = re.sub(r"(?<!\\)\$(?=\d)", "USD ", report)
    chunks = re.split(r"(?m)(?=^#{2,4} )", report)
    cells = [nbformat.v4.new_markdown_cell(chunks[0])]
    toc = ["## Table of Contents"]
    for part in chunks[1:]:
        header = part.splitlines()[0]
        level = len(header) - len(header.lstrip("#"))
        title = header[level + 1 :]
        anchor = stable_anchor(title)
        # GitHub displays notebooks inside an iframe with links targeted at the
        # outer page. Override that target so section jumps remain in the
        # notebook preview instead of reopening the repository page.
        link = f'<a href="#{anchor}" target="_self">{escape(title)}</a>'
        toc.append(f"{'  ' * (level - 2)}- {link}")
    cells.append(nbformat.v4.new_markdown_cell("\n\n".join(toc)))
    cells.append(
        nbformat.v4.new_markdown_cell(
            "**How to read and run this notebook.** The research text and summary tables remain visible without execution. The saved figures and calculation outputs show the verified run. Run the code cells from top to bottom to recreate the results from the raw data."
        )
    )
    # Keep the setup cell near the start while leaving the introduction readable first.
    first_section = add_anchor(chunks[1].strip())
    cells.append(nbformat.v4.new_markdown_cell(first_section))
    cells.append(nbformat.v4.new_code_cell(SETUP.strip()))
    for part in chunks[2:]:
        header = part.splitlines()[0]
        title = header.lstrip("# ").strip()
        part = add_anchor(part.strip())
        # Figure outputs are embedded in the executed ipynb for portable viewing.
        pieces = re.split(r"(!\[[^\]]*\]\(\.\./[^/)]+\.(?:png|PNG)\))", part)
        for piece in pieces:
            image = re.fullmatch(r"!\[([^\]]*)\]\(\.\./([^)]+)\)", piece)
            if image:
                if image.group(1) in FIGURE_CODE:
                    cells.append(
                        nbformat.v4.new_code_cell(FIGURE_CODE[image.group(1)].strip())
                    )
                image_name = Path(image.group(2)).name
                image_data = base64.b64encode(
                    (root / "files" / image_name).read_bytes()
                ).decode("ascii")
                figure_cell = nbformat.v4.new_markdown_cell(
                    f"![{image.group(1)}](attachment:{image_name})"
                )
                figure_cell["attachments"] = {image_name: {"image/png": image_data}}
                cells.append(figure_cell)
            elif piece.strip():
                cells.append(nbformat.v4.new_markdown_cell(piece.strip()))
        if title in CODE:
            cells.append(nbformat.v4.new_code_cell(CODE[title].strip()))
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python"}
    notebook.metadata["econ481"] = {
        "narrative_source": ".generated/research_report.md",
        "native_markdown": True,
    }
    nbformat.validate(notebook)
    nbformat.write(notebook, root / "project.ipynb")
    words = sum(len(c.source.split()) for c in cells if c.cell_type == "markdown")
    print(f"Built {len(cells)} cells; {words:,} words of native Markdown.")


if __name__ == "__main__":
    build_notebook()
