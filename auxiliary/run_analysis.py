"""Run the audited 2023 replication from the explicit raw CSV."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import platform
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from auxiliary.indicators import build, LABELS, SOURCES
from auxiliary.weighted_stats import estimate, valid_weights


def run(root=ROOT):
    path = root / "data/public2023.csv"
    if not path.exists():
        raise FileNotFoundError(f"Place the official 2023 SHED CSV at {path}")
    raw = pd.read_csv(path, low_memory=False)
    d = build(raw)
    out = root / ".generated/tables"
    figs = root / "files"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    for c in list(LABELS) + ["bnpl_user", "bnpl_late"]:
        assert d[c].dropna().isin([0, 1]).all(), c
    assert d.constraint_index.dropna().between(0, 11).all()
    groups = [("BNPL users", d.bnpl_user.eq(1)), ("Nonusers", d.bnpl_user.eq(0))]
    late = [
        ("Late payment", d.bnpl_user.eq(1) & d.bnpl_late.eq(1)),
        ("No late payment", d.bnpl_user.eq(1) & d.bnpl_late.eq(0)),
    ]
    tables = {}
    for number, gg, distribution in [
        (1, groups, True),
        (2, groups, False),
        (3, late, True),
        (4, late, False),
    ]:
        rows = []
        for label, mask in gg:
            subset = d.loc[mask]
            if distribution:
                subset = subset.loc[
                    subset.constraint_index.notna() & valid_weights(subset)
                ].copy()
                for score in range(12):
                    subset["at_score"] = subset.constraint_index.eq(score).astype(float)
                    rows.append(
                        dict(group=label, item=score, **estimate(subset, "at_score"))
                    )
            else:
                for col in LABELS:
                    rows.append(dict(group=label, item=col, **estimate(subset, col)))
        table = pd.DataFrame(rows)
        tables[number] = table
        table.to_csv(out / f"chart{number}.csv", index=False)
        pivot = table.pivot(index="item", columns="group", values="percent")
        if distribution:
            order = list(range(12))
        else:
            labels = pd.read_csv(root / "files/docs/published_chart_labels.csv")
            order = (
                labels.loc[labels.chart.eq(number), "item"].drop_duplicates().tolist()
            )
        pivot = pivot.reindex(order)[[g[0] for g in gg]]
        if distribution:
            assert np.allclose(pivot.sum(), 100)
        ax = pivot.plot(
            kind="bar" if distribution else "barh",
            figsize=(11, 6 if distribution else 8),
            color=["#166b8a", "#a96c9d"],
            width=0.8,
        )
        if distribution:
            ax.set_xlabel("Number of financial constraints")
            ax.set_ylabel("Weighted percent")
            ax.tick_params(axis="x", rotation=0)
        else:
            ax.set_yticklabels([LABELS[x] for x in order])
            ax.invert_yaxis()
            ax.set_ylabel("")
            ax.set_xlabel("Weighted percent")
        ax.set_title(
            f"Chart {number}: "
            + (
                "Distribution of financial constraints"
                if distribution
                else "Individual financial constraints"
            )
            + ("\nAmong BNPL users by late payment" if number > 2 else "\nBy BNPL use")
        )
        ax.legend(title="")
        ax.figure.text(
            0.02,
            0.01,
            "Source: 2023 SHED; cross-sectional weight. Nonmissing outcome denominators; audited assistance definition.",
            fontsize=8,
        )
        ax.figure.tight_layout(rect=(0, 0.035, 1, 1))
        ax.figure.savefig(figs / f"chart{number}.png", dpi=300)
        plt.close(ax.figure)
    headline = pd.DataFrame(
        [
            dict(measure="BNPL use", **estimate(d, "bnpl_user")),
            dict(
                measure="Late payment among BNPL users",
                **estimate(d.loc[d.bnpl_user.eq(1)], "bnpl_late"),
            ),
        ]
    )
    headline.to_csv(out / "headline.csv", index=False)
    audit = []
    for c in sorted(set(sum(SOURCES.values(), []) + ["BNPL1", "BNPL3"])):
        flag = c + "_iflag"
        audit.append(
            dict(
                variable=c,
                missing=int(raw[c].isna().sum()),
                imputed=int(raw[flag].eq(1).sum()) if flag in raw else None,
                flag_available=flag in raw,
            )
        )
    pd.DataFrame(audit).to_csv(out / "raw_missingness_imputation.csv", index=False)
    pd.DataFrame(
        [
            dict(indicator=c, missing=int(d[c].isna().sum()))
            for c in list(LABELS) + ["constraint_index"]
        ]
    ).to_csv(out / "indicator_missingness.csv", index=False)
    # Compare only benchmarks explicitly stated in the paper's narrative.
    comparisons = []
    for chart, group, benchmark in [
        (1, "BNPL users", 12),
        (1, "Nonusers", 40),
        (3, "Late payment", 4),
        (3, "No late payment", 14),
    ]:
        value = tables[chart].query("group == @group and item == 0").percent.iloc[0]
        comparisons.append(
            dict(
                measure="Zero constraints",
                group=group,
                published_percent=benchmark,
                reproduced_percent=value,
                difference_pp=value - benchmark,
                source=f"Paper narrative, Chart {chart}",
                benchmark_type="Printed rounded percentage",
            )
        )
    pd.DataFrame(comparisons).to_csv(out / "replication_comparison.csv", index=False)
    # Reconstruct the old four-program definition to isolate the audit's effect.
    old = raw[["I41_b", "I41_c", "I41_d", "I41_e"]].eq("Yes").any(axis=1).astype(float)
    delta = []
    for label, mask in groups:
        s = d.loc[mask].copy()
        s["original_assistance"] = old.loc[mask]
        delta.append(
            dict(
                group=label,
                original_percent=estimate(s, "original_assistance")["percent"],
                audited_percent=estimate(s, "government_assistance")["percent"],
                changed_n=int(s.government_assistance.ne(s.original_assistance).sum()),
            )
        )
    pd.DataFrame(delta).to_csv(out / "assistance_audit.csv", index=False)
    summary = dict(
        rows=len(raw),
        columns=len(raw.columns),
        complete_index=int(d.constraint_index.notna().sum()),
        invalid_weights=int((~valid_weights(d)).sum()),
        python=platform.python_version(),
        bnpl_users=int(d.bnpl_user.eq(1).sum()),
        late_payers=int(d.bnpl_late.eq(1).sum()),
    )
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(headline.to_string(index=False))
    print(pd.DataFrame(delta).to_string(index=False))
    import hashlib

    provenance = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            path,
        ]
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    from auxiliary.models import run_models
    from auxiliary.report_builder import build_report

    run_models(d, root)
    from auxiliary.extended_analysis import run_extended

    run_extended(d, root)
    from auxiliary.specification_checks import curvature_check

    curvature_check(d, root)
    build_report(root)
    return d, tables


if __name__ == "__main__":
    run()
