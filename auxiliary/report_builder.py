"""Write the generated notebook narrative."""

from pathlib import Path

from auxiliary.template_report import build_template_report


def build_report(root):
    root = Path(root)
    generated = root / ".generated"
    generated.mkdir(parents=True, exist_ok=True)

    report = build_template_report(root)
    (generated / "research_report.md").write_text(report)
