"""Export a readable HTML copy with research code and outputs visible."""

from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]


def export(root=ROOT):
    notebook = nbformat.read(root / "project.ipynb", as_version=4)
    exporter = HTMLExporter()
    exporter.exclude_input = False
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    html, _ = exporter.from_notebook_node(notebook)
    html = html.replace('href="files/docs/', 'href="docs/').replace(
        'href="README.md"', 'href="../README.md"'
    )
    # The notebook lives at the repository root, while this export lives in files/.
    html = html.replace('src="files/', 'src="')
    style = """<style id="report-layout">
    body { color: #222; }
    main { max-width: 900px !important; margin: 0 auto; padding: 24px; }
    .jp-RenderedHTMLCommon { font-size: 16px; line-height: 1.65; }
    .jp-RenderedHTMLCommon p { margin: 0.7em 0 1em; }
    .jp-RenderedHTMLCommon h1, .jp-RenderedHTMLCommon h2,
    .jp-RenderedHTMLCommon h3, .jp-RenderedHTMLCommon h4 { line-height: 1.3; }
    .jp-RenderedHTMLCommon img, .jp-OutputArea-output img {
        display: block; width: auto; max-width: 760px; max-height: 560px;
        object-fit: contain; margin: 18px auto 24px;
    }
    .jp-RenderedHTMLCommon table { font-size: 14px; }
    @media (max-width: 820px) {
        main { padding: 14px; }
        .jp-RenderedHTMLCommon img, .jp-OutputArea-output img {
            max-width: 100%; height: auto;
        }
    }
    </style>"""
    html = html.replace("</head>", style + "\n</head>")
    destination = root / "files/analysis.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html)
    print(f"Exported {destination}")


if __name__ == "__main__":
    export()
