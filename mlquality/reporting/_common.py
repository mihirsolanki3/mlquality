"""Shared HTML, Markdown, JSON, and PDF rendering utilities for reports."""

from __future__ import annotations

import html
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mlquality.utils.exceptions import ConfigurationError, ReportingError
from mlquality.utils.validators import to_serializable

ReportFormat = Literal["html", "json", "markdown", "pdf"]

_EXTENSION_TO_FORMAT: dict[str, ReportFormat] = {
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
}


@dataclass
class ReportSection:
    """Normalized report section used across HTML, Markdown, and PDF renderers."""

    title: str
    summary_items: list[tuple[str, str]] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    image_data_uris: list[str] = field(default_factory=list)


def resolve_report_format(
    format: str | None,
    output_path: str | Path | None = None,
) -> ReportFormat:
    """Resolve and validate the target report format."""
    if format is not None:
        norm = format.strip().lower()
        if norm == "md":
            norm = "markdown"
        if norm not in ("html", "json", "markdown", "pdf"):
            raise ConfigurationError(
                f"Unsupported report format '{format}'. "
                "Supported formats: 'html', 'json', 'markdown', 'pdf'."
            )
        return norm  # type: ignore[return-value]

    if output_path is not None:
        ext = Path(output_path).suffix.lower()
        if ext in _EXTENSION_TO_FORMAT:
            return _EXTENSION_TO_FORMAT[ext]

    return "html"


def render_markdown_document(
    title: str,
    subtitle: str,
    sections: list[ReportSection],
) -> str:
    """Render structured report sections as a GitHub-flavored Markdown string."""
    lines = [f"# {title}", "", f"_{subtitle}_", ""]
    for sec in sections:
        lines.append(f"## {sec.title}")
        lines.append("")
        if sec.summary_items:
            for key, val in sec.summary_items:
                lines.append(f"- **{key}:** {val}")
            lines.append("")
        if sec.headers and sec.rows:
            lines.append("| " + " | ".join(sec.headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(sec.headers)) + " |")
            for row in sec.rows:
                escaped = [str(cell).replace("|", "\\|") for cell in row]
                lines.append("| " + " | ".join(escaped) + " |")
            lines.append("")
        for note in sec.notes:
            lines.append(f"> {note}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_html_document(
    title: str,
    subtitle: str,
    kpi_cards: list[tuple[str, str]],
    sections: list[ReportSection],
) -> str:
    """Render structured report sections as a self-contained responsive HTML page."""
    kpi_html = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div></div>'
        for label, value in kpi_cards
    )

    section_blocks: list[str] = []
    for sec in sections:
        parts = [f'<section class="card"><h2>{html.escape(sec.title)}</h2>']
        if sec.summary_items:
            parts.append('<dl class="kv-grid">')
            for k, v in sec.summary_items:
                parts.append(
                    f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>"
                )
            parts.append("</dl>")

        if sec.headers and sec.rows:
            parts.append('<div class="table-wrap"><table><thead><tr>')
            for h in sec.headers:
                parts.append(f"<th>{html.escape(h)}</th>")
            parts.append("</tr></thead><tbody>")
            for row in sec.rows:
                parts.append("<tr>")
                for cell in row:
                    parts.append(f"<td>{html.escape(str(cell))}</td>")
                parts.append("</tr>")
            parts.append("</tbody></table></div>")

        for note in sec.notes:
            parts.append(f'<p class="note">{html.escape(note)}</p>')

        for uri in sec.image_data_uris:
            parts.append(
                f'<div class="chart"><img src="{uri}" alt="{html.escape(sec.title)} chart"/></div>'
            )

        parts.append("</section>")
        section_blocks.append("\n".join(parts))

    body_sections = "\n".join(section_blocks)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
  }}
  body {{
    margin: 0;
    padding: 2rem 1rem;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  header {{ margin-bottom: 1.5rem; }}
  h1 {{ margin: 0 0 0.25rem 0; font-size: 1.75rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.95rem; margin: 0; }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.5rem;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
  }}
  .kpi-label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); margin-top: 0.2rem; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem;
    margin-bottom: 1.25rem;
  }}
  .card h2 {{
    margin: 0 0 0.85rem 0;
    font-size: 1.15rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.45rem;
  }}
  .kv-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.65rem 1.2rem;
    margin: 0 0 0.85rem 0;
  }}
  .kv-grid dt {{ font-size: 0.8rem; color: var(--muted); }}
  .kv-grid dd {{ margin: 0; font-weight: 600; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 0.5rem 0.65rem; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .note {{
    background: #eff6ff;
    border-left: 3px solid var(--accent);
    padding: 0.55rem 0.8rem;
    font-size: 0.88rem;
    color: #1e3a8a;
    margin: 0.75rem 0 0 0;
  }}
  .chart {{ margin-top: 1rem; text-align: center; }}
  .chart img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.82rem; margin-top: 1.5rem; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{html.escape(title)}</h1>
    <p class="subtitle">{html.escape(subtitle)}</p>
  </header>
  <div class="kpis">{kpi_html}</div>
  {body_sections}
  <footer>Generated by mlquality</footer>
</div>
</body>
</html>
"""


def _write_minimal_pdf(lines: list[str], output_path: Path) -> None:
    """Write a valid pure-Python multi-page PDF-1.4 document without external libs."""
    wrapped: list[str] = []
    for line in lines:
        if not line:
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(line, width=92) or [""])

    lines_per_page = 48
    pages_lines = [
        wrapped[i : i + lines_per_page]
        for i in range(0, max(len(wrapped), 1), lines_per_page)
    ]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_ids: list[int] = []
    font_obj_id = 3

    next_id = 4
    page_entries: list[tuple[int, int, bytes]] = []
    for page_text in pages_lines:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        stream_cmds = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
        for row in page_text:
            safe = (
                row.encode("latin-1", "replace")
                .decode("latin-1")
                .replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream_cmds.append(f"({safe}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")
        page_entries.append((page_id, content_id, stream_bytes))

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for page_id, content_id, stream_bytes in page_entries:
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode(
                "ascii"
            )
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    output_path.write_bytes(bytes(pdf))


def write_pdf_report(
    title: str,
    subtitle: str,
    text_summary: str,
    figures: list[Any],
    output_path: Path,
) -> None:
    """Write a multi-page PDF report using matplotlib PdfPages or pure-Python fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from mlquality.visualization._helpers import import_pyplot

        plt = import_pyplot(offscreen=True)
        from matplotlib.backends.backend_pdf import PdfPages

        summary_lines = [title, subtitle, "=" * 70, ""] + text_summary.splitlines()
        lines_per_page = 46
        chunks = [
            summary_lines[i : i + lines_per_page]
            for i in range(0, len(summary_lines), lines_per_page)
        ]

        with PdfPages(output_path) as pdf:
            for chunk in chunks:
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.text(
                    0.06,
                    0.95,
                    "\n".join(chunk),
                    va="top",
                    ha="left",
                    family="monospace",
                    fontsize=8.5,
                )
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

            for fig in figures:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
    except ReportingError:
        lines = [title, subtitle, ""] + text_summary.splitlines()
        _write_minimal_pdf(lines, output_path)


def save_rendered_text(content: str, output_path: Path) -> Path:
    """Write UTF-8 text report content to ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def render_json_document(payload: dict[str, Any]) -> str:
    """Serialize report dictionary into indented JSON."""
    return json.dumps(to_serializable(payload), indent=2)
