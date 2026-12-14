"""Report package: structured report, JSON/Markdown and PDF export."""
from .pdf_generator import build_pdf
from .report_generator import build_report, report_to_json, report_to_markdown, save_report_bundle

__all__ = ["build_pdf", "build_report", "report_to_json", "report_to_markdown", "save_report_bundle"]
