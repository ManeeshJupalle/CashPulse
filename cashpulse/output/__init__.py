"""Phase 5 output layer.

The output layer turns the structured results of Phase 4 (forecasts +
alerts + overdraft risk) into human-readable artefacts: the terminal
vital-signs panel and an exportable PDF report.
"""

from __future__ import annotations

from cashpulse.output.pdf_export import export_pdf_report
from cashpulse.output.report_generator import (
    render_vital_signs_report,
    vital_signs_lines,
)
from cashpulse.output.runner import AnalyzeResult, run_analyze, run_report
from cashpulse.output.vital_signs import (
    VitalSigns,
    compute_vital_signs,
)

__all__ = [
    "AnalyzeResult",
    "VitalSigns",
    "compute_vital_signs",
    "export_pdf_report",
    "render_vital_signs_report",
    "run_analyze",
    "run_report",
    "vital_signs_lines",
]
