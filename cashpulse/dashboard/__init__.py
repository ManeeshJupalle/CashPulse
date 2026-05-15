"""Streamlit dashboard for CashPulse.

The dashboard is a self-contained Streamlit app shipped inside the
package. Launch it from the CLI with ``cashpulse dashboard`` or
``cashpulse analyze --input ./data/ --dashboard``.

The :func:`app_entrypoint` helper returns the path to ``app.py`` so the
CLI can invoke ``streamlit run`` without exposing internal paths to the
caller.
"""

from __future__ import annotations

from pathlib import Path


def app_entrypoint() -> str:
    """Absolute path to the dashboard's Streamlit entry script."""
    return str(Path(__file__).parent / "app.py")


__all__ = ["app_entrypoint"]
