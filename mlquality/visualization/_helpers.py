"""Shared matplotlib helpers for visualization and report rendering."""

from __future__ import annotations

import base64
import io
from typing import Any

from mlquality.utils.exceptions import ReportingError


def import_pyplot(*, offscreen: bool = False) -> Any:
    """Lazily import matplotlib.pyplot with an informative optional-dependency error."""
    try:
        import matplotlib

        if offscreen and matplotlib.get_backend().lower() != "agg":
            try:
                matplotlib.use("Agg", force=False)
            except Exception:
                pass
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ReportingError(
            "Visualization requires matplotlib. Install it with: pip install mlquality[viz]"
        ) from exc


def figure_to_base64(fig: Any, *, dpi: int = 130) -> str:
    """Encode a matplotlib Figure into a PNG base64 data URI and close it."""
    plt = import_pyplot(offscreen=True)
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    finally:
        plt.close(fig)
