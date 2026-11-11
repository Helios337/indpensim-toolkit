"""Consistent scientific figure styling for IndPenSim visualizations."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

# Colour-blind-friendly research palette
PALETTE = {
    "navy": "#1B2A4A",
    "teal": "#2A9D8F",
    "blue": "#3D6FA8",
    "purple": "#6C5B9A",
    "coral": "#E07A5F",
    "gold": "#C9A227",
    "slate": "#5C6B7A",
    "light_bg": "#F7F9FC",
    "grid": "#E2E8F0",
}

REGIME_COLORS = {
    "recipe-driven (batches 1-30)": PALETTE["teal"],
    "operator-controlled (batches 31-60)": PALETTE["blue"],
    "APC-controlled (batches 61-90)": PALETTE["purple"],
    "fault-containing (batches 91-100)": PALETTE["coral"],
    "unknown": PALETTE["slate"],
}

CATEGORICAL = [PALETTE["navy"], PALETTE["teal"], PALETTE["blue"], PALETTE["purple"], PALETTE["coral"], PALETTE["gold"]]

STYLE_APPLIED = False


def apply_style() -> None:
    global STYLE_APPLIED
    if STYLE_APPLIED:
        return
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=1.15,
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["light_bg"],
            "axes.edgecolor": PALETTE["slate"],
            "axes.labelcolor": PALETTE["navy"],
            "axes.titleweight": "semibold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": PALETTE["grid"],
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        },
    )
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.spines.right"] = False
    STYLE_APPLIED = True


def short_label(column_name: str) -> str:
    """Human-readable axis label from IndPenSim column header."""
    text = str(column_name)
    if "(" in text and ":" in text:
        base, rest = text.split("(", 1)
        unit = rest.split(":", 1)[-1].rstrip(")")
        name = base.strip()
        return f"{name} ({unit})" if unit else name
    return text.strip()


def add_subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.0, 1.02, text,
        transform=ax.transAxes,
        fontsize=9,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
    )


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    *,
    dpi: int = 400,
    catalog: Optional[list[dict[str, Any]]] = None,
    meta: Optional[dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """Export PNG (high DPI) and SVG; optionally append to figure catalog."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    if catalog is not None and meta is not None:
        catalog.append({
            "filename_png": png_path.name,
            "filename_svg": svg_path.name,
            "subdir": out_dir.name,
            **meta,
        })
    plt.close(fig)
    return png_path, svg_path


def regime_color(regime: str) -> str:
    return REGIME_COLORS.get(regime, PALETTE["slate"])
