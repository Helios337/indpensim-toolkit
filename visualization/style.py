"""Consistent scientific figure styling for IndPenSim visualizations."""
from __future__ import annotations

import re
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
            "axes.titleweight": "bold",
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
    text = str(column_name).strip()
    match = re.fullmatch(r"(?P<name>[^(]+)\([^:]*:(?P<unit>.*)\)", text)
    if not match:
        return text
    name, unit = match["name"].strip(), match["unit"].strip()
    # Some units repeat the variable name around the real unit, such as "PAA (g L^{-1})".
    inner = re.search(r"\(([^()]*)\)$", unit)
    if inner:
        unit = inner[1].strip()
    unit = re.sub(r"\s+(\w+)\^\{-1\}", r"/\1", unit)
    return name if not unit or unit == name else f"{name} ({unit})"


def add_subtitle(ax: plt.Axes, text: str) -> None:
    """Put a line of small text between the title and the plot. Call it after setting the title."""
    title = ax.get_title()
    ax.set_title("")
    ax.set_title(title, loc="left", pad=22)
    ax.text(
        0.0, 1.02, text,
        transform=ax.transAxes,
        fontsize=9,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
    )


def move_exponents_into_labels(fig: plt.Figure) -> None:
    """Write a factor such as 1e6 in the axis label, where it cannot collide with the title."""
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            offset = axis.get_offset_text()
            match = re.fullmatch(r"1e(−|-)?(\d+)", offset.get_text())
            if match and offset.get_visible():
                sign = "-" if match[1] else ""
                axis.set_label_text(f"{axis.get_label_text()} ×10$^{{{sign}{match[2]}}}$".strip())
                offset.set_visible(False)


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
    move_exponents_into_labels(fig)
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
