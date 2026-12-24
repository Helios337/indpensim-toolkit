#!/usr/bin/env python3
"""Generate the full IndPenSim publication visualization suite."""
from __future__ import annotations

import argparse
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from indpensim_utils import portable_path
from visualization import (
    batch_monitoring,
    dataset_overview,
    process_analysis,
    raman_analysis,
    statistical_analysis,
    time_availability,
)
from visualization.data import DatasetEngine, VisualizationConfig
from visualization.style import apply_style


def write_figure_catalog(catalog: list[dict], path: Path, config: VisualizationConfig, batch_column: str) -> None:
    lines = [
        "# IndPenSim Figure Catalog",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Source: `{portable_path(config.data_path)}`",
        f"Batch column: `{batch_column}`",
        "",
        "## Summary",
        "",
        f"- Figures: **{len(catalog)}**",
        f"- Output root: `{portable_path(config.output_root)}`",
        "",
        "---",
        "",
    ]
    for i, item in enumerate(catalog, start=1):
        stem = Path(item["filename_png"]).stem
        lines.extend([
            f"## {i}. {item.get('title', stem)}",
            "",
            f"- **PNG:** `{item['subdir']}/{item['filename_png']}`",
            f"- **SVG:** `{item['subdir']}/{item['filename_svg']}`",
            f"- **Research purpose:** {item.get('purpose', '')}",
            f"- **Variables:** {item.get('variables', '')}",
            f"- **Subset / batches:** {item.get('subset', '')}",
            f"- **Preprocessing:** {item.get('preprocessing', '')}",
            f"- **Interpretation:** {item.get('interpretation', '')}",
            f"- **Limitations:** {item.get('limitations', 'See preprocessing notes.')}",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_html_gallery(catalog: list[dict], path: Path, output_root: Path) -> None:
    cards = []
    for item in catalog:
        rel = f"{item['subdir']}/{item['filename_png']}"
        title = item.get("title", item["filename_png"])
        purpose = item.get("purpose", "")
        cards.append(textwrap.dedent(f"""
            <article class="card">
              <a href="{rel}"><img src="{rel}" alt="{title}" loading="lazy"/></a>
              <h3>{title}</h3>
              <p>{purpose}</p>
              <div class="links">
                <a href="{rel}">PNG</a>
                <a href="{item['subdir']}/{item['filename_svg']}">SVG</a>
              </div>
            </article>
        """))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>IndPenSim Visualization Gallery</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 2rem; background: #f7f9fc; color: #1b2a4a; }}
    h1 {{ font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 1.25rem; }}
    .card {{ background: white; border-radius: 10px; padding: 1rem; box-shadow: 0 4px 16px rgba(27,42,74,.08); }}
    img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
    h3 {{ font-size: 1rem; margin: .75rem 0 .35rem; }}
    p {{ font-size: .85rem; color: #5c6b7a; line-height: 1.4; }}
    .links a {{ margin-right: .75rem; font-size: .85rem; }}
  </style>
</head>
<body>
  <h1>IndPenSim Visualization Gallery</h1>
  <p>{len(catalog)} figures under <code>{portable_path(output_root)}</code>. See <a href="FIGURE_CATALOG.md">FIGURE_CATALOG.md</a>.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IndPenSim publication-quality figures.")
    parser.add_argument(
        "--data-path",
        default="100_Batches_IndPenSim_V3.csv",
        help="Path to the main IndPenSim CSV/Parquet table.",
    )
    parser.add_argument("--output-root", default="outputs/visualizations")
    parser.add_argument("--chunksize", type=int, default=5000)
    parser.add_argument("--scatter-sample", type=int, default=8000)
    parser.add_argument("--raman-pca-samples", type=int, default=4000)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--skip-raman-mean", action="store_true", help="Skip full-dataset Raman mean/std (uses cache if present).")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    apply_style()
    config = VisualizationConfig(
        data_path=Path(args.data_path),
        output_root=Path(args.output_root),
        chunksize=args.chunksize,
        scatter_sample_rows=args.scatter_sample,
        raman_pca_samples=args.raman_pca_samples,
        dpi=args.dpi,
    )
    engine = DatasetEngine(config)
    if args.rebuild_cache:
        engine.clear_cache()

    subdirs = {
        "overview": config.output_root / "dataset_overview",
        "process": config.output_root / "process_variables",
        "raman": config.output_root / "raman_spectroscopy",
        "monitoring": config.output_root / "batch_monitoring",
        "stats": config.output_root / "statistical_analysis",
        "availability": config.output_root / "measurement_availability",
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    catalog: list[dict] = []
    report: dict = {"started": datetime.now(timezone.utc).isoformat(), "sections": []}

    sections = [
        ("dataset_overview", dataset_overview.generate, subdirs["overview"]),
        ("process_variables", process_analysis.generate, subdirs["process"]),
        ("raman_spectroscopy", raman_analysis.generate, subdirs["raman"]),
        ("batch_monitoring", batch_monitoring.generate, subdirs["monitoring"]),
        ("measurement_availability", time_availability.generate, subdirs["availability"]),
        ("statistical_analysis", statistical_analysis.generate, subdirs["stats"]),
    ]

    for name, func, out_dir in sections:
        print(f"\n=== {name} ===")
        try:
            func(engine, out_dir, catalog, config.dpi)
            report["sections"].append({"name": name, "status": "ok"})
        except Exception as exc:
            report["sections"].append({"name": name, "status": "error", "error": str(exc)})
            print(f"ERROR in {name}: {exc}")

    catalog_path = config.output_root / "FIGURE_CATALOG.md"
    write_figure_catalog(catalog, catalog_path, config, engine.schema.batch_column)
    gallery_path = config.output_root / "gallery.html"
    write_html_gallery(catalog, gallery_path, config.output_root)

    report["figure_count"] = len(catalog)
    report["catalog"] = portable_path(catalog_path)
    report["gallery"] = portable_path(gallery_path)
    report["schema"] = {
        "batch_column": engine.schema.batch_column,
        "time_column": engine.schema.time_column,
        "process_columns": len(engine.schema.process_columns),
        "raman_columns": len(engine.schema.raman_columns),
        "offline_columns": len(engine.schema.offline_columns),
    }
    summary_path = config.output_root / "generation_report.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Complete ===")
    print(json.dumps(report, indent=2))
    print(f"Catalog: {catalog_path}")
    print(f"Gallery: {gallery_path}")

    failed = [section["name"] for section in report["sections"] if section["status"] != "ok"]
    if failed:
        raise SystemExit(f"These sections did not finish, so their figures are missing: {', '.join(failed)}")


if __name__ == "__main__":
    main()
