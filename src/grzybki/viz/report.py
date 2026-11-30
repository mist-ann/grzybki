"""Self-contained HTML report for a run, with sections chosen by problem kind."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def write_report(
    out_path: str | Path,
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any] | None,
    best: dict[str, Any] | None,
    images: dict[str, str | Path],
    title: str | None = None,
    comparison: dict[str, Any] | None = None,
    corridor: dict[str, Any] | None = None,
) -> Path:
    """Write ``report.html``.

    Always: problem parameters, best result and figures. Corridor runs add the
    routed-versus-straight cost table (``corridor``); runs that were passed to
    ``grzybki compare`` add the real-network comparison (``comparison``).
    """
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    instance_name = manifest.get("instance", {}).get("name", "run")
    page_title = title or f"FGO run: {instance_name}"
    problem = manifest.get("problem") or {}
    kind = problem.get("kind", "euclidean")

    sections = [
        _section("Problem", _table(_problem_rows(manifest, problem))),
        _section("Best result", _table(_result_rows(summary))),
    ]
    if corridor:
        sections.append(_section("Corridor routing", _corridor_html(corridor)))
    if comparison:
        sections.append(_section("Comparison with the real rail network", _comparison_html(comparison)))
    figures = "".join(_figure(label, path, output.parent) for label, path in images.items())
    sections.append(_section("Figures", f'<div class="grid">{figures}</div>'))
    raw = "".join(
        f"<details><summary>{html.escape(name)}</summary><pre>{_json(data)}</pre></details>"
        for name, data in [
            ("summary.json", summary),
            ("best.json", best),
            ("manifest.json", manifest),
            ("comparison.json", comparison),
        ]
        if data
    )
    sections.append(_section("Raw data", raw))

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(page_title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #222; }}
    h1, h2 {{ line-height: 1.2; }}
    .kind {{ display: inline-block; font-size: .8rem; padding: .15rem .5rem; border-radius: 4px; background: #0072B2; color: white; vertical-align: middle; }}
    table {{ border-collapse: collapse; margin: .5rem 0 1rem; font-size: .9rem; }}
    th, td {{ border-bottom: 1px solid #e3e3e3; padding: .25rem .8rem; text-align: left; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    figure {{ margin: 1rem 0; }}
    img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; }}
    figcaption {{ font-weight: 600; margin-bottom: .4rem; }}
    pre {{ background: #f5f5f5; padding: 1rem; overflow: auto; border-radius: 6px; font-size: .8rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
    .note {{ color: #555; font-size: .85rem; }}
  </style>
</head>
<body>
  <h1>{html.escape(page_title)} <span class="kind">{html.escape(str(kind))}</span></h1>
  {''.join(sections)}
</body>
</html>
"""
    output.write_text(document, encoding="utf-8")
    return output


def _problem_rows(manifest: dict[str, Any], problem: dict[str, Any]) -> list[tuple[str, Any]]:
    instance = manifest.get("instance") or {}
    projection = instance.get("projection") or {}
    weights = problem.get("weights") or {}
    rows: list[tuple[str, Any]] = [
        ("kind", problem.get("kind", "euclidean")),
        ("instance", instance.get("name")),
        ("terminals n", problem.get("n", instance.get("n"))),
        ("Steiner points K", problem.get("K")),
        ("weights w1 / w2 / w3", " / ".join(str(weights.get(k)) for k in ("w1", "w2", "w3"))),
        ("projection", projection.get("method")),
        ("km per unit", problem.get("km_per_unit")),
    ]
    if problem.get("kind") == "corridor":
        surface = problem.get("cost_surface") or {}
        rows += [
            ("alpha (cost near track)", problem.get("alpha")),
            ("corridor radius km", problem.get("radius_km")),
            ("MST candidates", "all pairs" if problem.get("neighbours") is None else f"Delaunay + {problem.get('neighbours')} nearest"),
            ("cost surface", surface.get("path")),
        ]
    baseline = problem.get("baseline") or {}
    rows.append(("terminal MST baseline C (km)", baseline.get("C_mst_km")))
    config = manifest.get("config") or {}
    rows += [
        ("seed", config.get("seed")),
        ("population / budget", f"{config.get('population_size')} / {config.get('max_evals')}"),
    ]
    return rows


def _result_rows(summary: dict[str, Any] | None) -> list[tuple[str, Any]]:
    if not summary:
        return [("status", "no summary.json")]
    metrics = ((summary.get("best_details") or {}).get("metrics")) or {}
    rows: list[tuple[str, Any]] = [("best J", summary.get("best_score"))]
    labels = {
        "C": "C (normalized)",
        "C_km": "C km (corridor: equivalent km)",
        "L_km": "network length km",
        "D": "detour D",
        "FT": "fault tolerance FT",
        "edge_count": "edges",
        "extra_edge_count": "extra edges",
    }
    rows += [(label, metrics[key]) for key, label in labels.items() if key in metrics]
    rows += [
        ("evaluations", summary.get("evaluations")),
        ("runtime s", summary.get("runtime")),
    ]
    return rows


def _corridor_html(corridor: dict[str, Any]) -> str:
    rows = [
        ("links", corridor.get("links")),
        ("straight-line cost (eq. km)", corridor.get("straight_cost_eq_km")),
        ("least-cost routed cost (eq. km)", corridor.get("routed_cost_eq_km")),
        ("routed length km", corridor.get("routed_length_km")),
    ]
    return _table(rows) + (
        '<p class="note">Routing is display-only: the optimizer scores straight links; '
        "the map shows each link re-routed along the cheapest raster path.</p>"
    )


def _comparison_html(comparison: dict[str, Any]) -> str:
    fgo, real = comparison.get("fgo") or {}, comparison.get("real") or {}
    metric_rows = "".join(
        f"<tr><td>{label}</td><td class='num'>{_fmt(fgo.get(key))}</td><td class='num'>{_fmt(real.get(key))}</td></tr>"
        for key, label in [("J", "J"), ("C_km", "C km"), ("D", "D"), ("FT", "FT")]
    )
    parts = [
        "<table><tr><th></th><th>FGO</th><th>real</th></tr>" + metric_rows + "</table>",
        f'<p class="note">Both scored in {html.escape(str(comparison.get("frame", "EPSG:2180 km")))} '
        f"against one terminal-MST baseline; the real network is the reference subnetwork of "
        f"{html.escape(str(real.get('path_weight', 'length_km')))} shortest paths "
        f"({_fmt(real.get('track_km'))} track-km, D_time {_fmt(real.get('D_time'))}).</p>",
    ]
    overlap = comparison.get("overlap") or {}
    buffers = overlap.get("buffers_km") or []
    if buffers:
        header = "".join(f"<th>{b:g} km</th>" for b in buffers)
        rows = []
        for key, label in [
            ("precision", "FGO length near reference"),
            ("random_control", "random segments near reference"),
            ("recall", "reference length near FGO"),
            ("precision_full_network", "FGO length near any rail"),
            ("random_control_full_network", "random segments near any rail"),
        ]:
            values = overlap.get(key) or {}
            cells = "".join(f"<td class='num'>{_pct(values.get(f'{b:g}km'))}</td>" for b in buffers)
            rows.append(f"<tr><td>{label}</td>{cells}</tr>")
        parts.append(f"<table><tr><th>buffer</th>{header}</tr>{''.join(rows)}</table>")
    pairs = comparison.get("pairs") or {}
    if pairs:
        parts.append(
            _table(
                [
                    ("Spearman, pair path length", pairs.get("spearman_path_km")),
                    ("Spearman, pair detour", pairs.get("spearman_detour")),
                    ("mean FGO / real path length", pairs.get("mean_path_ratio_fgo_to_real")),
                ]
            )
        )
    return "".join(parts)


def _section(title: str, body: str) -> str:
    return f"<section><h2>{html.escape(title)}</h2>{body}</section>"


def _table(rows: list[tuple[str, Any]]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(str(label))}</td><td class='num'>{_fmt(value)}</td></tr>"
        for label, value in rows
    )
    return f"<table>{body}</table>"


def _figure(label: str, path: str | Path, base: Path) -> str:
    image = Path(path)
    try:
        relative = image.relative_to(base)
    except ValueError:
        relative = image
    return (
        f"<figure><figcaption>{html.escape(label)}</figcaption>"
        f'<img src="{html.escape(str(relative))}" alt="{html.escape(label)}"></figure>'
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:,.0f}"
        return f"{value:.4g}"
    return html.escape(str(value))


def _pct(value: Any) -> str:
    return "–" if value is None else f"{float(value):.0%}"


def _json(data: Any) -> str:
    return html.escape(json.dumps(data, indent=2, ensure_ascii=False, default=str))
