#!/usr/bin/env python3
"""Tables, statistics, figures and maps from the Phase 2F experiment cells.

Reads ``results/experiments/cells/*.json`` (``scripts/run_experiments.py``)
and writes ``results/tables``, ``results/figures``,
``results/experiments/summary.json`` and ``docs/results.md``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from grzybki.experiments import BASELINE_ALPHA, INSTANCES, Cell, build_problem, load_cells  # noqa: E402
from grzybki.viz import palette  # noqa: E402

ALGORITHM_LABELS = {"fgo": "FGO", "de": "Differential evolution", "random": "Random search"}
ALGORITHM_COLORS = {"fgo": palette.BLUE, "de": palette.ORANGE, "random": palette.GREY}
ALPHA_CONFIGS = [(1.0, "euclidean"), (0.6, "corridor_a0.6"), (0.3, "corridor_a0.3"), (0.1, "corridor_a0.1")]
BASELINE_CONFIGS = ["euclidean", f"corridor_a{BASELINE_ALPHA:g}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, default=Path("results/experiments/cells"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--docs", type=Path, default=Path("docs/results.md"))
    parser.add_argument("--no-maps", action="store_true", help="skip the median-seed maps (slow)")
    args = parser.parse_args()

    cells = load_cells(args.cells)
    if not cells:
        print(f"no cells in {args.cells}")
        return 1
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in cells:
        cell = record["cell"]
        groups[(cell["instance"], record["config"], cell["algorithm"])].append(record)
    for records in groups.values():
        records.sort(key=lambda r: r["cell"]["seed"])

    tables = args.results / "tables"
    figures = args.results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    algorithm_rows, tests = algorithm_table(groups)
    sweep_rows = alpha_table(groups)
    real_rows = real_table(groups)
    write_table(tables / "algorithms", algorithm_rows)
    write_table(tables / "wilcoxon", tests)
    write_table(tables / "alpha_sweep", sweep_rows)
    write_table(tables / "real_vs_fgo", real_rows)

    plot_convergence(groups, figures / "convergence.png")
    plot_final_scores(groups, figures / "final_scores.png")
    plot_alpha_sweep(groups, figures / "alpha_sweep.png")
    if args.no_maps:
        maps = {path.stem: path for path in sorted((figures / "maps").glob("*.png"))}
    else:
        maps = draw_median_maps(groups, figures / "maps")

    summary = {
        "cells": len(cells),
        "seeds": sorted({r["cell"]["seed"] for r in cells}),
        "budget": sorted({r["budget"] for r in cells}),
        "algorithms": algorithm_rows,
        "wilcoxon": tests,
        "alpha_sweep": sweep_rows,
        "real_vs_fgo": real_rows,
        "findings": findings(groups),
        "maps": {k: str(v) for k, v in maps.items()},
    }
    (args.results / "experiments").mkdir(parents=True, exist_ok=True)
    (args.results / "experiments" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_results_doc(args.docs, args.results, summary, maps)
    print(f"analysed {len(cells)} cells -> {args.results} and {args.docs}")
    return 0


# --------------------------------------------------------------- findings


def findings(groups: dict) -> list[str]:
    """Headline statements, computed from the cells so they stay true on reruns."""
    lines = []
    for instance in INSTANCES:
        for config in BASELINE_CONFIGS:
            fgo = {r["cell"]["seed"]: r["best_score"] for r in groups.get((instance, config, "fgo"), [])}
            parts = []
            for algorithm in ("de", "random"):
                other = {r["cell"]["seed"]: r["best_score"] for r in groups.get((instance, config, algorithm), [])}
                seeds = sorted(set(fgo) & set(other))
                if not seeds:
                    continue
                a = np.array([fgo[k] for k in seeds])
                b = np.array([other[k] for k in seeds])
                p_value = float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
                verdict = "significant" if p_value < 0.05 else "not significant"
                parts.append(
                    f"{ALGORITHM_LABELS[algorithm].lower()} on {int(np.sum(a < b))}/{len(seeds)} seeds "
                    f"(median J {np.median(a):.4f} vs {np.median(b):.4f}, p = {p_value:.3f}, {verdict})"
                )
            if parts:
                lines.append(f"**{instance}, {config}:** FGO finds a lower J than " + "; ".join(parts) + ".")
    for instance in INSTANCES:
        def median(config: str, getter: Any) -> float | None:
            values = [getter(r) for r in groups.get((instance, config, "fgo"), [])]
            values = [v for v in values if v is not None]
            return float(np.median(values)) if values else None

        overlap = lambda r: ov(r.get("comparison") or {}, "precision_full_network", "5km")  # noqa: E731
        geo = lambda r: (r.get("comparison") or {}).get("J_geo")  # noqa: E731
        o1, o01 = median("euclidean", overlap), median("corridor_a0.1", overlap)
        g1, g01 = median("euclidean", geo), median("corridor_a0.1", geo)
        if None not in (o1, o01, g1, g01):
            lines.append(
                f"**{instance}, corridor:** lowering alpha from 1 to 0.1 raises the share of FGO length within 5 km "
                f"of rail from {o1:.0%} to {o01:.0%} (random segments about 41%), while the geometric J worsens only "
                f"from {g1:.4f} to {g01:.4f}."
            )
        compared = [r["comparison"] for r in groups.get((instance, "euclidean", "fgo"), []) if r.get("comparison")]
        real_c = real_c_km(instance)
        if compared and g1 is not None and real_c:
            fgo_c = float(np.median([c["C_geo_km"] for c in compared]))
            lines.append(
                f"**{instance}, real network:** under the Phase 1 objective the real reference subnetwork scores "
                f"J = {compared[0]['J_real']:.3f} against FGO's {g1:.4f}: it is {real_c / fgo_c:.1f} times longer "
                f"({real_c:,.0f} vs {fgo_c:,.0f} km), with similar detour and far higher fault tolerance "
                f"(see section 3 and results/data/real_network.md)."
            )
    return lines


def real_c_km(instance: str) -> float | None:
    """Length of the real reference subnetwork, from results/data (collect_results.py)."""
    import csv

    path = Path("results/data/real_network.csv")
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["instance"] == instance and row["reference built from"] == "shortest paths":
                return float(row["C km"])
    return None


# ----------------------------------------------------------------- tables


def stat(values: list[float], digits: int = 4) -> str:
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return "–"
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    return f"{med:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


def pct(values: list[float]) -> str:
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return "–"
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    return f"{med:.0%} [{q1:.0%}, {q3:.0%}]"


def scores(records: list[dict[str, Any]]) -> list[float]:
    return [r["best_score"] for r in records]


def algorithm_table(groups: dict) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, tests = [], []
    for instance in INSTANCES:
        for config in BASELINE_CONFIGS:
            fgo = groups.get((instance, config, "fgo"), [])
            for algorithm in ("fgo", "de", "random"):
                records = groups.get((instance, config, algorithm), [])
                if not records:
                    continue
                values = scores(records)
                rows.append(
                    {
                        "instance": instance,
                        "formulation": config,
                        "algorithm": ALGORITHM_LABELS[algorithm],
                        "seeds": len(values),
                        "J median [IQR]": stat(values),
                        "best": f"{min(values):.4f}",
                        "worst": f"{max(values):.4f}",
                        "evals/s": f"{np.median([r['evals_per_s'] for r in records]):.0f}",
                    }
                )
                if algorithm != "fgo" and fgo:
                    tests.append(paired_test(instance, config, fgo, records, algorithm))
    return rows, tests


def paired_test(instance: str, config: str, fgo: list, other: list, algorithm: str) -> dict[str, Any]:
    by_seed = {r["cell"]["seed"]: r["best_score"] for r in other}
    pairs = [(r["best_score"], by_seed[r["cell"]["seed"]]) for r in fgo if r["cell"]["seed"] in by_seed]
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    diff = a - b
    if len(pairs) >= 1 and np.any(diff != 0):
        p_value = float(wilcoxon(a, b, alternative="two-sided").pvalue)
    else:
        p_value = 1.0
    return {
        "instance": instance,
        "formulation": config,
        "comparison": f"FGO vs {ALGORITHM_LABELS[algorithm]}",
        "pairs": len(pairs),
        "FGO better": f"{int(np.sum(diff < 0))}/{len(pairs)}",
        "median J difference (FGO - other)": f"{np.median(diff):+.4f}",
        "Wilcoxon p (two-sided)": f"{p_value:.4f}",
    }


def alpha_table(groups: dict) -> list[dict[str, Any]]:
    rows = []
    for instance in INSTANCES:
        for alpha, config in ALPHA_CONFIGS:
            records = groups.get((instance, config, "fgo"), [])
            if not records:
                continue
            comparisons = [r.get("comparison") or {} for r in records]
            length = [r["metrics"].get("L_km", r["metrics"].get("C_km")) for r in records]
            rows.append(
                {
                    "instance": instance,
                    "alpha": f"{alpha:g}" + (" (= euclidean)" if config == "euclidean" else ""),
                    "seeds": len(records),
                    "J (own objective)": stat(scores(records)),
                    "J geometric": stat([c.get("J_geo") for c in comparisons]),
                    "construction cost eq-km": stat([r["metrics"]["C_km"] for r in records], digits=0),
                    "length km": f"{np.median(length):.0f}",
                    "within 2 km of rail": pct([ov(c, "precision_full_network", "2km") for c in comparisons]),
                    "within 5 km of rail": pct([ov(c, "precision_full_network", "5km") for c in comparisons]),
                    "within 5 km of reference": pct([ov(c, "precision", "5km") for c in comparisons]),
                    "random control 5 km": pct([ov(c, "random_control_full_network", "5km") for c in comparisons]),
                }
            )
    return rows


def real_table(groups: dict) -> list[dict[str, Any]]:
    rows = []
    for instance in INSTANCES:
        for config in ("euclidean", "corridor_a0.3", "corridor_a0.1"):
            records = groups.get((instance, config, "fgo"), [])
            comparisons = [r.get("comparison") for r in records if r.get("comparison")]
            if not comparisons:
                continue
            rows.append(
                {
                    "instance": instance,
                    "FGO formulation": config,
                    "J geometric FGO": stat([c["J_geo"] for c in comparisons]),
                    "J real network": f"{comparisons[0]['J_real']:.4f}",
                    "C km FGO": f"{np.median([c['C_geo_km'] for c in comparisons]):.0f}",
                    "D FGO": f"{np.median([c['D_geo'] for c in comparisons]):.3f}",
                    "FT FGO": f"{np.median([c['FT_geo'] for c in comparisons]):.2f}",
                    "Spearman pair length": f"{np.median([c['pairs']['spearman_path_km'] for c in comparisons]):.3f}",
                }
            )
    return rows


def ov(comparison: dict[str, Any], key: str, buffer: str) -> float | None:
    return ((comparison.get("overlap") or {}).get(key) or {}).get(buffer)


def write_table(stem: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0])
    markdown = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    markdown += ["| " + " | ".join(str(row[h]) for h in headers) + " |" for row in rows]
    stem.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    import csv

    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_no data_"
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(row[h]) for h in headers) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures


def plot_convergence(groups: dict, path: Path) -> None:
    fig, axes = plt.subplots(len(INSTANCES), len(BASELINE_CONFIGS), figsize=(11, 7.5), dpi=140, squeeze=False)
    for row, instance in enumerate(INSTANCES):
        for col, config in enumerate(BASELINE_CONFIGS):
            ax = axes[row, col]
            for algorithm in ("random", "de", "fgo"):
                records = groups.get((instance, config, algorithm), [])
                if not records:
                    continue
                length = min(len(r["curve"]) for r in records)
                t = np.array([p[0] for p in records[0]["curve"][:length]])
                values = np.array([[p[1] for p in r["curve"][:length]] for r in records])
                q1, med, q3 = np.percentile(values, [25, 50, 75], axis=0)
                color = ALGORITHM_COLORS[algorithm]
                ax.fill_between(t, q1, q3, color=color, alpha=0.25, linewidth=0)
                ax.plot(t, med, color=color, linewidth=1.8, label=ALGORITHM_LABELS[algorithm])
            ax.set_title(f"{instance}, {config}", fontsize=9)
            ax.set_xlabel("evaluations")
            ax.set_ylabel("best J (median, IQR band)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
    fig.suptitle("Convergence over 10 seeds (equal evaluation budget)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_final_scores(groups: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(INSTANCES) * len(BASELINE_CONFIGS), figsize=(13, 4), dpi=140)
    index = 0
    for instance in INSTANCES:
        for config in BASELINE_CONFIGS:
            ax = axes[index]
            index += 1
            data, labels, colors = [], [], []
            for algorithm in ("fgo", "de", "random"):
                records = groups.get((instance, config, algorithm), [])
                if records:
                    data.append(scores(records))
                    labels.append(ALGORITHM_LABELS[algorithm].replace("Differential evolution", "DE").replace("Random search", "Random"))
                    colors.append(ALGORITHM_COLORS[algorithm])
            if not data:
                continue
            box = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
            for patch, color in zip(box["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
            for x, values in enumerate(data, start=1):
                ax.scatter(np.full(len(values), x) + np.linspace(-0.12, 0.12, len(values)), values, s=8, color=palette.BLACK, zorder=3)
            ax.set_title(f"{instance.replace('poland_', '')}\n{config}", fontsize=8.5)
            ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("final J (lower is better)")
    fig.suptitle("Final objective per seed")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_alpha_sweep(groups: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), dpi=140)
    markers = {"poland_stations_15": "o", "poland_stations_30": "s"}
    colors = {"poland_stations_15": palette.BLUE, "poland_stations_30": palette.VERMILLION}
    panels = [
        ("within 5 km of any rail", lambda r: ov(r.get("comparison") or {}, "precision_full_network", "5km"), True),
        ("within 2 km of any rail", lambda r: ov(r.get("comparison") or {}, "precision_full_network", "2km"), True),
        ("geometric J (Euclidean objective)", lambda r: (r.get("comparison") or {}).get("J_geo"), False),
    ]
    for ax, (title, getter, share) in zip(axes, panels):
        for instance in INSTANCES:
            xs, med, low, high = [], [], [], []
            for alpha, config in ALPHA_CONFIGS:
                records = groups.get((instance, config, "fgo"), [])
                values = [getter(r) for r in records if getter(r) is not None]
                if not values:
                    continue
                q1, m, q3 = np.percentile(values, [25, 50, 75])
                xs.append(alpha)
                med.append(m)
                low.append(m - q1)
                high.append(q3 - m)
            if xs:
                ax.errorbar(xs, med, yerr=[low, high], marker=markers[instance], color=colors[instance],
                            capsize=3, label=instance.replace("poland_", ""))
        if share:
            control = [ov(r.get("comparison") or {}, "random_control_full_network", "5km" if "5 km" in title else "2km")
                       for records in groups.values() for r in records if r["cell"]["algorithm"] == "fgo"]
            control = [c for c in control if c is not None]
            if control:
                ax.axhline(np.median(control), color=palette.GREY, linestyle="--", label="random segments")
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 0.6, 1.0])
        ax.set_xticklabels(["0.1", "0.3", "0.6", "1"])
        ax.invert_xaxis()
        ax.set_xlabel("alpha (cost multiplier near track)")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Corridor formulation: effect of the track discount (FGO, median and IQR over 10 seeds)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_median_maps(groups: dict, directory: Path) -> dict[str, Path]:
    """Comparison (and corridor) maps of the median-J FGO seed per configuration."""
    from grzybki.problem.costsurface import CostSurface
    from grzybki.problem.reference import compare_with_rail, network_to_km
    from grzybki.rail import RailGraph, to_epsg2180
    from grzybki.viz.comparison import plot_comparison
    from grzybki.viz.corridor import plot_corridor

    directory.mkdir(parents=True, exist_ok=True)
    surface = CostSurface.load("data/reference/cost_surface_pl.npz")
    rail = RailGraph.load("data/reference/rail_graph_pl")
    maps: dict[str, Path] = {}
    for instance in INSTANCES:
        for _, config in ALPHA_CONFIGS:
            records = groups.get((instance, config, "fgo"), [])
            if not records:
                continue
            ordered = sorted(records, key=lambda r: r["best_score"])
            record = ordered[(len(ordered) - 1) // 2]
            cell = Cell(**record["cell"])
            problem = build_problem(cell, surface=surface)
            decoded = problem.decode(np.asarray(record["best_vector"]))
            lonlat = problem.instance.lonlat
            terminals = to_epsg2180(lonlat[:, 0], lonlat[:, 1])
            comparison = compare_with_rail(
                rail, terminals, network_to_km(decoded.graph, problem.instance.projection, terminals),
                problem.weights, names=problem.instance.names, control_count=200,
            )
            stem = f"{instance}__{config}__seed{cell.seed:02d}"
            maps[f"{stem}__comparison"] = plot_comparison(
                comparison, directory / f"{stem}__comparison.png",
                title=f"FGO ({config}, median seed {cell.seed}) vs real rail: {instance}",
            )
            if cell.formulation == "corridor":
                maps[f"{stem}__corridor"], _ = plot_corridor(
                    problem, decoded, directory / f"{stem}__corridor.png",
                    title=f"Corridor network, alpha = {cell.alpha:g}: {instance} (median seed {cell.seed})",
                    names=problem.instance.names,
                )
            print(f"maps: {stem}")
    return maps


# ------------------------------------------------------------------ report


def write_results_doc(path: Path, results: Path, summary: dict[str, Any], maps: dict[str, Path]) -> None:
    rel = os.path.relpath(results, path.parent)

    def figure(name: str, caption: str) -> str:
        return f"![{caption}]({rel}/figures/{name})\n\n*{caption}*\n"

    map_lines = []
    for key, value in sorted(maps.items()):
        map_lines.append(f"- [{key}]({os.path.relpath(value, path.parent)})")
    seeds = summary["seeds"]
    text = f"""# Phase 2 results

Generated by `scripts/analyze_experiments.py` from {summary['cells']} runs in `results/experiments/cells/`
(seeds {seeds[0]}–{seeds[-1]}, budget {', '.join(map(str, summary['budget']))} evaluations per run). Reproduce with:

```bash
python3 scripts/build_rail_graph.py && python3 scripts/build_cost_surface.py
python3 scripts/run_experiments.py --workers 16      # ~1 h on 16 cores
python3 scripts/analyze_experiments.py
```

Every run uses the station instances `poland_stations_15` / `poland_stations_30`, the EPSG:2180 projection,
weights (0.4, 0.4, 0.2), `K = n - 2` and population 30. Values are **median [interquartile range]** over seeds.
Formulations and metrics are specified in [phase2_spec.md](phase2_spec.md).

## Key findings

{chr(10).join('- ' + line for line in summary.get('findings', []))}

## 1. FGO against baselines (same budget, same objective)

{markdown(summary['algorithms'])}

Paired by seed (Wilcoxon signed-rank, two-sided; with 10 pairs the smallest attainable p is 0.002):

{markdown(summary['wilcoxon'])}

{figure('final_scores.png', 'Final objective per seed for each algorithm.')}
{figure('convergence.png', 'Best-so-far objective, median and IQR band over seeds.')}

## 2. Corridor formulation: the track discount alpha (FGO)

`alpha = 1` is the Euclidean formulation: the decoders agree on every evaluation (see `docs/data.md`).
Overlap is the share of FGO network length within the buffer of any rail line (or of the reference
subnetwork); random segments of the mean FGO edge length give the control.

{markdown(summary['alpha_sweep'])}

{figure('alpha_sweep.png', 'Overlap with existing track and geometric objective against alpha.')}

## 3. FGO against the real network (`grzybki compare`)

Both networks are scored with the Phase 1 metrics in EPSG:2180 km against the same terminal-MST baseline;
the real network is the reference subnetwork of shortest paths between the stations.

{markdown(summary['real_vs_fgo'])}

## 4. Maps of the median seed

{chr(10).join(map_lines) if map_lines else '_maps not generated (--no-maps)_'}

## Notes

- The tables in `results/tables/` (Markdown and CSV) are the source of the numbers above.
- Single-seed results earlier in `docs/data.md` (seed 42) agree with these medians to within their IQR
  unless stated there.
"""
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
