from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click
import numpy as np

from .config import FGOConfig, ObjectiveWeights
from .export.schema import (
    SCHEMA_VERSION,
    manifest_payload,
    summary_payload,
    read_json,
    to_jsonable,
    upgrade_manifest,
    utc_now,
    write_json,
)
from .export.writer import RunWriter, load_run
from .fgo.optimizer import FGOOptimizer, load_checkpoint
from .problem.comparison import load_geojson_lines, project_lines
from .problem.decoder import NetworkProblem
from .problem.instance import Instance
from .viz import (
    build_basemap,
    plot_convergence,
    plot_decoded,
    plot_metrics,
    write_animation,
    write_report,
)


def run_optimize(
    instance_path: str,
    out_dir: str | None,
    *,
    seed: int = 42,
    population_size: int = 30,
    max_evals: int = 20_000,
    K: int | None = None,
    M: float = 0.6,
    Ep: float = 0.7,
    R: float = 0.9,
    w1: float = 0.4,
    w2: float = 0.4,
    w3: float = 0.2,
    projection: str = "epsg2180",
    nutrient_mode: str = "fitness",
    snapshot_interval: int = 100,
    checkpoint_interval: int = 1_000,
    save_vectors: bool = False,
    resume: str | None = None,
    problem_kind: str = "euclidean",
    cost_surface: str = "data/reference/cost_surface_pl.npz",
    alpha: float = 0.3,
    corridor_radius_km: float = 1.0,
    neighbours: int | None = 10,
) -> None:
    resolved_instance_path = _resolve_instance_path(instance_path)
    instance = Instance.from_json(resolved_instance_path)
    if problem_kind == "corridor" and projection != "epsg2180":
        click.echo("note: the corridor problem uses the epsg2180 projection", err=True)
        projection = "epsg2180"
    try:
        instance.project(method=projection)
    except RuntimeError as error:
        raise click.ClickException(str(error)) from error
    resolved_seed = _resolve_seed(seed)

    steiner_count = instance.n - 2 if K is None else K
    if steiner_count < 0:
        raise click.ClickException("K must be non-negative")
    weights = ObjectiveWeights(w1=w1, w2=w2, w3=w3)
    problem: Any
    if problem_kind == "euclidean":
        problem = NetworkProblem(instance, steiner_count, weights)
    elif problem_kind == "corridor":
        from .problem.corridor import CorridorProblem
        from .problem.costsurface import CostSurface

        try:
            surface = CostSurface.load(cost_surface)
        except FileNotFoundError as error:
            raise click.ClickException(
                f"cost surface not found: {cost_surface} (run scripts/build_cost_surface.py)"
            ) from error
        try:
            problem = CorridorProblem(
                instance,
                steiner_count,
                surface,
                weights,
                alpha=alpha,
                radius_km=corridor_radius_km,
                neighbours=neighbours,
                surface_path=str(Path(cost_surface).resolve()),
            )
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    else:
        raise click.ClickException(f"unknown problem kind {problem_kind!r}")
    config = FGOConfig(
        population_size=population_size,
        max_evals=max_evals,
        M=M,
        Ep=Ep,
        R=R,
        seed=resolved_seed,
        nutrient_mode=nutrient_mode,
        snapshot_interval=snapshot_interval,
        checkpoint_interval=checkpoint_interval,
        save_vectors=save_vectors,
    )

    resume_state = None
    resume_run_dir: Path | None = None
    if resume is not None:
        checkpoint_dir, resume_run_dir = _resolve_resume(resume)
        resume_state = load_checkpoint(checkpoint_dir)

    run_dir = _resolve_run_dir(out_dir, resume_run_dir, instance.name, resolved_seed)
    append = (
        resume_run_dir is not None
        and run_dir.resolve() == resume_run_dir.resolve()
    )

    extra = {
        "instance_path": str(resolved_instance_path.resolve()),
        "instance": instance.to_dict(),
        "resolved_seed": resolved_seed,
    }
    manifest = manifest_payload(
        instance=instance,
        problem=problem,
        config=config,
        extra=extra,
    )

    if resume_run_dir is not None:
        _check_resume_matches(resume_run_dir, manifest)

    start_evals = resume_state.t if resume_state is not None else 0
    remaining_evals = max(max_evals - start_evals, 0)

    writer = RunWriter(run_dir, manifest, append=append)
    try:
        def _show_item(record: dict[str, Any] | None) -> str | None:
            if record is None:
                return None
            return f"best J = {record['best_score']:.4f}"

        with click.progressbar(
            length=remaining_evals,
            label=f"optimizing {instance.name}",
            item_show_func=_show_item,
            file=sys.stderr,
        ) as bar:

            def _on_evaluation(record: dict[str, Any]) -> None:
                writer.append_history(record)
                bar.update(1, current_item=record)

            optimizer = FGOOptimizer(
                problem.evaluate,
                problem.dimension,
                config,
                checkpoint_dir=writer.checkpoint_dir,
                on_evaluation=_on_evaluation,
                on_snapshot=writer.append_snapshot,
            )
            result = optimizer.run(resume=resume_state)
        decoded = problem.decode(result.best_vector)
        best_payload = {
            "schema_version": SCHEMA_VERSION,
            "created_at": utc_now(),
            "best_score": result.best_score,
            "best_vector": result.best_vector,
            "best": decoded.to_dict(),
            "config": result.config.to_dict(),
        }
        writer.write_best(best_payload)
        writer.write_summary(summary_payload(result=result))
    finally:
        writer.close()

    click.echo(f"best J = {result.best_score:.6f}")
    click.echo(f"evaluations = {result.evaluations}")
    click.echo(f"runtime = {result.runtime:.2f} s")
    click.echo(f"run = {run_dir}")


def run_visualize(
    run_dir: str,
    out_dir: str | None,
    *,
    animation: bool = True,
    animation_format: str = "gif",
    fps: int = 10,
    dpi: int = 140,
    reference: str | None = None,
    report: bool = True,
    labels: bool = True,
    outline: bool = True,
) -> None:
    try:
        artifacts = load_run(run_dir)
    except ValueError as error:
        raise click.ClickException(f"cannot read run {run_dir}: {error}") from error
    manifest = artifacts.manifest
    summary = artifacts.summary
    best = artifacts.best
    if best is None and summary is None:
        raise click.ClickException("run has no best solution or summary")

    instance = _instance_from_manifest(manifest)
    problem = _problem_from_manifest(manifest, instance)

    decoded = problem.decode(_best_vector(best, summary))

    output = Path(out_dir) if out_dir is not None else Path(run_dir) / "figures"
    output.mkdir(parents=True, exist_ok=True)
    images: dict[str, Path] = {}

    if artifacts.history:
        images["Convergence"] = plot_convergence(
            artifacts.history,
            output / "convergence.png",
            snapshots=artifacts.snapshots,
            title=f"FGO convergence: {instance.name}",
        )
        try:
            images["Metrics"] = plot_metrics(
                artifacts.history,
                output / "metrics.png",
                title=f"Network metrics: {instance.name}",
            )
        except ValueError:
            pass

    reference_payload = None
    if reference is not None:
        lines = load_geojson_lines(reference)
        if instance.projection is not None:
            lines = project_lines(instance.projection, lines)
        reference_payload = _reference_payload(lines)
        if reference_payload is None:
            raise click.ClickException("reference file contains no line features")

    basemap = build_basemap(instance, labels=labels, outline=outline)
    images["Network"] = plot_decoded(
        decoded,
        output / "network.png",
        title=f"Best network: {instance.name}",
        reference=reference_payload,
        basemap=basemap,
        dpi=dpi,
    )
    corridor_summary = None
    if problem.kind == "corridor":
        from .viz.corridor import plot_corridor

        images["Corridor"], corridor_summary = plot_corridor(
            problem,
            decoded,
            output / "corridor.png",
            title=f"Corridor network: {instance.name} (alpha = {problem.alpha:g})",
            labels=labels,
            names=instance.names,
            dpi=dpi,
        )
        write_json(output / "corridor.json", corridor_summary)

    if animation:
        if not artifacts.snapshots:
            raise click.ClickException("run contains no snapshots for animation")
        if animation_format not in {"gif", "mp4"}:
            raise click.ClickException("animation format must be gif or mp4")
        images["Animation"] = write_animation(
            problem,
            artifacts.snapshots,
            output / f"animation.{animation_format}",
            fps=fps,
            dpi=dpi,
            basemap=basemap,
        )

    comparison = None
    comparison_json = Path(run_dir) / "comparison.json"
    if comparison_json.exists():
        comparison = read_json(comparison_json)
        comparison_png = Path(run_dir) / "figures" / "comparison.png"
        if comparison_png.exists():
            images["Comparison with real rail"] = comparison_png.resolve()

    if report:
        images["Report"] = write_report(
            output / "report.html",
            manifest=manifest,
            summary=summary,
            best=best,
            images={k: v for k, v in images.items() if k != "Report"},
            title=f"FGO run: {instance.name}",
            comparison=comparison,
            corridor=corridor_summary,
        )

    for label, path in images.items():
        click.echo(f"{label}: {path}")


def run_compare(
    run_dir: str,
    rail_graph: str,
    out: str | None,
    *,
    figure: bool = True,
    buffers: tuple[float, ...] = (2.0, 5.0, 10.0),
    node_radius_m: float = 500.0,
    path_weight: str = "length_km",
    seed: int = 0,
    labels: bool = True,
    dpi: int = 140,
) -> None:
    from .problem.reference import compare_with_rail, network_to_km
    from .rail import RailGraph, to_epsg2180
    from .viz.comparison import plot_comparison

    try:
        artifacts = load_run(run_dir)
    except ValueError as error:
        raise click.ClickException(f"cannot read run {run_dir}: {error}") from error
    instance = _instance_from_manifest(artifacts.manifest)
    problem = _problem_from_manifest(artifacts.manifest, instance)
    if not all(terminal.has_lonlat for terminal in instance.terminals):
        raise click.ClickException("compare needs an instance with lon/lat terminals")
    if instance.projection is None:
        raise click.ClickException("run instance has no projection")
    decoded = problem.decode(_best_vector(artifacts.best, artifacts.summary))

    try:
        rail = RailGraph.load(rail_graph)
    except FileNotFoundError as error:
        raise click.ClickException(
            f"rail graph not found: {rail_graph} (run scripts/build_rail_graph.py)"
        ) from error
    try:
        lonlat = instance.lonlat
        terminal_xy_m = to_epsg2180(lonlat[:, 0], lonlat[:, 1])
        fgo_km = network_to_km(decoded.graph, instance.projection, terminal_xy_m)
        comparison = compare_with_rail(
            rail,
            terminal_xy_m,
            fgo_km,
            problem.weights,
            names=instance.names,
            buffers_km=buffers,
            path_weight=path_weight,
            node_radius_m=node_radius_m,
            seed=seed,
        )
    except (RuntimeError, ValueError) as error:
        raise click.ClickException(str(error)) from error

    payload = {
        "schema_version": 1,
        "created_at": utc_now(),
        "run_dir": str(run_dir),
        "instance": instance.name,
        "rail_graph": {
            "path": str(rail_graph),
            "osm_timestamp": rail.metadata.get("osm_timestamp"),
            "total_km": rail.total_km,
            "attribution": rail.metadata.get("attribution"),
        },
        "J_run": decoded.score,
        **comparison.to_dict(),
    }
    out_path = Path(out) if out is not None else Path(run_dir) / "comparison.json"
    write_json(out_path, payload)
    click.echo(f"comparison: {out_path}")
    if figure:
        figure_path = plot_comparison(
            comparison,
            Path(run_dir) / "figures" / "comparison.png",
            title=f"FGO vs real rail: {instance.name}",
            labels=labels,
            dpi=dpi,
        )
        click.echo(f"figure: {figure_path}")

    fgo, real = comparison.fgo_metrics, comparison.real_metrics
    click.echo(f"{'':6s}{'FGO':>9s}{'real':>9s}")
    for label, a, b, fmt in [
        ("J", fgo.objective, real.objective, ".4f"),
        ("C km", fgo.cost, real.cost, ".0f"),
        ("D", fgo.detour, real.detour, ".4f"),
        ("FT", fgo.fault_tolerance, real.fault_tolerance, ".4f"),
    ]:
        click.echo(f"{label:6s}{a:9{fmt}}{b:9{fmt}}")
    overlap = comparison.overlap
    for key, share in overlap["precision"].items():
        control = overlap["random_control"].get(key)
        control_text = "n/a" if control is None else f"{control:.0%}"
        click.echo(
            f"FGO length within {key} of real: {share:.0%} "
            f"(random {control_text}); real within {key} of FGO: "
            f"{overlap['recall'][key]:.0%}"
        )


_RESUME_PROBLEM_KEYS = ("kind", "n", "K", "weights", "alpha", "radius_km", "neighbours")


def _check_resume_matches(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Refuse to resume when the instance, projection or problem changed."""
    path = Path(run_dir) / "manifest.json"
    if not path.exists():
        return
    try:
        old = upgrade_manifest(read_json(path))
    except ValueError as error:
        raise click.ClickException(f"cannot resume {run_dir}: {error}") from error
    new = to_jsonable(manifest)
    problems = []

    def terminals(data: dict[str, Any]) -> list[tuple[Any, ...]]:
        items = ((data.get("extra") or {}).get("instance") or {}).get("terminals") or []
        return [
            (t.get("name"), *(round(float(t[k]), 9) for k in ("lon", "lat", "x", "y") if t.get(k) is not None))
            for t in items
        ]

    old_terminals = terminals(old)
    if old_terminals and old_terminals != terminals(new):
        problems.append("terminals differ (the instance file changed?)")
    old_method = ((old.get("instance") or {}).get("projection") or {}).get("method")
    new_method = ((new.get("instance") or {}).get("projection") or {}).get("method")
    if old_method and old_method != new_method:
        problems.append(f"projection {new_method!r} differs from the run's {old_method!r} (use --projection {old_method})")
    for key in _RESUME_PROBLEM_KEYS:
        if key in old["problem"] and old["problem"].get(key) != new["problem"].get(key):
            problems.append(f"problem.{key} {new['problem'].get(key)!r} differs from the run's {old['problem'].get(key)!r}")
    if problems:
        raise click.ClickException(f"cannot resume {run_dir}: " + "; ".join(problems))


def _best_vector(best: dict[str, Any] | None, summary: dict[str, Any] | None) -> np.ndarray:
    vector = best.get("best_vector") if best is not None else None
    if vector is None and summary is not None:
        vector = summary.get("best_vector")
    if vector is None:
        raise click.ClickException("run does not contain a best vector")
    return np.asarray(vector, dtype=float)


def _resolve_instance_path(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    candidate = Path("data") / "instances" / f"{value}.json"
    if candidate.exists():
        return candidate
    raise click.ClickException(
        f"instance not found: {value} (tried {path} and {candidate})"
    )


def _resolve_seed(seed: int) -> int:
    if seed >= 0:
        return seed
    return int(np.random.SeedSequence().entropy)


def _resolve_run_dir(
    out_dir: str | None,
    resume_run_dir: Path | None,
    instance_name: str,
    seed: int,
) -> Path:
    if out_dir is not None:
        return Path(out_dir)
    if resume_run_dir is not None:
        return resume_run_dir
    return Path("runs") / f"{instance_name}_seed{seed}"


def _resolve_resume(resume: str) -> tuple[Path, Path]:
    path = Path(resume)
    if (path / "state.npz").exists():
        return path, path.parent if path.name == "checkpoints" else path
    if (path / "checkpoints" / "state.npz").exists():
        return path / "checkpoints", path
    raise click.ClickException(
        "resume path must contain state.npz or checkpoints/state.npz"
    )


def _instance_from_manifest(manifest: dict[str, Any]) -> Instance:
    extra = manifest.get("extra", {})
    instance_data = extra.get("instance")
    if isinstance(instance_data, dict):
        instance = Instance.from_dict(instance_data)
    else:
        instance_path = extra.get("instance_path")
        if not instance_path:
            raise click.ClickException("manifest does not contain instance data")
        instance = Instance.from_json(instance_path)
    if not all(terminal.has_xy for terminal in instance.terminals):
        projection = manifest.get("instance", {}).get("projection", {})
        # Manifests without a stored projection predate the epsg2180 default.
        instance.project(method=projection.get("method", "equirectangular"))
    return instance


def _problem_from_manifest(manifest: dict[str, Any], instance: Instance) -> Any:
    """Rebuild the run's problem; ``manifest`` must come from ``load_run``."""
    problem_data = manifest["problem"]
    kind = problem_data["kind"]
    if kind == NetworkProblem.kind:
        return NetworkProblem.from_dict(problem_data, instance)
    if kind == "corridor":
        from .problem.corridor import CorridorProblem

        try:
            return CorridorProblem.from_dict(problem_data, instance)
        except FileNotFoundError as error:
            path = (problem_data.get("cost_surface") or {}).get("path")
            raise click.ClickException(
                f"cost surface of this run not found: {path} (run scripts/build_cost_surface.py)"
            ) from error
        except (KeyError, ValueError) as error:
            raise click.ClickException(f"invalid corridor problem in manifest: {error}") from error
    raise click.ClickException(f"unsupported problem kind {kind!r}")


def _reference_payload(lines: list[np.ndarray]) -> dict[str, Any] | None:
    points = []
    edges = []
    offset = 0
    for line in lines:
        line = np.asarray(line, dtype=float)
        if len(line) < 2:
            continue
        points.append(line)
        edges.extend((offset + index, offset + index + 1) for index in range(len(line) - 1))
        offset += len(line)
    if not points:
        return None
    return {
        "points": np.vstack(points),
        "edges": edges,
        "label": "reference rail",
        "color": "#7f7f7f",
        "linewidth": 0.8,
        "alpha": 0.5,
        "size": 2,
    }
