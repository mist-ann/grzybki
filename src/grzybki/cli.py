import click

from . import __version__


@click.group()
@click.version_option(__version__, prog_name="grzybki")
def main() -> None:
    pass


@main.command()
@click.argument("instance_arg", required=False, type=click.Path(dir_okay=False))
@click.option(
    "--instance",
    "instance_opt",
    type=click.Path(dir_okay=False),
    default=None,
    help="Instance path or a name under data/instances.",
)
@click.option("--out", "out_dir", type=click.Path(file_okay=False), default=None)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--population", "population_size", type=int, default=30, show_default=True)
@click.option("--max-evals", type=int, default=20_000, show_default=True)
@click.option("--K", "K", type=int, default=None)
@click.option("--M", "M", type=float, default=0.6, show_default=True)
@click.option("--Ep", "Ep", type=float, default=0.7, show_default=True)
@click.option("--R", "R", type=float, default=0.9, show_default=True)
@click.option("--w1", type=float, default=0.4, show_default=True)
@click.option("--w2", type=float, default=0.4, show_default=True)
@click.option("--w3", type=float, default=0.2, show_default=True)
@click.option(
    "--projection",
    type=click.Choice(["equirectangular", "epsg2180"]),
    default="epsg2180",
    show_default=True,
)
@click.option(
    "--nutrient-mode",
    type=click.Choice(["fitness", "inverse"]),
    default="fitness",
    show_default=True,
)
@click.option("--snapshot-interval", type=int, default=100, show_default=True)
@click.option("--checkpoint-interval", type=int, default=1_000, show_default=True)
@click.option("--save-vectors", is_flag=True, help="Include candidate vectors in history.")
@click.option(
    "--resume",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Resume from a run directory or checkpoint directory.",
)
@click.option(
    "--problem",
    "problem_kind",
    type=click.Choice(["euclidean", "corridor"]),
    default="euclidean",
    show_default=True,
    help="Formulation: Phase 1 Euclidean, or corridor-aware construction cost.",
)
@click.option(
    "--cost-surface",
    default="data/reference/cost_surface_pl.npz",
    show_default=True,
    help="Corridor problem: raster from scripts/build_cost_surface.py.",
)
@click.option(
    "--alpha",
    type=float,
    default=0.3,
    show_default=True,
    help="Corridor problem: cost multiplier near existing track (1 = Phase 1).",
)
@click.option(
    "--corridor-radius",
    "corridor_radius_km",
    type=float,
    default=1.0,
    show_default=True,
    help="Corridor problem: distance from track (km) that gets the alpha discount.",
)
@click.option(
    "--corridor-neighbours",
    "neighbours",
    type=int,
    default=10,
    show_default=True,
    help="Corridor problem: MST candidates are Delaunay edges plus this many nearest "
    "neighbours per point; 0 uses all pairs.",
)
def optimize(
    instance_arg: str | None,
    instance_opt: str | None,
    out_dir: str | None,
    seed: int,
    population_size: int,
    max_evals: int,
    K: int | None,
    M: float,
    Ep: float,
    R: float,
    w1: float,
    w2: float,
    w3: float,
    projection: str,
    nutrient_mode: str,
    snapshot_interval: int,
    checkpoint_interval: int,
    save_vectors: bool,
    resume: str | None,
    problem_kind: str,
    cost_surface: str,
    alpha: float,
    corridor_radius_km: float,
    neighbours: int,
) -> None:
    from .commands import run_optimize

    instance = instance_arg or instance_opt
    if instance is None:
        raise click.UsageError("INSTANCE or --instance is required")

    run_optimize(
        instance,
        out_dir,
        seed=seed,
        population_size=population_size,
        max_evals=max_evals,
        K=K,
        M=M,
        Ep=Ep,
        R=R,
        w1=w1,
        w2=w2,
        w3=w3,
        projection=projection,
        nutrient_mode=nutrient_mode,
        snapshot_interval=snapshot_interval,
        checkpoint_interval=checkpoint_interval,
        save_vectors=save_vectors,
        resume=resume,
        problem_kind=problem_kind,
        cost_surface=cost_surface,
        alpha=alpha,
        corridor_radius_km=corridor_radius_km,
        neighbours=None if neighbours <= 0 else neighbours,
    )


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--out", "out_dir", type=click.Path(file_okay=False), default=None)
@click.option(
    "--animation/--no-animation",
    default=True,
    show_default=True,
    help="Write a GIF or MP4 animation.",
)
@click.option(
    "--animation-format",
    type=click.Choice(["gif", "mp4"]),
    default="gif",
    show_default=True,
)
@click.option("--fps", type=int, default=10, show_default=True)
@click.option("--dpi", type=int, default=140, show_default=True)
@click.option(
    "--reference",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Optional GeoJSON reference rail lines.",
)
@click.option("--report/--no-report", default=True, show_default=True)
@click.option(
    "--labels/--no-labels",
    default=True,
    show_default=True,
    help="Label terminals with their names.",
)
@click.option(
    "--outline/--no-outline",
    default=True,
    show_default=True,
    help="Draw the country border when a bundled outline matches the instance.",
)
def visualize(
    run_dir: str,
    out_dir: str | None,
    animation: bool,
    animation_format: str,
    fps: int,
    dpi: int,
    reference: str | None,
    report: bool,
    labels: bool,
    outline: bool,
) -> None:
    from .commands import run_visualize

    run_visualize(
        run_dir,
        out_dir,
        animation=animation,
        animation_format=animation_format,
        fps=fps,
        dpi=dpi,
        reference=reference,
        report=report,
        labels=labels,
        outline=outline,
    )


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--rail-graph",
    default="data/reference/rail_graph_pl",
    show_default=True,
    help="Prefix of the rail graph built by scripts/build_rail_graph.py.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False),
    default=None,
    help="Output JSON (default: RUN_DIR/comparison.json).",
)
@click.option("--figure/--no-figure", default=True, show_default=True)
@click.option(
    "--buffer",
    "buffers",
    type=float,
    multiple=True,
    default=(2.0, 5.0, 10.0),
    show_default=True,
    help="Buffer distance in km for overlap shares; repeat for several.",
)
@click.option(
    "--node-radius",
    "node_radius_m",
    type=float,
    default=500.0,
    show_default=True,
    help="Snap a terminal to an existing rail node within this many metres.",
)
@click.option(
    "--path-weight",
    type=click.Choice(["length_km", "time_h"]),
    default="length_km",
    show_default=True,
    help="Shortest paths that define the reference subnetwork.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Seed of the random-segment control.")
@click.option("--labels/--no-labels", default=True, show_default=True)
@click.option("--dpi", type=int, default=140, show_default=True)
def compare(
    run_dir: str,
    rail_graph: str,
    out: str | None,
    figure: bool,
    buffers: tuple[float, ...],
    node_radius_m: float,
    path_weight: str,
    seed: int,
    labels: bool,
    dpi: int,
) -> None:
    """Compare a run's best network with the real rail network."""
    from .commands import run_compare

    run_compare(
        run_dir,
        rail_graph,
        out,
        figure=figure,
        buffers=buffers,
        node_radius_m=node_radius_m,
        path_weight=path_weight,
        seed=seed,
        labels=labels,
        dpi=dpi,
    )
