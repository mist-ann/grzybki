import json
from pathlib import Path

from click.testing import CliRunner

from grzybki.cli import main
from grzybki.export.writer import load_run
from grzybki.problem import Instance


def _make_instance(path: Path) -> Path:
    instance = Instance.from_xy(
        "tiny",
        [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        names=["A", "B", "C", "D"],
        source="test",
        license="CC0-1.0",
    )
    instance.save(path)
    return path


def test_optimize_and_visualize_end_to_end(tmp_path) -> None:
    instance_path = _make_instance(tmp_path / "tiny.json")
    run_dir = tmp_path / "run"
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "optimize",
            str(instance_path),
            "--out",
            str(run_dir),
            "--seed",
            "7",
            "--population",
            "8",
            "--max-evals",
            "20",
            "--K",
            "2",
            "--snapshot-interval",
            "5",
            "--checkpoint-interval",
            "10",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "best J" in result.output
    for name in [
        "manifest.json",
        "summary.json",
        "best.json",
        "history.jsonl",
        "snapshots.jsonl",
        "checkpoints/state.npz",
        "checkpoints/state.json",
    ]:
        assert (run_dir / name).exists(), name

    artifacts = load_run(run_dir)
    assert len(artifacts.history) == 20
    assert artifacts.snapshots
    assert artifacts.best is not None
    assert artifacts.manifest["schema_version"] == 2
    assert artifacts.manifest["problem"]["kind"] == "euclidean"
    assert artifacts.manifest["extra"]["instance"]["name"] == "tiny"
    assert len(artifacts.best["best"]["graph"]["edges"]) > 0

    figures = tmp_path / "figures"
    result = runner.invoke(
        main,
        [
            "visualize",
            str(run_dir),
            "--out",
            str(figures),
            "--animation",
            "--fps",
            "2",
            "--dpi",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    for name in [
        "convergence.png",
        "metrics.png",
        "network.png",
        "animation.gif",
        "report.html",
    ]:
        assert (figures / name).exists(), name
    report = (figures / "report.html").read_text(encoding="utf-8")
    assert "FGO run: tiny" in report


def test_resume_appends_history(tmp_path) -> None:
    instance_path = _make_instance(tmp_path / "tiny.json")
    run_dir = tmp_path / "run"
    runner = CliRunner()
    common = [
        "optimize",
        str(instance_path),
        "--out",
        str(run_dir),
        "--population",
        "8",
        "--K",
        "2",
        "--snapshot-interval",
        "5",
        "--checkpoint-interval",
        "10",
    ]
    result = runner.invoke(main, common + ["--seed", "3", "--max-evals", "20"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        main,
        common + ["--seed", "3", "--max-evals", "24", "--resume", str(run_dir)],
    )
    assert result.exit_code == 0, result.output
    artifacts = load_run(run_dir)
    assert len(artifacts.history) == 24
    assert artifacts.summary is not None
    assert artifacts.summary["evaluations"] == 24


def test_visualize_reference_geojson(tmp_path) -> None:
    instance_path = _make_instance(tmp_path / "tiny.json")
    run_dir = tmp_path / "run"
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "optimize",
            str(instance_path),
            "--out",
            str(run_dir),
            "--population",
            "8",
            "--max-evals",
            "12",
            "--K",
            "2",
            "--snapshot-interval",
            "4",
        ],
    )
    assert result.exit_code == 0, result.output

    reference = tmp_path / "reference.geojson"
    reference.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[0.0, 0.0], [1.0, 1.0]],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    figures = tmp_path / "figures"
    result = runner.invoke(
        main,
        [
            "visualize",
            str(run_dir),
            "--out",
            str(figures),
            "--reference",
            str(reference),
            "--no-report",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (figures / "network.png").exists()
    assert not (figures / "report.html").exists()


def test_instance_option_and_name_resolution(tmp_path) -> None:
    instance_path = _make_instance(tmp_path / "tiny.json")
    runner = CliRunner()

    result = runner.invoke(
        main,
        [
            "optimize",
            "--instance",
            str(instance_path),
            "--out",
            str(tmp_path / "run_path"),
            "--population",
            "8",
            "--max-evals",
            "10",
            "--K",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "run_path" / "best.json").exists()

    result = runner.invoke(
        main,
        [
            "optimize",
            "--instance",
            "poland_15",
            "--out",
            str(tmp_path / "run_name"),
            "--population",
            "8",
            "--max-evals",
            "8",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "run_name" / "best.json").exists()


def _optimize_tiny(tmp_path: Path) -> Path:
    instance_path = _make_instance(tmp_path / "tiny.json")
    run_dir = tmp_path / "run"
    result = CliRunner().invoke(
        main,
        [
            "optimize",
            str(instance_path),
            "--out",
            str(run_dir),
            "--seed",
            "5",
            "--population",
            "6",
            "--max-evals",
            "12",
            "--K",
            "2",
            "--snapshot-interval",
            "6",
        ],
    )
    assert result.exit_code == 0, result.output
    return run_dir


def _edit_manifest(run_dir: Path, edit) -> None:
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _visualize(run_dir: Path, out: Path):
    return CliRunner().invoke(
        main,
        ["visualize", str(run_dir), "--out", str(out), "--no-animation", "--dpi", "40"],
    )


def test_visualize_reads_v1_run(tmp_path) -> None:
    run_dir = _optimize_tiny(tmp_path)

    def to_v1(manifest: dict) -> None:
        manifest["schema_version"] = 1
        del manifest["problem"]["kind"]

    _edit_manifest(run_dir, to_v1)
    result = _visualize(run_dir, tmp_path / "figures")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "figures" / "network.png").exists()


def test_visualize_rejects_unknown_kind_and_version(tmp_path) -> None:
    run_dir = _optimize_tiny(tmp_path)

    _edit_manifest(run_dir, lambda m: m["problem"].update(kind="upgrade"))
    result = _visualize(run_dir, tmp_path / "figures")
    assert result.exit_code != 0
    assert "problem kind 'upgrade'" in result.output

    # A corridor manifest without its cost surface is reported, not a traceback.
    _edit_manifest(run_dir, lambda m: m["problem"].update(kind="corridor"))
    result = _visualize(run_dir, tmp_path / "figures")
    assert result.exit_code != 0
    assert "cost_surface" in result.output

    _edit_manifest(run_dir, lambda m: m.update(schema_version=99))
    result = _visualize(run_dir, tmp_path / "figures")
    assert result.exit_code != 0
    assert "schema version 99" in result.output


def test_resume_refuses_changed_instance_or_projection(tmp_path) -> None:
    instance_path = _make_instance(tmp_path / "tiny.json")
    run_dir = tmp_path / "run"
    runner = CliRunner()
    common = ["optimize", str(instance_path), "--out", str(run_dir), "--population", "6",
              "--K", "2", "--checkpoint-interval", "6", "--seed", "1"]
    assert runner.invoke(main, common + ["--max-evals", "12"]).exit_code == 0

    result = runner.invoke(main, common + ["--max-evals", "18", "--K", "1", "--resume", str(run_dir)])
    assert result.exit_code != 0 and "problem.K" in result.output

    moved = Instance.from_xy("tiny", [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.2, 0.9]], names=["A", "B", "C", "D"])
    moved.save(instance_path)
    result = runner.invoke(main, common + ["--max-evals", "18", "--resume", str(run_dir)])
    assert result.exit_code != 0 and "terminals differ" in result.output
