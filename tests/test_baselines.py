import numpy as np
import pytest

from grzybki.baselines import (
    ALGORITHMS,
    BudgetedObjective,
    BudgetExhausted,
    de_search,
    random_search,
)
from grzybki.experiments import Cell, default_matrix, median_iqr, run_cell
from grzybki.problem import Instance


def sphere(vector: np.ndarray) -> float:
    return float(np.sum((vector - 0.3) ** 2))


def test_budgeted_objective_counts_clips_and_stops() -> None:
    wrapped = BudgetedObjective(sphere, budget=5, curve_every=2)
    assert wrapped(np.array([2.0, -1.0])) == pytest.approx(sphere(np.array([1.0, 0.0])))
    for _ in range(4):
        wrapped(np.array([0.3, 0.3]))
    assert wrapped.count == 5
    assert wrapped.best_score == pytest.approx(0.0)
    assert [t for t, _ in wrapped.curve] == [2, 4, 5]
    with pytest.raises(BudgetExhausted):
        wrapped(np.array([0.3, 0.3]))


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_every_algorithm_spends_exactly_the_budget(name: str) -> None:
    result = ALGORITHMS[name](sphere, 6, 450, seed=3)
    assert result.evaluations == 450
    assert result.curve[-1] == (450, pytest.approx(result.best_score))
    assert result.best_score == pytest.approx(sphere(result.best_vector))
    best = [score for _, score in result.curve]
    assert best == sorted(best, reverse=True)  # best-so-far never worsens
    again = ALGORITHMS[name](sphere, 6, 450, seed=3)
    assert again.best_score == result.best_score  # seeded


def test_de_beats_random_search_on_a_smooth_function() -> None:
    assert de_search(sphere, 10, 3000, seed=1).best_score < random_search(sphere, 10, 3000, seed=1).best_score


def test_default_matrix() -> None:
    cells = default_matrix(range(10))
    assert len(cells) == 160
    assert len({c.name for c in cells}) == 160
    by_config = {(c.instance, c.config, c.algorithm) for c in cells}
    assert ("poland_stations_30", "corridor_a0.3", "de") in by_config
    assert ("poland_stations_30", "corridor_a0.1", "de") not in by_config
    assert Cell("corridor", "x", "fgo", 3, 0.3).name == "x__corridor_a0.3__fgo__s03"


def test_run_cell_on_a_small_instance(tmp_path) -> None:
    Instance.from_lonlat(
        "geo4", [(19.0, 52.0), (20.0, 52.1), (19.4, 52.7), (20.3, 52.6)], names=list("ABCD")
    ).save(tmp_path / "geo4.json")
    record = run_cell(Cell("euclidean", "geo4", "de", 0), budget=90, instances_dir=tmp_path)
    assert record["evaluations"] == 90
    assert record["metrics"]["J"] == pytest.approx(record["best_score"])
    assert record["config"] == "euclidean"
    assert median_iqr([1.0, 2.0, 3.0, 4.0]) == (2.5, 1.75, 3.25)
