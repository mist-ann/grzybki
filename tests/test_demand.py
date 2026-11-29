import numpy as np
import pytest

from grzybki.problem import Instance
from grzybki.rail.demand import (
    gravity_demand,
    haversine_km,
    instance_demand,
    uniform_demand,
)


def test_gravity_demand_is_normalized_symmetric_and_gravity_shaped() -> None:
    populations = np.array([1000.0, 500.0, 100.0])
    distances = np.array([[0.0, 100.0, 200.0], [100.0, 0.0, 100.0], [200.0, 100.0, 0.0]])
    demand = gravity_demand(populations, distances)
    assert demand.sum() == pytest.approx(1.0)
    assert np.allclose(demand, demand.T)
    assert np.all(np.diag(demand) == 0.0)
    # T_ij proportional to P_i P_j / d_ij.
    assert demand[0, 1] / demand[1, 2] == pytest.approx((1000 * 500 / 100) / (500 * 100 / 100))
    assert demand[0, 1] / demand[0, 2] == pytest.approx((500 / 100) / (100 / 200))


def test_gamma_zero_ignores_distance_and_min_distance_clamps() -> None:
    populations = np.array([2.0, 1.0, 1.0])
    near = np.array([[0.0, 0.01, 50.0], [0.01, 0.0, 50.0], [50.0, 50.0, 0.0]])
    flat = gravity_demand(populations, near, gamma=0.0)
    assert flat[0, 1] == pytest.approx(flat[0, 2])
    clamped = gravity_demand(populations, near, min_distance_km=1.0)
    assert clamped[0, 1] / clamped[0, 2] == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("populations", "distances", "kwargs"),
    [
        ([1.0], np.zeros((1, 1)), {}),
        ([1.0, 2.0], np.zeros((3, 3)), {}),
        ([1.0, 0.0], np.ones((2, 2)), {}),
        ([1.0, 2.0], np.ones((2, 2)), {"gamma": -1.0}),
        ([1.0, 2.0], np.ones((2, 2)), {"min_distance_km": 0.0}),
    ],
)
def test_gravity_demand_validates(populations, distances, kwargs) -> None:
    with pytest.raises(ValueError):
        gravity_demand(populations, distances, **kwargs)


def test_uniform_demand() -> None:
    demand = uniform_demand(4)
    assert demand.sum() == pytest.approx(1.0)
    assert np.all(np.diag(demand) == 0.0)
    assert len(set(demand[~np.eye(4, dtype=bool)].round(12))) == 1


def test_haversine_km_known_distance() -> None:
    # Warszawa Centralna - Kraków Główny, about 252 km great-circle.
    distances = haversine_km([21.0030, 19.9474], [52.2288, 50.0681])
    assert distances[0, 1] == pytest.approx(252.0, abs=2.0)
    assert distances[0, 0] == 0.0


def test_instance_demand_reads_population_metadata() -> None:
    instance = Instance.from_lonlat(
        "three", [(21.0, 52.2), (19.9, 50.1), (17.0, 51.1)], names=["A", "B", "C"]
    )
    with pytest.raises(ValueError):
        instance_demand(instance)
    assert instance_demand(instance, weighted=False) == pytest.approx(uniform_demand(3))
    instance.metadata["population"] = [1_700_000, 800_000]
    with pytest.raises(ValueError):
        instance_demand(instance)
    instance.metadata["population"] = [1_700_000, 800_000, 670_000]
    demand = instance_demand(instance, gamma=1.0)
    assert demand.sum() == pytest.approx(1.0)
    assert demand[0, 1] > demand[1, 2]
