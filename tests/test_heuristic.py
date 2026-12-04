import pytest

from adaptive_rank.experiments.common import HeuristicRankSelectionResults
from adaptive_rank.heuristic import (
    DEFAULT_HEURISTIC_HYPERPARAMETERS,
    MOLECULE_HEURISTIC_HYPERPARAMETERS,
    estimate_heuristic_rank,
    estimate_heuristic_runtime,
    get_heuristic_hyperparameters,
)


@pytest.mark.parametrize(
    ("system_dimension", "expected_rank"),
    [
        (1000, 368),
        (10000, 1710),
        (100000, 7937),
    ],
)
def test_estimate_heuristic_rank_default_values(
    system_dimension: int, expected_rank: int
) -> None:
    assert estimate_heuristic_rank(system_dimension) == expected_rank


@pytest.mark.parametrize(
    ("molecule", "system_dimension", "expected_rank"),
    [
        ("ethanol", 1000, 185),
        ("aspirin", 1000, 495),
        ("catcher", 1000, 542),
    ],
)
def test_estimate_heuristic_rank_molecule_specific_values(
    molecule: str, system_dimension: int, expected_rank: int
) -> None:
    params = MOLECULE_HEURISTIC_HYPERPARAMETERS[molecule]
    assert (
        estimate_heuristic_rank(system_dimension, m=params.m, k_min=params.k_min)
        == expected_rank
    )


def test_get_heuristic_hyperparameters() -> None:
    params, used_specific = get_heuristic_hyperparameters(
        "sgdml-aspirin", use_molecule_specific=False
    )
    assert params == DEFAULT_HEURISTIC_HYPERPARAMETERS
    assert used_specific is False

    params, used_specific = get_heuristic_hyperparameters(
        "sgdml-aspirin", use_molecule_specific=True
    )
    assert params == MOLECULE_HEURISTIC_HYPERPARAMETERS["aspirin"]
    assert used_specific is True

    params, used_specific = get_heuristic_hyperparameters(
        "Aspirin", use_molecule_specific=True
    )
    assert params == MOLECULE_HEURISTIC_HYPERPARAMETERS["aspirin"]
    assert used_specific is True

    params, used_specific = get_heuristic_hyperparameters(
        "random-multivariate-normal", use_molecule_specific=True
    )
    assert params == DEFAULT_HEURISTIC_HYPERPARAMETERS
    assert used_specific is False


def test_estimate_heuristic_rank_clamping() -> None:
    assert estimate_heuristic_rank(10, m=1.0, k_min=100.0) == 10
    assert estimate_heuristic_rank(1, m=1.0, k_min=100.0) == 1
    assert estimate_heuristic_rank(1000, m=1.0, k_min=1e-9) == 1


@pytest.mark.parametrize(
    ("system_dimension", "m", "k_min"),
    [
        (0, 1.0, 100.0),
        (-5, 1.0, 100.0),
        (100, 0.0, 100.0),
        (100, -1.0, 100.0),
        (100, 1.0, 0.0),
        (100, 1.0, -10.0),
    ],
)
def test_estimate_heuristic_rank_validation(
    system_dimension: int, m: float, k_min: float
) -> None:
    with pytest.raises(ValueError):
        estimate_heuristic_rank(system_dimension, m=m, k_min=k_min)


def test_estimate_heuristic_runtime_minimized_at_recommended_rank() -> None:
    n = 1000
    for params in [
        DEFAULT_HEURISTIC_HYPERPARAMETERS,
        *MOLECULE_HEURISTIC_HYPERPARAMETERS.values(),
    ]:
        k_rot = estimate_heuristic_rank(n, m=params.m, k_min=params.k_min)
        rot_cost = estimate_heuristic_runtime(n, k_rot, m=params.m, k_min=params.k_min)
        for delta in (-2, -1, 1, 2):
            neighbor = k_rot + delta
            if 1 <= neighbor <= n:
                neighbor_cost = estimate_heuristic_runtime(
                    n, neighbor, m=params.m, k_min=params.k_min
                )
                assert rot_cost <= neighbor_cost


def test_heuristic_results_round_trip() -> None:
    results = HeuristicRankSelectionResults(
        dataset="sgdml-aspirin",
        num_points=1000,
        dimension=210,
        seed=42,
        kernel_function="rbf",
        kernel_matrix_regularization_factor=1e-5,
        pivoting_strategy="greedy",
        preconditioner_regularization_factor=1e-5,
        tolerance=1e-5,
        max_iterations=5000,
        heuristic_m=1.14,
        heuristic_k_min=236.0,
        used_molecule_specific_hyperparameters=True,
        recommended_rank=503,
        num_iterations=12,
        residual_error_norm=1.2e-6,
        converged=True,
        real_elapsed_time=0.42,
    )

    serialized = results.model_dump_json()
    deserialized = HeuristicRankSelectionResults.model_validate_json(serialized)
    assert deserialized == results
