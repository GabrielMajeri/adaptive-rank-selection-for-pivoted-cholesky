import pytest

from adaptive_rank.experiments.common import (
    AdaptiveRankSelectionResults,
    HeuristicRankSelectionResults,
    MethodComparisonMetrics,
    MethodComparisonResults,
    RankSolveSummary,
    compute_adaptive_time_regret_breakdown,
    compute_time_regret,
)
from adaptive_rank.heuristic import (
    DEFAULT_HEURISTIC_HYPERPARAMETERS,
    MOLECULE_HEURISTIC_HYPERPARAMETERS,
    estimate_heuristic_rank,
    estimate_heuristic_runtime,
    estimate_log_sqrt_rank,
    estimate_sqrt_rank,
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
    assert deserialized.sqrt_n_benchmark is None
    assert deserialized.log_n_sqrt_n_benchmark is None


def test_heuristic_results_round_trip_with_benchmarks() -> None:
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
        recommended_rank=495,
        num_iterations=12,
        residual_error_norm=1.2e-6,
        converged=True,
        real_elapsed_time=0.42,
        sqrt_n_benchmark=RankSolveSummary(
            rank=32,
            num_iterations=110,
            residual_error_norm=5.4e-6,
            converged=True,
            real_elapsed_time=0.85,
        ),
        log_n_sqrt_n_benchmark=RankSolveSummary(
            rank=218,
            num_iterations=34,
            residual_error_norm=2.1e-6,
            converged=True,
            real_elapsed_time=0.51,
        ),
    )

    serialized = results.model_dump_json()
    deserialized = HeuristicRankSelectionResults.model_validate_json(serialized)
    assert deserialized == results


@pytest.mark.parametrize(
    ("system_dimension", "expected_rank"),
    [
        (1, 1),
        (100, 10),
        (1000, 32),
        (20000, 141),
    ],
)
def test_estimate_sqrt_rank(system_dimension: int, expected_rank: int) -> None:
    assert estimate_sqrt_rank(system_dimension) == expected_rank


@pytest.mark.parametrize(
    ("system_dimension", "expected_rank"),
    [
        (1, 1),
        (1000, 218),
        (20000, 1401),
    ],
)
def test_estimate_log_sqrt_rank(system_dimension: int, expected_rank: int) -> None:
    assert estimate_log_sqrt_rank(system_dimension) == expected_rank


@pytest.mark.parametrize("bad_dimension", [0, -1, -100])
def test_benchmark_rank_validation(bad_dimension: int) -> None:
    with pytest.raises(ValueError):
        estimate_sqrt_rank(bad_dimension)
    with pytest.raises(ValueError):
        estimate_log_sqrt_rank(bad_dimension)


def test_compute_time_regret() -> None:
    regret, rel_regret = compute_time_regret(2.5, 2.5)
    assert regret == pytest.approx(0.0)
    assert rel_regret == pytest.approx(0.0)

    regret, rel_regret = compute_time_regret(3.0, 2.0)
    assert regret == pytest.approx(1.0)
    assert rel_regret == pytest.approx(0.5)

    for bad_optimal in (0.0, -1.5):
        with pytest.raises(ValueError):
            compute_time_regret(1.0, bad_optimal)


def test_method_comparison_results_round_trip() -> None:
    metrics = MethodComparisonMetrics(
        selected_rank=200,
        elapsed_time=1.5,
        measured_elapsed_time=1.45,
        converged=True,
        rank_offset=50,
        relative_rank_error=0.05,
        time_regret=0.5,
        relative_time_regret=0.5,
    )
    comparison = MethodComparisonResults(
        dataset="random-multivariate-normal",
        num_points=1000,
        seed=42,
        kernel_function="rbf",
        pivoting_strategy="greedy",
        max_rank=500,
        rank_step=50,
        empirical_minimum_rank=150,
        empirical_minimum_time=1.0,
        adaptive=metrics,
        heuristic=metrics,
        sqrt_n=metrics,
        log_n_sqrt_n=metrics,
    )

    serialized = comparison.model_dump_json()
    deserialized = MethodComparisonResults.model_validate_json(serialized)
    assert deserialized == comparison


def test_compute_adaptive_time_regret_breakdown() -> None:
    breakdown = compute_adaptive_time_regret_breakdown(
        solve_time=2.5,
        optimal_time=2.0,
        interpolation_exponent_fitting_time=0.25,
        iteration_count_scaling_constant_fitting_time=0.75,
        rank_estimation_time=0.1,
    )
    assert breakdown.setup_time_regret == pytest.approx(1.0)
    assert breakdown.relative_setup_time_regret == pytest.approx(0.5)
    assert breakdown.solve_time_regret == pytest.approx(0.5)
    assert breakdown.relative_solve_time_regret == pytest.approx(0.25)
    assert breakdown.total_time_regret == pytest.approx(1.5)
    assert breakdown.relative_total_time_regret == pytest.approx(0.75)
    assert breakdown.rank_estimation_time == pytest.approx(0.1)

    legacy_breakdown = compute_adaptive_time_regret_breakdown(
        solve_time=2.5,
        optimal_time=2.0,
    )
    assert legacy_breakdown.solve_time_regret == pytest.approx(0.5)
    assert legacy_breakdown.relative_solve_time_regret == pytest.approx(0.25)
    assert legacy_breakdown.setup_time_regret is None
    assert legacy_breakdown.total_time_regret is None


def test_adaptive_results_timing_backwards_compatibility() -> None:
    base_kwargs = {
        "dataset": "random-multivariate-normal",
        "num_points": 100,
        "dimension": 16,
        "seed": 42,
        "kernel_function": "rbf",
        "kernel_matrix_regularization_factor": 1e-5,
        "pivoting_strategy": "greedy",
        "preconditioner_regularization_factor": 1e-5,
        "tolerance": 1e-5,
        "max_iterations": 5000,
        "interpolation_exponent": 0.1,
        "iteration_count_scaling_constant": 0.5,
        "ranks": [0, 1],
        "initial_residual_error_norm": 10.0,
        "estimated_conditioning_numbers": [100.0, 50.0],
        "estimated_num_iterations": [20, 14],
        "estimated_times": [1000.0, 800.0],
        "best_rank": 1,
        "best_estimated_time": 800.0,
        "num_iterations": 12,
        "residual_error_norm": 1e-6,
        "converged": True,
        "real_elapsed_time": 0.3,
    }
    legacy = AdaptiveRankSelectionResults(**base_kwargs)
    assert legacy.calibration_time is None
    assert legacy.rank_estimation_time is None

    with_timings = AdaptiveRankSelectionResults(
        **base_kwargs,
        interpolation_exponent_fitting_time=0.05,
        iteration_count_scaling_constant_fitting_time=0.15,
        calibration_time=0.20,
        rank_estimation_time=0.02,
    )
    round_tripped = AdaptiveRankSelectionResults.model_validate_json(
        with_timings.model_dump_json()
    )
    assert round_tripped == with_timings

    comparison = MethodComparisonResults(
        dataset="random-multivariate-normal",
        num_points=100,
        seed=42,
        kernel_function="rbf",
        pivoting_strategy="greedy",
        max_rank=50,
        rank_step=25,
        empirical_minimum_rank=25,
        empirical_minimum_time=0.2,
        adaptive=MethodComparisonMetrics(
            selected_rank=1,
            elapsed_time=0.3,
            rank_offset=24,
            relative_rank_error=0.24,
            time_regret=0.1,
            relative_time_regret=0.5,
            time_regret_breakdown=compute_adaptive_time_regret_breakdown(
                solve_time=0.3,
                optimal_time=0.2,
                calibration_time=0.2,
                rank_estimation_time=0.02,
            ),
        ),
    )
    assert (
        MethodComparisonResults.model_validate_json(comparison.model_dump_json())
        == comparison
    )
