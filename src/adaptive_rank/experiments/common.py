import numpy as np
from pydantic import BaseModel


class ExperimentResults(BaseModel):
    "Base class for experiment results."

    dataset: str
    num_points: int
    dimension: int
    seed: int | None

    kernel_function: str
    kernel_matrix_regularization_factor: float

    pivoting_strategy: str
    preconditioner_regularization_factor: float

    tolerance: float
    max_iterations: int


class SingleRankSolveResults(ExperimentResults):
    "Data class to store the results of the single rank solve experiment."

    rank: int
    num_iterations: int
    residual_error_norm: float
    converged: bool
    real_elapsed_time: float


class ExhaustiveSearchResults(ExperimentResults):
    "Data class to store the results of the exhaustive search experiment."

    ranks: list[int]
    num_iterations: list[int]
    residual_error_norms: list[float]
    elapsed_times: list[float]
    convergences: list[bool]
    pivots: list[float]


class AdaptiveRankSelectionResults(ExperimentResults):
    "Data class to store the results of the adaptive rank selection experiment."

    interpolation_exponent: float
    iteration_count_scaling_constant: float

    ranks: list[int]

    initial_residual_error_norm: float
    estimated_conditioning_numbers: list[float]
    estimated_num_iterations: list[int]

    estimated_times: list[float]
    best_rank: int
    best_estimated_time: float

    num_iterations: int
    residual_error_norm: float
    converged: bool
    real_elapsed_time: float

    interpolation_exponent_fitting_time: float | None = None
    iteration_count_scaling_constant_fitting_time: float | None = None
    calibration_time: float | None = None
    rank_estimation_time: float | None = None


class RankSolveSummary(BaseModel):
    "Summary of solving the linear system with a specific preconditioner rank."

    rank: int
    num_iterations: int
    residual_error_norm: float
    converged: bool
    real_elapsed_time: float


class HeuristicRankSelectionResults(ExperimentResults):
    "Data class to store the results of the heuristic rank selection experiment."

    heuristic_m: float
    heuristic_k_min: float
    used_molecule_specific_hyperparameters: bool

    recommended_rank: int

    num_iterations: int
    residual_error_norm: float
    converged: bool
    real_elapsed_time: float

    sqrt_n_benchmark: RankSolveSummary | None = None
    log_n_sqrt_n_benchmark: RankSolveSummary | None = None


class TimeRegretBreakdown(BaseModel):
    "Decomposition of time regret into setup/calibration overhead and solve-only regret."

    setup_time_regret: float | None = None
    relative_setup_time_regret: float | None = None
    solve_time_regret: float
    relative_solve_time_regret: float
    total_time_regret: float | None = None
    relative_total_time_regret: float | None = None
    interpolation_exponent_fitting_time: float | None = None
    iteration_count_scaling_constant_fitting_time: float | None = None
    rank_estimation_time: float | None = None


class MethodComparisonMetrics(BaseModel):
    "Comparison metrics for a single rank selection method relative to the empirical optimum."

    selected_rank: int
    elapsed_time: float
    measured_elapsed_time: float | None = None
    converged: bool | None = None
    rank_offset: int
    relative_rank_error: float
    time_regret: float
    relative_time_regret: float
    time_regret_breakdown: TimeRegretBreakdown | None = None


class MethodComparisonResults(BaseModel):
    "Data class to store comparison metrics (including time regret) across rank selection methods."

    dataset: str
    num_points: int
    seed: int | None
    kernel_function: str
    pivoting_strategy: str
    max_rank: int
    rank_step: int

    empirical_minimum_rank: int
    empirical_minimum_time: float

    adaptive: MethodComparisonMetrics
    heuristic: MethodComparisonMetrics | None = None
    sqrt_n: MethodComparisonMetrics | None = None
    log_n_sqrt_n: MethodComparisonMetrics | None = None


def compute_time_regret(chosen_time: float, optimal_time: float) -> tuple[float, float]:
    """Compute absolute and relative time regret relative to the empirical optimal time."""
    if optimal_time <= 0:
        raise ValueError("`optimal_time` must be positive")

    time_regret = chosen_time - optimal_time
    relative_time_regret = time_regret / optimal_time
    return time_regret, relative_time_regret


def compute_adaptive_time_regret_breakdown(
    solve_time: float,
    optimal_time: float,
    *,
    interpolation_exponent_fitting_time: float | None = None,
    iteration_count_scaling_constant_fitting_time: float | None = None,
    calibration_time: float | None = None,
    rank_estimation_time: float | None = None,
) -> TimeRegretBreakdown:
    """Decompose adaptive method time regret into calibration setup overhead and solve regret."""
    solve_time_regret, relative_solve_time_regret = compute_time_regret(
        solve_time, optimal_time
    )

    resolved_calibration_time = calibration_time
    if (
        resolved_calibration_time is None
        and interpolation_exponent_fitting_time is not None
        and iteration_count_scaling_constant_fitting_time is not None
    ):
        resolved_calibration_time = (
            interpolation_exponent_fitting_time
            + iteration_count_scaling_constant_fitting_time
        )

    if resolved_calibration_time is not None:
        setup_time_regret = resolved_calibration_time
        relative_setup_time_regret = setup_time_regret / optimal_time
        total_time_regret = setup_time_regret + solve_time_regret
        relative_total_time_regret = total_time_regret / optimal_time
    else:
        setup_time_regret = None
        relative_setup_time_regret = None
        total_time_regret = None
        relative_total_time_regret = None

    return TimeRegretBreakdown(
        setup_time_regret=setup_time_regret,
        relative_setup_time_regret=relative_setup_time_regret,
        solve_time_regret=solve_time_regret,
        relative_solve_time_regret=relative_solve_time_regret,
        total_time_regret=total_time_regret,
        relative_total_time_regret=relative_total_time_regret,
        interpolation_exponent_fitting_time=interpolation_exponent_fitting_time,
        iteration_count_scaling_constant_fitting_time=iteration_count_scaling_constant_fitting_time,
        rank_estimation_time=rank_estimation_time,
    )


def find_empirical_minimum_index(
    elapsed_times: np.ndarray, convergences: np.ndarray
) -> int:
    """Return the index of the minimum elapsed time among converged runs,
    falling back to the overall minimum if no runs converged.
    """
    converged_mask = np.asarray(convergences, dtype=np.bool_)
    if np.any(converged_mask):
        masked_times = np.where(converged_mask, elapsed_times, np.inf)
        return int(np.argmin(masked_times))
    return int(np.argmin(elapsed_times))


def conjugate_gradient_iterations_bound(
    conditioning_number: float,
    initial_residual_error_norm: float,
    tolerance: float,
    scaling_constant: float = 1.0,
) -> int:
    """Computes an upper bound on the number of iterations required for the conjugate gradient solver
    to converge to a solution with residual error norm below the specified tolerance,
    given an estimate of the conditioning number of the system matrix.
    """
    return int(
        np.ceil(
            scaling_constant
            * 0.5
            * np.sqrt(conditioning_number)
            * np.log(initial_residual_error_norm / tolerance)
        )
    )
