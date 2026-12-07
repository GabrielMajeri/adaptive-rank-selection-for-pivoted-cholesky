from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection

from adaptive_rank.experiments.common import (
    AdaptiveRankSelectionResults,
    ExhaustiveSearchResults,
    ExperimentResults,
    HeuristicRankSelectionResults,
    MethodComparisonMetrics,
    MethodComparisonResults,
    TimeRegretBreakdown,
    compute_adaptive_time_regret_breakdown,
    compute_time_regret,
    find_empirical_minimum_index,
)
from adaptive_rank.kernels import KernelFunction
from adaptive_rank.preconditioner import PivotedCholeskyStrategy


def _interpolate_elapsed_time(
    ranks: list[int], elapsed_times: np.ndarray, target_rank: int
) -> float:
    """Linearly interpolate elapsed time on the exhaustive curve for `target_rank`."""
    return float(np.interp(target_rank, ranks, elapsed_times))


def _load_model_with_legacy_fallback[TResult: ExperimentResults](
    preferred_path: Path,
    legacy_path: Path | None,
    model_cls: type[TResult],
    expected_seed: int | None,
) -> TResult:
    """Load result JSON from `preferred_path`, falling back to `legacy_path` if its seed matches."""
    if preferred_path.exists():
        return model_cls.model_validate_json(preferred_path.read_text())

    if legacy_path is not None and legacy_path.exists():
        result = model_cls.model_validate_json(legacy_path.read_text())
        if result.seed == expected_seed:
            print(
                f"Note: using legacy result file '{legacy_path}' (seed={result.seed}) "
                f"for missing '{preferred_path}'."
            )
            return result

    with open(preferred_path, "r") as file:
        return model_cls.model_validate_json(file.read())


def _build_comparison_metrics(
    selected_rank: int,
    exhaustive_ranks: list[int],
    elapsed_times: np.ndarray,
    empirical_minimum_rank: int,
    empirical_minimum_time: float,
    num_points: int,
    *,
    measured_elapsed_time: float | None = None,
    converged: bool | None = None,
    time_regret_breakdown: TimeRegretBreakdown | None = None,
) -> MethodComparisonMetrics:
    if selected_rank <= exhaustive_ranks[-1]:
        y_elapsed_time = _interpolate_elapsed_time(
            exhaustive_ranks, elapsed_times, selected_rank
        )
    elif measured_elapsed_time is not None:
        y_elapsed_time = measured_elapsed_time
    else:
        y_elapsed_time = float(elapsed_times[-1])

    rank_offset = abs(selected_rank - empirical_minimum_rank)
    relative_rank_error = rank_offset / num_points
    time_regret, relative_time_regret = compute_time_regret(
        y_elapsed_time, empirical_minimum_time
    )

    return MethodComparisonMetrics(
        selected_rank=selected_rank,
        elapsed_time=y_elapsed_time,
        measured_elapsed_time=measured_elapsed_time,
        converged=converged,
        rank_offset=rank_offset,
        relative_rank_error=relative_rank_error,
        time_regret=time_regret,
        relative_time_regret=relative_time_regret,
        time_regret_breakdown=time_regret_breakdown,
    )


def _report_and_plot_method_marker(
    ax: Axes,
    method_label: str,
    plain_name: str,
    metrics: MethodComparisonMetrics,
    *,
    marker_size: float,
    color: str,
    marker: str,
    zorder: int = 3,
) -> None:
    ax.scatter(
        metrics.selected_rank,
        metrics.elapsed_time,
        marker_size,
        color=color,
        marker=marker,
        label=method_label,
        zorder=zorder,
    )

    print(f"[{plain_name}] Selected rank:", metrics.selected_rank)
    print(f"[{plain_name}] Rank offset vs empirical minimum:", metrics.rank_offset)
    print(
        f"[{plain_name}] Relative rank error: {metrics.relative_rank_error * 100:.2f}%"
    )
    print(f"[{plain_name}] Time regret (seconds):", metrics.time_regret)
    print(
        f"[{plain_name}] Relative time regret: {metrics.relative_time_regret:.4f} "
        f"({metrics.relative_time_regret * 100:.2f}%)"
    )
    if metrics.measured_elapsed_time is not None:
        print(
            f"[{plain_name}] Measured elapsed time (seconds):",
            metrics.measured_elapsed_time,
        )
    if metrics.time_regret_breakdown is not None:
        breakdown = metrics.time_regret_breakdown
        print(
            f"[{plain_name}] Solve-only time regret (seconds):",
            breakdown.solve_time_regret,
            f"({breakdown.relative_solve_time_regret * 100:.2f}%)",
        )
        if (
            breakdown.setup_time_regret is not None
            and breakdown.relative_setup_time_regret is not None
            and breakdown.total_time_regret is not None
            and breakdown.relative_total_time_regret is not None
        ):
            print(
                f"[{plain_name}] Setup/calibration time regret (seconds):",
                breakdown.setup_time_regret,
                f"({breakdown.relative_setup_time_regret * 100:.2f}%)",
            )
            print(
                f"[{plain_name}] Total time regret (setup + solve, seconds):",
                breakdown.total_time_regret,
                f"({breakdown.relative_total_time_regret * 100:.2f}%)",
            )
        else:
            print(
                f"[{plain_name}] Note: setup/calibration timings missing from adaptive JSON "
                "(re-run adaptive_rank_selection.py to record them)."
            )


def main(
    dataset: Annotated[
        str, typer.Option(help="Identifier of dataset to use.")
    ] = "random-multivariate-normal",
    num_points: Annotated[
        int,
        typer.Option(
            "--num-points",
            "-N",
            help="Number of points of the dataset. Equal to the dimension of the kernel matrix.",
        ),
    ] = 1000,
    seed: Annotated[
        int | None, typer.Option(help="Seed for random number generator")
    ] = 42,
    kernel_function: Annotated[
        KernelFunction,
        typer.Option(
            help=f"Kernel function to use for constructing the kernel matrix. Options: {', '.join([k.value for k in KernelFunction])}"
        ),
    ] = KernelFunction.RBF,
    pivoting_strategy: Annotated[
        PivotedCholeskyStrategy,
        typer.Option(
            help=f"Preconditioner to use for the conjugate gradient solver. Options: {', '.join([p.value for p in PivotedCholeskyStrategy])}"
        ),
    ] = PivotedCholeskyStrategy.GREEDY,
    max_rank: Annotated[
        int | None,
        typer.Option(help="Rank up to which solve time was exhaustively checked."),
    ] = None,
    rank_step: Annotated[
        int,
        typer.Option(
            help="Number of ranks by which the preconditioner's rank was increased in the exhaustive search experiment."
        ),
    ] = 50,
    results_directory: Annotated[
        Path,
        typer.Option(help="Base directory containing experiment result JSON files."),
    ] = Path("results"),
    plots_directory: Annotated[
        Path,
        typer.Option(help="Base directory where output comparison plots are saved."),
    ] = Path("plots"),
) -> None:
    """Compares the results of the exhaustive search, adaptive rank selection,
    heuristic rank selection (RoT), and sqrt(N) / log(N)*sqrt(N) benchmarks,
    plots the comparison, and saves time regret metrics to JSON.
    """
    if dataset == "random-multivariate-normal":
        if seed is None:
            raise ValueError(
                "Seed must be specified for `random-multivariate-normal` dataset"
            )

        seed_component = f"_seed_{seed}"
    else:
        seed_component = ""

    print(
        f"Comparing rank selection methods for dataset {dataset} with {num_points} points"
    )
    print(f"Kernel function: {kernel_function.value}")
    print(f"Pivoting strategy: {pivoting_strategy.value}")
    print(f"Max rank for exhaustive search: {max_rank}")
    print(f"Rank step for exhaustive search: {rank_step}")

    max_rank = max_rank if max_rank is not None else num_points // 2

    method_subpath = (
        Path(f"kernel_{kernel_function.value}")
        / f"pivoting_{pivoting_strategy.value}"
        / dataset
    )

    exhaustive_search_results_path = (
        results_directory
        / "exhaustive_search"
        / method_subpath
        / f"N_{num_points}{seed_component}_max_k_{max_rank}_step_{rank_step}.json"
    )
    legacy_exhaustive_path = (
        results_directory
        / "exhaustive_search"
        / method_subpath
        / f"N_{num_points}_max_k_{max_rank}_step_{rank_step}.json"
        if seed_component
        else None
    )
    exhaustive_search_results = _load_model_with_legacy_fallback(
        exhaustive_search_results_path,
        legacy_exhaustive_path,
        ExhaustiveSearchResults,
        seed,
    )

    adaptive_rank_selection_results_path = (
        results_directory
        / "adaptive_rank_selection"
        / method_subpath
        / f"N_{num_points}{seed_component}.json"
    )
    legacy_adaptive_path = (
        results_directory
        / "adaptive_rank_selection"
        / method_subpath
        / f"N_{num_points}.json"
        if seed_component
        else None
    )
    adaptive_rank_selection_results = _load_model_with_legacy_fallback(
        adaptive_rank_selection_results_path,
        legacy_adaptive_path,
        AdaptiveRankSelectionResults,
        seed,
    )

    heuristic_results_path = (
        results_directory
        / "heuristic_rank_selection"
        / method_subpath
        / f"N_{num_points}{seed_component}.json"
    )
    heuristic_results: HeuristicRankSelectionResults | None = None
    if heuristic_results_path.exists():
        with open(heuristic_results_path, "r") as file:
            heuristic_results = HeuristicRankSelectionResults.model_validate_json(
                file.read()
            )
    else:
        print(
            f"Warning: heuristic results file '{heuristic_results_path}' not found; "
            "skipping heuristic and benchmark markers in plot."
        )

    ranks = np.asarray(exhaustive_search_results.ranks)
    elapsed_times = np.asarray(exhaustive_search_results.elapsed_times, dtype=float)
    convergences = np.asarray(exhaustive_search_results.convergences, dtype=np.bool_)

    fig, ax = plt.subplots(figsize=(8, 6))

    not_converged = np.where(~convergences)[0]

    ax.plot(
        ranks,
        elapsed_times,
        label="Elapsed time",
    )

    if len(not_converged) > 0:
        ax.scatter(
            ranks[not_converged],
            elapsed_times[not_converged],
            color="red",
            marker="x",
            zorder=4,
            label="Not converged",
        )

    # Mark the empirical minimum of the elapsed times from the converged exhaustive search results
    empirical_minimum = find_empirical_minimum_index(elapsed_times, convergences)
    empirical_minimum_rank = exhaustive_search_results.ranks[empirical_minimum]
    empirical_minimum_time = float(elapsed_times[empirical_minimum])
    print("Empirical minimum rank from exhaustive search:", empirical_minimum_rank)
    print("Empirical minimum time (seconds):", empirical_minimum_time)

    ax.scatter(
        empirical_minimum_rank,
        empirical_minimum_time,
        20**2,
        color="green",
        marker="s",
        label="Empirical minimum",
        zorder=3,
    )

    adaptive_metrics = _build_comparison_metrics(
        adaptive_rank_selection_results.best_rank,
        exhaustive_search_results.ranks,
        elapsed_times,
        empirical_minimum_rank,
        empirical_minimum_time,
        num_points,
        measured_elapsed_time=adaptive_rank_selection_results.real_elapsed_time,
        converged=adaptive_rank_selection_results.converged,
    )
    adaptive_metrics.time_regret_breakdown = compute_adaptive_time_regret_breakdown(
        solve_time=adaptive_metrics.elapsed_time,
        optimal_time=empirical_minimum_time,
        interpolation_exponent_fitting_time=adaptive_rank_selection_results.interpolation_exponent_fitting_time,
        iteration_count_scaling_constant_fitting_time=adaptive_rank_selection_results.iteration_count_scaling_constant_fitting_time,
        calibration_time=adaptive_rank_selection_results.calibration_time,
        rank_estimation_time=adaptive_rank_selection_results.rank_estimation_time,
    )
    _report_and_plot_method_marker(
        ax,
        "Adaptive method",
        "Adaptive method",
        adaptive_metrics,
        marker_size=30**2,
        color="orange",
        marker="*",
        zorder=4,
    )

    heuristic_metrics: MethodComparisonMetrics | None = None
    sqrt_metrics: MethodComparisonMetrics | None = None
    log_sqrt_metrics: MethodComparisonMetrics | None = None

    if heuristic_results is not None:
        heuristic_metrics = _build_comparison_metrics(
            heuristic_results.recommended_rank,
            exhaustive_search_results.ranks,
            elapsed_times,
            empirical_minimum_rank,
            empirical_minimum_time,
            num_points,
            measured_elapsed_time=heuristic_results.real_elapsed_time,
            converged=heuristic_results.converged,
        )
        _report_and_plot_method_marker(
            ax,
            "Heuristic (RoT)",
            "Heuristic (RoT)",
            heuristic_metrics,
            marker_size=18**2,
            color="purple",
            marker="D",
            zorder=3,
        )

        if heuristic_results.sqrt_n_benchmark is not None:
            sqrt_bench = heuristic_results.sqrt_n_benchmark
            sqrt_metrics = _build_comparison_metrics(
                sqrt_bench.rank,
                exhaustive_search_results.ranks,
                elapsed_times,
                empirical_minimum_rank,
                empirical_minimum_time,
                num_points,
                measured_elapsed_time=sqrt_bench.real_elapsed_time,
                converged=sqrt_bench.converged,
            )
            _report_and_plot_method_marker(
                ax,
                r"$k = \sqrt{N}$",
                "k = sqrt(N)",
                sqrt_metrics,
                marker_size=18**2,
                color="teal",
                marker="^",
                zorder=3,
            )

        if heuristic_results.log_n_sqrt_n_benchmark is not None:
            log_sqrt_bench = heuristic_results.log_n_sqrt_n_benchmark
            log_sqrt_metrics = _build_comparison_metrics(
                log_sqrt_bench.rank,
                exhaustive_search_results.ranks,
                elapsed_times,
                empirical_minimum_rank,
                empirical_minimum_time,
                num_points,
                measured_elapsed_time=log_sqrt_bench.real_elapsed_time,
                converged=log_sqrt_bench.converged,
            )
            _report_and_plot_method_marker(
                ax,
                r"$k = \log(N)\sqrt{N}$",
                "k = log(N)*sqrt(N)",
                log_sqrt_metrics,
                marker_size=18**2,
                color="saddlebrown",
                marker="v",
                zorder=3,
            )

    comparison_results = MethodComparisonResults(
        dataset=dataset,
        num_points=num_points,
        seed=seed,
        kernel_function=kernel_function.value,
        pivoting_strategy=pivoting_strategy.value,
        max_rank=max_rank,
        rank_step=rank_step,
        empirical_minimum_rank=empirical_minimum_rank,
        empirical_minimum_time=empirical_minimum_time,
        adaptive=adaptive_metrics,
        heuristic=heuristic_metrics,
        sqrt_n=sqrt_metrics,
        log_n_sqrt_n=log_sqrt_metrics,
    )

    comparison_results_directory = (
        results_directory / "method_comparison" / method_subpath
    )
    comparison_results_directory.mkdir(parents=True, exist_ok=True)
    comparison_results_path = (
        comparison_results_directory / f"N_{num_points}{seed_component}.json"
    )
    with open(comparison_results_path, "w") as file:
        file.write(comparison_results.model_dump_json(indent=2))
    print(f"Saved comparison metrics (with time regret) to '{comparison_results_path}'")

    ax.set_xlabel("Rank of pivoted Cholesky preconditioner", fontsize=15)
    ax.set_ylabel("Elapsed time (seconds)", fontsize=15)

    legend = ax.legend(loc="upper right", fontsize=12)
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([12**2])

    ax.tick_params(axis="both", which="major", labelsize=15)
    ax.grid()

    fig.tight_layout()

    output_directory = plots_directory / "method_comparison" / method_subpath
    output_directory.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_directory / f"comparison_{dataset}_N_{num_points}{seed_component}.pdf"
    )


if __name__ == "__main__":
    typer.run(main)
