from bisect import bisect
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
    HeuristicRankSelectionResults,
)
from adaptive_rank.kernels import KernelFunction
from adaptive_rank.preconditioner import PivotedCholeskyStrategy


def _interpolate_elapsed_time(
    ranks: list[int], elapsed_times: np.ndarray, target_rank: int
) -> float:
    """Return an elapsed-time y-coordinate on the exhaustive curve for `target_rank`."""
    rank_index = bisect(ranks, target_rank)
    if rank_index == 0:
        return float(elapsed_times[rank_index])
    if rank_index == len(elapsed_times):
        return float(elapsed_times[rank_index - 1])
    return float((elapsed_times[rank_index - 1] + elapsed_times[rank_index]) / 2)


def _report_and_plot_method_marker(
    ax: Axes,
    method_label: str,
    selected_rank: int,
    y_elapsed_time: float,
    empirical_minimum_rank: int,
    empirical_minimum_time: float,
    num_points: int,
    *,
    marker_size: float,
    color: str,
    marker: str,
) -> None:
    ax.scatter(
        selected_rank,
        y_elapsed_time,
        marker_size,
        color=color,
        marker=marker,
        label=method_label,
        zorder=3,
    )

    rank_difference = abs(selected_rank - empirical_minimum_rank)
    print(f"Best rank found by {method_label.lower()}:", selected_rank)
    print(
        f"Rank offset between empirical minimum and {method_label.lower()}:",
        rank_difference,
    )
    print(
        f"Difference in solve time between empirical minimum and {method_label.lower()}:",
        y_elapsed_time - empirical_minimum_time,
    )
    print(
        f"Relative error ({method_label.lower()}): {rank_difference / num_points * 100:.2f}%"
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
    """Compares the results of the exhaustive search, adaptive rank selection, and
    heuristic rank selection experiments for a given dataset and number of points.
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
    with open(exhaustive_search_results_path, "r") as file:
        exhaustive_search_results = ExhaustiveSearchResults.model_validate_json(
            file.read()
        )

    adaptive_rank_selection_results_path = (
        results_directory
        / "adaptive_rank_selection"
        / method_subpath
        / f"N_{num_points}{seed_component}.json"
    )
    with open(adaptive_rank_selection_results_path, "r") as file:
        adaptive_rank_selection_results = (
            AdaptiveRankSelectionResults.model_validate_json(file.read())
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
            "skipping heuristic marker in plot."
        )

    elapsed_times = np.asarray(exhaustive_search_results.elapsed_times)

    fig, ax = plt.subplots(figsize=(8, 6))

    not_converged = np.where(
        ~np.asarray(exhaustive_search_results.convergences, dtype=np.bool_)
    )[0]
    elapsed_times[not_converged] = elapsed_times.max()

    ax.plot(
        exhaustive_search_results.ranks,
        elapsed_times,
        label="Elapsed time",
    )

    if len(not_converged) > 0:
        ax.plot(
            np.asarray(exhaustive_search_results.ranks)[not_converged],
            elapsed_times[not_converged],
            color="red",
            label="Not converged",
        )

    # Mark the empirical minimum of the elapsed times from the exhaustive search results
    empirical_minimum = int(np.argmin(elapsed_times))
    empirical_minimum_rank = exhaustive_search_results.ranks[empirical_minimum]
    empirical_minimum_time = float(elapsed_times[empirical_minimum])
    print("Empirical minimum rank from exhaustive search:", empirical_minimum_rank)

    ax.scatter(
        empirical_minimum_rank,
        empirical_minimum_time,
        20**2,
        color="green",
        marker="s",
        label="Empirical minimum",
        zorder=3,
    )

    adaptive_elapsed_time = _interpolate_elapsed_time(
        exhaustive_search_results.ranks,
        elapsed_times,
        adaptive_rank_selection_results.best_rank,
    )
    _report_and_plot_method_marker(
        ax,
        "Adaptive method",
        adaptive_rank_selection_results.best_rank,
        adaptive_elapsed_time,
        empirical_minimum_rank,
        empirical_minimum_time,
        num_points,
        marker_size=30**2,
        color="orange",
        marker="*",
    )

    if heuristic_results is not None:
        if heuristic_results.recommended_rank <= exhaustive_search_results.ranks[-1]:
            heuristic_elapsed_time = _interpolate_elapsed_time(
                exhaustive_search_results.ranks,
                elapsed_times,
                heuristic_results.recommended_rank,
            )
        else:
            heuristic_elapsed_time = heuristic_results.real_elapsed_time

        print(
            "Heuristic measured elapsed time (seconds):",
            heuristic_results.real_elapsed_time,
        )
        _report_and_plot_method_marker(
            ax,
            "Heuristic method",
            heuristic_results.recommended_rank,
            heuristic_elapsed_time,
            empirical_minimum_rank,
            empirical_minimum_time,
            num_points,
            marker_size=20**2,
            color="purple",
            marker="D",
        )

    ax.set_xlabel("Rank of pivoted Cholesky preconditioner", fontsize=15)
    ax.set_ylabel("Elapsed time (seconds)", fontsize=15)

    legend = ax.legend(loc="upper right", fontsize=15)
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([15**2])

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
