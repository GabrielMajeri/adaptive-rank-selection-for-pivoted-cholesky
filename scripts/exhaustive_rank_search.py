from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.figure import Figure
from rich import print
from tqdm import tqdm

from adaptive_rank.datasets.utils import load_dataset
from adaptive_rank.experiments import warm_up_code
from adaptive_rank.experiments.common import ExhaustiveSearchResults
from adaptive_rank.interface import (
    LazyTensorKernelAdapter,
    MatrixInterface,
    NumPyArrayAdapter,
    RegularizedMatrixAdapter,
)
from adaptive_rank.kernels import (
    KernelFunction,
    exponential_kernel,
    rbf_kernel,
    rbf_kernel_keops,
)
from adaptive_rank.preconditioner import (
    GreedilyPivotedCholeskyPreconditioner,
    PivotedCholeskyPreconditioner,
    PivotedCholeskyStrategy,
    RandomlyPivotedCholeskyPreconditioner,
    UniformlyRandomPivotedCholeskyPreconditioner,
)
from adaptive_rank.solver import PreconditionedConjugateGradientSolver
from adaptive_rank.types import Vector


def main(
    dataset: Annotated[
        str, typer.Option(help="Identifier of dataset to use.")
    ] = "random-multivariate-normal",
    num_points: Annotated[
        int | None,
        typer.Option(
            "--num-points",
            "-N",
            help="Number of points of the dataset. Equal to the dimension of the kernel matrix.",
        ),
    ] = 1000,
    all: Annotated[
        bool,
        typer.Option(
            help="Use all points of the dataset. Overrides the `num_points` option."
        ),
    ] = False,
    dimension: Annotated[
        int | None,
        typer.Option(
            "--dimension",
            "-D",
            help="Dimension of each point's feature vector. Only relevant for synthetic datasets.",
        ),
    ] = 16,
    seed: Annotated[
        int | None, typer.Option(help="Seed for random number generator")
    ] = 42,
    kernel_function: Annotated[
        KernelFunction,
        typer.Option(
            help=f"Kernel function to use for constructing the kernel matrix. Options: {', '.join([k.value for k in KernelFunction])}"
        ),
    ] = KernelFunction.RBF,
    kernel_matrix_regularization_factor: Annotated[
        float,
        typer.Option(
            help="Regularization factor for the kernel matrix. Added to the diagonal of the kernel matrix to ensure positive definiteness and improve numerical stability."
        ),
    ] = 1e-5,
    pivoting_strategy: Annotated[
        PivotedCholeskyStrategy,
        typer.Option(
            help=f"Preconditioner to use for the conjugate gradient solver. Options: {', '.join([p.value for p in PivotedCholeskyStrategy])}"
        ),
    ] = PivotedCholeskyStrategy.GREEDY,
    preconditioner_regularization_factor: Annotated[
        float,
        typer.Option(
            help="Regularization factor for the preconditioner. Added to the diagonal of the preconditioner matrix to ensure positive definiteness and improve numerical stability."
        ),
    ] = 1e-5,
    max_rank: Annotated[
        int | None,
        typer.Option(help="Rank up to which to exhaustively check solve time"),
    ] = None,
    rank_step: Annotated[
        int,
        typer.Option(
            help="Number of ranks by which to increase preconditioner's rank before again determining solver's full elapsed time"
        ),
    ] = 50,
    tolerance: Annotated[
        float,
        typer.Option(
            help="Tolerance for the conjugate gradient solver. If the residual error norm is below this value, the solver is considered to have converged."
        ),
    ] = 1e-5,
    max_iterations: Annotated[
        int,
        typer.Option(
            help="Maximum number of iterations for the conjugate gradient solver. If exceeded, the solver will be considered to have not converged."
        ),
    ] = 5000,
    use_keops: Annotated[
        bool, typer.Option(help="Use PyKeOps for kernel matrix computation")
    ] = False,
    use_tqdm: Annotated[
        bool, typer.Option(help="Enable tqdm for interactive progress bars")
    ] = True,
    plot_only: Annotated[
        bool,
        typer.Option(
            help="Skip performing experiment and just plot results from a previous run"
        ),
    ] = False,
    hide_title: Annotated[
        bool,
        typer.Option(
            help="Hide title in plot. Useful for including figures in LaTeX documents."
        ),
    ] = False,
) -> None:
    """Tries to find the optimal rank for solving a dense linear system
    (using the conjugate gradient method together with
    the pivoted Cholesky decomposition as a preconditioner)
    by repeatedly solving the system with preconditioners of various fixed ranks.
    """
    if all:
        num_points = None

    results_directory = (
        Path("results/exhaustive_search")
        / f"kernel_{kernel_function.value}"
        / f"pivoting_{pivoting_strategy.value}"
        / dataset
    )

    if dataset == "random-multivariate-normal":
        if seed is None:
            raise ValueError(
                "Seed must be specified for `random-multivariate-normal` dataset"
            )

        seed_component = f"_seed_{seed}"
    else:
        seed_component = ""

    if plot_only:
        if not num_points:
            print(
                "[red]Error: --num-points must be specified when using --plot-only[/red]"
            )
            raise typer.Exit(1)

        N = num_points

        max_rank = max_rank if max_rank is not None else N // 2

        results_path = (
            results_directory
            / f"N_{N}{seed_component}_max_k_{max_rank}_step_{rank_step}.json"
        )

        if not results_path.exists():
            print(f"[red]Error: results file '{results_path}' not found[/red]")
            raise typer.Exit(1)

        with open(results_path, "r") as file:
            results = ExhaustiveSearchResults.model_validate_json(file.read())

    else:
        print(f"Loading dataset '{dataset}'...")
        labeled_dataset = load_dataset(dataset, num_points, 1.0, 0.0, dimension, seed)

        points = labeled_dataset.X_train
        b = labeled_dataset.y_train.squeeze()

        N: int = points.shape[0]
        D: int = points.shape[1]

        print(f"Working with N = {N} vectors of dimension D = {D}")

        max_rank = max_rank if max_rank is not None else N // 2

        results_path = (
            results_directory
            / f"N_{N}{seed_component}_max_k_{max_rank}_step_{rank_step}.json"
        )

        if use_keops:
            print("Constructing kernel matrix using PyKeOps...")
            if kernel_function == KernelFunction.RBF:
                K = rbf_kernel_keops(points, points)
            else:
                raise NotImplementedError(
                    f"Unsupported kernel function for PyKeOps: '{kernel_function.value}'"
                )

            K_unreg_adapted: MatrixInterface = LazyTensorKernelAdapter(
                K,
                dtype=points.dtype,
                get_row=lambda row: rbf_kernel(points[row : row + 1], points).squeeze(
                    axis=0
                ),
            )
            K_reg_adapted: MatrixInterface = RegularizedMatrixAdapter(
                K_unreg_adapted, kernel_matrix_regularization_factor
            )
        else:
            print("Constructing kernel matrix using NumPy...")
            if kernel_function == KernelFunction.RBF:
                K = rbf_kernel(points, points)
            elif kernel_function == KernelFunction.EXPONENTIAL:
                K = exponential_kernel(points, points)
            else:
                raise NotImplementedError(
                    f"Unsupported kernel function for NumPy: '{kernel_function.value}'"
                )

            K_unreg_adapted = NumPyArrayAdapter(K)
            K_reg_adapted = RegularizedMatrixAdapter(
                K_unreg_adapted, kernel_matrix_regularization_factor
            )

        warm_up_code(N)

        ranks = list(range(0, max_rank, rank_step))
        num_iterations_per_rank: list[int] = []
        residual_error_norms: list[float] = []
        elapsed_times: list[float] = []
        convergences: list[bool] = []
        pivots: list[float] = []

        def construct_pivoted_cholesky_preconditioner(
            matrix: MatrixInterface, rank: int
        ) -> PivotedCholeskyPreconditioner:
            if pivoting_strategy == PivotedCholeskyStrategy.GREEDY:
                return GreedilyPivotedCholeskyPreconditioner(
                    matrix, rank, preconditioner_regularization_factor, rank
                )
            elif pivoting_strategy == PivotedCholeskyStrategy.UNIFORM_RANDOM:
                generator = np.random.default_rng(seed)
                return UniformlyRandomPivotedCholeskyPreconditioner(
                    generator, matrix, rank, preconditioner_regularization_factor
                )
            elif pivoting_strategy == PivotedCholeskyStrategy.RPCHOLESKY:
                generator = np.random.default_rng(seed)
                return RandomlyPivotedCholeskyPreconditioner(
                    generator, matrix, rank, preconditioner_regularization_factor
                )
            else:
                raise NotImplementedError(
                    f"Unsupported pivoting strategy: '{pivoting_strategy.value}'"
                )

        if use_tqdm:
            ranks_iterator = tqdm(ranks)
        else:
            ranks_iterator = iter(ranks)

        print(
            f"Solving system using pivoted Cholesky preconditioner with every rank from 0 to {max_rank}"
        )
        for target_rank in ranks_iterator:
            num_iterations, residual_error_norm, elapsed_time, converged, last_pivot = (
                solve_system_using_pivoted_cholesky_preconditioner(
                    K_reg_adapted,
                    K_unreg_adapted,
                    b,
                    target_rank,
                    construct_pivoted_cholesky_preconditioner,
                    tolerance,
                    max_iterations,
                )
            )
            num_iterations_per_rank.append(num_iterations)
            residual_error_norms.append(residual_error_norm)
            elapsed_times.append(elapsed_time)
            convergences.append(converged)
            pivots.append(last_pivot)

        results = ExhaustiveSearchResults(
            dataset=dataset,
            num_points=N,
            dimension=D,
            seed=seed,
            kernel_function=kernel_function.value,
            kernel_matrix_regularization_factor=kernel_matrix_regularization_factor,
            pivoting_strategy=pivoting_strategy.value,
            preconditioner_regularization_factor=preconditioner_regularization_factor,
            tolerance=tolerance,
            max_iterations=max_iterations,
            ranks=ranks,
            num_iterations=num_iterations_per_rank,
            residual_error_norms=residual_error_norms,
            elapsed_times=elapsed_times,
            convergences=convergences,
            pivots=pivots,
        )

        print("Saving results to disk...")
        results_directory.mkdir(parents=True, exist_ok=True)

        with open(results_path, "w") as file:
            file.write(results.model_dump_json(indent=2))

    print("Plotting results...")
    plots_directory = (
        Path("plots/exhaustive_search")
        / f"kernel_{kernel_function.value}"
        / f"pivoting_{pivoting_strategy.value}"
        / dataset
    )
    plots_directory.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(dpi=200)

    if not hide_title:
        figure.suptitle(
            "Solving kernel ridge regression problem\n"
            "using CG with pivoted Cholesky preconditioner"
        )

    plot_results(figure, results)
    figure.tight_layout()
    figure.savefig(
        plots_directory / f"N_{N}{seed_component}_max_k_{max_rank}_step_{rank_step}.pdf"
    )


def solve_system_using_pivoted_cholesky_preconditioner(
    A: MatrixInterface,
    K: MatrixInterface,
    b: Vector,
    rank: int,
    preconditioner_factory: Callable[
        [MatrixInterface, int], PivotedCholeskyPreconditioner
    ],
    tolerance: float,
    max_iterations: int,
) -> tuple[int, float, float, bool, float]:
    """Solves the regularized linear system `A x = b` using the conjugate gradient method,
    with a partial pivoted Cholesky preconditioner built from the unregularized matrix `K`.
    """
    start_time = perf_counter()

    preconditioner = preconditioner_factory(K, rank)
    preconditioner.compute_full()

    last_pivot = preconditioner.latest_pivot

    solver = PreconditionedConjugateGradientSolver(A, b, preconditioner, tolerance)

    solution, num_iterations = solver.solve(max_iterations)

    end_time = perf_counter()
    elapsed_time = end_time - start_time

    residual_error_norm = np.linalg.vector_norm(A @ solution - b).item()

    converged = (num_iterations < max_iterations) and (residual_error_norm <= tolerance)

    return num_iterations, residual_error_norm, elapsed_time, converged, last_pivot


def plot_results(figure: Figure, results: ExhaustiveSearchResults) -> None:
    ranks = np.asarray(results.ranks)
    elapsed_times = np.asarray(results.elapsed_times, dtype=float)
    convergences = np.asarray(results.convergences, dtype=np.bool_)

    not_converged = np.where(~convergences)[0]

    ax = figure.add_subplot(1, 1, 1)

    ax.plot(ranks, elapsed_times, label="Elapsed time")

    if len(not_converged) > 0:
        ax.scatter(
            ranks[not_converged],
            elapsed_times[not_converged],
            color="red",
            marker="x",
            zorder=4,
            label="Not converged",
        )

    ax.set_xlabel("Rank of pivoted Cholesky preconditioner")
    ax.set_ylabel("Elapsed time (seconds)")

    ax.legend()
    ax.grid()


if __name__ == "__main__":
    typer.run(main)
