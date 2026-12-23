from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import typer
from rich import print

from adaptive_rank.datasets.utils import load_dataset
from adaptive_rank.experiments import warm_up_code
from adaptive_rank.experiments.common import (
    HeuristicRankSelectionResults,
    RankSolveSummary,
)
from adaptive_rank.heuristic import (
    estimate_heuristic_rank,
    estimate_log_sqrt_rank,
    estimate_sqrt_rank,
    get_heuristic_hyperparameters,
)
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


def _construct_preconditioner(
    matrix: MatrixInterface,
    rank: int,
    pivoting_strategy: PivotedCholeskyStrategy,
    preconditioner_regularization_factor: float,
    seed: int | None,
) -> PivotedCholeskyPreconditioner:
    if pivoting_strategy == PivotedCholeskyStrategy.GREEDY:
        return GreedilyPivotedCholeskyPreconditioner(
            matrix,
            rank,
            preconditioner_regularization_factor,
            max(1, rank),
        )
    if pivoting_strategy == PivotedCholeskyStrategy.UNIFORM_RANDOM:
        generator = np.random.default_rng(seed)
        return UniformlyRandomPivotedCholeskyPreconditioner(
            generator,
            matrix,
            rank,
            preconditioner_regularization_factor,
        )
    if pivoting_strategy == PivotedCholeskyStrategy.RPCHOLESKY:
        generator = np.random.default_rng(seed)
        return RandomlyPivotedCholeskyPreconditioner(
            generator,
            matrix,
            rank,
            preconditioner_regularization_factor,
        )
    raise ValueError(f"Unsupported pivoting strategy: {pivoting_strategy.value}")


def _solve_with_rank(
    K_reg_adapted: MatrixInterface,
    K_unreg_adapted: MatrixInterface,
    b: Vector,
    rank: int,
    pivoting_strategy: PivotedCholeskyStrategy,
    preconditioner_regularization_factor: float,
    seed: int | None,
    tolerance: float,
    max_iterations: int,
    label: str,
) -> RankSolveSummary:
    """Solve the regularized linear system with a preconditioner built from the unregularized
    kernel matrix at `rank` and time the run.
    """
    print(
        f"Solving the system using PCG with {label} preconditioner rank k = {rank}..."
    )
    start_time = perf_counter()

    preconditioner = _construct_preconditioner(
        K_unreg_adapted,
        rank,
        pivoting_strategy,
        preconditioner_regularization_factor,
        seed,
    )
    preconditioner.compute_full()

    solver = PreconditionedConjugateGradientSolver(
        K_reg_adapted, b, preconditioner, tolerance
    )
    solution, num_iterations = solver.solve(max_iterations)

    end_time = perf_counter()
    real_elapsed_time = end_time - start_time

    residual_error_norm = np.linalg.vector_norm(K_reg_adapted @ solution - b).item()
    converged = (num_iterations < max_iterations) and (residual_error_norm <= tolerance)

    print(f"[{label}] Residual error norm:", residual_error_norm)
    print(f"[{label}] Number of iterations:", num_iterations)
    print(f"[{label}] Converged:", converged)
    print(
        f"[{label}] Time taken to solve the system (rank k = {rank}): {real_elapsed_time:.4g} seconds"
    )

    return RankSolveSummary(
        rank=rank,
        num_iterations=num_iterations,
        residual_error_norm=residual_error_norm,
        converged=converged,
        real_elapsed_time=real_elapsed_time,
    )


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
    heuristic_m: Annotated[
        float | None,
        typer.Option(
            help="Power-law exponent `m` for the Rule of Thumb heuristic. Defaults to 1.0 (or molecule-specific Table I value when enabled)."
        ),
    ] = None,
    heuristic_k_min: Annotated[
        float | None,
        typer.Option(
            help="Minimal preconditioner size `k_min` for the Rule of Thumb heuristic. Defaults to 100.0 (or molecule-specific Table I value when enabled)."
        ),
    ] = None,
    use_molecule_specific_hyperparameters: Annotated[
        bool,
        typer.Option(
            help="Use molecule-specific (m, k_min) values from Table I of the paper when available for the dataset."
        ),
    ] = False,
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
) -> None:
    """Evaluates the Rule of Thumb heuristic from Blücher et al. (2023) for selecting the
    pivoted Cholesky preconditioner rank, solves the problem with that rank, and records the runtime.
    """
    if dataset == "random-multivariate-normal":
        if seed is None:
            raise ValueError(
                "Seed must be specified for `random-multivariate-normal` dataset"
            )

        seed_component = f"_seed_{seed}"

    else:
        seed_component = ""

    if all:
        num_points = None

    print(f"Loading dataset '{dataset}'...")
    labeled_dataset = load_dataset(dataset, num_points, 1.0, 0.0, dimension, seed)

    points = labeled_dataset.X_train
    b = labeled_dataset.y_train.squeeze()

    N: int = points.shape[0]
    D: int = points.shape[1]
    print(f"Dataset loaded. Using N = {N} vectors, each of dimension D = {D}")

    base_params, found_molecule_specific = get_heuristic_hyperparameters(
        dataset, use_molecule_specific=use_molecule_specific_hyperparameters
    )
    if use_molecule_specific_hyperparameters and not found_molecule_specific:
        print(
            f"[yellow]No molecule-specific hyperparameters in Table I for '{dataset}'; falling back to default (m={base_params.m}, k_min={base_params.k_min}).[/yellow]"
        )

    resolved_m = heuristic_m if heuristic_m is not None else base_params.m
    resolved_k_min = (
        heuristic_k_min if heuristic_k_min is not None else base_params.k_min
    )
    used_molecule_specific = found_molecule_specific and (
        heuristic_m is None or heuristic_k_min is None
    )

    recommended_rank = estimate_heuristic_rank(N, m=resolved_m, k_min=resolved_k_min)
    sqrt_rank = estimate_sqrt_rank(N)
    log_sqrt_rank = estimate_log_sqrt_rank(N)
    print(
        f"Heuristic hyperparameters: m = {resolved_m}, k_min = {resolved_k_min} "
        f"(molecule-specific: {used_molecule_specific})"
    )
    print(
        f"Recommended preconditioner rank (RoT): k = {recommended_rank} "
        f"({recommended_rank / N * 100:.2f}% of N = {N})"
    )
    print(f"Benchmark rank sqrt(N): k = {sqrt_rank} ({sqrt_rank / N * 100:.2f}% of N)")
    print(
        f"Benchmark rank log(N)*sqrt(N): k = {log_sqrt_rank} "
        f"({log_sqrt_rank / N * 100:.2f}% of N)"
    )

    if use_keops:
        print("Constructing kernel matrix using PyKeOps...")

        if kernel_function == KernelFunction.RBF:
            K = rbf_kernel_keops(points, points)
        else:
            raise ValueError(f"Unsupported kernel function: {kernel_function.value}")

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

        start_time = perf_counter()

        if kernel_function == KernelFunction.RBF:
            K = rbf_kernel(points, points)
        elif kernel_function == KernelFunction.EXPONENTIAL:
            K = exponential_kernel(points, points)
        else:
            raise ValueError(f"Unsupported kernel function: {kernel_function.value}")
        K_unreg_adapted = NumPyArrayAdapter(K)
        K_reg_adapted = RegularizedMatrixAdapter(
            K_unreg_adapted, kernel_matrix_regularization_factor
        )

        end_time = perf_counter()
        print(f"Kernel matrix constructed in {end_time - start_time:.4g} seconds.")

    warm_up_code(N)

    rot_summary = _solve_with_rank(
        K_reg_adapted,
        K_unreg_adapted,
        b,
        recommended_rank,
        pivoting_strategy,
        preconditioner_regularization_factor,
        seed,
        tolerance,
        max_iterations,
        label="heuristic (RoT)",
    )
    sqrt_summary = _solve_with_rank(
        K_reg_adapted,
        K_unreg_adapted,
        b,
        sqrt_rank,
        pivoting_strategy,
        preconditioner_regularization_factor,
        seed,
        tolerance,
        max_iterations,
        label="sqrt(N)",
    )
    log_sqrt_summary = _solve_with_rank(
        K_reg_adapted,
        K_unreg_adapted,
        b,
        log_sqrt_rank,
        pivoting_strategy,
        preconditioner_regularization_factor,
        seed,
        tolerance,
        max_iterations,
        label="log(N)*sqrt(N)",
    )

    results = HeuristicRankSelectionResults(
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
        heuristic_m=resolved_m,
        heuristic_k_min=resolved_k_min,
        used_molecule_specific_hyperparameters=used_molecule_specific,
        recommended_rank=recommended_rank,
        num_iterations=rot_summary.num_iterations,
        residual_error_norm=rot_summary.residual_error_norm,
        converged=rot_summary.converged,
        real_elapsed_time=rot_summary.real_elapsed_time,
        sqrt_n_benchmark=sqrt_summary,
        log_n_sqrt_n_benchmark=log_sqrt_summary,
    )

    print("Saving results to disk...")

    results_directory = (
        Path("results/heuristic_rank_selection")
        / f"kernel_{kernel_function.value}"
        / f"pivoting_{pivoting_strategy.value}"
        / dataset
    )
    results_directory.mkdir(parents=True, exist_ok=True)

    results_path = results_directory / f"N_{N}{seed_component}.json"
    with open(results_path, "w") as file:
        file.write(results.model_dump_json(indent=2))


if __name__ == "__main__":
    typer.run(main)
