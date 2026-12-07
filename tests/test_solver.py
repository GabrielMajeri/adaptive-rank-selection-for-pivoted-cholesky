import numpy as np
import pytest
from conftest import (  # pyright: ignore[reportImplicitRelativeImport]
    generate_random_spd_matrix,
)

from adaptive_rank.interface import NumPyArrayAdapter
from adaptive_rank.preconditioner import (
    GreedilyPivotedCholeskyPreconditioner,
    IdentityPreconditioner,
)
from adaptive_rank.solver import (
    PreconditionedConjugateGradientSolver,
)
from adaptive_rank.types import Matrix, Vector


def generate_random_spd_system(
    rng: np.random.Generator, dimension: int, regularization_factor: float = 1e-3
) -> tuple[Matrix, Vector]:
    A = generate_random_spd_matrix(rng, dimension, regularization_factor)
    b = rng.normal(size=(dimension,))
    return A, b


def test_can_solve_spd_system_using_cg_with_no_preconditioner() -> None:
    rng = np.random.default_rng(1234)

    dimension = 16
    A, b = generate_random_spd_system(rng, dimension)

    tolerance = 1e-5

    solver = PreconditionedConjugateGradientSolver(
        coefficients=NumPyArrayAdapter(A),
        biases=b,
        preconditioner=IdentityPreconditioner(),
        tolerance=tolerance,
    )

    result, iterations = solver.solve()

    assert iterations < 2 * dimension
    assert np.linalg.vector_norm(A @ result - b) < tolerance


def test_can_solve_spd_system_using_cg_with_pivoted_cholesky_preconditioner_at_partial_rank() -> (
    None
):
    rng = np.random.default_rng(42)

    dimension = 64
    A, b = generate_random_spd_system(rng, dimension)

    A_adapted = NumPyArrayAdapter(A)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        A_adapted, dimension, regularization_factor=1e-3
    )

    tolerance = 1e-5

    solver = PreconditionedConjugateGradientSolver(
        coefficients=A_adapted,
        biases=b,
        preconditioner=preconditioner,
        tolerance=tolerance,
    )

    result_without_prec, iterations_without_prec = solver.solve()
    assert np.linalg.vector_norm(A @ result_without_prec - b).item() <= tolerance

    assert iterations_without_prec < 1000

    for _ in range(32):
        preconditioner.update_inner()
    preconditioner.update_outer()

    solver.restart(np.ones_like(solver.solution))

    result_with_prec, iterations_with_prec = solver.solve()

    assert iterations_with_prec < iterations_without_prec
    assert np.linalg.vector_norm(A @ result_with_prec - b).item() <= tolerance


def test_can_solve_spd_system_using_cg_with_pivoted_cholesky_preconditioner_at_full_rank() -> (
    None
):
    rng = np.random.default_rng(1234)

    dimension = 16
    A, b = generate_random_spd_system(rng, dimension)

    A_adapted = NumPyArrayAdapter(A)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        A_adapted, dimension, regularization_factor=1e-5
    )
    preconditioner.compute_full()

    tolerance = 1e-5

    solver = PreconditionedConjugateGradientSolver(
        coefficients=A_adapted,
        biases=b,
        preconditioner=preconditioner,
        tolerance=tolerance,
    )

    result, iterations = solver.solve()

    assert iterations <= 3
    assert np.linalg.vector_norm(A @ result - b) < tolerance


def test_solver_recomputes_residual_at_configured_interval() -> None:
    rng = np.random.default_rng(123)
    dimension = 24
    A, b = generate_random_spd_system(rng, dimension, regularization_factor=1e-4)

    solver = PreconditionedConjugateGradientSolver(
        coefficients=NumPyArrayAdapter(A),
        biases=b,
        preconditioner=IdentityPreconditioner(),
        tolerance=1e-8,
    )

    recompute_iterations: list[int] = []
    original_recompute = solver.recompute_residual
    step_count = 0
    original_step = solver.step

    def tracked_step() -> None:
        nonlocal step_count
        step_count += 1
        original_step()

    def tracked_recompute() -> None:
        recompute_iterations.append(step_count)
        original_recompute()

    solver.step = tracked_step  # type: ignore[method-assign]
    solver.recompute_residual = tracked_recompute  # type: ignore[method-assign]

    result, iterations = solver.solve(
        max_iterations=50, residual_recomputation_interval=5
    )

    expected_periodic = [k for k in range(5, iterations, 5)]
    for k in expected_periodic:
        assert k in recompute_iterations
    if iterations < 50:
        assert iterations in recompute_iterations
    assert np.linalg.vector_norm(A @ result - b) <= 1e-8


def test_solver_prevents_premature_exit_from_residual_drift() -> None:
    rng = np.random.default_rng(7)
    dimension = 16
    A, b = generate_random_spd_system(rng, dimension, regularization_factor=1e-3)
    tolerance = 1e-5

    solver = PreconditionedConjugateGradientSolver(
        coefficients=NumPyArrayAdapter(A),
        biases=b,
        preconditioner=IdentityPreconditioner(),
        tolerance=tolerance,
    )

    original_step = solver.step
    injected_drift = False

    def drifting_step() -> None:
        nonlocal injected_drift
        original_step()
        if not injected_drift:
            injected_drift = True
            # Artificially under-report the recursive residual on iteration 1
            solver.residual_error[:] = 0.0
            solver.residual_error_norm = tolerance * 0.5

    solver.step = drifting_step  # type: ignore[method-assign]

    result, iterations = solver.solve(
        max_iterations=200, residual_recomputation_interval=None
    )

    assert injected_drift
    assert iterations > 1
    assert np.linalg.vector_norm(A @ result - b).item() <= tolerance


def test_solver_rejects_non_positive_residual_recomputation_interval() -> None:
    rng = np.random.default_rng(1)
    A, b = generate_random_spd_system(rng, 8)
    solver = PreconditionedConjugateGradientSolver(
        coefficients=NumPyArrayAdapter(A),
        biases=b,
        preconditioner=IdentityPreconditioner(),
    )

    with pytest.raises(ValueError, match="residual_recomputation_interval"):
        solver.solve(residual_recomputation_interval=0)

    with pytest.raises(ValueError, match="residual_recomputation_interval"):
        solver.solve(residual_recomputation_interval=-5)
