import numpy as np
import scipy
from conftest import (  # pyright: ignore[reportImplicitRelativeImport]
    generate_random_spd_matrix,
)

from adaptive_rank.interface import (
    LazyTensorKernelAdapter,
    NumPyArrayAdapter,
    RegularizedMatrixAdapter,
)
from adaptive_rank.kernels import rbf_kernel, rbf_kernel_keops
from adaptive_rank.preconditioner import (
    GreedilyPivotedCholeskyPreconditioner,
    RandomlyPivotedCholeskyPreconditioner,
    UniformlyRandomPivotedCholeskyPreconditioner,
)
from adaptive_rank.solver import PreconditionedConjugateGradientSolver


def test_greedily_pivoted_cholesky_can_compute_full_decomposition() -> None:
    rng = np.random.default_rng(7)

    dimension = 10
    tolerance = 1e-10

    A = generate_random_spd_matrix(rng, dimension)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        matrix=NumPyArrayAdapter(A), max_rank=dimension, regularization_factor=0
    )

    for _ in range(dimension):
        preconditioner.update_inner()

    # The preconditioner should now have the full Cholesky decomposition
    L = preconditioner._preconditioner_upper[:dimension, :].T  # pyright: ignore[reportPrivateUsage]

    reconstructed_A = L @ L.T

    assert np.allclose(A, reconstructed_A, atol=tolerance), (
        "The full Cholesky decomposition was not computed correctly"
    )


def test_pivoted_cholesky_capacitance_factor_is_fortran_contiguous_and_accurate() -> (
    None
):
    rng = np.random.default_rng(11)
    dimension = 40
    reg = 1e-3
    A = generate_random_spd_matrix(rng, dimension, regularization_factor=reg)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        matrix=NumPyArrayAdapter(A),
        max_rank=30,
        regularization_factor=reg,
        allocation_size=16,
    )

    # Partial update where current_rank < allocated capacity (exercises slice path)
    for _ in range(12):
        preconditioner.update_inner()
    preconditioner.update_outer()

    factor = preconditioner._capacitance_cholesky_factor  # pyright: ignore[reportPrivateUsage]
    assert factor is not None
    assert factor.flags.f_contiguous

    U = preconditioner._preconditioner_upper[:12, :]  # pyright: ignore[reportPrivateUsage]
    rhs = rng.normal(size=(dimension,))
    expected = np.linalg.solve(U.T @ U + reg * np.eye(dimension), rhs)
    actual = preconditioner.apply(rhs)
    assert np.allclose(actual, expected, rtol=1e-8, atol=1e-8)

    # Full update where current_rank == max_rank
    preconditioner.compute_full()
    full_factor = preconditioner._capacitance_cholesky_factor  # pyright: ignore[reportPrivateUsage]
    assert full_factor is not None
    assert full_factor.flags.f_contiguous

    U_full = preconditioner._preconditioner_upper[:30, :]  # pyright: ignore[reportPrivateUsage]
    expected_full = np.linalg.solve(U_full.T @ U_full + reg * np.eye(dimension), rhs)
    actual_full = preconditioner.apply(rhs)
    assert np.allclose(actual_full, expected_full, rtol=1e-8, atol=1e-8)


def test_greedily_pivoted_cholesky_decomposition_matches_lapack() -> None:
    rng = np.random.default_rng(7)

    dimension = 4
    A = generate_random_spd_matrix(rng, dimension)

    tolerance = 1e-5

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        matrix=NumPyArrayAdapter(A), max_rank=dimension, regularization_factor=0
    )
    preconditioner.compute_full()

    U = preconditioner._preconditioner_upper  # pyright: ignore[reportPrivateUsage]

    U_lapack, piv, _rank, _info = scipy.linalg.lapack.dpstrf(
        A, tol=tolerance, lower=False
    )

    # LAPACK returns junk values in the lower half
    U_lapack = np.triu(U_lapack)

    P = np.zeros((dimension, dimension), dtype=np.float64)
    for k in range(len(piv)):
        P[piv[k] - 1, k] = 1

    assert U.shape == U_lapack.shape
    assert np.allclose(U, U_lapack @ P.mT, atol=tolerance, rtol=tolerance)
    assert np.allclose(
        U.mT @ U, P @ U_lapack.mT @ U_lapack @ P.mT, rtol=tolerance, atol=tolerance
    )


def test_greedily_pivoted_cholesky_decomposition_gives_correct_factors() -> None:
    rng = np.random.default_rng(7)

    dimension = 32

    A = generate_random_spd_matrix(rng, dimension)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        matrix=NumPyArrayAdapter(A), max_rank=dimension, regularization_factor=1e-3
    )

    rank = 28
    for _ in range(rank):
        preconditioner.update_inner()

    U = preconditioner._preconditioner_upper[:rank, :]  # pyright: ignore[reportPrivateUsage]

    x = rng.normal(size=(dimension,))
    x_norm = np.linalg.norm(x).item()

    correct_result = A @ x
    lra_result = U.T @ (U @ x)

    assert np.linalg.norm(lra_result - correct_result).item() / x_norm < 1


def test_uniformly_random_pivoted_cholesky_can_compute_full_decomposition() -> None:
    rng = np.random.default_rng(7)

    dimension = 10
    tolerance = 1e-10

    A = generate_random_spd_matrix(rng, dimension)

    preconditioner = UniformlyRandomPivotedCholeskyPreconditioner(
        generator=rng,
        matrix=NumPyArrayAdapter(A),
        max_rank=dimension,
        regularization_factor=None,
    )

    for _ in range(dimension):
        preconditioner.update_inner()

    # The preconditioner should now have the full Cholesky decomposition
    L = preconditioner._preconditioner_upper[:dimension, :].T  # pyright: ignore[reportPrivateUsage]

    reconstructed_A = L @ L.T

    assert np.allclose(A, reconstructed_A, atol=tolerance), (
        "The full Cholesky decomposition was not computed correctly"
    )


def test_regularized_matrix_adapter_does_not_mutate_underlying_matrix() -> None:
    rng = np.random.default_rng(19)
    dimension = 12
    reg = 1e-2
    X = rng.normal(size=(dimension, 4))
    K = rbf_kernel(X, X)
    K_copy = K.copy()

    K_unreg = NumPyArrayAdapter(K)
    A_reg = RegularizedMatrixAdapter(K_unreg, reg)
    rhs = rng.normal(size=(dimension,))
    expected_A = K + reg * np.eye(dimension)

    assert np.allclose(A_reg @ rhs, expected_A @ rhs)
    assert np.allclose(A_reg.diagonal(), np.diagonal(expected_A))
    for i in range(dimension):
        assert np.allclose(A_reg[i], expected_A[i, :])
    assert np.array_equal(K, K_copy)


def test_full_rank_preconditioner_on_unregularized_kernel_avoids_double_regularization() -> (
    None
):
    rng = np.random.default_rng(23)
    dimension = 20
    reg = 1e-2
    X = rng.normal(size=(dimension, 4))
    K = rbf_kernel(X, X)
    b = rng.normal(size=(dimension,))

    K_unreg = NumPyArrayAdapter(K)
    A_reg = RegularizedMatrixAdapter(K_unreg, reg)

    preconditioner = GreedilyPivotedCholeskyPreconditioner(
        matrix=K_unreg, max_rank=dimension, regularization_factor=reg
    )
    preconditioner.compute_full()

    # At full rank, P = U^T U + reg * I should equal K + reg * I (not K + 2 * reg * I).
    expected_inv_b = np.linalg.solve(K + reg * np.eye(dimension), b)
    assert np.allclose(preconditioner.apply(b), expected_inv_b, rtol=1e-8, atol=1e-8)

    solver = PreconditionedConjugateGradientSolver(
        coefficients=A_reg,
        biases=b,
        preconditioner=preconditioner,
        tolerance=1e-8,
    )
    solution, num_iterations = solver.solve()
    assert num_iterations == 1
    assert np.allclose(solution, expected_inv_b, rtol=1e-8, atol=1e-8)


def test_pivoted_cholesky_handles_zero_pivots_on_rank_deficient_matrix() -> None:
    rng = np.random.default_rng(31)
    # Duplicate points produce a rank-deficient unregularized RBF kernel matrix.
    unique_points = rng.normal(size=(4, 3))
    X = np.vstack([unique_points, unique_points])
    K = rbf_kernel(X, X)
    K_unreg = NumPyArrayAdapter(K)
    dimension = K.shape[0]
    reg = 1e-4
    rhs = rng.normal(size=(dimension,))
    expected = np.linalg.solve(K + reg * np.eye(dimension), rhs)

    for prec in (
        GreedilyPivotedCholeskyPreconditioner(
            matrix=K_unreg, max_rank=dimension, regularization_factor=reg
        ),
        UniformlyRandomPivotedCholeskyPreconditioner(
            generator=np.random.default_rng(5),
            matrix=K_unreg,
            max_rank=dimension,
            regularization_factor=reg,
        ),
        RandomlyPivotedCholeskyPreconditioner(
            generator=np.random.default_rng(5),
            matrix=K_unreg,
            max_rank=dimension,
            regularization_factor=reg,
        ),
    ):
        prec.compute_full()
        assert np.all(np.isfinite(prec.apply(rhs)))
        assert np.allclose(prec.apply(rhs), expected, rtol=1e-7, atol=1e-7)


def test_keops_path_matches_fixed_numpy_path() -> None:
    rng = np.random.default_rng(37)
    dimension = 24
    reg = 1e-3
    X = rng.normal(size=(dimension, 5))
    b = rng.normal(size=(dimension,))

    # Fixed NumPy path
    K_np = rbf_kernel(X, X)
    K_unreg_np = NumPyArrayAdapter(K_np)
    A_reg_np = RegularizedMatrixAdapter(K_unreg_np, reg)

    # KeOps path (matching scripts: unregularized LazyTensorKernelAdapter + RegularizedMatrixAdapter)
    K_keops_tensor = rbf_kernel_keops(X, X)
    K_unreg_keops = LazyTensorKernelAdapter(
        K_keops_tensor,
        dtype=X.dtype,
        get_row=lambda row: rbf_kernel(X[row : row + 1], X).squeeze(axis=0),
    )
    A_reg_keops = RegularizedMatrixAdapter(K_unreg_keops, reg)

    assert np.allclose(K_unreg_keops.diagonal(), K_unreg_np.diagonal())
    assert np.allclose(A_reg_keops.diagonal(), A_reg_np.diagonal())
    assert np.allclose(A_reg_keops @ b, A_reg_np @ b, rtol=1e-12, atol=1e-12)
    assert np.allclose(K_unreg_keops[0], K_unreg_np[0], rtol=1e-12, atol=1e-12)
    assert np.allclose(A_reg_keops[0], A_reg_np[0], rtol=1e-12, atol=1e-12)

    rank = 12
    prec_np = GreedilyPivotedCholeskyPreconditioner(K_unreg_np, rank, reg)
    prec_keops = GreedilyPivotedCholeskyPreconditioner(K_unreg_keops, rank, reg)
    prec_np.compute_full()
    prec_keops.compute_full()

    assert np.allclose(prec_keops.apply(b), prec_np.apply(b), rtol=1e-10, atol=1e-10)

    sol_np, iters_np = PreconditionedConjugateGradientSolver(
        A_reg_np, b, prec_np, tolerance=1e-8
    ).solve()
    sol_keops, iters_keops = PreconditionedConjugateGradientSolver(
        A_reg_keops, b, prec_keops, tolerance=1e-8
    ).solve()

    assert iters_keops == iters_np
    assert np.allclose(sol_keops, sol_np, rtol=1e-8, atol=1e-8)
