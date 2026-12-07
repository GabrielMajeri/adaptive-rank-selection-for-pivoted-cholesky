import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pytest

from adaptive_rank.experiments.common import (
    ExhaustiveSearchResults,
    find_empirical_minimum_index,
)
from adaptive_rank.kernels import KernelFunction
from adaptive_rank.preconditioner import PivotedCholeskyStrategy

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, relative_path: str) -> ModuleType:
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


launch_slurm_jobs = _load_module(
    "launch_slurm_jobs", "scripts/slurm/launch_slurm_jobs.py"
)
plot_method_comparison = _load_module(
    "plot_method_comparison", "scripts/plot_method_comparison.py"
)


def test_build_slurm_script_subset_steps() -> None:
    job = launch_slurm_jobs.SlurmJobSpec(
        dataset="sgdml-aspirin",
        num_points=20000,
        kernel_function=KernelFunction.RBF,
        pivoting_strategy=PivotedCholeskyStrategy.GREEDY,
        max_rank=10000,
        rank_step=100,
        seed=42,
    )
    script = launch_slurm_jobs.build_slurm_script(
        job,
        (
            launch_slurm_jobs.PipelineStep.COMPARISON,
            launch_slurm_jobs.PipelineStep.HEURISTIC,
        ),
        use_molecule_specific_hyperparameters=True,
        partition="interactive",
        time_limit="02:00:00",
    )

    assert "#SBATCH --partition=interactive" in script
    assert "#SBATCH --time=02:00:00" in script
    assert "#SBATCH --output=logs/heuristic_comparison_%j.log" in script
    assert "scripts/exhaustive_rank_search.py" not in script
    assert "scripts/adaptive_rank_selection.py" not in script
    assert "scripts/heuristic_rank_selection.py" in script
    assert "--use-molecule-specific-hyperparameters" in script
    assert "scripts/plot_method_comparison.py" in script
    assert "--seed 42" in script
    assert script.index("heuristic_rank_selection.py") < script.index(
        "plot_method_comparison.py"
    )


def test_build_slurm_script_all_steps_canonical_order() -> None:
    job = launch_slurm_jobs.SlurmJobSpec(
        dataset="libsvm-cadata",
        num_points=10000,
        kernel_function=KernelFunction.RBF,
        pivoting_strategy=PivotedCholeskyStrategy.RPCHOLESKY,
        max_rank=5000,
        rank_step=100,
        seed=7,
    )
    script = launch_slurm_jobs.build_slurm_script(
        job,
        (
            launch_slurm_jobs.PipelineStep.COMPARISON,
            launch_slurm_jobs.PipelineStep.ADAPTIVE,
            launch_slurm_jobs.PipelineStep.EXHAUSTIVE,
            launch_slurm_jobs.PipelineStep.HEURISTIC,
        ),
    )

    assert "#SBATCH --output=logs/full_pipeline_%j.log" in script
    positions = [
        script.index("scripts/exhaustive_rank_search.py"),
        script.index("scripts/adaptive_rank_selection.py"),
        script.index("scripts/heuristic_rank_selection.py"),
        script.index("scripts/plot_method_comparison.py"),
    ]
    assert positions == sorted(positions)


def test_discover_existing_jobs_and_deduplication(tmp_path: Path) -> None:
    exh_base = tmp_path / "exhaustive_search" / "kernel_rbf"
    adp_base = tmp_path / "adaptive_rank_selection" / "kernel_rbf"

    # Legacy random-multivariate-normal pair without _seed_ in filename (seed=42 in JSON)
    rmn_exh = exh_base / "pivoting_uniform" / "random-multivariate-normal"
    rmn_adp = adp_base / "pivoting_uniform" / "random-multivariate-normal"
    rmn_exh.mkdir(parents=True)
    rmn_adp.mkdir(parents=True)
    (rmn_exh / "N_5000_max_k_2500_step_100.json").write_text('{"seed": 42}')
    (rmn_adp / "N_5000.json").write_text('{"seed": 42}')

    # Duplicate exhaustive files for same (dataset, N, kernel, pivoting, seed) -> prefer N//2
    uracil_exh = exh_base / "pivoting_greedy" / "sgdml-uracil"
    uracil_adp = adp_base / "pivoting_greedy" / "sgdml-uracil"
    uracil_exh.mkdir(parents=True)
    uracil_adp.mkdir(parents=True)
    (uracil_exh / "N_5000_max_k_2500_step_100.json").write_text('{"seed": 42}')
    (uracil_exh / "N_5000_max_k_5000_step_100.json").write_text('{"seed": 42}')
    (uracil_adp / "N_5000.json").write_text('{"seed": 42}')

    # Exhaustive without matching adaptive should be skipped when require_adaptive=True
    orphan_exh = exh_base / "pivoting_greedy" / "sgdml-ethanol"
    orphan_exh.mkdir(parents=True)
    (orphan_exh / "N_1000_max_k_1000_step_50.json").write_text('{"seed": 42}')

    jobs = launch_slurm_jobs.discover_existing_jobs(tmp_path, require_adaptive=True)
    assert len(jobs) == 2
    assert jobs[0] == launch_slurm_jobs.SlurmJobSpec(
        dataset="random-multivariate-normal",
        num_points=5000,
        kernel_function=KernelFunction.RBF,
        pivoting_strategy=PivotedCholeskyStrategy.UNIFORM_RANDOM,
        max_rank=2500,
        rank_step=100,
        seed=42,
    )
    assert jobs[1] == launch_slurm_jobs.SlurmJobSpec(
        dataset="sgdml-uracil",
        num_points=5000,
        kernel_function=KernelFunction.RBF,
        pivoting_strategy=PivotedCholeskyStrategy.GREEDY,
        max_rank=2500,
        rank_step=100,
        seed=42,
    )

    jobs_all = launch_slurm_jobs.discover_existing_jobs(
        tmp_path, require_adaptive=False
    )
    assert len(jobs_all) == 3

    filtered = launch_slurm_jobs.discover_existing_jobs(
        tmp_path,
        datasets={"sgdml-uracil"},
        require_adaptive=True,
    )
    assert len(filtered) == 1
    assert filtered[0].dataset == "sgdml-uracil"


def test_load_model_with_legacy_fallback(tmp_path: Path) -> None:
    sample = ExhaustiveSearchResults(
        dataset="random-multivariate-normal",
        num_points=100,
        dimension=16,
        seed=42,
        kernel_function="rbf",
        kernel_matrix_regularization_factor=1e-5,
        pivoting_strategy="greedy",
        preconditioner_regularization_factor=1e-5,
        tolerance=1e-5,
        max_iterations=5000,
        ranks=[0, 50],
        num_iterations=[20, 5],
        residual_error_norms=[1e-6, 1e-6],
        elapsed_times=[0.5, 0.2],
        convergences=[True, True],
        pivots=[1.0, 0.1],
    )

    preferred = tmp_path / "N_100_seed_42_max_k_50_step_50.json"
    legacy = tmp_path / "N_100_max_k_50_step_50.json"
    legacy.write_text(sample.model_dump_json())

    loaded = plot_method_comparison._load_model_with_legacy_fallback(
        preferred, legacy, ExhaustiveSearchResults, expected_seed=42
    )
    assert loaded.seed == 42

    with pytest.raises(FileNotFoundError):
        plot_method_comparison._load_model_with_legacy_fallback(
            preferred, legacy, ExhaustiveSearchResults, expected_seed=99
        )


def test_find_empirical_minimum_index_prefers_converged_runs() -> None:
    times = np.array([10.0, 25.0, 15.0, 30.0])
    convergences = np.array([False, True, True, False])
    assert find_empirical_minimum_index(times, convergences) == 2

    all_failed = np.array([False, False, False, False])
    assert find_empirical_minimum_index(times, all_failed) == 0


def test_exhaustive_plot_does_not_clamp_non_converged_times() -> None:
    exhaustive_rank_search = _load_module(
        "exhaustive_rank_search", "scripts/exhaustive_rank_search.py"
    )
    results = ExhaustiveSearchResults(
        dataset="random-multivariate-normal",
        num_points=100,
        dimension=16,
        seed=42,
        kernel_function="rbf",
        kernel_matrix_regularization_factor=1e-5,
        pivoting_strategy="rpcholesky",
        preconditioner_regularization_factor=1e-5,
        tolerance=1e-5,
        max_iterations=5000,
        ranks=[0, 10, 20, 30],
        num_iterations=[5000, 100, 80, 60],
        residual_error_norms=[1.0, 1e-6, 1.01e-5, 1e-6],
        elapsed_times=[10.0, 5.0, 4.0, 20.0],
        convergences=[False, True, False, True],
        pivots=[1.0, 0.5, 0.2, 0.1],
    )

    fig = plt.figure()
    exhaustive_rank_search.plot_results(fig, results)
    ax = fig.axes[0]
    line = ax.lines[0]
    assert np.allclose(line.get_ydata(), [10.0, 5.0, 4.0, 20.0])
    assert len(ax.collections) == 1
    offsets = ax.collections[0].get_offsets()
    assert np.allclose(offsets, [[0.0, 10.0], [20.0, 4.0]])
    plt.close(fig)
