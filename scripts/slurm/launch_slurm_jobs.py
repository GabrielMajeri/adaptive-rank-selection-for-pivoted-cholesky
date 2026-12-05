import json
import re
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import typer

from adaptive_rank.kernels import KernelFunction
from adaptive_rank.preconditioner import PivotedCholeskyStrategy

DATASETS = (
    "random-multivariate-normal",
    "libsvm-cadata",
    "libsvm-cpusmall",
    "libsvm-YearPredictionMSD",
    "sgdml-aspirin",
    "sgdml-azobenzene",
    "sgdml-benzene",
    "sgdml-ethanol",
    "sgdml-malonaldehyde",
    "sgdml-naphthalene",
    "sgdml-paracetamol",
    "sgdml-salicylic_acid",
    "sgdml-toluene",
    "sgdml-uracil",
)

EXHAUSTIVE_FILENAME_PATTERN = re.compile(
    r"^N_(?P<N>\d+)(?:_seed_(?P<seed>\d+))?_max_k_(?P<max_k>\d+)_step_(?P<step>\d+)\.json$"
)


class PipelineStep(StrEnum):
    "Pipeline stages that can be scheduled in a Slurm job."

    EXHAUSTIVE = "exhaustive"
    ADAPTIVE = "adaptive"
    HEURISTIC = "heuristic"
    COMPARISON = "comparison"


PIPELINE_STEP_ORDER = (
    PipelineStep.EXHAUSTIVE,
    PipelineStep.ADAPTIVE,
    PipelineStep.HEURISTIC,
    PipelineStep.COMPARISON,
)


@dataclass(frozen=True, order=True)
class SlurmJobSpec:
    "Configuration identifying a single Slurm job."

    dataset: str
    num_points: int
    kernel_function: KernelFunction
    pivoting_strategy: PivotedCholeskyStrategy
    max_rank: int
    rank_step: int
    seed: int = 42


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _order_steps(steps: tuple[PipelineStep, ...]) -> tuple[PipelineStep, ...]:
    step_set = set(steps)
    ordered = tuple(step for step in PIPELINE_STEP_ORDER if step in step_set)
    if not ordered:
        raise ValueError("At least one pipeline step must be specified")
    return ordered


def build_slurm_script(
    job: SlurmJobSpec,
    steps: tuple[PipelineStep, ...] = PIPELINE_STEP_ORDER,
    *,
    use_molecule_specific_hyperparameters: bool = False,
    partition: str = "cpu-wide",
    time_limit: str = "24:00:00",
    cpus_per_task: int = 256,
    mem: str = "1T",
    account: str = "acc-d-fiz-26-001",
) -> str:
    """Build the bash submission script for the requested pipeline steps."""
    ordered_steps = _order_steps(steps)
    if ordered_steps == PIPELINE_STEP_ORDER:
        job_prefix = "adaptive_rank_selection_full_pipeline"
        log_prefix = "full_pipeline"
    else:
        suffix = "_".join(step.value for step in ordered_steps)
        job_prefix = f"rank_selection_{suffix}"
        log_prefix = suffix

    job_name = (
        f"{job_prefix}_{job.dataset}_{job.num_points}_seed{job.seed}"
        f"_{job.kernel_function.value}_{job.pivoting_strategy.value}"
        f"_{job.max_rank}_{job.rank_step}"
    )

    commands: list[str] = []

    if PipelineStep.EXHAUSTIVE in ordered_steps:
        commands.append(
            dedent(f"""
            # Run the exhaustive rank search script
            uv run scripts/exhaustive_rank_search.py \\
                --dataset {job.dataset} \\
                --num-points {job.num_points} \\
                --seed {job.seed} \\
                --kernel-function {job.kernel_function.value} \\
                --pivoting-strategy {job.pivoting_strategy.value} \\
                --max-rank {job.max_rank} \\
                --rank-step {job.rank_step}
            """).strip()
        )

    if PipelineStep.ADAPTIVE in ordered_steps:
        commands.append(
            dedent(f"""
            # Run the adaptive rank selection method
            uv run scripts/adaptive_rank_selection.py \\
                --dataset {job.dataset} \\
                --num-points {job.num_points} \\
                --seed {job.seed} \\
                --kernel-function {job.kernel_function.value} \\
                --pivoting-strategy {job.pivoting_strategy.value}
            """).strip()
        )

    if PipelineStep.HEURISTIC in ordered_steps:
        heuristic_cmd = dedent(f"""
            # Run the heuristic rank selection method
            uv run scripts/heuristic_rank_selection.py \\
                --dataset {job.dataset} \\
                --num-points {job.num_points} \\
                --seed {job.seed} \\
                --kernel-function {job.kernel_function.value} \\
                --pivoting-strategy {job.pivoting_strategy.value}
            """).strip()
        if use_molecule_specific_hyperparameters:
            heuristic_cmd += " \\\n    --use-molecule-specific-hyperparameters"
        commands.append(heuristic_cmd)

    if PipelineStep.COMPARISON in ordered_steps:
        commands.append(
            dedent(f"""
            # Plot comparison and compute time regret metrics
            uv run scripts/plot_method_comparison.py \\
                --dataset {job.dataset} \\
                --num-points {job.num_points} \\
                --seed {job.seed} \\
                --kernel-function {job.kernel_function.value} \\
                --pivoting-strategy {job.pivoting_strategy.value} \\
                --max-rank {job.max_rank} \\
                --rank-step {job.rank_step}
            """).strip()
        )

    header = dedent(f"""
    #!/usr/bin/env bash

    #SBATCH --job-name={job_name}
    #SBATCH --output=logs/{log_prefix}_%j.log
    #SBATCH --error=logs/{log_prefix}_%j.err
    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task={cpus_per_task}
    #SBATCH --mem={mem}
    #SBATCH --time={time_limit}
    #SBATCH --account={account}
    #SBATCH --partition={partition}

    set -ex

    # Disable Python output buffering to see real-time output
    export PYTHONUNBUFFERED=1
    """).strip()

    return header + "\n\n" + "\n\n".join(commands) + "\n"


def _has_matching_adaptive_result(
    results_directory: Path,
    kernel_function: KernelFunction,
    pivoting_strategy: PivotedCholeskyStrategy,
    dataset: str,
    num_points: int,
    seed: int,
) -> bool:
    adaptive_dir = (
        results_directory
        / "adaptive_rank_selection"
        / f"kernel_{kernel_function.value}"
        / f"pivoting_{pivoting_strategy.value}"
        / dataset
    )
    seed_component = (
        f"_seed_{seed}" if dataset == "random-multivariate-normal" else ""
    )
    preferred = adaptive_dir / f"N_{num_points}{seed_component}.json"
    if preferred.exists():
        return True

    if seed_component:
        legacy = adaptive_dir / f"N_{num_points}.json"
        if legacy.exists():
            legacy_data = json.loads(legacy.read_text())
            if legacy_data.get("seed") == seed:
                return True

    return False


def discover_existing_jobs(
    results_directory: Path,
    *,
    datasets: set[str] | None = None,
    num_points: set[int] | None = None,
    kernel_functions: set[KernelFunction] | None = None,
    pivoting_strategies: set[PivotedCholeskyStrategy] | None = None,
    seeds: set[int] | None = None,
    require_adaptive: bool = True,
) -> list[SlurmJobSpec]:
    """Discover existing exhaustive-search experiment runs to backfill heuristic/comparison jobs."""
    exhaustive_root = results_directory / "exhaustive_search"
    if not exhaustive_root.exists():
        return []

    best_by_key: dict[
        tuple[str, int, KernelFunction, PivotedCholeskyStrategy, int],
        SlurmJobSpec,
    ] = {}
    duplicate_counts: dict[
        tuple[str, int, KernelFunction, PivotedCholeskyStrategy, int], int
    ] = {}

    for path in sorted(exhaustive_root.glob("kernel_*/pivoting_*/*/N_*.json")):
        match = EXHAUSTIVE_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue

        relative = path.relative_to(exhaustive_root)
        kernel_dir, pivoting_dir, dataset, _ = relative.parts
        kernel_fn = KernelFunction(kernel_dir.removeprefix("kernel_"))
        pivoting = PivotedCholeskyStrategy(pivoting_dir.removeprefix("pivoting_"))
        n = int(match["N"])
        max_rank = int(match["max_k"])
        rank_step = int(match["step"])

        if datasets is not None and dataset not in datasets:
            continue
        if num_points is not None and n not in num_points:
            continue
        if kernel_functions is not None and kernel_fn not in kernel_functions:
            continue
        if pivoting_strategies is not None and pivoting not in pivoting_strategies:
            continue

        if match["seed"] is not None:
            seed = int(match["seed"])
        else:
            raw_seed = json.loads(path.read_text()).get("seed")
            seed = int(raw_seed) if raw_seed is not None else 42

        if seeds is not None and seed not in seeds:
            continue

        if require_adaptive and not _has_matching_adaptive_result(
            results_directory, kernel_fn, pivoting, dataset, n, seed
        ):
            continue

        candidate = SlurmJobSpec(
            dataset=dataset,
            num_points=n,
            kernel_function=kernel_fn,
            pivoting_strategy=pivoting,
            max_rank=max_rank,
            rank_step=rank_step,
            seed=seed,
        )
        key = (dataset, n, kernel_fn, pivoting, seed)
        duplicate_counts[key] = duplicate_counts.get(key, 0) + 1

        existing = best_by_key.get(key)
        if existing is None:
            best_by_key[key] = candidate
            continue

        # Prefer default max_rank == N // 2, then smallest rank_step, then largest max_rank
        candidate_priority = (
            0 if candidate.max_rank == n // 2 else 1,
            candidate.rank_step,
            -candidate.max_rank,
        )
        existing_priority = (
            0 if existing.max_rank == n // 2 else 1,
            existing.rank_step,
            -existing.max_rank,
        )
        if candidate_priority < existing_priority:
            best_by_key[key] = candidate

    for key, count in sorted(duplicate_counts.items()):
        if count > 1:
            chosen = best_by_key[key]
            print(
                f"Note: found {count} exhaustive result files for {key[0]} N={key[1]} "
                f"({key[2].value}/{key[3].value}, seed={key[4]}); "
                f"using max_rank={chosen.max_rank}, rank_step={chosen.rank_step}."
            )

    return sorted(best_by_key.values())


def launch_slurm_job(
    job: SlurmJobSpec,
    steps: tuple[PipelineStep, ...] = PIPELINE_STEP_ORDER,
    *,
    use_molecule_specific_hyperparameters: bool = False,
    partition: str = "cpu-wide",
    time_limit: str = "24:00:00",
    cpus_per_task: int = 256,
    mem: str = "1T",
    account: str = "acc-d-fiz-26-001",
) -> None:
    """Launch a SLURM job for running the selected pipeline steps."""
    Path("logs").mkdir(exist_ok=True)
    script = build_slurm_script(
        job,
        steps,
        use_molecule_specific_hyperparameters=use_molecule_specific_hyperparameters,
        partition=partition,
        time_limit=time_limit,
        cpus_per_task=cpus_per_task,
        mem=mem,
        account=account,
    )

    try:
        _ = subprocess.run("sbatch", input=script.encode("utf-8"), check=True)
    except subprocess.CalledProcessError as err:
        print(f"An error occurred while launching Slurm job for {job.dataset}: {err}")


def main(
    datasets: Annotated[
        str, typer.Option(help="Datasets to process, separated by commas.")
    ] = ",".join(DATASETS),
    num_points: Annotated[
        str | None,
        typer.Option(
            help="Number of points to use for the datasets, separated by commas. Defaults to '20000' in grid mode, or all discovered sizes when --from-existing-results is enabled."
        ),
    ] = None,
    kernel_functions: Annotated[
        str,
        typer.Option(
            help=f"Kernel functions to use, separated by commas. Options: {', '.join(k.value for k in KernelFunction)}."
        ),
    ] = "rbf",
    pivoting_strategies: Annotated[
        str,
        typer.Option(
            help=f"Pivoting strategies to use, separated by commas. Options: {', '.join(s.value for s in PivotedCholeskyStrategy)}."
        ),
    ] = ",".join(s.value for s in PivotedCholeskyStrategy),
    max_ranks: Annotated[
        str | None,
        typer.Option(
            help="Maximum ranks to use for the pivoted Cholesky decomposition, separated by commas. Defaults to '10000' in grid mode."
        ),
    ] = None,
    rank_steps: Annotated[
        str | None,
        typer.Option(
            help="Rank steps to use for the pivoted Cholesky decomposition, separated by commas. Defaults to '100' in grid mode."
        ),
    ] = None,
    seeds: Annotated[
        str,
        typer.Option(help="Random seeds to use, separated by commas."),
    ] = "42",
    steps: Annotated[
        str,
        typer.Option(
            help=f"Pipeline steps to run in each Slurm job, separated by commas. Options: {', '.join(s.value for s in PIPELINE_STEP_ORDER)}."
        ),
    ] = ",".join(s.value for s in PIPELINE_STEP_ORDER),
    from_existing_results: Annotated[
        bool,
        typer.Option(
            help="Discover job configurations from existing results/exhaustive_search files instead of generating a parameter grid."
        ),
    ] = False,
    results_directory: Annotated[
        Path,
        typer.Option(
            help="Base results directory used when --from-existing-results is enabled."
        ),
    ] = Path("results"),
    use_molecule_specific_hyperparameters: Annotated[
        bool,
        typer.Option(
            help="Pass --use-molecule-specific-hyperparameters to heuristic_rank_selection.py."
        ),
    ] = False,
    partition: Annotated[
        str, typer.Option(help="Slurm partition to submit jobs to.")
    ] = "cpu-wide",
    time: Annotated[
        str, typer.Option(help="Slurm wall-time limit (e.g. 02:00:00 or 24:00:00).")
    ] = "24:00:00",
    cpus_per_task: Annotated[
        int, typer.Option(help="Number of CPUs per Slurm task.")
    ] = 256,
    mem: Annotated[str, typer.Option(help="Memory limit per Slurm job.")] = "1T",
    account: Annotated[
        str, typer.Option(help="Slurm account for job billing.")
    ] = "acc-d-fiz-26-001",
    dry_run: Annotated[
        bool,
        typer.Option(
            help="If set, print the Slurm jobs that would be submitted without calling sbatch."
        ),
    ] = False,
    show_scripts: Annotated[
        bool,
        typer.Option(
            help="When combined with --dry-run, also print each generated sbatch script."
        ),
    ] = False,
) -> None:
    parsed_steps = _order_steps(
        tuple(PipelineStep(item) for item in _parse_csv(steps))
    )
    dataset_list = _parse_csv(datasets)
    kernel_list = [KernelFunction(item) for item in _parse_csv(kernel_functions)]
    pivoting_list = [
        PivotedCholeskyStrategy(item) for item in _parse_csv(pivoting_strategies)
    ]
    seed_list = [int(item) for item in _parse_csv(seeds)]

    jobs: list[SlurmJobSpec] = []

    if from_existing_results:
        num_points_filter = (
            {int(item) for item in _parse_csv(num_points)}
            if num_points is not None
            else None
        )
        require_adaptive = (
            PipelineStep.COMPARISON in parsed_steps
            and PipelineStep.ADAPTIVE not in parsed_steps
        )
        jobs = discover_existing_jobs(
            results_directory,
            datasets=set(dataset_list),
            num_points=num_points_filter,
            kernel_functions=set(kernel_list),
            pivoting_strategies=set(pivoting_list),
            seeds=set(seed_list),
            require_adaptive=require_adaptive,
        )
    else:
        num_points_str = num_points if num_points is not None else "20000"
        max_ranks_str = max_ranks if max_ranks is not None else "10000"
        rank_steps_str = rank_steps if rank_steps is not None else "100"

        seen_keys: set[
            tuple[str, int, KernelFunction, PivotedCholeskyStrategy, int]
        ] = set()

        for dataset in dataset_list:
            for raw_n, raw_max_k, raw_step in zip(
                _parse_csv(num_points_str),
                _parse_csv(max_ranks_str),
                _parse_csv(rank_steps_str),
                strict=True,
            ):
                n = int(raw_n)
                max_k = int(raw_max_k)
                step = int(raw_step)

                if dataset == "libsvm-cpusmall" and n > 8192:
                    print(
                        "`libsvm-cpusmall` dataset has a maximum of 8192 points. Adjusting num_points to 8192."
                    )
                    n = 8192
                    if max_k > 4096:
                        print(
                            "`libsvm-cpusmall` dataset has a maximum of 8192 points. Adjusting max_rank to 4096."
                        )
                        max_k = 4096

                for kernel_fn in kernel_list:
                    for pivoting in pivoting_list:
                        for seed in seed_list:
                            key = (dataset, n, kernel_fn, pivoting, seed)
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)
                            jobs.append(
                                SlurmJobSpec(
                                    dataset=dataset,
                                    num_points=n,
                                    kernel_function=kernel_fn,
                                    pivoting_strategy=pivoting,
                                    max_rank=max_k,
                                    rank_step=step,
                                    seed=seed,
                                )
                            )

    steps_label = ",".join(step.value for step in parsed_steps)
    for job in jobs:
        if dry_run:
            print(
                f"Dry run: would launch Slurm job for dataset={job.dataset}, "
                f"num_points={job.num_points}, seed={job.seed}, "
                f"kernel_function={job.kernel_function.value}, "
                f"pivoting_strategy={job.pivoting_strategy.value}, "
                f"max_rank={job.max_rank}, rank_step={job.rank_step}, "
                f"steps={steps_label}"
            )
            if show_scripts:
                print(
                    build_slurm_script(
                        job,
                        parsed_steps,
                        use_molecule_specific_hyperparameters=use_molecule_specific_hyperparameters,
                        partition=partition,
                        time_limit=time,
                        cpus_per_task=cpus_per_task,
                        mem=mem,
                        account=account,
                    )
                )
        else:
            launch_slurm_job(
                job,
                parsed_steps,
                use_molecule_specific_hyperparameters=use_molecule_specific_hyperparameters,
                partition=partition,
                time_limit=time,
                cpus_per_task=cpus_per_task,
                mem=mem,
                account=account,
            )

    action = "Would launch" if dry_run else "Launched"
    print(f"{action} {len(jobs)} Slurm job(s) (steps: {steps_label}).")


if __name__ == "__main__":
    typer.run(main)
