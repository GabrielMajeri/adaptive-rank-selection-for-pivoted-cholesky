import csv
import sys
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from adaptive_rank.experiments.common import (
    MethodComparisonMetrics,
    MethodComparisonResults,
)

CSV_COLUMNS: tuple[str, ...] = (
    "kernel_function",
    "pivoting_strategy",
    "dataset_family",
    "dataset_id",
    "num_points",
    "seed",
    "max_rank",
    "rank_step",
    "empirical_minimum_rank",
    "empirical_minimum_time",
    "adaptive_selected_rank",
    "adaptive_elapsed_time",
    "adaptive_setup_time_regret",
    "adaptive_solve_time_regret",
    "adaptive_total_time_regret",
    "heuristic_selected_rank",
    "heuristic_elapsed_time",
    "heuristic_time_regret",
    "sqrt_n_selected_rank",
    "sqrt_n_elapsed_time",
    "sqrt_n_time_regret",
    "log_n_sqrt_n_selected_rank",
    "log_n_sqrt_n_elapsed_time",
    "log_n_sqrt_n_time_regret",
)


def parse_dataset_name(dataset: str) -> tuple[str, str]:
    """Split a dataset string like `libsvm-cadata` into `(family, identifier)`."""
    family, separator, identifier = dataset.partition("-")
    if not separator:
        return "", dataset
    return family, identifier


def _extract_method_fields(
    prefix: str, metrics: MethodComparisonMetrics | None
) -> dict[str, int | float | None]:
    """Extract rank, elapsed time, and time regret columns for a comparison method."""
    return {
        f"{prefix}_selected_rank": metrics.selected_rank
        if metrics is not None
        else None,
        f"{prefix}_elapsed_time": metrics.elapsed_time if metrics is not None else None,
        f"{prefix}_time_regret": metrics.time_regret if metrics is not None else None,
    }


def extract_row(result: MethodComparisonResults) -> dict[str, str | int | float | None]:
    """Convert a `MethodComparisonResults` object into a flat tabular row."""
    dataset_family, dataset_id = parse_dataset_name(result.dataset)
    breakdown = result.adaptive.time_regret_breakdown
    if breakdown is not None:
        setup_time_regret = breakdown.setup_time_regret
        solve_time_regret = breakdown.solve_time_regret
        total_time_regret = breakdown.total_time_regret
    else:
        setup_time_regret = None
        solve_time_regret = result.adaptive.time_regret
        total_time_regret = None

    row: dict[str, str | int | float | None] = {
        "kernel_function": result.kernel_function,
        "pivoting_strategy": result.pivoting_strategy,
        "dataset_family": dataset_family,
        "dataset_id": dataset_id,
        "num_points": result.num_points,
        "seed": result.seed,
        "max_rank": result.max_rank,
        "rank_step": result.rank_step,
        "empirical_minimum_rank": result.empirical_minimum_rank,
        "empirical_minimum_time": result.empirical_minimum_time,
        "adaptive_selected_rank": result.adaptive.selected_rank,
        "adaptive_elapsed_time": result.adaptive.elapsed_time,
        "adaptive_setup_time_regret": setup_time_regret,
        "adaptive_solve_time_regret": solve_time_regret,
        "adaptive_total_time_regret": total_time_regret,
    }
    row.update(_extract_method_fields("heuristic", result.heuristic))
    row.update(_extract_method_fields("sqrt_n", result.sqrt_n))
    row.update(_extract_method_fields("log_n_sqrt_n", result.log_n_sqrt_n))
    return row


def _row_sort_key(
    row: dict[str, str | int | float | None],
) -> tuple[str, str, str, str, int, int, int, int]:
    return (
        str(row["kernel_function"]),
        str(row["pivoting_strategy"]),
        str(row["dataset_family"]),
        str(row["dataset_id"]).lower(),
        int(row["num_points"] or 0),
        int(row["seed"] if row["seed"] is not None else -1),
        int(row["max_rank"] or 0),
        int(row["rank_step"] or 0),
    )


def collect_rows(
    input_directory: Path,
) -> list[dict[str, str | int | float | None]]:
    """Recursively load and flatten all method comparison JSON files in `input_directory`."""
    if not input_directory.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_directory}")

    rows: list[dict[str, str | int | float | None]] = []
    for json_path in sorted(input_directory.rglob("*.json")):
        try:
            result = MethodComparisonResults.model_validate_json(json_path.read_text())
        except ValidationError as err:
            print(
                f"Skipping {json_path}: invalid method comparison JSON ({err.title})",
                file=sys.stderr,
            )
            continue
        rows.append(extract_row(result))

    rows.sort(key=_row_sort_key)
    return rows


def write_table(
    rows: list[dict[str, str | int | float | None]],
    output_path: Path,
    *,
    delimiter: str = ",",
) -> None:
    """Write extracted comparison rows as CSV/TSV to `output_path` (or stdout if `-`)."""
    if str(output_path) == "-":
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=CSV_COLUMNS,
            delimiter=delimiter,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
            delimiter=delimiter,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main(
    input_directory: Annotated[
        Path,
        typer.Option(
            "--input-dir",
            help="Directory containing method comparison JSON files (searched recursively).",
        ),
    ] = Path("results/method_comparison"),
    output_path: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output CSV file path (use '-' to write to stdout).",
        ),
    ] = Path("results/method_comparison_summary.csv"),
    delimiter: Annotated[
        str,
        typer.Option(
            "--delimiter",
            "-d",
            help="Column delimiter to use in the generated table (e.g. ',' or '\\t').",
        ),
    ] = ",",
) -> None:
    """Recursively extract `method_comparison` result JSONs into a CSV table."""
    resolved_delimiter = "\t" if delimiter == "\\t" else delimiter
    rows = collect_rows(input_directory)
    write_table(rows, output_path, delimiter=resolved_delimiter)
    destination = "stdout" if str(output_path) == "-" else str(output_path)
    print(f"Wrote {len(rows)} rows to {destination}", file=sys.stderr)


if __name__ == "__main__":
    typer.run(main)
