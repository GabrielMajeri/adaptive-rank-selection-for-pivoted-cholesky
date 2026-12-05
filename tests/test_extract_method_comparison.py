import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

from adaptive_rank.experiments.common import (
    MethodComparisonMetrics,
    MethodComparisonResults,
    TimeRegretBreakdown,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, relative_path: str) -> ModuleType:
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


extract_method_comparison = _load_module(
    "extract_method_comparison", "scripts/extract_method_comparison.py"
)


def _make_metrics(
    selected_rank: int,
    elapsed_time: float,
    time_regret: float,
    breakdown: TimeRegretBreakdown | None = None,
) -> MethodComparisonMetrics:
    return MethodComparisonMetrics(
        selected_rank=selected_rank,
        elapsed_time=elapsed_time,
        measured_elapsed_time=elapsed_time,
        converged=True,
        rank_offset=abs(selected_rank - 100),
        relative_rank_error=0.01,
        time_regret=time_regret,
        relative_time_regret=time_regret / 2.0,
        time_regret_breakdown=breakdown,
    )


def test_parse_dataset_name() -> None:
    assert extract_method_comparison.parse_dataset_name("libsvm-cadata") == (
        "libsvm",
        "cadata",
    )
    assert extract_method_comparison.parse_dataset_name(
        "random-multivariate-normal"
    ) == ("random", "multivariate-normal")
    assert extract_method_comparison.parse_dataset_name("sgdml-salicylic_acid") == (
        "sgdml",
        "salicylic_acid",
    )
    assert extract_method_comparison.parse_dataset_name("custom") == ("", "custom")


def test_collect_rows_and_write_csv(tmp_path: Path) -> None:
    breakdown = TimeRegretBreakdown(
        setup_time_regret=0.5,
        relative_setup_time_regret=0.25,
        solve_time_regret=1.5,
        relative_solve_time_regret=0.75,
        total_time_regret=2.0,
        relative_total_time_regret=1.0,
    )
    first = MethodComparisonResults(
        dataset="sgdml-benzene",
        num_points=5000,
        seed=42,
        kernel_function="rbf",
        pivoting_strategy="rpcholesky",
        max_rank=2500,
        rank_step=50,
        empirical_minimum_rank=400,
        empirical_minimum_time=2.0,
        adaptive=_make_metrics(450, 3.5, 1.5, breakdown),
        heuristic=_make_metrics(600, 4.0, 2.0),
        sqrt_n=_make_metrics(70, 10.0, 8.0),
        log_n_sqrt_n=_make_metrics(600, 4.0, 2.0),
    )
    second = MethodComparisonResults(
        dataset="libsvm-cadata",
        num_points=10000,
        seed=42,
        kernel_function="rbf",
        pivoting_strategy="greedy",
        max_rank=5000,
        rank_step=100,
        empirical_minimum_rank=1100,
        empirical_minimum_time=1.0,
        adaptive=_make_metrics(500, 2.5, 1.5, None),
        heuristic=None,
        sqrt_n=_make_metrics(100, 20.0, 19.0),
        log_n_sqrt_n=_make_metrics(921, 1.1, 0.1),
    )

    nested_a = tmp_path / "kernel_rbf" / "pivoting_rpcholesky" / "sgdml-benzene"
    nested_a.mkdir(parents=True)
    (nested_a / "N_5000.json").write_text(first.model_dump_json())

    nested_b = tmp_path / "kernel_rbf" / "pivoting_greedy" / "libsvm-cadata"
    nested_b.mkdir(parents=True)
    (nested_b / "N_10000.json").write_text(second.model_dump_json())

    # Invalid JSON should be skipped without failing the run.
    (nested_b / "corrupt.json").write_text(json.dumps({"unexpected": True}))

    rows = extract_method_comparison.collect_rows(tmp_path)
    assert len(rows) == 2

    # Greedy sorts before rpcholesky.
    assert rows[0]["pivoting_strategy"] == "greedy"
    assert rows[0]["dataset_family"] == "libsvm"
    assert rows[0]["dataset_id"] == "cadata"
    assert rows[0]["adaptive_setup_time_regret"] is None
    assert rows[0]["adaptive_solve_time_regret"] == 1.5
    assert rows[0]["adaptive_total_time_regret"] is None
    assert rows[0]["heuristic_selected_rank"] is None

    assert rows[1]["pivoting_strategy"] == "rpcholesky"
    assert rows[1]["dataset_family"] == "sgdml"
    assert rows[1]["dataset_id"] == "benzene"
    assert rows[1]["adaptive_setup_time_regret"] == 0.5
    assert rows[1]["adaptive_solve_time_regret"] == 1.5
    assert rows[1]["adaptive_total_time_regret"] == 2.0

    csv_path = tmp_path / "out" / "summary.csv"
    extract_method_comparison.write_table(rows, csv_path)
    with open(csv_path, newline="", encoding="utf-8") as file:
        parsed = list(csv.DictReader(file))

    assert len(parsed) == 2
    assert parsed[0]["heuristic_selected_rank"] == ""
    assert parsed[1]["adaptive_total_time_regret"] == "2.0"
