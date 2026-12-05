"""This module implements Blücher, Müller, and Chmiela's (2023) "Rule-of-Thumb" heuristic
for adaptively selecting the preconditioner rank.
"""

import math
from typing import NamedTuple


class HeuristicHyperparameters(NamedTuple):
    """Hyperparameters (m, k_min) for the Rule of Thumb rank selection heuristic."""

    m: float
    k_min: float


DEFAULT_HEURISTIC_M: float = 1.0
DEFAULT_HEURISTIC_K_MIN: float = 100.0
DEFAULT_HEURISTIC_HYPERPARAMETERS = HeuristicHyperparameters(
    m=DEFAULT_HEURISTIC_M,
    k_min=DEFAULT_HEURISTIC_K_MIN,
)

# Molecule-specific hyperparameters from Table I of Blücher, Müller, and Chmiela (2023)
MOLECULE_HEURISTIC_HYPERPARAMETERS: dict[str, HeuristicHyperparameters] = {
    "ethanol": HeuristicHyperparameters(m=0.87, k_min=10.0),
    "uracil": HeuristicHyperparameters(m=1.07, k_min=32.0),
    "toluene": HeuristicHyperparameters(m=1.01, k_min=44.0),
    "aspirin": HeuristicHyperparameters(m=1.14, k_min=236.0),
    "azobenzene": HeuristicHyperparameters(m=1.02, k_min=62.0),
    "catcher": HeuristicHyperparameters(m=1.02, k_min=316.0),
    "nanotube": HeuristicHyperparameters(m=0.73, k_min=89.0),
}


def get_heuristic_hyperparameters(
    dataset: str | None = None,
    *,
    use_molecule_specific: bool = False,
) -> tuple[HeuristicHyperparameters, bool]:
    "Return the hyperparameters from the paper and whether molecule-specific values were used."
    if use_molecule_specific and dataset is not None:
        key = dataset.removeprefix("sgdml-").lower()
        if key in MOLECULE_HEURISTIC_HYPERPARAMETERS:
            return MOLECULE_HEURISTIC_HYPERPARAMETERS[key], True

    return DEFAULT_HEURISTIC_HYPERPARAMETERS, False


def _validate_heuristic_inputs(system_dimension: int, m: float, k_min: float) -> None:
    "Checks that the inputs to the heuristic functions are valid."
    if system_dimension < 1:
        raise ValueError("`system_dimension` must be at least 1")
    if m <= 0:
        raise ValueError("`m` must be positive")
    if k_min <= 0:
        raise ValueError("`k_min` must be positive")


def estimate_heuristic_rank(
    system_dimension: int,
    m: float = DEFAULT_HEURISTIC_M,
    k_min: float = DEFAULT_HEURISTIC_K_MIN,
) -> int:
    """Estimate the optimal preconditioner rank using the Rule of Thumb (Eq. 8).

    Computes k^RoT = ((k_min^m * m * n^2) / 2) ** (1 / (2 + m)) in log-space,
    rounds to the nearest integer, and clamps to [1, system_dimension].
    """
    _validate_heuristic_inputs(system_dimension, m, k_min)

    log_k_rot = (
        m * math.log(k_min)
        + math.log(m)
        + 2.0 * math.log(system_dimension)
        - math.log(2.0)
    ) / (2.0 + m)
    k_rot = math.exp(log_k_rot)

    return max(1, min(system_dimension, round(k_rot)))


def estimate_heuristic_runtime(
    system_dimension: int,
    rank: int,
    m: float = DEFAULT_HEURISTIC_M,
    k_min: float = DEFAULT_HEURISTIC_K_MIN,
) -> float:
    "Compute the proportional runtime cost model from Eq. 7 for a given rank."
    _validate_heuristic_inputs(system_dimension, m, k_min)
    if not (1 <= rank <= system_dimension):
        raise ValueError("`rank` must be in [1, system_dimension]")

    return float(
        (system_dimension**3) * ((k_min / rank) ** m + (rank / system_dimension) ** 2)
    )


def estimate_sqrt_rank(system_dimension: int) -> int:
    "Estimate preconditioner rank as round(sqrt(N)), clamped to [1, N]."
    if system_dimension < 1:
        raise ValueError("`system_dimension` must be at least 1")

    return max(1, min(system_dimension, round(math.sqrt(system_dimension))))


def estimate_log_sqrt_rank(system_dimension: int) -> int:
    "Estimate preconditioner rank as round(log(N) * sqrt(N)), clamped to [1, N]."
    if system_dimension < 1:
        raise ValueError("`system_dimension` must be at least 1")

    return max(
        1,
        min(
            system_dimension,
            round(math.log(system_dimension) * math.sqrt(system_dimension)),
        ),
    )
