"""The reaction lab: a simulated Buchwald-Hartwig C-N coupling screen, budgeted by experiments and time."""

from reaction_lab.constants import BATCH_SIZES, BUDGET, INITIAL_DESIGN, SCORE_CHECKPOINTS, SEEDS, TIME_LIMIT_SECONDS
from reaction_lab.lab import ReactionLab
from reaction_lab.notebook import (
    check_my_algorithm,
    list_versions,
    run_comparison,
    save_version,
    show_experiments,
    show_results,
)

__all__ = [
    "BATCH_SIZES",
    "BUDGET",
    "INITIAL_DESIGN",
    "SCORE_CHECKPOINTS",
    "SEEDS",
    "TIME_LIMIT_SECONDS",
    "ReactionLab",
    "check_my_algorithm",
    "list_versions",
    "run_comparison",
    "save_version",
    "show_experiments",
    "show_results",
]
