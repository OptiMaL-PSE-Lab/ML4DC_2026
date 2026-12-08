"""My algorithm. Written from project.ipynb — edit it there, this file is overwritten."""

import numpy as np

# Full names of everyone in your group. Your results are reported under these names.
STUDENT_NAMES = ["TODO Firstname Lastname"]


def my_algorithm(initial_x, initial_y, lab, seed):
    """Spend the lab's budget to find the highest-yielding reaction.

    Parameters
    ----------
    initial_x : numpy.ndarray
        Initial design rows (already run and counted).
    initial_y : numpy.ndarray
        Yields observed for `initial_x`.
    lab : ReactionLab
        Call `yields, spent = lab(x)` with one full batch at one fidelity
        (`lab.batch_sizes[fidelity]` rows, each a (fidelity, ligand, base, additive,
        halide) combination from `lab.fidelities` and `lab.categories`). Only
        `lab.objective_fidelity` results count toward the score.
    seed : int
        Seed all your randomness from this.
    """
    rng = np.random.default_rng(seed)
    categories = lab.categories
    while lab.affordable_fidelities():  # empty once no fidelity can run another batch
        fidelity = rng.choice(lab.affordable_fidelities())
        size = lab.batch_sizes[fidelity]
        x = np.empty((size, 5), dtype=object)
        x[:, 0] = fidelity
        x[:, 1] = rng.choice(categories["ligand"], size=size)
        x[:, 2] = rng.choice(categories["base"], size=size)
        x[:, 3] = rng.choice(categories["additive"], size=size)
        x[:, 4] = rng.choice(categories["halide"], size=size)
        yields, spent = lab(x)
