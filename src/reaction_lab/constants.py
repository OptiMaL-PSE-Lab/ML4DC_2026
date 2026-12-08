"""Default settings of the coursework problem.

The benchmark in `assessment/benchmark/config.py` can override the lab
parameters (config dir, budget, initial design, time limit), so algorithms must
read these from the `lab` object they are given, never hard-code them.
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_LAB_CONFIG_DIR = Path(__file__).resolve().parent / "lab_config"
LAB_CONFIG_FILENAME = "lab.json"

# The four reaction classes of the Ahneman et al. (Science, 2018) Buchwald-Hartwig
# C-N cross-coupling HTE dataset, as cleaned/cross-tabulated by the Olympus benchmark
# suite. Every case is a full 4 (ligand) x 3 (base) x 22 (additive) x 3 (aryl halide)
# factorial grid of real, measured yields (one csv each in `data/`).
CASES = ("a", "b", "c", "d")

N_LIGANDS = 4
N_BASES = 3
N_ADDITIVES = 22
N_HALIDES = 3
LIGANDS = [f"ligand_{i + 1}" for i in range(N_LIGANDS)]
BASES = [f"base_{i + 1}" for i in range(N_BASES)]
ADDITIVES = [f"additive_{i + 1}" for i in range(N_ADDITIVES)]
HALIDES = [f"halide_{i + 1}" for i in range(N_HALIDES)]
# Column order of a combination (after the fidelity column): lab.categories gives the
# allowed values of each.
CATEGORY_NAMES = ("ligand", "base", "additive", "halide")
N_COMBINATIONS = N_LIGANDS * N_BASES * N_ADDITIVES * N_HALIDES  # 792

# Two fidelities, like the bioprocess coursework's reactor scales: a cheap "screen" (a
# fast, lower-resolution in-situ read, taken before the reaction has fully converted) and
# an expensive "validate" (the real, published, fully-converted UPLC yield). Only
# "validate" counts toward the score — see `reaction_lab.lab` for how "screen" is modelled.
FIDELITIES = ("screen", "validate")
OBJECTIVE_FIDELITY = "validate"
FIDELITY_COSTS = {"screen": 1, "validate": 4}
# Column order of a full input row: fidelity, then the four categories.
COLUMN_NAMES = ("fidelity", *CATEGORY_NAMES)
N_FEATURES = len(COLUMN_NAMES)
# Fixed seed for the "screen" fidelity's conversion factor (see `reaction_lab.lab`): this
# represents a real, lab-independent property of each (ligand, base) pair's catalytic
# turnover rate, so it is not shuffled per lab instance like the category labels are.
SCREEN_KINETICS_SEED = 20240101

SEED = 42
N_SEEDS = 5
SEEDS = [SEED + i for i in range(N_SEEDS)]

BUDGET = 60  # cost units (see FIDELITY_COSTS) — tight against the 792-combination space
# Experiments run (and counted) before the algorithm starts: a handful of cheap screens
# plus a couple of validated points to anchor the model, like the bioprocess coursework's
# one plate + one mini-bioreactor batch.
INITIAL_DESIGN = {"screen": 8, "validate": 2}
# Exact rows per lab(x) call, by fidelity: a screen is a small plate (5 wells at once), a
# validate is measured one at a time, like the bioprocess coursework's Pilot reactor.
BATCH_SIZES = {"screen": 5, "validate": 1}
TIME_LIMIT_SECONDS = 5 * 60  # wall-clock limit per run (one seed)
# Score of one run: the best VALIDATED yield found once 33 %, 66 % and 100 % of the budget
# (cost units) is spent, summed. A checkpoint with no validated result yet counts 0.
SCORE_CHECKPOINTS = (0.33, 0.66, 1.0)

# Only these top-level imports are allowed in a submitted my_algorithm.py.
ALLOWED_IMPORTS = {"numpy", "scipy", "random", "itertools", "sobol_seq", "time", "datetime", "typing"}
