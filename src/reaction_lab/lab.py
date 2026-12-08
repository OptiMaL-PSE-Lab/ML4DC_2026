"""Reaction lab: run simulated Buchwald-Hartwig C-N coupling experiments against a budget and a time limit.

Two fidelities are available, like the bioprocess coursework's reactor scales:

- **"validate"**: the real, measured yield. Every "validate" lookup returns a (noisily
  re-measured) real experimental yield from the Ahneman et al. (Science, 2018)
  Buchwald-Hartwig HTE dataset (see `data/real_identities.json` for the full provenance) —
  this is nothing invented. Only "validate" results count toward the score.
- **"screen"**: a cheap, fast proxy a chemist might read in-situ before the reaction has
  fully converted (e.g. an early UPLC timepoint). This *is* a modelled approximation, not
  literal published data (the paper only reports the final, converged yield): it is the
  real "validate" yield scaled down by a fixed, per-(ligand, base) "conversion" factor
  (representing that different ligand/base pairs drive the catalytic cycle at different
  rates, so some reactions are further from completion than others at an early timepoint),
  plus larger measurement noise. See `_screen_conversion_table`.

What is hidden from the algorithm is only *which* opaque label ("ligand_2", ...)
corresponds to which real reagent, and which of the dataset's four reaction classes
("a".."d") this particular lab instance uses: both are set by the lab's configuration file
and shuffled independently of the practice lab, the same way the grading lab in the
bioprocess coursework uses different (randomly generated) clones.
"""

import csv
import functools
import json
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from reaction_lab.constants import (
    ADDITIVES,
    BASES,
    BATCH_SIZES,
    CASES,
    CATEGORY_NAMES,
    COLUMN_NAMES,
    DATA_DIR,
    DEFAULT_LAB_CONFIG_DIR,
    FIDELITIES,
    FIDELITY_COSTS,
    HALIDES,
    LAB_CONFIG_FILENAME,
    LIGANDS,
    N_ADDITIVES,
    N_BASES,
    N_FEATURES,
    N_HALIDES,
    N_LIGANDS,
    OBJECTIVE_FIDELITY,
    SCORE_CHECKPOINTS,
    SCREEN_KINETICS_SEED,
    TIME_LIMIT_SECONDS,
)
from reaction_lab.constants import BUDGET, INITIAL_DESIGN


class TimeLimitReached(BaseException):
    """Raised inside the algorithm when its time limit is up.

    A `BaseException` (not `Exception`) so an algorithm's own `except Exception`
    can't swallow it. The harness catches it and scores the run as it stands.
    """


def _load_table(case: str) -> dict[tuple[int, int, int, int], float]:
    """Load one reaction class's full factorial grid of real measured yields.

    Parameters
    ----------
    case : str
        One of "a", "b", "c", "d" (see `data/real_identities.json`).

    Returns
    -------
    dict[tuple[int, int, int, int], float]
        (ligand_idx, base_idx, additive_idx, halide_idx) -> measured yield (%), canonical
        indices (the same ordering as `data/real_identities.json`, not the lab's shuffled labels).
    """
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}. Must be one of {CASES}.")
    table = {}
    with open(DATA_DIR / f"case_{case}.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["ligand_idx"]), int(row["base_idx"]), int(row["additive_idx"]), int(row["halide_idx"]))
            table[key] = float(row["yield"])
    return table


def _label_permutation(shuffle_seed: int) -> dict[str, NDArray]:
    """Build the per-category permutation mapping an opaque label's index to a canonical index.

    Parameters
    ----------
    shuffle_seed : int
        Seed for the permutations (from the lab's configuration file).

    Returns
    -------
    dict[str, numpy.typing.NDArray]
        Category name -> array such that `perm[category][opaque_index]` is the canonical index
        (the row/column of `data/real_identities.json`) that opaque label actually refers to.
    """
    rng = np.random.default_rng(shuffle_seed)
    return {
        "ligand": rng.permutation(N_LIGANDS),
        "base": rng.permutation(N_BASES),
        "additive": rng.permutation(N_ADDITIVES),
        "halide": rng.permutation(N_HALIDES),
    }


@functools.lru_cache(maxsize=1)
def _screen_conversion_table() -> NDArray:
    """Return the fixed (ligand_idx, base_idx) -> fraction of yield visible at the "screen" timepoint.

    Not shuffled per lab instance: canonical ligand/base identities (and so their real
    catalytic turnover kinetics) are shared across all four reaction classes, so this is a
    fixed, lab-independent property of the chemistry, seeded by `SCREEN_KINETICS_SEED`.

    Returns
    -------
    numpy.typing.NDArray
        `(N_LIGANDS, N_BASES)` array of conversion fractions in [0.5, 0.95].
    """
    rng = np.random.default_rng(SCREEN_KINETICS_SEED)
    return rng.uniform(0.5, 0.95, size=(N_LIGANDS, N_BASES))


class ReactionLab:
    """A budgeted, time-limited simulated Buchwald-Hartwig C-N coupling reaction screen.

    Call it with a batch of experiments: `yields, spent = lab(x)`. `x` is a `(n, 5)` object
    array, every row `(fidelity, ligand, base, additive, halide)`: `fidelity` is one of
    `lab.fidelities` ("screen" or "validate", the same for every row in the batch) and the
    rest are category labels from `lab.categories`. A batch at `fidelity` must have exactly
    `lab.batch_sizes[fidelity]` rows (a screen is a small plate of 5, a validate is measured
    one at a time) — see `lab.affordable_fidelities()`. A batch runs completely or not at
    all: if its cost doesn't fit the remaining budget, nothing runs and an empty array is
    returned; check `lab.can_run(fidelity)` first. Once the time limit is up the run is
    stopped (`TimeLimitReached`) and scored on what it found so far.

    Only `lab.objective_fidelity` ("validate") results count toward the score: "screen" is
    for cheap, informative-but-approximate exploration (see module docstring).

    The read-only attributes (`budget`, `categories`, `fidelities`, ...) describe the
    problem. Algorithms should read them from here rather than hard-coding them, since the
    benchmark may change them.

    Parameters
    ----------
    seed : int
        Seed for the simulated measurement noise.
    config_dir : str or pathlib.Path, optional
        Directory holding the lab's `lab.json` (which reaction class and label shuffle to use).
    budget : int, optional
        Total cost budget, by default `BUDGET`.
    initial_design : dict[str, int], optional
        Number of experiments per fidelity the harness runs (and counts) before the
        algorithm starts, by default `INITIAL_DESIGN`.
    batch_sizes : dict[str, int], optional
        Exact rows per `lab(x)` call, by fidelity, by default `BATCH_SIZES`.
    time_limit : float, optional
        Wall-clock limit in seconds, counted from `start_clock()`.
    """

    def __init__(
        self,
        seed: int,
        *,
        config_dir: str | Path = DEFAULT_LAB_CONFIG_DIR,
        budget: int = BUDGET,
        initial_design: dict[str, int] | None = None,
        batch_sizes: dict[str, int] | None = None,
        time_limit: float = TIME_LIMIT_SECONDS,
    ) -> None:
        config = json.loads((Path(config_dir) / LAB_CONFIG_FILENAME).read_text(encoding="utf-8"))
        self._table = _load_table(config["case"])
        self._perm = _label_permutation(config["label_shuffle_seed"])
        self._noise_sd = {"screen": float(config["screen_noise_sd"]), "validate": float(config["validate_noise_sd"])}
        self._noise_rng = np.random.default_rng(seed)
        self._conversion = _screen_conversion_table()

        self.seed = seed
        self.budget = budget
        self.initial_design = dict(initial_design or INITIAL_DESIGN)
        self.batch_sizes = dict(batch_sizes or BATCH_SIZES)
        self.time_limit = time_limit
        self.fidelities = list(FIDELITIES)
        self.fidelity_costs = dict(FIDELITY_COSTS)
        self.objective_fidelity = OBJECTIVE_FIDELITY
        self.categories = {
            "ligand": list(LIGANDS), "base": list(BASES), "additive": list(ADDITIVES), "halide": list(HALIDES),
        }
        # Cost spent at which the run is scored: best VALIDATED yield so far, summed.
        self.score_checkpoints = [fraction * budget for fraction in SCORE_CHECKPOINTS]

        self.spent = 0
        self.n_experiments = 0
        self.n_batches = 0  # lab(x) calls that ran; the initial design is batch 0
        self.history: list[dict] = []
        self.time_limit_hit = False
        self._start_time = time.time()

    @property
    def remaining_budget(self) -> int:
        """Cost budget left to spend."""
        return self.budget - self.spent

    @property
    def elapsed(self) -> float:
        """Seconds since `start_clock()` (or construction)."""
        return time.time() - self._start_time

    @property
    def time_remaining(self) -> float:
        """Seconds left before the run is stopped."""
        return max(0.0, self.time_limit - self.elapsed)

    def batch_cost(self, fidelity: str) -> int:
        """Cost of one full batch at `fidelity`.

        Parameters
        ----------
        fidelity : str
            One of `lab.fidelities`.

        Returns
        -------
        int
            `lab.batch_sizes[fidelity] * lab.fidelity_costs[fidelity]`.
        """
        return self.batch_sizes[fidelity] * self.fidelity_costs[fidelity]

    def can_run(self, fidelity: str) -> bool:
        """Whether the remaining budget covers one more full batch at `fidelity`.

        Parameters
        ----------
        fidelity : str
            One of `lab.fidelities`.

        Returns
        -------
        bool
            True if `lab(x)` with a full batch at `fidelity` would run.
        """
        return self.spent + self.batch_cost(fidelity) <= self.budget

    def affordable_fidelities(self) -> list[str]:
        """Fidelities in which one more full batch can still run; empty when the run is over.

        Returns
        -------
        list[str]
            Fidelity names, cheapest batch first.
        """
        return sorted((f for f in self.fidelities if self.can_run(f)), key=self.batch_cost)

    def start_clock(self) -> None:
        """Restart the wall-clock timer; called right before the algorithm is handed the lab."""
        self._start_time = time.time()

    def __call__(self, x: NDArray) -> tuple[NDArray, int]:
        """Run one full batch of experiments at one fidelity.

        Parameters
        ----------
        x : numpy.typing.NDArray
            `(lab.batch_sizes[fidelity], 5)` object array, every row
            `(fidelity, ligand, base, additive, halide)`, the same fidelity throughout.

        Returns
        -------
        tuple[numpy.typing.NDArray, int]
            Yields for the batch (empty if the remaining budget can't cover the whole
            batch), and the cumulative cost spent so far.
        """
        self._check_input(x)
        fidelity = self._check_batch(x)
        if not self.can_run(fidelity):
            return np.array([]), self.spent
        self.n_batches += 1
        return self._run(x)

    def _check_batch(self, x: NDArray) -> str:
        """Check the batch uses one fidelity and has exactly that fidelity's batch size.

        Parameters
        ----------
        x : numpy.typing.NDArray
            Candidate batch.

        Returns
        -------
        str
            The batch's fidelity.

        Raises
        ------
        ValueError
            If the batch mixes fidelities, or has the wrong number of rows for its fidelity.
        """
        fidelities = set(x[:, 0])
        if len(fidelities) != 1:
            raise ValueError(f"A batch must use one fidelity only. Got {sorted(fidelities)}.")
        fidelity = x[0, 0]
        if len(x) != self.batch_sizes[fidelity]:
            raise ValueError(
                f"A {fidelity!r} batch must have exactly {self.batch_sizes[fidelity]} rows. Got {len(x)} rows. "
                f"Batch sizes: {self.batch_sizes}."
            )
        return fidelity

    def _run(self, x: NDArray) -> tuple[NDArray, int]:
        """Run rows in order until the budget runs out (no batch-size check).

        Parameters
        ----------
        x : numpy.typing.NDArray
            Input rows.

        Returns
        -------
        tuple[numpy.typing.NDArray, int]
            Yields for the rows that ran, and the cumulative cost spent.

        Raises
        ------
        TimeLimitReached
            If the time limit is up.
        """
        y = []
        for row in x:
            if self.elapsed >= self.time_limit:
                self.time_limit_hit = True
                raise TimeLimitReached
            cost = self.fidelity_costs[row[0]]
            if self.spent + cost > self.budget:
                break
            value = float(self._simulate(row))
            self.spent += cost
            self.n_experiments += 1
            y.append(value)
            self.history.append({
                "n_experiments": self.n_experiments, "batch": self.n_batches, "spent": self.spent,
                "time": self.elapsed, "yield": value, "fidelity": row[0],
                **dict(zip(CATEGORY_NAMES, (str(v) for v in row[1:]))),
            })
        return np.array(y), self.spent

    def _simulate(self, row: NDArray) -> float:
        """Look up one input row's real measured yield and simulate the requested fidelity.

        Parameters
        ----------
        row : numpy.typing.NDArray
            One input row: (fidelity, ligand, base, additive, halide) labels.

        Returns
        -------
        float
            Simulated yield (%), clipped to [0, 100].
        """
        fidelity = row[0]
        opaque = {name: int(value.rsplit("_", 1)[1]) - 1 for name, value in zip(CATEGORY_NAMES, row[1:])}
        lig, base, additive, halide = (int(self._perm[name][opaque[name]]) for name in CATEGORY_NAMES)
        true_yield = self._table[(lig, base, additive, halide)]
        if fidelity == "screen":
            true_yield *= self._conversion[lig, base]
        noisy = true_yield + self._noise_rng.normal(0.0, self._noise_sd[fidelity])
        return float(np.clip(noisy, 0.0, 100.0))

    def _check_input(self, x: NDArray) -> None:
        """Validate that x has the expected shape, dtype and category/fidelity values.

        Parameters
        ----------
        x : numpy.typing.NDArray
            Candidate input array, one row per experiment.

        Raises
        ------
        TypeError
            If x is not a 2-D numpy array, or a value is not a string.
        ValueError
            If x does not have `N_FEATURES` columns or names an unknown fidelity/category value.
        """
        if not isinstance(x, np.ndarray) or x.ndim != 2:
            raise TypeError(f"Input (x) must be a 2-D numpy array. Got {type(x)} instead.")
        if x.shape[1] != N_FEATURES:
            raise ValueError(f"Input (x) must have {N_FEATURES} columns {COLUMN_NAMES}. Got {x.shape[1]} instead.")
        if not all(isinstance(val, str) for val in x.flatten().tolist()):
            raise TypeError("Every column must be of type str (a fidelity or category label). Use dtype=object.")
        unknown_fidelities = set(x[:, 0]) - set(self.fidelities)
        if unknown_fidelities:
            raise ValueError(
                f"Unknown fidelity/fidelities {sorted(unknown_fidelities)}. Must be one of {self.fidelities}."
            )
        for col, name in enumerate(CATEGORY_NAMES, start=1):
            unknown = set(x[:, col]) - set(self.categories[name])
            if unknown:
                raise ValueError(f"Unknown {name}(s) {sorted(unknown)}. Must be one of {self.categories[name]}.")


# The documented interface an algorithm may use. Everything else on the lab is internal.
PUBLIC_LAB_API = frozenset({
    "affordable_fidelities", "batch_cost", "batch_sizes", "budget", "can_run", "categories", "elapsed", "fidelities",
    "fidelity_costs", "initial_design", "n_batches", "n_experiments", "objective_fidelity", "remaining_budget",
    "score_checkpoints", "seed", "spent", "time_limit", "time_remaining",
})
_HARMLESS_DUNDERS = frozenset({"__class__", "__doc__"})


def public_view(lab: ReactionLab, access_log: list[str]):
    """Wrap a lab so an algorithm can only use its documented, public interface.

    Reading any other attribute (private ones like `_simulate`, internal data like
    `history`, or dunders like `__dict__`) is recorded in `access_log` and raises
    AttributeError; so is any attempt to set an attribute. Dicts and lists are returned
    as copies, so an algorithm can't change the lab's categories or budget.

    Parameters
    ----------
    lab : ReactionLab
        The real lab.
    access_log : list[str]
        Receives one entry per blocked access, e.g. "get _simulate" or "set budget".

    Returns
    -------
    object
        A callable, read-only stand-in for the lab.
    """

    class Lab:  # pylint: disable=too-few-public-methods
        """Read-only public view of the reaction lab (see `PUBLIC_LAB_API`)."""

        __slots__ = ()

        def __getattribute__(self, name):
            if name in PUBLIC_LAB_API:
                value = getattr(lab, name)
                return value.copy() if isinstance(value, (dict, list)) else value
            if name in _HARMLESS_DUNDERS:
                return object.__getattribute__(self, name)
            access_log.append(f"get {name}")
            raise AttributeError(f"The lab has no public attribute {name!r}. Use only: {sorted(PUBLIC_LAB_API)}.")

        def __setattr__(self, name, value):
            access_log.append(f"set {name}")
            raise AttributeError("The lab is read-only.")

        def __call__(self, x):
            return lab(x)

        def __repr__(self):
            return f"ReactionLab(spent={lab.spent}, budget={lab.budget}, n_experiments={lab.n_experiments})"

    return Lab()
