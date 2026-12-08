"""Reference: simplified multi-fidelity Bayesian optimization.

Loosely inspired by the same approach as the bioprocess coursework's reference_mfbo.py:

- **Model**: one joint GP over *both* fidelities, with the fidelity's (log) cost as an
  extra input feature alongside a one-hot encoding of (ligand, base, additive, halide), so
  cheap "screen" and expensive "validate" observations share one model. Fit on
  log(1 + yield), since yields span a wide range.
- Each iteration it proposes the best batch *at each fidelity it can still afford*: every
  untried (combination, fidelity) pair is scored by Expected Improvement over the best
  value seen *at that fidelity so far* (so a "screen" EI doesn't get compared on the same
  scale as a "validate" EI).
- It runs whichever fidelity's batch has the highest total EI per sqrt(cost share) of the
  remaining budget, so "screen" is favoured when it's informative without making
  "validate" pointless.
- After `VALIDATE_ONLY_AFTER` of the budget, it only validates, to turn what it learned
  into scored (validated) results. And the best candidate so far is validated before the
  first scoring checkpoint if screening any longer would leave no room for that
  (`_validate_due`), since a checkpoint with no validated result scores 0.

Since the whole search space is small here (<=792 combinations), every untried
(combination, fidelity) pair is scored each iteration — there is no need to sample random
candidates, unlike in a continuous or combinatorially huge space.
"""

import itertools
import math
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

CATEGORIES = ("ligand", "base", "additive", "halide")
VALIDATE_ONLY_AFTER = 0.6  # fraction of the budget after which only "validate" batches run


def _encode(rows: list, categories: dict, costs: dict) -> np.ndarray:
    """One-hot encode (ligand, base, additive, halide) and append the fidelity's log cost.

    Parameters
    ----------
    rows : list
        Tuples `(fidelity, ligand, base, additive, halide)`.
    categories : dict
        `lab.categories`: category name -> its list of allowed labels.
    costs : dict
        `lab.fidelity_costs`: fidelity name -> its cost.

    Returns
    -------
    numpy.ndarray
        `(len(rows), 1 + sum of category sizes)` features: log(cost), then one-hot.
    """
    indices = [{v: i for i, v in enumerate(categories[name])} for name in CATEGORIES]
    features = np.zeros((len(rows), 1 + sum(len(categories[name]) for name in CATEGORIES)))
    offsets = np.cumsum([1] + [len(categories[name]) for name in CATEGORIES])
    for i, row in enumerate(rows):
        features[i, 0] = math.log(costs[row[0]])
        for col, (value, index) in enumerate(zip(row[1:], indices)):
            features[i, offsets[col] + index[value]] = 1.0
    return features


def _fit_gp(train_rows: list, train_y: list, categories: dict, costs: dict, seed: int):
    """Fit a GP (Matern 5/2, ARD) on log(1 + yield) over the encoded features.

    Parameters
    ----------
    train_rows : list
        Observed `(fidelity, ligand, base, additive, halide)` tuples.
    train_y : list
        Corresponding yields.
    categories : dict
        `lab.categories`.
    costs : dict
        `lab.fidelity_costs`.
    seed : int
        Random state for the GP's restart optimizer.

    Returns
    -------
    sklearn.gaussian_process.GaussianProcessRegressor
        The fitted GP (predicts log(1 + yield)).
    """
    encoded = _encode(train_rows, categories, costs)
    kernel = Matern(length_scale=np.ones(encoded.shape[1]), nu=2.5) + WhiteKernel(noise_level=1e-2)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # hitting a length-scale bound is harmless here
        gp.fit(encoded, np.log1p(np.maximum(train_y, 0.0)))
    return gp


def _expected_improvement(mean: np.ndarray, std: np.ndarray, best_f: float) -> np.ndarray:
    """Compute Expected Improvement over `best_f`."""
    std = np.maximum(std, 1e-9)
    z = (mean - best_f) / std
    return (mean - best_f) * norm.cdf(z) + std * norm.pdf(z)


def _incumbent(all_rows: list, all_y: list, fidelity: str, predict_mean) -> float:
    """Best log-yield seen at `fidelity`, or the best predicted one if none was measured there.

    Parameters
    ----------
    all_rows : list
        Observed input rows.
    all_y : list
        Observed yields.
    fidelity : str
        Fidelity to get the incumbent for.
    predict_mean : Callable
        Maps raw rows to the GP's predicted log-yield.

    Returns
    -------
    float
        Incumbent in the GP's log space.
    """
    observed = [y for row, y in zip(all_rows, all_y) if row[0] == fidelity]
    if observed:
        return math.log1p(max(*observed, 0.0))
    as_fidelity = [(fidelity, *row[1:]) for row in all_rows]
    return float(predict_mean(as_fidelity).max())


def reference_mfbo(initial_x, initial_y, lab, seed):
    """Fit a joint multi-fidelity GP and run whichever fidelity's highest-EI batch pays off most.

    Parameters
    ----------
    initial_x : numpy.ndarray
        Initial design rows.
    initial_y : numpy.ndarray
        Yields observed for `initial_x`.
    lab : ReactionLab
        Call `yields, spent = lab(x)`.
    seed : int
        Seed for this run's randomness (GP restarts).
    """
    all_rows = [tuple(row) for row in initial_x]
    all_y = [float(v) for v in initial_y]
    tried = {fidelity: set() for fidelity in lab.fidelities}
    for row in all_rows:
        tried[row[0]].add(row[1:])
    universe = list(itertools.product(*(lab.categories[name] for name in CATEGORIES)))

    while lab.affordable_fidelities():
        gp = _fit_gp(all_rows, all_y, lab.categories, lab.fidelity_costs, seed)

        def predict(rows, gp=gp):
            mean, std = gp.predict(_encode(rows, lab.categories, lab.fidelity_costs), return_std=True)
            return mean, std

        affordable = lab.affordable_fidelities()
        validate = lab.objective_fidelity
        no_validate_yet = all(row[0] != validate for row in all_rows)
        cheapest_other = min((f for f in affordable if f != validate), key=lab.batch_cost, default=None)
        validate_due = no_validate_yet and cheapest_other is not None and (
            lab.spent + lab.batch_cost(cheapest_other) + lab.batch_cost(validate) > lab.score_checkpoints[0]
        )
        if (lab.spent >= VALIDATE_ONLY_AFTER * lab.budget or validate_due) and validate in affordable:
            affordable = [validate]

        best_batch, best_score = None, -1.0
        for fidelity in affordable:
            best_f = _incumbent(all_rows, all_y, fidelity, lambda rows: predict(rows)[0])
            candidates = [c for c in universe if c not in tried[fidelity]] or universe
            cand_rows = [(fidelity, *c) for c in candidates]
            mean, std = predict(cand_rows)
            ei = _expected_improvement(mean, std, best_f)
            size = lab.batch_sizes[fidelity]
            order = np.argsort(ei)[::-1][:size]
            batch = np.array([cand_rows[i] for i in order], dtype=object)
            share = lab.batch_cost(fidelity) / lab.remaining_budget
            score = float(ei[order].sum()) / math.sqrt(share)
            if score > best_score:
                best_batch, best_score = batch, score

        yields, _ = lab(best_batch)
        new_rows = [tuple(row) for row in best_batch[: len(yields)]]
        all_rows += new_rows
        all_y += [float(y) for y in yields]
        for row in new_rows:
            tried[row[0]].add(row[1:])
