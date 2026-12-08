"""Reference: one-factor-at-a-time (OFAT) screening funnel, no model at all.

The classic "screen each knob in turn, then confirm" approach a bench chemist might use
without any statistics, now using both fidelities:

1. **Screen** (cheap): hold three categories fixed at the current best combination, try
   every untried option of the fourth at the "screen" fidelity, keep whichever improved
   the screen yield, move to the next category. Repeats full sweeps (in a random order
   each time) until one changes nothing, or the screening budget runs out.
2. **Validate the top screened candidates** (expensive): the best few *distinct* combos
   seen while screening are each measured once at "validate", since "screen" is only an
   approximate proxy — the combo that screened best isn't guaranteed to validate best.
3. **Confirm**: spend whatever budget is left re-validating the best *validated* combo
   found, to average out measurement noise.

OFAT can't see interactions between categories (e.g. a ligand that only works well with
one particular additive): it changes one thing at a time, so it can get stuck on a
combination that is merely good in every single-category sense. And it never learns from
screen to validate beyond "this looked good" — it is the no-model baseline a joint
multi-fidelity model (reference_mfbo.py) should be able to beat.
"""

import numpy as np

SCREEN_SHARE = 0.6  # of the budget, spent screening (the rest validates)
N_CONFIRM_CANDIDATES = 3  # distinct best-screened combos validated before confirming
CATEGORIES = ("ligand", "base", "additive", "halide")


def _row(fidelity: str, combo: dict) -> list:
    """Fidelity + combo dict -> a row in the lab's column order."""
    return [fidelity, *(combo[name] for name in CATEGORIES)]


def _run(lab, data: list, rows: np.ndarray) -> None:
    """Run a batch and append (fidelity, combo_tuple, yield) to data, in place."""
    yields, _ = lab(rows)
    data += [(row[0], tuple(row[1:]), float(y)) for row, y in zip(rows, yields)]


def _sweep_category(lab, data: list, screen_budget: int, current: dict, category: str, rng) -> None:
    """Try every untried option of `category` (holding the rest fixed at `current`), screening in full batches.

    A screen batch must have exactly `lab.batch_sizes["screen"]` rows (here, 5) — more than
    some categories even have untried options for (ligand, base and halide each have 2-3).
    A short final chunk is padded by cycling back through the untried options, so the batch
    still runs full; the repeats are extra replicates of those options, not wasted.
    """
    size = lab.batch_sizes["screen"]
    options = [v for v in lab.categories[category] if v != current[category]]
    rng.shuffle(options)
    i = 0
    while i < len(options) and lab.spent < screen_budget and lab.can_run("screen"):
        chunk = (options[i:] * size)[:size]
        trials = [dict(current, **{category: value}) for value in chunk]
        rows = np.array([_row("screen", trial) for trial in trials], dtype=object)
        _run(lab, data, rows)
        i += size


def reference_screen_then_confirm(initial_x, initial_y, lab, seed):
    """Screen each category in turn, validate the best few candidates, then confirm."""
    rng = np.random.default_rng(seed)
    data = [(row[0], tuple(row[1:]), float(y)) for row, y in zip(initial_x, initial_y)]
    screen_seen = [(combo, y) for fidelity, combo, y in data if fidelity == "screen"]
    if screen_seen:
        current = dict(zip(CATEGORIES, max(screen_seen, key=lambda d: d[1])[0]))
    else:
        combo, _ = max(((combo, y) for _, combo, y in data), key=lambda d: d[1])
        current = dict(zip(CATEGORIES, combo))

    screen_budget = int(SCREEN_SHARE * lab.budget)
    improved = True
    while improved and lab.spent < screen_budget:
        improved = False
        order = list(CATEGORIES)
        rng.shuffle(order)
        for category in order:
            if lab.spent >= screen_budget:
                break
            before = len(data)
            _sweep_category(lab, data, screen_budget, current, category, rng)
            for _, combo, y in data[before:]:
                screen_seen.append((combo, y))
            best_combo, _ = max(screen_seen, key=lambda d: d[1])
            if dict(zip(CATEGORIES, best_combo)) != current:
                current = dict(zip(CATEGORIES, best_combo))
                improved = True

    # Validate the best few distinct combos seen while screening (screen != validate ranking).
    seen_by_combo: dict = {}
    for combo, y in screen_seen:
        seen_by_combo[combo] = max(y, seen_by_combo.get(combo, -np.inf))
    top_combos = sorted(seen_by_combo, key=seen_by_combo.get, reverse=True)[:N_CONFIRM_CANDIDATES]
    for combo in top_combos:
        if not lab.can_run("validate"):
            break
        row = np.array([_row("validate", dict(zip(CATEGORIES, combo)))], dtype=object)
        _run(lab, data, row)

    # Confirm: re-measure the best *validated* combo, to average out measurement noise.
    validated = [(combo, y) for fidelity, combo, y in data if fidelity == "validate"]
    if validated:
        best_combo = dict(zip(CATEGORIES, max(validated, key=lambda d: d[1])[0]))
        best_row = np.array([_row("validate", best_combo)], dtype=object)
        while lab.can_run("validate"):
            _run(lab, data, best_row)
