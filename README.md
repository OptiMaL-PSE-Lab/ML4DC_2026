# BO coursework: getting started

You write a Bayesian-optimisation algorithm that spends a fixed cost budget searching a **real** Buchwald-Hartwig C-N
coupling space (ligand x base x additive x aryl halide) to find the combination with the highest yield. Every experiment
is run at one of two fidelities: a cheap, approximate **"screen"**, or an expensive **"validate"** (the real measured
yield — the only one that counts toward your score). Part of the challenge is deciding how to split your budget between
the two.

Everything you need is in **[project.ipynb](project.ipynb)**: the rules, the problem description, the cell where you write your
algorithm, and plots comparing it with two reference algorithms. You don't need to look at anything outside this `student/`
folder.

## 1. Install uv

[uv](https://docs.astral.sh/uv/) installs Python and every package for you.

- macOS / Linux:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- Windows (PowerShell):

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Close and reopen your terminal afterwards.

## 2. Install the project

In a terminal, go to **this coursework's folder** (`bo_coursework_chemists/`, the one that contains `pyproject.toml` —
*not* the repository root, which is a different coursework) and run:

```bash
uv sync
```

This downloads Python if you don't have a suitable version, then installs everything into a `.venv/` folder. You only need
to do this once, and again whenever the course repository is updated.

## 3. Open the notebook

- **VS Code** (recommended): open the `bo_coursework_chemists/` folder, open `student/project.ipynb`, click *Select Kernel*
  in the top right and choose the `.venv` Python environment.
- **Jupyter Lab**: from `bo_coursework_chemists/`, run `uv run --with jupyterlab jupyter lab` and open `student/project.ipynb`.

Run the cells from top to bottom.

## Files

| File | What it is |
| --- | --- |
| `project.ipynb` | The notebook you work in. |
| `algorithms/my_algorithm.py` | Your algorithm. The notebook writes this file, so edit your code in the notebook, not here. |
| `algorithms/reference_screen_then_confirm.py` | Reference: one-factor-at-a-time screening (at the cheap fidelity), then validating the best few candidates, without any model. A good place to see how to build a valid batch and read `lab.categories`. |
| `algorithms/reference_mfbo.py` | Reference: a one-hot Gaussian Process with Expected Improvement, fit jointly on screen and validate observations. |
| `algorithms/saved/` | Versions of your algorithm you saved with `save_version("name")`, to compare against in the notebook. |
| `results/` | Saved results of every run, reused so unchanged algorithms don't have to run again. Safe to delete. |

## The rules in short

- Search space: 4 **ligands**, 3 **bases**, 22 **additives**, 3 aryl **halides** (`lab.categories`) — 792 combinations in total.
- Two fidelities (`lab.fidelities`): **"screen"** (cheap, approximate) and **"validate"** (expensive, the real measured
  yield). Each costs a different amount of your budget (`lab.fidelity_costs`: "validate" costs 4x "screen" here) — but
  only **"validate"** results count toward your score.
- Budget: **60 cost units** per run (`lab.budget`) — tight against the 792 possible combinations and the cost of
  validating, so you can't just validate everything. 8 cheap screens and 2 validates are already run for you as the
  initial design (`lab.initial_design`), and count against it.
- 5 minutes per run (one seed). At 5 minutes your algorithm is stopped and graded on what it found up to then.
- Every `lab(x)` call runs **one full batch at one fidelity** (`lab.batch_sizes`: a "validate" is measured one at a
  time, a "screen" is a plate of 5), each row a `(fidelity, ligand, base, additive, halide)` combination. A batch runs
  completely or not at all; `lab.affordable_fidelities()` says which fidelities can still run one.
- Allowed imports only: `numpy`, `scipy`, `random`, `itertools`, `sobol_seq`, `time`, `datetime`, `typing`.
- Grading runs on a **different, unseen lab**: a different reaction class and a different shuffle of which opaque label
  (`"ligand_2"`, ...) means what, possibly different costs, budget, batch size and time limit too. Read every setting
  from the `lab` object and don't tune to the practice lab (see "Please don't tune to this lab" below).
- Only use the `lab` object's public interface: anything starting with `_` (e.g. `lab._simulate`) is rejected at
  submission, and the lab is read-only. Reading files, or hard-coding category labels like `"additive_15"`, is flagged
  for the GTA.
- Put the full names of everyone in your group in `STUDENT_NAMES`.

## How you're scored

The score of one run looks at the best **validated** yield found at three moments: when 33 %, 66 % and 100 % of the
budget (cost spent, screens included) has been spent (`lab.score_checkpoints`). It is the sum of the three:

```text
score = best validated yield by 33 % of budget + best validated yield by 66 % + best validated yield by 100 %
```

Cheap "screen" results never count directly — they're only useful for deciding what to validate. A checkpoint with no
*validated* result yet counts **0**, even if you've run plenty of screens: **validate something before each checkpoint.**
Finding a good combination early is worth up to three times as much as finding it at the very end. The notebook warns
you when a run misses a checkpoint. A run stopped at the 5-minute mark is scored on what it had by then.

Your final score is this averaged over several seeds. The ranking uses only the score.

## Where the yields come from

This is **real published chemistry**, not a simulation fitted to look realistic: every yield `lab(x)` returns is a
(noisily re-measured) real experimental yield from a high-throughput Buchwald-Hartwig C-N cross-coupling screen —
Ahneman, Estrada, Lin, Dreher & Doyle, *Science* 360, 186-190 (2018). The reaction looks like this:

```text
Ar-X  +  H2N-Ar'   --[Pd / ligand, base, additive, heat]-->   Ar-NH-Ar'
```

where `Ar-X` is an aryl halide (`X` = Cl, Br or I — your `halide` choice), the ligand and base set up the palladium
catalyst, and the additive is a small heterocycle added to the mix to mimic a functional group that might be present in a
real drug-like substrate (some additives poison the catalyst badly, others barely matter — part of what you're learning
is which).

**"validate"** is this real, published number (with a little re-measurement noise added). **"screen"** is *not* a
literal second published number — the dataset only reports the final, fully-reacted yield — it's a modelled
approximation of a faster, cheaper in-situ read taken before the reaction has finished converting: the real yield,
scaled down by how far that particular ligand/base pair's catalytic cycle has progressed by then (different ligand/base
pairs turn over at genuinely different rates), plus extra measurement noise. So a "screen" result is informative but not
reliable: it's usually in the right ballpark, but it can rank two combinations differently than "validate" would.

## Please don't tune to this lab

Unlike some BO courseworks, this isn't a model fitted to *look* like real chemistry — the numbers you measure *are* the
real ones. That has one consequence worth knowing: this is a recognisable, published dataset, so if you search for it you
could find the paper's reported best ligand/base/additive for one of its reaction classes. That still wouldn't tell you
the answer here, because:

- which opaque label (`"ligand_2"`, `"additive_15"`, ...) refers to which real reagent is **shuffled** for this lab, and
  shuffled again, independently, for the grading lab, and
- which of the dataset's four reaction classes is used for grading isn't the one you're practising on.

So looking the paper up might satisfy your curiosity about the chemistry (and the background above already tells you the
gist), but it won't shortcut the coursework: you still have to find the best combination *for this lab's shuffle* by
running experiments. Treat it like any other "don't fit to the practice lab" rule — we do look for hard-coded category
labels when marking.

## Submitting

Hand in **only** `algorithms/my_algorithm.py`. Before you do, re-run the `%%writefile` cell so the file is up to date, and
check that the `check_my_algorithm` cell reports no problems.
