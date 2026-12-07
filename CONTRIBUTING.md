# Contributing to `pack`

Thanks for looking at the internals. This document is the short version of how
the project is developed; the full process lives in
[docs/sdlc.md](docs/sdlc.md).

## Development setup

```bash
git clone https://github.com/joe-hagerty-dsml/pack.git
cd arb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## The three gates

Every change must pass all three before review:

```bash
ruff check src tests docs/figures          # lint
ruff format --check src tests docs/figures # formatting
pytest -q                                  # tests
```

CI runs exactly these commands on Python 3.11 and 3.12. Nothing is enforced
locally that CI does not check, and nothing is checked in CI that you cannot
run locally.

## What a good change looks like

1. **A test that fails first.** Numerical code is easy to make plausibly
   wrong; the test is the argument that it is right.
2. **Validation against something external** — a closed form, a published
   figure, a simulation with known parameters. Agreement with the previous
   version of the same code is not validation.
3. **A docstring that explains the decision**, not the syntax. Why this
   estimator, why this default, what breaks if you change it.
4. **A note in [CHANGELOG.md](CHANGELOG.md)** under *Unreleased*.

## Numerical conventions

- `float64` everywhere by default. Single precision is opt-in and explicit.
- Public functions take and return NumPy arrays regardless of backend.
- Raise on invalid input rather than silently clipping or coercing. A bad
  argument should fail loudly at the boundary, not produce a plausible number.
- No mutable default arguments, no global state outside the backend registry.

## Prose conventions

- **American English** throughout: *optimize*, *normalization*, *behavior*,
  *modeling*, *center*, *analyze*, *meter*, *gray*. The one exception is a
  quoted title — a bibliography entry keeps the spelling it was published
  with, so *Modelling Extremal Events* stays as its authors wrote it.
- **Units on every physical quantity.** Prices in USD/MWh, power in MW, energy
  in MWh, timestamps in UTC.
- **Say what breaks.** A docstring that explains the failure mode is worth more
  than one that restates the signature.

## Commit messages

Subject line in the imperative mood, under 72 characters. Body explains *why*,
including what you measured and what you rejected. A commit that fixes a bug
should say what the bug produced, not just that it was fixed.

## Reporting a problem

Open an issue with a minimal reproduction, the versions of `pack`, NumPy and
Python, and what you expected instead. For numerical disagreements, include
the inputs — a seed is enough.
