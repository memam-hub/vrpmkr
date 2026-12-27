# Instructions for coding agents

Read [`ARCHITECTURE.md`](ARCHITECTURE.md) before changing code, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the checks, naming rules, and visibility rules.

- Work on a branch and open a pull request. Never push to `main`.
- Run every check listed in `CONTRIBUTING.md` before pushing.
- Fix the root cause with a small change. Leave unrelated code alone.
- A bug fix needs a regression test that fails without the fix.
- The project is in alpha: replace outdated code instead of keeping it compatible, and
  mark breaking changes in `CHANGELOG.md`.
- Draw random numbers only from `InstanceMaker._rng`, or, for street maps, from the
  generator of the town in `towns.py`, whose seed comes from `InstanceMaker._rng`.
- Update a golden seed only for an intended change, and explain it in `CHANGELOG.md`.
- If the same recipe gives another instance, add a version to `GENERATOR_RELEASES` in
  `recipe.py` and update `tests/regression/test_generator_versions.py`.
- After changing modules, contexts, or defaults, run
  `python scripts/update_architecture.py`.
- When work from `ROADMAP.md` is done, remove it there.
- Document behavior in docstrings, and design in `ARCHITECTURE.md`. Do not repeat either
  elsewhere.
