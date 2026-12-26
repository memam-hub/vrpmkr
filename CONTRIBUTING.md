# Contributing

Issues and pull requests are welcome.

## Setup

```bash
git clone https://github.com/memam-hub/vrpmkr.git
cd vrpmkr
pip install -e ".[dev]"
```

## Checks

Run these before you open a pull request. CI runs the same ones:

```bash
ruff check .
ruff format --check .
mypy
python scripts/update_architecture.py --check   # without --check: update ARCHITECTURE.md
pytest -m "not slow"
```

If you change how instances or solutions are made, also run the slow tests with
`pytest -m slow`. Which tests a change needs is in
[`TESTING_PLAN.md`](TESTING_PLAN.md#what-a-change-needs).

## Names of functions

- **`make_*`** builds something without randomness, such as a name or a map from a seed.
- **`sample_*`** draws random numbers from `InstanceMaker._rng`.
- **`generate_*`** returns whole instances. Only `generate_one` and `generate_suite` use it.
- Everything else gets the verb that says best what it does, such as `_build_*`, `_grow_*`,
  `register_*`, or `link_*`.

## Public or protected

- A function or attribute is public only if users should call or read it themselves. If in
  doubt, start its name with `_`: making it public later breaks nothing.
- Settings that need checks, such as `InstanceMaker.size_ranges`, are properties. The getter
  returns a copy, and the setter validates.
- Registries of custom classes belong to one `InstanceMaker` and need a context.

## Documentation

- Describe the current state in short sentences. History belongs in `CHANGELOG.md`, and
  reasons for a design in `ARCHITECTURE.md`.
- A docstring says what a function does, with units. Do not repeat it in other documents.
- A new feature that users should know gets a line in `GUIDE.md` and an example.
