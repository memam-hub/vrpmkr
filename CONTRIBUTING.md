# Contributing

This is an open-source project; issues and pull requests are highly encouraged.

## Setup

```bash
pip install -e ".[dev]"
```

## Before submitting a PR

```bash
ruff check .
ruff format --check .
mypy
python scripts/update_architecture.py --check   # without --check: update ARCHITECTURE.md
pytest -m "not slow"   # fast subset (~30s), run this at minimum
pytest                 # everything, including slow tests (~2-4 min) -- run this too if you touched generation/heuristic code
```

See [`TESTING_PLAN.md`](TESTING_PLAN.md) for the full test strategy (unit /
integration / regression categories, fixtures, DoD) and
[`tests/README.md`](tests/README.md) for layout. In particular:

- **Bug fixes** should add a named regression test to
  `tests/regression/test_known_bugs_stay_fixed.py`, reconstructing the exact
  failure condition, not just a passing case.
- **New public methods/attributes** should be exercised by an example in
  `examples/` if they are meant to be user-facing, or covered by a unit test
  otherwise -- `TESTING_PLAN.md`'s _"Definition of Done"_ (Sec.7) is the
  checklist to go by.

## Naming convention

Method/function names follow one rule per verb, not a case-by-case choice:

- **`make_*`** -- deterministic, no randomness: formats a canonical name
  string from an index (e.g., `BaseAgent.make_name`, `NodeName.make_pickup_name`).
  Never used for anything that constructs or computes a data structure.
- **`sample_*`** -- anything that draws from `InstanceMaker._rng`, such as
  `sample_agents`, `sample_requests`, `sample_stations`, `sample_depots`.
- **`generate_*`** -- reserved for `InstanceMaker`'s three top-level public
  entry points (`generate_one`, `generate_suite`, `generate_from_json_seed`).
  Do not reuse this verb for anything else, even something that _"generates"_
  a smaller piece of state internally (that's `_build_*`/`_sample_*`/
  `_setup_*`, whichever actually describes what it does) -- a reader should
  be able to assume _"generate"_ means _"produce a whole new `ProblemInstance`
  from parameters"_.
- **Everything else** gets a verb naming its actual distinct operation
  (`_build_*` assembles components into one whole; `_grow_*` names a
  specific search/growth algorithm; `_setup_*` configures persistent state
  as a side effect, no meaningful return value; `resolve_*`/`register_*`/
  `link_*` for the registry patterns). Do not force something into
  `make`/`sample`/`generate` just because it's the closest of the three --
  a new, precise verb is better than an approximate reuse of an existing one.

## Public vs. protected

A method/attribute is public only if it's meant to be called/read directly
by someone using the library -- reachable only through another public
method's internals doesn't count. When in doubt, default to protected
(`_name`); it's much cheaper to make something public later (additive, no
break) than to walk back a public method once people depend on it.

Two specific patterns worth following if you add something similar:

- **Validated mutable config** (like `InstanceMaker.size_ranges`): store as
  a protected attribute, expose a `@property` getter (returning a defensive
  copy so mutating the returned value in place cannot silently bypass
  validation) and a `@<name>.setter` that validates before committing.
- **Registries** (like `InstanceMaker.register_agent_class`/
  `register_station_class`): instance-scoped, not global -- a maker only
  exposes registry features once bound to a context (`InstanceMaker(seed=...,
  context=...)`), since a registry entry only makes sense once the expected
  shape (agent/request kind) is fixed.
