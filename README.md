# vrpmkr

[![CI](https://github.com/memam-hub/vrpmkr/actions/workflows/ci.yml/badge.svg)](https://github.com/memam-hub/vrpmkr/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Status: Alpha (v0.3.0).** The API may still change without a major
> version bump (this project follows [Semantic Versioning](https://semver.org/)
> once it reaches 1.0.0). Functionality is tested and working -- see
> [`CHANGELOG.md`](CHANGELOG.md) for what is currently shipped -- note that
> this is an early release, not yet fully tested by external users.

**vrpmkr** (_formerly evrpgen_) generates reproducible, feasibility-checked benchmark
instances (with constructive-heuristic reference solutions) for a family of **electric
vehicle routing problems**: Dial-a-Ride (DARP), general pickup-and-delivery
(VRPPD), pure backhaul (VRPB), pure linehaul/delivery (VRPL), and mixed
delivery-pickup (VRPMDP). Every instance is generated from an explicit seed,
so the exact same scenario (and its heuristic solution) can be reproduced by
anyone, anywhere.

It was built for researchers and students who need realistic, scalable
EV-VRP/DARP test instances -- for exact solvers (MILP), metaheuristics (ALNS,
genetic algorithms, ...), or learning-based (neural) solvers -- without hand
-crafting instance data.

## Screenshots

A DARP instance (4 shuttles, 24 requests, clustered demand, two depots) -- generated, solved with the built-in constructive heuristic, and
plotted in a few lines of code:

<p align="center">
  <img src="assets/network_example.png"
  width="48%"
  alt="Generated network layout: depots, requests, and stations">
  <img src="assets/routes_example.png"
  width="48%"
  alt="Constructive-heuristic routes for the same instance">
</p>

More plot kinds (timing diagrams, SoC, load-over-time) ship out of the box
too -- see the [Quickstart](#quickstart) below and `examples/`.

## Installation

Requires **Python 3.11+** (uses `enum.StrEnum`).

```bash
git clone https://github.com/memam-hub/vrpmkr.git
cd vrpmkr
pip install .

# or, for development (editable install + test/lint tools):
pip install -e ".[dev]"
```

Runtime dependencies: `numpy`, `matplotlib` (see `pyproject.toml` /
`requirements.txt` for pinned floors).

## Quickstart

```python
from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioSize,
    ScenarioType,
    ScenarioArrival,
    ScenarioTiming,
    ScenarioStress,
)

maker = InstanceMaker(seed=42)
instance = maker.generate_one(
    ScenarioSize.S,
    ScenarioType.RANDOM,
    ScenarioArrival.INCREASING,
    ScenarioTiming.LOOSE,
    ScenarioStress.NORMAL,
    context=ProblemContext.DARP,
)

instance.solution.validate_solution_feasibility()  # raises if infeasible
instance.scenario.plot_network()  # depots, requests, stations
instance.solution.plot_routes()  # agent routes over the network
instance.to_json("darp_instance.json")  # store instance for later / sharing
```

See **[`examples/`](examples/)** for a runnable script per problem context
(DARP, VRPPD, VRPB, VRPL, VRPMDP) and per major feature: heterogeneous
fleets (with custom depots, driving cycles, and station-kind linking together),
suite generation, JSON persistence, learning-feature export, driving cycles,
fully custom (including non-electric) agent/station classes, and a round
trip through PyVRP -- see **[`examples/README.md`](examples/README.md)**
for the full index.

## Features, at a glance

- **Five problem contexts, one engine** (`DARP`, `VRPPD`, `VRPB`, `VRPL`,
  `VRPMDP`) sharing one constructive heuristic, feasibility validator, and
  plotting/reporting stack.
- **Pluggable agents and stations** -- custom (including non-electric)
  vehicle/station classes round-trip through JSON with a dedicated registry.
- **Pluggable solution algorithms** -- run your own algorithm on any instance and
  compare it with the built-in heuristic on equal terms.
- **Street maps** -- optional generated road networks (grid city, old European
  town, small town) with fastest routes instead of straight lines
- **Physics-based energy modeling** -- a linearized, load-aware battery
  discharge model plus configurable driving cycles and charging.
- **Dynamic fleet-size growth** -- no fixed fleet count sampled up front; the
  heuristic's own feasibility outcome drives it.
- **Balanced, reproducible suite generation** and **full JSON
  (de)serialization**, including a flat export for learning-based solvers.
- **Built-in plotting** for every problem context: network, routes, timing,
  SoC (energy), and load.

Check **[`GUIDE.md`](GUIDE.md)** for the complete feature list, the instance
sizing/demand model, reproducibility notes, benchmarks,
and cited literature.

## Problem Contexts _(At a glance)_

| Context  | Request shape                         | Agent starts / ends at depot | Typical use case                          |
|----------|----------------------------------------|-------------------------------|--------------------------------------------|
| `DARP`   | Two nodes (pickup + delivery), passengers | empty / empty              | Ride-sharing / dial-a-ride shuttle fleets  |
| `VRPPD`  | One node, any mix of pickup/delivery (kg) | empty / empty              | General freight pickup-and-delivery        |
| `VRPB`   | One node, pickup only (kg)              | empty / full                  | Pure backhaul (collection only)           |
| `VRPL`   | One node, delivery only (kg)            | full / empty                  | Pure linehaul (distribution only)         |
| `VRPMDP` | One node, delivery-then-pickup (kg)     | empty / empty                  | Mixed distribution-collection (milk run)  |

## Testing

```bash
pip install -e ".[dev]"
pytest -m "not slow"   # fast subset (~30s)
pytest                 # everything, including slow tests (~2 min)
```

The tests are split into unit, integration, and regression categories -- see
**[`TESTING_PLAN.md`](TESTING_PLAN.md)** for the strategy and
**[`tests/README.md`](tests/README.md)** for layout and more run options.

## Contributing

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for how the package is built, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) -- setup, what to run before
submitting a PR, and the naming/visibility conventions the codebase follows.

## Dedication

This project spanned many weeks of conceptualizing, drafting, coding, testing,
bug-fixing, and finally shipping. I decided to release it as an open-source
software to promote [FAIR](https://www.nature.com/articles/s41597-022-01710-x)
coding principles, with the hope of aiding fellow researchers studying vehicle
routing problems and operations research, particularly those who struggle with
finding usable data for evaluating their algorithms -- as much as I do.
Finally, many thanks, and my deepest gratitude, to S., A., and Y. :)

## License

MIT -- see [`LICENSE`](LICENSE).

## Citation

If you use vrpmkr in academic work, please cite it -- see
[`CITATION.cff`](CITATION.cff). Citation details for the accompanying paper
will be added there once it is published; the software itself can already
be cited via the file as-is.
