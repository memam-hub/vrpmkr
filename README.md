# vrpmkr

[![CI](https://github.com/memam-hub/vrpmkr/actions/workflows/ci.yml/badge.svg)](https://github.com/memam-hub/vrpmkr/actions/workflows/ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21843681-blue.svg)](https://doi.org/10.5281/zenodo.21843681)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**vrpmkr** provides benchmarking tools for a wide family of vehicle routing problems (VRP)
and dial-a-ride problems (DARP), with electric, fueled, or your own types of vehicles. Every
generated instance is proven to be feasible: a built-in heuristic serves all requests within
all limits, and its feasible solution comes with the instance as a reference. A validator
with a simple API evaluates the solutions of your own algorithms.

It is made for researchers and students who develop exact, heuristic, or learning-based
solvers.

<p align="center">
  <img src="assets/towns.png" width="100%"
  alt="Three generated maps with the routes of three delivery vehicles each: a grid city, an old town, and a small town with villages">
</p>

<p align="center"><em>Freight deliveries in three generated towns, solved by the built-in
heuristic. The colors of the map show the land use.</em></p>

## Installation

vrpmkr needs Python 3.11 or newer. It installs `numpy` and `matplotlib`.

```bash
pip install git+https://github.com/memam-hub/vrpmkr.git
```

## Quickstart

Generate a very small passenger instance in an old town, and look at its routes:

```python
from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TownStyle,
)

instance = InstanceMaker(seed=1).generate_one(
    ScenarioSize.XS,
    ScenarioType.RANDOM,
    ScenarioArrival.OVERLAPPING,
    ScenarioTiming.TIGHT,
    context=ProblemContext.DARP,
    streets=TownStyle.old_town(),  # or straight lines without it
)

for name, journey in instance.solution.agent_journeys.items():
    print(name, journey.route)

instance.solution.plot_routes()
instance.to_json("instance.json")
```

```text
agent_1 ['a_1', 'p_1', 'd_1', 'p_5', 'd_5', 'p_4', 'd_4', 'h_1']
agent_2 ['a_2', 'p_3', 'd_3', 'h_1']
agent_3 ['a_3', 'p_2', 'd_2', 'h_1']
```

Agent 1 leaves its start (`a_1`), picks up (`p_`) and delivers (`d_`) its passengers, and
returns to the depot (`h_1`). The same seed always gives the same instance.

To evaluate your own routes for this instance, pass the names of the visited places:

```python
from vrpmkr import ProblemSolution

routes = {
    "agent_1": ["p_1", "d_1", "p_5", "d_5"],
    "agent_2": ["p_3", "d_3", "p_4", "d_4"],
    "agent_3": ["p_2", "d_2"],
}
solution = ProblemSolution.from_routes(instance.scenario, routes)
solution.validate_solution_feasibility()  # raises an error that names the broken rule
```

## Features

- **Five problems:** passengers (DARP), and freight with deliveries, pickups, or both (VRPL,
  VRPB, VRPMDP, VRPPD). See the [overview](GUIDE.md#problem-contexts).
- **Realistic towns:** generated street maps with land use, one-way streets, and speed
  limits, compared with real cities. You can also use your own map, or straight lines.
- **Vehicles:** electric ones with energy use from speed and load, charging curves, and
  several kinds of stations; your own classes, such as diesel vans; or no energy at all.
- **Any size:** from 5 requests to 400 rides or 1,000 freight stops.
- **Limits:** time windows, delay, ride time, shift, cost, and capacity. A validator checks
  every solution.
- **Your own solver:** run any algorithm on an instance, and compare it with the built-in
  heuristic.
- **Reproducible sets:** balanced suites of instances, and small recipe files that recreate
  an instance or a whole suite.
- **Exchange:** JSON, benchmark files of Schneider et al. (2014), and features for
  learning-based solvers.
- **Plots:** map, routes, timing, charge, and load.

## Learn more

- [Guide](GUIDE.md): all features, how instances are sized, and the literature behind them.
- [Examples](examples/README.md): 17 short scripts, from a first instance to your own solver.
- [Architecture](ARCHITECTURE.md): how the package is built, and its known limitations.
- [Roadmap](ROADMAP.md): open work and ideas.
- [Contributing](CONTRIBUTING.md): issues and pull requests are welcome.

## Status

vrpmkr is in alpha: the API and the generated instances can still change between versions.
The [changelog](CHANGELOG.md) lists all changes.

## Citation

If you use vrpmkr in your research, please cite it with the data in
[`CITATION.cff`](CITATION.cff), or with "Cite this repository" on GitHub.

## License

[MIT](LICENSE)

## Dedication

This project spanned many weeks of conceptualizing, drafting, coding, testing,
bug-fixing, and finally shipping. I decided to release it as an open-source
software to promote [FAIR](https://www.nature.com/articles/s41597-022-01710-x)
coding principles, with the hope of aiding fellow researchers studying vehicle
routing problems and operations research, particularly those who struggle with
finding usable data for evaluating their algorithms -- as much as I do.
Finally, many thanks, and my deepest gratitude, to S., A., and Y. :)
