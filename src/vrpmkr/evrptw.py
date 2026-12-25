"""
Import and export of E-VRPTW instances in the text format of Schneider et al. (2014),
which other generators, such as SynthCharge, use as well.

The format describes one depot, recharging stations, customers with a demand and a hard
time window, and identical vehicles with a constant speed. Energy use is proportional to
the distance, and charging time to the charged energy.

Imported instances use 1 km for a unit of distance and 1 min for a unit of time. With
their cost parameters, the objective is the total distance, in units of the file.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .core import (
    BaseAgent,
    ChargingStation,
    DepotNode,
    EnergyChargingModel,
    FreightAgent,
    FreightRequest,
    LinearFreightAgent,
    PowerUnit,
    TimeUnit,
)
from .driving_cycles import DrivingCycle
from .generator import InstanceGenerationError, InstanceMaker
from .instance import ProblemInstance
from .network import Network, NodeName
from .scenario import ProblemScenario, ScenarioLimits
from .solution import SolutionGenerationError
from .spec import ProblemContext, ScenarioSize, ScenarioSpec

_M_PER_UNIT = 1_000.0
_HEADER = (
    "StringID   Type       x          y          demand     "
    "ReadyTime  DueDate    ServiceTime"
)
# parameter letter -> description, in the order of the original files
_PARAMETERS = {
    "Q": "Vehicle fuel tank capacity",
    "C": "Vehicle load capacity",
    "r": "fuel consumption rate",
    "g": "inverse refueling rate",
    "v": "average Velocity",
}


@dataclass(frozen=True)
class _Location:
    """One line of the location table."""

    name: str
    type: str  # d: depot, f: recharging station, c: customer
    x: float
    y: float
    demand: float
    ready: float
    due: float
    service: float

    @property
    def position_m(self) -> tuple[float, float]:
        return self.x * _M_PER_UNIT, self.y * _M_PER_UNIT


def _parse(path: Path) -> tuple[list[_Location], dict[str, float]]:
    """
    Read the location table and the vehicle parameters of a file.

    Raises:
        ValueError: If the file does not follow the format.
    """
    locations: list[_Location] = []
    parameters: dict[str, float] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        fields = line.split()
        if not fields or fields[0] == "StringID":
            continue
        try:
            if line.rstrip().endswith("/"):
                parameters[fields[0]] = float(line.split("/")[-2])
            else:
                name, kind, *values = fields
                locations.append(_Location(name, kind, *map(float, values)))
        except (TypeError, ValueError, IndexError) as excp:
            raise ValueError(f"{path.name}, line {number}: cannot read {line!r}") from (
                excp
            )
    missing = _PARAMETERS.keys() - parameters.keys()
    if missing:
        raise ValueError(f"{path.name}: missing parameters {sorted(missing)}")
    unknown = {n.type for n in locations} - {"d", "f", "c"}
    if unknown:
        raise ValueError(f"{path.name}: unknown location types {sorted(unknown)}")
    if sum(n.type == "d" for n in locations) != 1:
        raise ValueError(f"{path.name}: expected exactly one depot")
    if not any(n.type == "c" for n in locations):
        raise ValueError(f"{path.name}: no customers")
    return locations, parameters


def _build_scenario(
    label: str,
    locations: Sequence[_Location],
    parameters: dict[str, float],
    nr_agents: int,
    station_copies: int,
) -> ProblemScenario:
    """Build the scenario of a parsed file with the given number of agents."""
    depot = next(n for n in locations if n.type == "d")
    customers = [n for n in locations if n.type == "c"]
    recharging = [n for n in locations if n.type == "f"]
    capacity = parameters["Q"]
    depots = {
        "depot_1": DepotNode(
            location=depot.position_m, node_idx=0, closing_time=depot.due
        )
    }
    agents: dict[str, BaseAgent] = {
        LinearFreightAgent.make_name(i): LinearFreightAgent(
            location=depot.position_m,
            node_idx=0,
            depot_name="depot_1",
            soc_beg=1.0,
            soc_min=0.0,
            service_time=0.0,
            cost_dispatch=0.0,
            cost_per_km_opr=1.0,
            max_shift_h=(depot.due - depot.ready) / 60.0,
            load_capacity=parameters["C"],
            battery_capacity=capacity,
            consumption_per_km=parameters["r"],
        )
        for i in range(1, nr_agents + 1)
    }
    requests = {
        FreightRequest.make_name(i): FreightRequest(
            location=n.position_m,
            node_idx=0,
            load_delivery=n.demand,
            service_time_delivery=n.service,
            tw_early=n.ready,
            tw_late=n.due,
        )
        for i, n in enumerate(customers, start=1)
    }
    stations = {
        ChargingStation.make_name(i): ChargingStation(
            location=n.position_m,
            node_idx=0,
            cost_per_min=0.0,
            charge_model_in=EnergyChargingModel(
                pwl_charging_data=[(0.0, 0.0), (capacity * parameters["g"], capacity)],
                power_unit=PowerUnit.KW,
                time_unit=TimeUnit.M,
            ),
        )
        for i, n in enumerate(recharging, start=1)
    }
    # speed: 1 unit of distance per unit of time = 1 km per min
    speed_m_s = parameters["v"] * _M_PER_UNIT / 60.0
    spec = ScenarioSpec(
        size=ScenarioSize.CUSTOM, context=ProblemContext.VRPL, label=label
    )
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=dict(stations),
        depots=depots,
        nr_duplicates=station_copies - 1,
        network=Network.from_data(
            agents,
            requests,
            dict(stations),
            depots,
            station_copies - 1,
            DrivingCycle.constant(speed_m_s),
        ),
        generation_data=spec.to_dict()
        | {
            "nr_duplicates_per_cs": station_copies - 1,
            "source_names": {
                "depot_1": depot.name,
                **{r: n.name for r, n in zip(requests, customers, strict=True)},
                **{s: n.name for s, n in zip(stations, recharging, strict=True)},
            },
        },
        limits=ScenarioLimits(
            max_delay_min=0.0, max_ride_factor=None, allows_consecutive_stations=True
        ),
    )


def load_evrptw(
    path: str | Path, nr_agents: int | None = None, station_copies: int = 5
) -> ProblemInstance:
    """
    Load an E-VRPTW instance from a text file.

    Args:
        path: File in the format of Schneider et al. (2014).
        nr_agents: Optional. Number of agents, as the format does not limit it. Defaults
            to a small fleet for which the built-in algorithm finds a solution, or to
            one agent per customer if there is none.
        station_copies: Optional. How often each station can be visited in a solution.
            The format does not limit this either. Defaults to 5.

    Returns:
        ProblemInstance: The instance (context VRPL, hard time windows) with the solution
            of the built-in algorithm. The solution is empty if that finds none; run
            another algorithm with ProblemInstance.solve_with. The original location
            names are in scenario.generation_data["source_names"].

    Raises:
        ValueError: If the file does not follow the format.
        ScenarioFeasibilityError: If a customer cannot be reached at all.
    """
    path = Path(path)
    locations, parameters = _parse(path)
    nr_customers = sum(n.type == "c" for n in locations)

    def _build(nr: int) -> ProblemScenario:
        return _build_scenario(path.stem, locations, parameters, nr, station_copies)

    def _try_build(nr: int) -> tuple[ProblemInstance | None, str]:
        try:
            return ProblemInstance(scenario=_build(nr)), ""
        except SolutionGenerationError as excp:
            return None, str(excp)

    if nr_agents is not None:
        instance, _ = _try_build(nr_agents)
        return instance or ProblemInstance(
            scenario=_build(nr_agents), make_solution_in=False
        )
    try:
        return InstanceMaker._grow_fleet(nr_customers, _try_build)
    except InstanceGenerationError:
        return ProblemInstance(scenario=_build(nr_customers), make_solution_in=False)


def _exact_parameters(scenario: ProblemScenario) -> dict[str, float]:
    """
    Return the vehicle parameters of a scenario that the format can represent exactly.

    Raises:
        ValueError: If it cannot; the message names the reason.
    """
    agent = next(iter(scenario.agents.values()))
    if not isinstance(agent, LinearFreightAgent):
        raise ValueError(  # noqa: TRY004 -- a property of the scenario, not a wrong type
            "energy use must be linear (see LinearFreightAgent)"
        )
    if agent.soc_min > 0.0 or agent.soc_beg < 1.0 or agent.service_time > 0.0:
        raise ValueError("agents must start full, may run empty, and charge at once")
    if scenario.network.streets is not None:
        raise ValueError("distances must be straight lines, not routes on a street map")
    if not scenario.limits.has_hard_time_windows:
        raise ValueError("time windows must be hard")
    if not scenario.limits.allows_consecutive_stations:
        raise ValueError("two station visits in a row must be allowed")
    minutes = set()
    for station in scenario.stations.values():
        if not isinstance(station, ChargingStation):
            raise ValueError("all stations must be charging stations")  # noqa: TRY004
        if len(station.charge_model.pwl_charging_data) != 2:
            raise ValueError("charging must be linear")
        minutes.add(station.replenish_time(0.0, 1.0))
    if len(minutes) > 1:
        raise ValueError("all stations must charge at the same speed")
    speeds = _speeds(scenario)
    if max(speeds) - min(speeds) > 1.0e-6 * max(speeds):
        raise ValueError("travel speed must be constant")
    return {
        "Q": agent.battery_capacity,
        "C": agent.load_capacity,
        "r": agent.consumption_per_km,
        "g": (minutes.pop() if minutes else 0.0) / agent.battery_capacity,
        "v": speeds[0],
    }


def _approximate_parameters(scenario: ProblemScenario) -> dict[str, float]:
    """Return vehicle parameters that fit a scenario on average; see save_evrptw."""
    a_name, agent = next(iter(scenario.agents.items()))
    network = scenario.network
    names = [n.name for n in network.nodes]
    # straight-line distances, as readers of the file compute them
    length = {
        (a, b): math.dist(network.node(a).location, network.node(b).location)
        for a in names
        for b in names
    }
    pairs = [pair for pair, distance in length.items() if distance > 1.0]
    distance_km = sum(length[pair] for pair in pairs) / 1_000.0
    minutes = sum(network.time(a, b, a_name) for a, b in pairs)
    used = sum(
        agent.energy_per_trip(network.segments(a, b, a_name), 0.5 * agent.max_load)
        for a, b in pairs
    )
    # energy in kWh if known, or else as a percentage of the battery capacity
    full = agent.battery_capacity_kWh if isinstance(agent, FreightAgent) else 100.0
    charging = [
        s.replenish_time(agent.soc_min, 1.0) for s in scenario.stations.values()
    ]
    usable = full * (1.0 - agent.soc_min)
    return {
        "Q": usable,
        "C": agent.max_load,
        "r": used * full / distance_km,
        "g": (sum(charging) / len(charging) if charging else 0.0) / usable,
        "v": distance_km / minutes,
    }


def _speeds(scenario: ProblemScenario) -> list[float]:
    """Return the travel speed (km/min) between all pairs of locations."""
    network = scenario.network
    names = [n.name for n in network.nodes]
    return [
        network.dist(a, b) / 1_000.0 / network.time(a, b)
        for a in names
        for b in names
        if network.dist(a, b) > 1.0
    ]


def save_evrptw(
    scenario: ProblemScenario, path: str | Path, approximate: bool = False
) -> str:
    """
    Save a scenario as an E-VRPTW text file. Distances are in km and times in min.

    The format covers pure deliveries (VRPL) or pure pickups (VRPB) from one depot with
    identical vehicles. The number of agents and station copies, and all costs, are not
    part of the format and are lost. Unless the scenario was loaded from such a file,
    request_1 is saved as C1, station_1 as S1, and so on.

    Args:
        scenario: The scenario to save.
        path: File path.
        approximate: Optional. Generated scenarios have features that the format cannot
            express. By default, saving them raises an error. With True, they are
            replaced as follows, so the result is a similar, but different problem:
            the average speed and energy use (at half load) over all pairs of locations,
            linear charging, a full battery at the start, and hard time windows.

    Returns:
        str: The file path.

    Raises:
        ValueError: If the format cannot represent the scenario.
    """
    if scenario.spec.context not in (ProblemContext.VRPL, ProblemContext.VRPB):
        raise ValueError(f"{scenario.spec.context} mixes pickups and deliveries")
    if len(scenario.depots) != 1:
        raise ValueError("the format allows only one depot")
    if len({_agent_key(a) for a in scenario.agents.values()}) != 1:
        raise ValueError("all agents must be identical")
    parameters = (
        _approximate_parameters(scenario)
        if approximate
        else _exact_parameters(scenario)
    )
    source_names = scenario.generation_data.get("source_names", {})
    depot_name, depot = next(iter(scenario.depots.items()))
    a_name, agent = next(iter(scenario.agents.items()))
    horizon = depot.closing_time
    if horizon is None:
        latest = max(
            scenario.freight_request(r).tw_late
            + scenario.freight_request(r).service_time
            + scenario.network.time(
                scenario.network.single_node(r).name,
                scenario.network.single_node(depot_name).name,
                a_name,
            )
            for r in scenario.requests
        )
        horizon = float(math.ceil(max(latest, agent.max_shift_h * 60.0)))
    rows = [_row(source_names.get(depot_name, "D0"), "d", depot.location, due=horizon)]
    rows += [
        _row(
            source_names.get(name, f"S{NodeName.index(name)}"),
            "f",
            scenario.stations[name].location,
            due=horizon,
        )
        for name in sorted(scenario.stations, key=NodeName.index)
    ]
    for name in sorted(scenario.requests, key=NodeName.index):
        request = scenario.freight_request(name)
        rows.append(
            _row(
                source_names.get(name, f"C{NodeName.index(name)}"),
                "c",
                request.location,
                request.load_delivery or request.load_pickup,
                request.tw_early,
                request.tw_late,
                request.service_time,
            )
        )
    lines = [_HEADER, *rows, ""]
    lines += [
        f"{k} {text} /{float(parameters[k])!r}/" for k, text in _PARAMETERS.items()
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _agent_key(agent: BaseAgent) -> str:
    """Return a key that is equal for agents with the same properties."""
    data = agent.to_dict()
    # generated agents differ in their initial charge, which the format cannot express
    return repr({k: v for k, v in data.items() if k not in ("node_idx", "soc_beg")})


def _row(
    name: str,
    kind: str,
    location: tuple[float, float],
    demand: float = 0.0,
    ready: float = 0.0,
    due: float = 0.0,
    service: float = 0.0,
) -> str:
    """Format one line of the location table."""
    numbers = (location[0] / _M_PER_UNIT, location[1] / _M_PER_UNIT)
    values = [repr(float(v)) for v in (*numbers, demand, ready, due, service)]
    return " ".join([name.ljust(10), kind.ljust(10), *(v.ljust(10) for v in values)])
