"""
Example 11: pluggable agents and stations.

Beyond the built-in PassengerAgent/FreightAgent and ChargingStation/
BatterySwapStation/RefuelStation, evrpgen lets you supply your own classes --
including non-electric vehicles -- as long as they implement BaseAgent's
(can_carry, max_load, energy_per_trip, to_dict, from_dict) or BaseStation's
(replenish_time, replenish_value, to_dict, from_dict) interface. Internal code
(the constructive heuristic, feasibility validation, plotting) only ever calls
these public methods, never a concrete class's internals.

This example defines a minimal diesel delivery van (a fuel-fraction "SoC"
instead of a battery, and a flat per-km fuel-consumption model -- no
LoadCapacityModel/EnergyConsumptionModel composition needed at all) and a
matching refuel station, demonstrates context-binding + registration (so the
custom classes survive a JSON save/reload), and agent<->station compatibility
via link_agent_stations.

Run: python examples/11_pluggable_agents.py
"""

from pathlib import Path

from evrpgen import (
    AgentKind,
    BaseAgent,
    BaseStation,
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output"
OUTDIR.mkdir(exist_ok=True)


class DieselVan(BaseAgent):
    """
    A non-electric delivery van: "SoC" here represents fuel-tank fraction,
    and energy_per_trip is a flat per-km consumption rate -- no battery
    physics at all, just enough to satisfy BaseAgent's contract.
    """

    KIND = AgentKind.FREIGHT
    AGENT_TYPE = "diesel_van_v1"
    LOAD_UNIT_LABEL = "kg"

    def __init__(
        self,
        *,
        max_load_kg: float = 800.0,
        l_per_100km: float = 9.0,
        tank_liters: float = 60.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_load_kg = max_load_kg
        self.l_per_100km = l_per_100km
        self.tank_liters = tank_liters

    def can_carry(self, load: float) -> bool:
        return 0.0 <= load <= self.max_load_kg

    @property
    def max_load(self) -> float:
        return self.max_load_kg

    def energy_per_trip(
        self, segments: list[tuple[float, float]], load: float
    ) -> float:
        # segments: list of (speed_m_s, time_min); load doesn't affect a
        # simple diesel-van fuel model the way it affects EV battery drag.
        dist_km = sum(speed * time_min * 60.0 for speed, time_min in segments) / 1000.0
        liters_used = dist_km * self.l_per_100km / 100.0
        return liters_used / self.tank_liters  # fraction of tank consumed

    def to_dict(self) -> dict:
        return {
            **self._base_to_dict(),
            "max_load_kg": self.max_load_kg,
            "l_per_100km": self.l_per_100km,
            "tank_liters": self.tank_liters,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DieselVan":
        data_copy = {k: v for k, v in data.items() if k not in ("agent_type", "kind")}
        return cls(**data_copy)


class FuelStation(BaseStation):
    """
    A simple gas-station replenishment model: fast, roughly proportional
    fill time, no charging curve.
    """

    STATION_TYPE = "fuel_station_v1"
    DEFAULT_KIND = "diesel"

    def __init__(self, *, fill_duration_min: float = 6.0, **kwargs):
        super().__init__(**kwargs)
        self.fill_duration_min = fill_duration_min

    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        return max(0.0, resource_end - resource_start) * self.fill_duration_min

    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        return min(1.0, resource_start + dwell_time / self.fill_duration_min)

    def to_dict(self) -> dict:
        return {**self._base_to_dict(), "fill_duration_min": self.fill_duration_min}

    @classmethod
    def from_dict(cls, data: dict) -> "FuelStation":
        data_copy = {k: v for k, v in data.items() if k not in ("station_type",)}
        return cls(**data_copy)


def main() -> None:
    # Binding a context is what unlocks registration -- generate_one/
    # generate_suite no longer need context= for this maker.
    maker = InstanceMaker(seed=7, context=ProblemContext.VRPB)
    maker.register_agent_class(DieselVan.AGENT_TYPE, DieselVan)
    maker.register_station_class(FuelStation.STATION_TYPE, FuelStation)

    van = DieselVan(location=(0.0, 0.0), node_idx=0, max_load_kg=900.0)
    # Restrict this van to diesel stations only (compatible_station_kinds
    # defaults to None = every kind; an explicit list restricts it).
    maker.link_agent_stations(van, ["diesel"])

    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        agent_pool=[(van, "depot_1")],
        station_pool=[FuelStation(location=(0.0, 0.0), node_idx=0)],
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    for a_name, agent in instance.scenario.agents.items():
        print(
            f"  {a_name}: {type(agent).__name__}, capacity={agent.max_load:.0f} kg, "
            f"compatible_station_kinds={agent.compatible_station_kinds}"
        )
    for s_name, station in instance.scenario.stations.items():
        print(f"  {s_name}: {type(station).__name__} (kind={station.kind})")

    # Custom classes survive JSON save/reload as long as they are registered.
    path = OUTDIR / "11_diesel_instance.json"
    instance.to_json(str(path))
    reloaded = maker.load_from_json(str(path))
    reloaded.solution.validate_solution_feasibility()
    print(f"\nSaved and reloaded from {path} -- custom classes round-tripped OK.")


if __name__ == "__main__":
    main()
