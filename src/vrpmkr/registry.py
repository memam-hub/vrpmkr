"""
Registries mapping AGENT_TYPE/STATION_TYPE strings to concrete classes, used to
resolve which class to instantiate when deserializing an agent/station from a
dict. Two tiers:

  - A small built-in registry (this module), auto-populated with the classes
    this package ships (PassengerAgent, FreightAgent, ChargingStation,
    BatterySwapStation, RefuelStation) -- always available, used as the
    fallback when no more specific registry has an entry.
  - Instance-scoped registries on InstanceMaker (see generator.py), which
    users populate with their own custom classes via
    InstanceMaker.register_agent_class()/register_station_class(). These are
    checked first when resolving a class, so a user's own registration for a
    given type always takes priority over (or extends) the built-ins.

This module intentionally has no dependency on generator.py (only on core.py),
so the standalone (maker-less) deserialization path -- e.g.
ProblemInstance.from_json() with no InstanceMaker involved -- can resolve
built-in classes without importing generator.py at all (avoiding an import
cycle, since generator.py already imports from scenario.py).
"""

from __future__ import annotations

from .core import (
    BaseAgent,
    BaseStation,
    BatterySwapStation,
    ChargingStation,
    FreightAgent,
    LinearFreightAgent,
    PassengerAgent,
    RefuelStation,
)


class UnknownAgentTypeError(ValueError):
    """
    Raised when an agent_type string has no registered class to resolve it.
    If this is a custom agent class, register it first with
    InstanceMaker.register_agent_class(...).
    """


class UnknownStationTypeError(ValueError):
    """
    Raised when a station_type string has no registered class to resolve it.
    If this is a custom station class, register it first with
    InstanceMaker.register_station_class(...).
    """


BUILTIN_AGENT_REGISTRY: dict[str, type[BaseAgent]] = {
    PassengerAgent.AGENT_TYPE: PassengerAgent,
    FreightAgent.AGENT_TYPE: FreightAgent,
    LinearFreightAgent.AGENT_TYPE: LinearFreightAgent,
}

BUILTIN_STATION_REGISTRY: dict[str, type[BaseStation]] = {
    ChargingStation.STATION_TYPE: ChargingStation,
    BatterySwapStation.STATION_TYPE: BatterySwapStation,
    RefuelStation.STATION_TYPE: RefuelStation,
}


def resolve_agent_class(
    agent_type: str, extra_registry: dict[str, type[BaseAgent]] | None = None
) -> type[BaseAgent]:
    """
    Resolve an agent_type string to a concrete BaseAgent class: extra_registry
    (if given, e.g., an InstanceMaker's own registrations) is checked first,
    then the built-in registry.

    Raises:
        UnknownAgentTypeError: If agent_type is not found in either registry.
    """
    if extra_registry and agent_type in extra_registry:
        return extra_registry[agent_type]
    if agent_type in BUILTIN_AGENT_REGISTRY:
        return BUILTIN_AGENT_REGISTRY[agent_type]
    raise UnknownAgentTypeError(
        f"Unknown agent_type {agent_type!r}. If this is a custom agent class, "
        "register it with InstanceMaker.register_agent_class(...), or pass it as "
        "agent_registry."
    )


def resolve_station_class(
    station_type: str, extra_registry: dict[str, type[BaseStation]] | None = None
) -> type[BaseStation]:
    """
    Resolve a station_type string to a concrete BaseStation class:
    extra_registry (if given) is checked first, then the built-in registry.

    Raises:
        UnknownStationTypeError: If station_type is not found in either registry.
    """
    if extra_registry and station_type in extra_registry:
        return extra_registry[station_type]
    if station_type in BUILTIN_STATION_REGISTRY:
        return BUILTIN_STATION_REGISTRY[station_type]
    raise UnknownStationTypeError(
        f"Unknown station_type {station_type!r}. If this is a custom station "
        "class, register it with InstanceMaker.register_station_class(...), or pass "
        "it as station_registry."
    )


def agent_from_dict(
    data: dict, extra_registry: dict[str, type[BaseAgent]] | None = None
) -> BaseAgent:
    """
    Dispatch a dict (from some concrete BaseAgent's to_dict()) to that class's
    own from_dict, resolving the class via the dict's "agent_type" key.
    """
    agent_type = data.get("agent_type", PassengerAgent.AGENT_TYPE)
    target_cls = resolve_agent_class(agent_type, extra_registry)
    return target_cls.from_dict(data)


def station_from_dict(
    data: dict, extra_registry: dict[str, type[BaseStation]] | None = None
) -> BaseStation:
    """
    Dispatch a dict (from some concrete BaseStation's to_dict()) to that
    class's own from_dict, resolving the class via the dict's "station_type"
    key.
    """
    station_type = data.get("station_type", ChargingStation.STATION_TYPE)
    target_cls = resolve_station_class(station_type, extra_registry)
    return target_cls.from_dict(data)
