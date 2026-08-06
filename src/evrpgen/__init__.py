"""
evrpgen: a generator for electro-mobility VRP/DARP benchmark instances.

evrpgen produces reproducible, capacity- and energy-feasible benchmark instances
(and constructive-heuristic reference solutions) for a family of electric-vehicle
routing problems -- Dial-a-Ride (DARP), general pickup-and-delivery (VRPPD), pure
backhaul (VRPB), pure linehaul/delivery (VRPL), and mixed delivery-pickup (VRPMDP)
-- with multi-depot dispatch, mixed/custom electric-vehicle fleets, configurable
driving cycles, and physics-based battery energy consumption.

Quickstart:

    from evrpgen import InstanceMaker, ProblemContext, ScenarioSize, ScenarioType, \\
        ScenarioArrival, ScenarioTiming, ScenarioStress

    maker = InstanceMaker(seed=42)
    instance = maker.generate_one(
        ScenarioSize.S, ScenarioType.RANDOM, ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE, ScenarioStress.NORMAL, context=ProblemContext.DARP,
    )
    instance.solution.validate_solution_feasibility()
    instance.scenario.plot_network()

See the examples/ directory (in the project repository) for a runnable script per
problem context and per major package feature, and README.md for an overview.
"""

__version__ = "0.1.0"

# --- core: requests, agents, energy/load models, charging stations, depots -------
from .core import (
    AgentKind,
    AnyAgent,
    AnyRequest,
    AnyStation,
    BaseAgent,
    BaseRequest,
    BaseStation,
    BatterySwapStation,
    ChargingStation,
    DepotNode,
    EnergyChargingModel,
    EnergyConsumptionModel,
    FreightAgent,
    FreightRequest,
    LoadCapacityModel,
    PassengerAgent,
    PassengerRequest,
    PowerUnit,
    RefuelStation,
    RequestKind,
    SpeedUnit,
    TimeUnit,
    Validator,
)

# --- generator: the InstanceMaker entry point --------------------------------------
from .generator import InstanceGenerationError, InstanceMaker

# --- instance: scenario/solution data model, contexts, feasibility errors ---------
from .instance import (
    PROBLEM_CONTEXT_CONFIG,
    BaseJourney,
    BaseSolutionNode,
    FinalSolutionNode,
    FreightJourney,
    InitialSolutionNode,
    InstanceCompatibilityError,
    JourneyFeasibilityError,
    ObjectiveComponents,
    ObjectiveCostParameters,
    PassengerJourney,
    ProblemContext,
    ProblemContextConfig,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    RequestSolutionNode,
    ScenarioArrival,
    ScenarioFeasibilityError,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionFeasibilityError,
    SolutionGenerationError,
    SolutionInfo,
    SolutionStatus,
    StationSolutionNode,
)

# --- network: nodes, driving cycles, distance/time matrices -----------------------
from .network import DrivingCycle, Network, NetworkNode, NodeName, NodeType

__all__ = [  # noqa: RUF022 -- grouped by module (with comments) on purpose
    "__version__",
    # core
    "AgentKind",
    "AnyAgent",
    "AnyRequest",
    "AnyStation",
    "BaseAgent",
    "BaseRequest",
    "BaseStation",
    "BatterySwapStation",
    "ChargingStation",
    "DepotNode",
    "EnergyChargingModel",
    "EnergyConsumptionModel",
    "FreightAgent",
    "FreightRequest",
    "LoadCapacityModel",
    "PassengerAgent",
    "PassengerRequest",
    "PowerUnit",
    "RefuelStation",
    "RequestKind",
    "SpeedUnit",
    "TimeUnit",
    "Validator",
    # network
    "DrivingCycle",
    "Network",
    "NetworkNode",
    "NodeName",
    "NodeType",
    # instance
    "BaseJourney",
    "BaseSolutionNode",
    "FinalSolutionNode",
    "FreightJourney",
    "InitialSolutionNode",
    "InstanceCompatibilityError",
    "JourneyFeasibilityError",
    "ObjectiveComponents",
    "ObjectiveCostParameters",
    "PROBLEM_CONTEXT_CONFIG",
    "PassengerJourney",
    "ProblemContext",
    "ProblemContextConfig",
    "ProblemInstance",
    "ProblemScenario",
    "ProblemSolution",
    "RequestSolutionNode",
    "ScenarioArrival",
    "ScenarioFeasibilityError",
    "ScenarioSize",
    "ScenarioSpec",
    "ScenarioStress",
    "ScenarioTiming",
    "ScenarioType",
    "SolutionFeasibilityError",
    "SolutionGenerationError",
    "SolutionInfo",
    "SolutionStatus",
    "StationSolutionNode",
    # generator
    "InstanceGenerationError",
    "InstanceMaker",
]
