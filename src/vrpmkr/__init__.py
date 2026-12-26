"""
vrpmkr: a generator of benchmark instances for vehicle routing (VRP) and dial-a-ride
(DARP) problems with electric or other vehicles.

Every instance is reproducible and comes with a feasible reference solution. See
README.md for an overview, GUIDE.md for all features, and examples/ for one script per
feature.

Example:

    from vrpmkr import InstanceMaker, ProblemContext, ScenarioSize, ScenarioType, \\
        ScenarioArrival, ScenarioTiming

    maker = InstanceMaker(seed=42)
    instance = maker.generate_one(
        ScenarioSize.S, ScenarioType.RANDOM, ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE, context=ProblemContext.DARP,
    )
    instance.solution.validate_solution_feasibility()
    instance.scenario.plot_network()
"""

__version__ = "0.3.0"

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
    LinearFreightAgent,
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

# --- driving_cycles: how fast agents drive ------------------------------------------
from .driving_cycles import DrivingCycle, DrivingProfile, TrafficLevel

# --- evrptw: exchange with E-VRPTW benchmark files ---------------------------------
from .evrptw import load_evrptw, save_evrptw

# --- generator: the InstanceMaker entry point --------------------------------------
from .generator import InstanceGenerationError, InstanceMaker

# --- instance: a scenario with its solution ----------------------------------
from .instance import (
    InstanceCompatibilityError,
    ProblemInstance,
)

# --- journey: the visited nodes of each agent --------------------------------
from .journey import (
    BaseJourney,
    BaseSolutionNode,
    FinalSolutionNode,
    FreightJourney,
    InitialSolutionNode,
    JourneyFeasibilityError,
    PassengerJourney,
    RequestSolutionNode,
    StationSolutionNode,
)

# --- network: nodes, distance/time matrices -----------------------------------------
from .network import Network, NetworkNode, NodeName, NodeType

# --- recipe: recreating a generated instance ---------------------------------
from .recipe import InstanceRecipe, RecipeError, SuiteRecipe

# --- scenario: the problem to solve ------------------------------------------
from .scenario import (
    ObjectiveComponents,
    ObjectiveCostParameters,
    ProblemScenario,
    ScenarioFeasibilityError,
    ScenarioLimits,
)

# --- solution: journeys plus solver information ------------------------------
from .solution import (
    ProblemSolution,
    SolutionGenerationError,
    SolutionInfo,
    SolutionStatus,
)

# --- solvers: solution algorithms -----------------------------------------------
from .solvers import ConstructiveHeuristic, SolutionAlgorithm

# --- spec: scenario vocabulary, contexts, and specification ------------------
from .spec import (
    PROBLEM_CONTEXT_CONFIG,
    ClusteredEnds,
    ProblemContext,
    ProblemContextConfig,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioTiming,
    ScenarioType,
)

# --- streets: road networks and the fastest routes on them --------------------
from .streets import (
    Block,
    LandUse,
    RoadClass,
    RouteTable,
    Street,
    StreetMap,
    StreetPosition,
    StreetRoute,
)

# --- towns: generated street maps -----------------------------------------------
from .towns import TownGenerationError, TownStyle

# --- validation: feasibility checks for any solution -------------------------
from .validation import (
    SolutionFeasibilityError,
    validate_solution,
)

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
    "LinearFreightAgent",
    "LoadCapacityModel",
    "PassengerAgent",
    "PassengerRequest",
    "PowerUnit",
    "RefuelStation",
    "RequestKind",
    "SpeedUnit",
    "TimeUnit",
    "Validator",
    # driving_cycles
    "DrivingCycle",
    "DrivingProfile",
    "TrafficLevel",
    # network
    "Network",
    "NetworkNode",
    "NodeName",
    "NodeType",
    # streets
    "Block",
    "LandUse",
    "RoadClass",
    "RouteTable",
    "Street",
    "StreetMap",
    "StreetPosition",
    "StreetRoute",
    # towns
    "TownGenerationError",
    "TownStyle",
    # spec
    "PROBLEM_CONTEXT_CONFIG",
    "ProblemContext",
    "ProblemContextConfig",
    "ClusteredEnds",
    "ScenarioArrival",
    "ScenarioSize",
    "ScenarioSpec",
    "ScenarioTiming",
    "ScenarioType",
    # scenario
    "ObjectiveComponents",
    "ObjectiveCostParameters",
    "ProblemScenario",
    "ScenarioFeasibilityError",
    "ScenarioLimits",
    # journey
    "BaseJourney",
    "BaseSolutionNode",
    "FinalSolutionNode",
    "FreightJourney",
    "InitialSolutionNode",
    "JourneyFeasibilityError",
    "PassengerJourney",
    "RequestSolutionNode",
    "StationSolutionNode",
    # solution
    "ProblemSolution",
    "SolutionGenerationError",
    "SolutionInfo",
    "SolutionStatus",
    # validation
    "SolutionFeasibilityError",
    "validate_solution",
    # instance
    "InstanceCompatibilityError",
    "ProblemInstance",
    # solvers
    "ConstructiveHeuristic",
    "SolutionAlgorithm",
    # evrptw
    "load_evrptw",
    "save_evrptw",
    # recipe
    "InstanceRecipe",
    "SuiteRecipe",
    "RecipeError",
    # generator
    "InstanceGenerationError",
    "InstanceMaker",
]
