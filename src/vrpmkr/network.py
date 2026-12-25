"""
Road-network utilities for VRP/DARP scenario generation.
Provides deterministic node naming, a light Network container, and
Euclidean distance/travel-time helpers used by InstanceMaker (see generator.py).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .core import (
    AnyRequest,
    BaseAgent,
    BaseStation,
    DepotNode,
    FreightRequest,
    Validator,
)
from .streets import Point, StreetMap


@dataclass
class DrivingCycle:
    """
    Class to represent the driving cycle (speed profile) when traversing a road segment.

    Attributes:
        anchors: shares of travel speeds (m/s) based on trip distance (m). Check CADC
            (Common Artemis Driving Cycles) and cadc_urban_profile() for more info.
    """

    anchors: list[tuple[float, list[tuple[float, float]]]] = field(
        default_factory=lambda: DrivingCycle.cadc_urban_profile()
    )

    def __post_init__(self) -> None:
        Validator.is_non_empty_list("anchors", self.anchors)
        distances = [a[0] for a in self.anchors]
        Validator.is_numeric_list("anchor distances", distances)
        Validator.is_non_negative_list("anchor distances", distances)
        Validator.is_increasing("anchor distances", distances)

        cycles = [a[1] for a in self.anchors]
        for i, cycle in enumerate(cycles):
            Validator.is_non_empty_list(f"anchor cycle {i}", cycle)
            speeds = [v for v, _ in cycle]
            shares = [share for _, share in cycle]
            Validator.is_numeric_list(f"anchor speeds {i}", speeds)
            Validator.is_numeric_list(f"anchor shares {i}", shares)
            Validator.is_non_negative_list(f"anchor speeds {i}", speeds)
            for j, share in enumerate(shares):
                Validator.is_between(f"anchor share {i}:{j}", share, 0.0, 1.0)
            Validator.sums_to(f"anchor shares {i}", shares, 1.0)
        Validator.is_same_set_list(
            "anchor speed sets", [[v for v, _ in cycle] for cycle in cycles]
        )

    @staticmethod
    def cadc_urban_profile() -> list[tuple[float, list[tuple[float, float]]]]:
        """
        Return distance-share anchors for travel speed (m/s) based on trip distance (m).
        Values are tuned for passenger-transport vehicles using the Common Artemis
        Driving Cycles (CADC) in typical urban driving scenarios.
        [<=0km]:    12kmh*1.00, 30kmh*0.00, 50kmh*0.00, 60kmh*0.00
        [1km]:      12kmh*0.75, 30kmh*0.25, 50kmh*0.00, 60kmh*0.00
        [5km]:      12kmh*0.35, 30kmh*0.55, 50kmh*0.10, 60kmh*0.00
        [8km]:      12kmh*0.20, 30kmh*0.45, 50kmh*0.30, 60kmh*0.05
        [>=15km]:   12kmh*0.15, 30kmh*0.35, 50kmh*0.40, 60kmh*0.10

        Returns:
            Anchors of distance thresholds and speed shares.
        """
        # distance_m, [(speed_m_s, distance_share), ...]
        return [
            (0.0, [(3.33, 1.00), (8.33, 0.00), (13.89, 0.00), (16.67, 0.00)]),
            (1_000.0, [(3.33, 0.75), (8.33, 0.25), (13.89, 0.00), (16.67, 0.00)]),
            (5_000.0, [(3.33, 0.35), (8.33, 0.55), (13.89, 0.10), (16.67, 0.00)]),
            (8_000.0, [(3.33, 0.20), (8.33, 0.45), (13.89, 0.30), (16.67, 0.05)]),
            (15_000.0, [(3.33, 0.15), (8.33, 0.35), (13.89, 0.40), (16.67, 0.10)]),
        ]

    @staticmethod
    def cadc_freight_profile() -> list[tuple[float, list[tuple[float, float]]]]:
        """
        Return distance-share anchors for travel speed (m/s) based on trip distance (m).
        Values are tuned for freight-transport vehicles using the Common Artemis
        Driving Cycles (CADC) in typical typical urban driving scenarios.
        [<=0km]:    12kmh*1.00, 30kmh*0.00, 50kmh*0.00, 60kmh*0.00
        [1km]:      12kmh*0.80, 30kmh*0.20, 50kmh*0.00, 60kmh*0.00
        [5km]:      12kmh*0.45, 30kmh*0.45, 50kmh*0.10, 60kmh*0.00
        [8km]:      12kmh*0.30, 30kmh*0.45, 50kmh*0.20, 60kmh*0.05
        [>=15km]:   12kmh*0.20, 30kmh*0.40, 50kmh*0.32, 60kmh*0.08

        Returns:
            Anchors of distance thresholds and speed shares.
        """
        # distance_m, [(speed_m_s, distance_share), ...]
        return [
            (0.0, [(3.33, 1.00), (8.33, 0.00), (13.89, 0.00), (16.67, 0.00)]),
            (1_000.0, [(3.33, 0.80), (8.33, 0.20), (13.89, 0.00), (16.67, 0.00)]),
            (5_000.0, [(3.33, 0.45), (8.33, 0.45), (13.89, 0.10), (16.67, 0.00)]),
            (8_000.0, [(3.33, 0.30), (8.33, 0.45), (13.89, 0.20), (16.67, 0.05)]),
            (15_000.0, [(3.33, 0.20), (8.33, 0.40), (13.89, 0.32), (16.67, 0.08)]),
        ]

    @staticmethod
    def constant_profile(
        speed_m_s: float = 10.0,
    ) -> list[tuple[float, list[tuple[float, float]]]]:
        """
        Return a single-anchor profile using one constant speed for the entire
        segment, regardless of trip distance.

        Args:
            speed_m_s: Constant travel speed (m/s), applied to all distances.

        Returns:
            Anchors of distance thresholds and speed shares (a single anchor at
            distance 0.0, with the given speed at share 1.0).
        """
        Validator.is_positive("speed_m_s", speed_m_s)
        return [(0.0, [(speed_m_s, 1.0)])]

    @classmethod
    def cadc_urban(cls) -> DrivingCycle:
        """Construct a passenger-car urban driving-cycle (CADC-based)."""
        return cls(anchors=cls.cadc_urban_profile())

    @classmethod
    def cadc_freight(cls) -> DrivingCycle:
        """Construct a freight/truck driving-cycle (CADC-based)."""
        return cls(anchors=cls.cadc_freight_profile())

    @classmethod
    def constant(cls, speed_m_s: float = 10.0) -> DrivingCycle:
        """Construct a single constant-speed profile (e.g., 10 m/s for all distances)."""
        return cls(anchors=cls.constant_profile(speed_m_s))

    def segments_from_dist(self, distance_m: float) -> list[tuple[float, float]]:
        """
        Piecewise constant speeds/times for a distance, returns [(speed_m_s, time_min)].
        Segment shares are linearly interpolated between the prescribed bands.

        Args:
            distance_m (float): Travel distance in meters.

        Returns:
            list[tuple[float, float]]: List of (speed_m_s, time_min) segments for the
                requested distance.
        """

        if distance_m <= 1.0e-9:
            return [(0.0, 0.0)]
        if distance_m >= self.anchors[-1][0]:
            profile = self.anchors[-1][1].copy()
        else:
            # interpolate speed profile: find index i with distance_m <= anchor[0]
            idx = next(i for i, v in enumerate(self.anchors) if distance_m <= v[0]) - 1
            profile = self.anchors[idx][1].copy()
            d0, vs0 = self.anchors[idx]
            d1, vs1 = self.anchors[idx + 1]
            ratio = (distance_m - d0) / (d1 - d0)
            profile = [
                (vs0[i][0], (1.0 - ratio) * vs0[i][1] + ratio * vs1[i][1])
                for i in range(len(vs0))
            ]
        segments: list[tuple[float, float]] = []
        for speed_m_s, share in profile:
            if share <= 1.0e-9:
                continue
            speed_m_m = speed_m_s * 60  # speed in meters per minute
            time_min = share * distance_m / speed_m_m
            segments.append((speed_m_s, time_min))
        return segments

    def time_from_dist(self, distance_m: float) -> float:
        """
        Calculate total travel time in minutes for a distance based on its speed shares.

        Args:
            distance_m (float): Travel distance in meters.

        Returns:
            float: Total travel time in minutes.
        """
        return sum(t for _, t in self.segments_from_dist(distance_m))

    def signature(self) -> tuple:
        """
        Return a fully-hashable representation of this cycle's anchors, for
        value-based deduplication (e.g., Network groups agents sharing an
        identical cycle so segments are computed/stored once per distinct
        cycle *value*, not once per agent -- most fleets have only a
        handful of distinct cycles in practice, even at large fleet sizes).
        Two DrivingCycle instances with equal anchors have equal signatures,
        regardless of object identity.
        """
        return tuple((d, tuple(cyc)) for d, cyc in self.anchors)

    @classmethod
    def from_dict(cls, data: dict) -> DrivingCycle:
        """
        Construct a DrivingCycle from a serialized dict/list representation.
        Expects anchors as list of [distance, {speed_str: share, ...}, ...].
        """
        anchors = data.get("anchors")
        if anchors is None:
            return cls()
        anchors = [
            (float(a[0]), [(float(v), float(s)) for v, s in a[1]]) for a in anchors
        ]
        return cls(anchors=anchors)

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the speed profile.
        """
        return asdict(self)


class NodeType(StrEnum):
    """
    Road network node type enumeration. Values double as the name prefix used
    in node names (e.g., "p_2" is a pickup node), see NodeName.
    """

    initial = "a"  # initial node
    pickup = "p"  # location pickup node
    delivery = "d"  # location delivery node
    station = "f"  # charging station node
    final = "h"  # final depot/hub node
    freight = "s"  # single-node freight stop (delivery-then-pickup)


class NodeName:
    """
    Node name handler class. Node names are in the format <type>_<index>,e.g., h_1, p_2.
    For charging stations and duplicates: f_<duplicate_index>_<index>, e.g., f_1_2.
    """

    @staticmethod
    def make_initial_name(idx: int) -> str:
        """
        Create the agent initial node name from the index using the format "a_<idx>"

        Args:
            idx (int): Index of the agent.

        Returns:
            str: Formatted agent initial node name.
        """
        return f"a_{idx}"

    @staticmethod
    def make_pickup_name(idx: int) -> str:
        """
        Create a pickup node name from the request index using the format "p_<idx>"

        Args:
            idx (int): Index of the request.

        Returns:
            str: Formatted pickup node name.
        """
        return f"p_{idx}"

    @staticmethod
    def make_delivery_name(idx: int) -> str:
        """
        Create a delivery node name from the request index using the format "d_<idx>"

        Args:
            idx (int): Index of the request.

        Returns:
            str: Formatted delivery node name.
        """
        return f"d_{idx}"

    @staticmethod
    def make_freight_name(idx: int) -> str:
        """
        Create a freight-stop node name from the request index using the format
        "s_<idx>" (single node, delivery-then-pickup).

        Args:
            idx (int): Index of the request.

        Returns:
            str: Formatted freight-stop node name.
        """
        return f"s_{idx}"

    @staticmethod
    def make_request_names(index: int) -> tuple[str, str]:
        """
        Create two node names (pickup and delivery) from the request index.

        Args:
            idx (int): Index of the request.

        Returns:
            tuple[str, str]: Pickup and delivery node names.
        """
        return (
            NodeName.make_pickup_name(index),
            NodeName.make_delivery_name(index),
        )

    @staticmethod
    def make_station_dpl_name(d_idx: int, idx: int) -> str:
        """
        Create a node name from the charging station index and duplicate index using
        the format "f_<d_idx>_<idx>". Visits to the same physical CS are:
        f_1_1 (original), f_2_1, f_3_1, ...

        Args:
            d_idx (int): Index of the duplicate charging station.
            idx (int): Index of the original charging station.

        Returns:
            str: Formatted station name.
        """
        return f"f_{d_idx}_{idx}"

    @staticmethod
    def make_final_name(idx: int) -> str:
        """
        Create a node name from the final hub index using the format "h_<idx>"

        Args:
            idx (int): Index of the final hub.

        Returns:
            str: Formatted hub node name.
        """
        return f"h_{idx}"

    @staticmethod
    def type(node_name: str) -> str:
        """
        Read the node type from the node name.

        Args:
            node_name (str): Node name.

        Returns:
            str: Node type extracted from the name.
        """
        return node_name.split("_")[0]

    @staticmethod
    def index(node_name: str) -> int:
        """
        Read the node index from the node name.

        Args:
            node_name (str): Node name.

        Returns:
            int: Parsed index component from the name.
        """
        return int(node_name.split("_")[-1])

    @staticmethod
    def station_dpl_index(node_name: str) -> int:
        """
        Read the station duplicate index from the node name.

        Args:
            node_name (str): Node name.

        Returns:
            int: Duplicate index of the charging station node.
        """
        return int(node_name.split("_")[1])


@dataclass
class NetworkNode:
    """
    Wrapper for Network Node data.

    Attributes:
        name: Unique node name. Check NodeName class for formatting.
        location: (x,y) tuple. node location coordinates in meters.
        index: Index to identify the node in the times/distances/speeds matrices
            (starts at 0, 1, 2, ...).
        type: Node type, one of the NodeType enum values.
        creator: Unique name of the object that created this node
            (e.g., agent, request, station, depot).
    """

    name: str
    location: tuple[float, float]
    index: int
    type: NodeType
    creator: str

    def __post_init__(self) -> None:
        self.type = NodeType(self.type)

    @classmethod
    def from_dict(cls, data: dict) -> NetworkNode:
        """
        Create a NetworkNode from a Dict (e.g., loaded from json).
        Expected keys match the dataclass field names.
        """
        x, y = data["location"]  # a list if loaded from json
        return cls(**{**data, "location": (x, y)})

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the node.
        """
        return asdict(self)


# Nodes on a street map may be this far (m) from the nearest street.
_MAX_ACCESS_M = 1.0


@dataclass(frozen=True)
class _Trips:
    """
    Trips of all agents that drive alike, between all pairs of nodes.

    Attributes:
        distances_m: Distances (m) by node index.
        times_min: Travel times (min) by node index.
        segments: Lists of (speed_m_s, time_min) by node names.
    """

    distances_m: np.ndarray
    times_min: np.ndarray
    segments: dict[tuple[str, str], list[tuple[float, float]]]


class Network:
    """
    Class to encapsulate the road network.

    Agents that drive alike share their trips: those with the same driving cycle or, on a
    street map, with the same top speed. Lookups without an agent name return nominal
    trips: those with the nominal driving cycle or, on a street map, of a vehicle that
    can drive at all speed limits.
    """

    def __init__(
        self,
        nodes: list[NetworkNode],
        distances_m: None | np.ndarray = None,
        times_min: None | np.ndarray = None,
        driving_cycle: None | DrivingCycle = None,
        agents: dict[str, BaseAgent] | None = None,
        streets: StreetMap | None = None,
    ) -> None:
        """
        Initialize network from a given list of nodes and, optionally, from distances
        and times or a driving cycle.

        Args:
            nodes: List of network nodes. Each node.index corresponds to its position in
                the given distances_m and times_min (if given).
            distances_m (optional): Travel distances (m) between the network nodes.
                Defaults to Euclidean distance if not given.
            times_min (optional): Travel times (min) between the network nodes. If not
                given, the matrix values are computed from driving_cycle.
            driving_cycle (optional): Nominal driving cycle for determining the travel
                speeds and corresponding times. Defaults to the urban cycle if not
                given. This is the network-wide default; an agent whose own
                BaseAgent.driving_cycle differs from it (see agents) gets its own
                precomputed segments/times instead, without affecting anyone else.
            agents (optional): Scenario agents, used only to precompute the trips of
                those that do not drive like the nominal ones: with another driving
                cycle or, on a street map, with a top speed below a speed limit.
            streets (optional): Street map. Trips then follow the fastest routes on it,
                at the speed limits or the top speed of the agent. Driving cycles have
                no effect.

        Raises:
            ValueError: If node indices or data matrices are invalid, if streets are
                combined with distances, times, or a driving cycle, or if a node is not
                on a street that allows stops.
        """

        def _check_node_indices(nodes: list[NetworkNode]) -> np.ndarray:
            """
            Node indices must strictly be in the format [0, 1, 2, ..., nr_nodes -1].

            Args:
                nodes: Iterable of NetworkNode instances.
            Returns:
                np.ndarray: Array of node indices.
            Raises:
                ValueError: If the indices are not sequential.
            """
            indices = np.unique(np.array([n.index for n in nodes], dtype=int))
            if not np.array_equal(indices, np.arange(indices.size)):
                raise ValueError("bad indices for the network nodes")
            return indices

        def _check_matrix_size(data_matrix: np.ndarray, nr_nodes: int) -> np.ndarray:
            """
            Ensure input data matrices are correctly shaped.

            Args:
                data_matrix: Matrix to validate.
                nr_nodes (int): Expected number of rows and columns.
            Returns:
                np.ndarray: Data matrix as numpy array.
            Raises:
                ValueError: If the matrix is not square or has incorrect dimensions.
            """
            data = np.asarray(data_matrix)
            if data.ndim != 2 or data.shape[0] != data.shape[1]:
                raise ValueError("matrix must be a square 2D matrix")
            if data.shape[0] != nr_nodes:
                raise ValueError("number of matrix elements != number of network nodes")
            return data

        # copy and sort the input network nodes per index
        self.nodes = sorted(nodes, key=lambda n: n.index)
        self.node_by_name = {n.name: n for n in self.nodes}
        self.node_by_creator: dict[str, NetworkNode | list[NetworkNode]] = {}
        for n in self.nodes:
            if n.type in (
                NodeType.initial,
                NodeType.station,
                NodeType.final,
                NodeType.freight,
            ):
                self.node_by_creator[n.creator] = n
            elif n.type in (NodeType.pickup, NodeType.delivery):
                pair = self.node_by_creator.setdefault(n.creator, [])
                if not isinstance(pair, list):
                    raise ValueError(f"{n.creator} mixes single and paired nodes")
                pair.append(n)
            else:
                raise ValueError(f"Undefined node type {n.type}")
        self._index_by_name = {n.name: n.index for n in self.nodes}
        indices = _check_node_indices(self.nodes)
        self.streets = streets
        if streets is not None:
            if not (
                distances_m is None and times_min is None and driving_cycle is None
            ):
                raise ValueError(
                    "a street map sets the distances and travel times: it cannot be "
                    "combined with distances_m, times_min, or driving_cycle"
                )
            for n in self.nodes:
                gap = math.dist(n.location, streets.snap(n.location))
                if gap > _MAX_ACCESS_M:
                    raise ValueError(
                        f"{n.name} is {gap:.0f} m away from the nearest street that "
                        "allows stops, see StreetMap.snap"
                    )
            self.use_euclidean_dist = False
        elif distances_m is not None:
            # use given distances
            self.use_euclidean_dist = False
            self.distances_m = _check_matrix_size(distances_m, indices.size)
        else:
            # compute distance matrix using Euclidean distance
            self.use_euclidean_dist = True
            self.distances_m = np.zeros((indices.size, indices.size), dtype=float)
            for idx in range(len(self.nodes)):
                for jdx in range(idx, len(self.nodes)):
                    n1 = self.nodes[idx]
                    n2 = self.nodes[jdx]
                    if (idx != jdx) and (n1.index != n2.index):
                        dist = math.dist(n1.location, n2.location)  # Euclidean distance
                        self.distances_m[n1.index, n2.index] = dist
                        self.distances_m[n2.index, n1.index] = dist
        if streets is not None:
            self.use_driving_cycle = False
            nominal = self._street_trips(None)
        elif times_min is not None:
            # use given times, get speed as dist/time (constant velocity over segment)
            self.use_driving_cycle = False
            nominal = self._given_trips(_check_matrix_size(times_min, indices.size))
        else:
            self.use_driving_cycle = True
            self.driving_cycle = (
                DrivingCycle() if driving_cycle is None else driving_cycle
            )
            nominal = self._cycle_trips(self.driving_cycle)
        self.distances_m = nominal.distances_m
        self.times_min = nominal.times_min

        # agents that do not drive like the nominal ones; those that drive alike share
        # their trips, as most fleets have only a few different kinds of agents
        self._nominal_trips = nominal
        self._agent_trips: dict[str, _Trips] = {}
        self._top_speeds: dict[str, float] = {}  # on a street map, if it matters
        shared: dict[Any, _Trips] = {}
        for a_name, agent in (agents or {}).items():
            if streets is not None:
                top_speed = streets.top_speed(agent.max_speed_km_h)
                if top_speed is None:
                    continue
                if top_speed not in shared:
                    shared[top_speed] = self._street_trips(top_speed)
                self._agent_trips[a_name] = shared[top_speed]
                self._top_speeds[a_name] = top_speed
            elif self.use_driving_cycle and agent.driving_cycle is not None:
                key = agent.driving_cycle.signature()
                if key == self.driving_cycle.signature():
                    continue
                if key not in shared:
                    shared[key] = self._cycle_trips(agent.driving_cycle)
                self._agent_trips[a_name] = shared[key]

        # plotting helpers
        self._locations = np.array([n.location for n in self.nodes], dtype=float)
        self._edge_pad = 500
        self._x_min = float(self._locations[:, 0].min())
        self._x_max = float(self._locations[:, 0].max())
        self._y_min = float(self._locations[:, 1].min())
        self._y_max = float(self._locations[:, 1].max())
        if streets is not None:
            xy = np.array(streets.crossings, dtype=float)
            self._x_min, self._y_min = map(float, xy.min(0))
            self._x_max, self._y_max = map(float, xy.max(0))

    def _given_trips(self, times_min: np.ndarray) -> _Trips:
        """Trips with given times: at a constant speed between two nodes."""
        segments = {}
        for n1 in self.nodes:
            for n2 in self.nodes:
                time_min = times_min[n1.index, n2.index]
                if n1.index == n2.index or time_min <= 1.0e-9:
                    segments[(n1.name, n2.name)] = [(0.0, 0.0)]
                else:
                    speed_m_s = self.distances_m[n1.index, n2.index] / (60 * time_min)
                    segments[(n1.name, n2.name)] = [(speed_m_s, time_min)]
        return _Trips(self.distances_m, times_min, segments)

    def _cycle_trips(self, cycle: DrivingCycle) -> _Trips:
        """Trips with a driving cycle over the distances of the network."""
        times_min = np.zeros_like(self.distances_m, dtype=float)
        segments = {}
        for n1 in self.nodes:
            for n2 in self.nodes:
                trip = cycle.segments_from_dist(self.distances_m[n1.index, n2.index])
                times_min[n1.index, n2.index] = sum(t for _, t in trip)
                segments[(n1.name, n2.name)] = trip
        return _Trips(self.distances_m, times_min, segments)

    def _street_trips(self, top_speed: float | None) -> _Trips:
        """Trips on the fastest routes of a vehicle with a given top speed (km/h)."""
        assert self.streets is not None
        distances_m = np.zeros((self.nodes[-1].index + 1,) * 2, dtype=float)
        times_min = np.zeros_like(distances_m)
        segments = {}
        # many nodes share a location: agents of the same depot, and station copies
        locations = list(dict.fromkeys(n.location for n in self.nodes))
        position = {location: i for i, location in enumerate(locations)}
        routes = self.streets.routes(locations, top_speed)
        trips = [[(r.distance_m, r.segments) for r in row] for row in routes]
        for n1 in self.nodes:
            for n2 in self.nodes:
                distance, trip = trips[position[n1.location]][position[n2.location]]
                distances_m[n1.index, n2.index] = distance
                times_min[n1.index, n2.index] = sum(t for _, t in trip)
                segments[(n1.name, n2.name)] = trip
        return _Trips(distances_m, times_min, segments)

    def _trips(self, agent_name: str | None) -> _Trips:
        """Return the trips of an agent; the nominal ones without a name."""
        if agent_name is None:
            return self._nominal_trips
        return self._agent_trips.get(agent_name, self._nominal_trips)

    def agents_by_trips(self, agent_names: Iterable[str]) -> list[list[str]]:
        """Group agents that drive alike, i.e., with the same distances and times."""
        groups: dict[int, list[str]] = {}
        for name in agent_names:
            groups.setdefault(id(self._trips(name)), []).append(name)
        return list(groups.values())

    def dist(self, n1: str, n2: str, agent_name: str | None = None) -> float:
        """
        Get distance between nodes using node names.

        Args:
            n1 (str): Name of the outbound node.
            n2 (str): Name of the inbound node.
            agent_name (optional): Name of the traveling agent. Only matters on a street
                map, where a slower vehicle may take another route.

        Returns:
            float: Distance in meters between the two nodes.
        """
        matrix = self._trips(agent_name).distances_m
        return float(matrix[self._index_by_name[n1], self._index_by_name[n2]])

    def time(self, n1: str, n2: str, agent_name: str | None = None) -> float:
        """
        Get time between nodes using node names.

        Args:
            n1 (str): Name of the outbound node.
            n2 (str): Name of the inbound node.
            agent_name (optional): Name of the traveling agent. Nominal if not given.

        Returns:
            float: Travel time in minutes between the two nodes.
        """
        matrix = self._trips(agent_name).times_min
        return float(matrix[self._index_by_name[n1], self._index_by_name[n2]])

    def segments(
        self, n1: str, n2: str, agent_name: str | None = None
    ) -> list[tuple[float, float]]:
        """
        Get speed/time segments between nodes using node names.

        Args:
            n1 (str): Name of the outbound node.
            n2 (str): Name of the inbound node.
            agent_name (optional): Name of the traveling agent. Nominal if not given.

        Returns:
            list[tuple[float, float]]: List of (speed_m_s, time_min) segments for the
                node pair.
        """
        return self._trips(agent_name).segments[(n1, n2)]

    def path(self, n1: str, n2: str, agent_name: str | None = None) -> list[Point]:
        """
        Return the coordinates of a trip: the two nodes and, on a street map, the
        crossings on the way.

        Args:
            n1 (str): Name of the outbound node.
            n2 (str): Name of the inbound node.
            agent_name (optional): Name of the traveling agent. Nominal if not given.
        """
        origin, destination = self.node(n1).location, self.node(n2).location
        if self.streets is None:
            return [origin, destination]
        top_speed = None if agent_name is None else self._top_speeds.get(agent_name)
        return self.streets.route(origin, destination, top_speed).points

    def node(self, node_name: str) -> NetworkNode:
        """
        Return node data by its name.

        Args:
            node_name: Given node name, follows the network naming convention.

        Returns:
            NetworkNode: The corresponding network node.
        """
        return self.node_by_name[node_name]

    def single_node(self, creator: str) -> NetworkNode:
        """
        Return the node of a creator that has exactly one: an agent, depot, station,
        or freight request. For a station with duplicates, this is its last copy.

        Args:
            creator: Name of the creator, e.g., "agent_1" or "depot_1".

        Returns:
            NetworkNode: The corresponding network node.

        Raises:
            TypeError: If the creator is a passenger request (pickup + delivery).
        """
        node = self.node_by_creator[creator]
        if isinstance(node, list):
            raise TypeError(f"{creator} has a pickup and a delivery node, not one node")
        return node

    def station_copies(self, cs_name: str) -> list[NetworkNode]:
        """
        Return all copies of a station. Each copy can be visited once per solution.

        Args:
            cs_name: Station name, e.g., "station_1".

        Returns:
            list[NetworkNode]: The nodes of the station, in order of their copy index.
        """
        return [
            n for n in self.nodes if n.type == NodeType.station and n.creator == cs_name
        ]

    def pickup_delivery_nodes(self, r_name: str) -> tuple[NetworkNode, NetworkNode]:
        """
        Return the two nodes of a passenger request.

        Args:
            r_name: Passenger request name.

        Returns:
            tuple[NetworkNode, NetworkNode]: The pickup and delivery nodes.

        Raises:
            TypeError: If the name does not belong to a passenger request.
        """
        nodes = self.node_by_creator[r_name]
        if not isinstance(nodes, list):
            raise TypeError(f"{r_name} has one node, not a pickup and a delivery node")
        pickup = next(n for n in nodes if n.type == NodeType.pickup)
        delivery = next(n for n in nodes if n.type == NodeType.delivery)
        return pickup, delivery

    @classmethod
    def from_data(
        cls,
        agents: dict[str, BaseAgent],
        requests: Mapping[str, AnyRequest],
        stations: dict[str, BaseStation],
        depots: dict[str, DepotNode],
        nr_duplicates: int = 0,
        driving_cycle: DrivingCycle | None = None,
        streets: StreetMap | None = None,
    ) -> Network:
        """
        Build a network from agents, requests, charging stations, and depots, updating
        (assigning) the corresponding node indices to the given problem-data objects.

        Args:
        """
        Validator.is_non_empty_dict("agents", agents)
        Validator.is_non_empty_dict("requests", requests)
        Validator.is_instance("stations", stations, dict)  # may be empty: no CS at all
        Validator.is_non_negative("nr_duplicates", nr_duplicates)
        Validator.is_non_empty_dict("depots", depots)

        nodes: list[NetworkNode] = []
        idx = 0
        for a_k, a_v in agents.items():
            a_idx = NodeName.index(a_k)
            nodes.append(
                NetworkNode(
                    name=NodeName.make_initial_name(a_idx),
                    location=a_v.location,
                    index=idx,
                    type=NodeType.initial,
                    creator=a_k,
                )
            )
            a_v.node_idx = idx
            idx += 1
        for r_k, r_v in requests.items():
            r_idx = NodeName.index(r_k)
            if isinstance(r_v, FreightRequest):
                nodes.append(
                    NetworkNode(
                        name=NodeName.make_freight_name(r_idx),
                        location=r_v.location,
                        index=idx,
                        type=NodeType.freight,
                        creator=r_k,
                    )
                )
                r_v.node_idx = idx
                idx += 1
                continue
            p_name, d_name = NodeName.make_request_names(r_idx)
            nodes.append(
                NetworkNode(
                    name=p_name,
                    location=r_v.pickup_location,
                    index=idx,
                    type=NodeType.pickup,
                    creator=r_k,
                )
            )
            r_v.pickup_node_idx = idx
            idx += 1
            nodes.append(
                NetworkNode(
                    name=d_name,
                    location=r_v.delivery_location,
                    index=idx,
                    type=NodeType.delivery,
                    creator=r_k,
                )
            )
            r_v.delivery_node_idx = idx
            idx += 1
        for s_k, s_v in stations.items():
            s_idx = NodeName.index(s_k)
            station_idx = idx
            for d_idx in range(1, nr_duplicates + 2):
                nodes.append(
                    NetworkNode(
                        name=NodeName.make_station_dpl_name(d_idx, s_idx),
                        location=s_v.location,
                        index=station_idx,
                        type=NodeType.station,
                        creator=s_k,
                    )
                )
            s_v.node_idx = station_idx
            idx += 1
        for d_k, d_v in depots.items():
            d_idx = NodeName.index(d_k)
            nodes.append(
                NetworkNode(
                    name=NodeName.make_final_name(d_idx),
                    location=d_v.location,
                    index=idx,
                    type=NodeType.final,
                    creator=d_k,
                )
            )
            d_v.node_idx = idx
            idx += 1
        return cls(
            nodes=nodes, driving_cycle=driving_cycle, agents=agents, streets=streets
        )

    @classmethod
    def from_dict(
        cls, data: dict, agents: dict[str, BaseAgent] | None = None
    ) -> Network:
        """
        Reconstruct a Network from a serialized Dict without regenerating
        distances or times. Per-agent driving-cycle overrides (see __init__) are
        *not* serialized (nothing new to store -- each agent's own driving_cycle
        is already part of its own serialized data), so they are rebuilt fresh
        from agents, if given.

        Args:
            data: Serialized network dict (from to_dict()).
            agents: Optional, already-deserialized scenario agents -- needed
                only to rebuild per-agent driving-cycle overrides; omit if
                none of the agents have one (or you Do not need it recomputed).
        """
        nodes = [NetworkNode.from_dict(n) for n in data["nodes"]]
        if "streets" in data:
            streets = StreetMap.from_dict(data["streets"])
            return cls(nodes=nodes, agents=agents, streets=streets)
        use_euclidean_dist = data["use_euclidean_dist"]
        distances_m = None if use_euclidean_dist else data["distances_m"]
        use_driving_cycle = data["use_driving_cycle"]
        if use_driving_cycle:
            times_min = None
            driving_cycle = DrivingCycle.from_dict(data["driving_cycle"])
        else:
            times_min = data["times_min"]
            driving_cycle = None
        return cls(
            nodes=nodes,
            distances_m=distances_m,
            times_min=times_min,
            driving_cycle=driving_cycle,
            agents=agents,
        )

    def to_dict(self) -> dict:
        """
        Convert the network to a serializable Dict structure. Excludes the
        travel speed segments to reduce size, as they can be inferred from speed anchors
        and travel distances. With a street map, distances and times are left out as
        well: they are computed again from the map.

        Returns:
            dict: Dict containing nodes, travel times, distances, and speed segments.
        """
        nr_agents = 0
        nr_locations = 0
        nr_stations = 0
        nr_hubs = 0
        for n in self.nodes:
            if n.type == NodeType.initial:
                nr_agents += 1
            elif n.type in (NodeType.pickup, NodeType.delivery, NodeType.freight):
                nr_locations += 1
            elif n.type == NodeType.station:
                nr_stations += 1
            elif n.type == NodeType.final:
                nr_hubs += 1
            else:
                raise ValueError(f"Undefined node type {n.type}")
        nr_nodes = nr_agents + nr_locations + nr_stations + nr_hubs
        sizes_dict = {
            "nr_agents": nr_agents,
            "nr_locations": nr_locations,
            "nr_stations": nr_stations,
            "nr_hubs": nr_hubs,
            "nr_nodes": nr_nodes,
        }
        data_dict = {
            "size": sizes_dict,
            "nodes": [n.to_dict() for n in self.nodes],
            "use_euclidean_dist": self.use_euclidean_dist,
            "use_driving_cycle": self.use_driving_cycle,
        }
        if self.streets is not None:
            data_dict["streets"] = self.streets.to_dict()
            return data_dict
        if not self.use_euclidean_dist:
            data_dict["distances_m"] = self.distances_m.tolist()
        if self.use_driving_cycle:
            data_dict["driving_cycle"] = self.driving_cycle.to_dict()
        else:
            data_dict["times_min"] = self.times_min.tolist()
        return data_dict

    def _agent_colors(self) -> list[str]:
        """A list of colors for plotting agent data."""
        return [
            "k",
            "tab:orange",
            "darkblue",
            "darkgreen",
            "tab:red",
            "tab:brown",
            "tab:olive",
            "darkblue",
            "darkred",
            "tab:gray",
        ]

    def _plot_base(
        self,
        title: str,
        legend: bool,
    ) -> tuple[Figure, Axes]:
        """
        Internal method to plot the network nodes with different markers and colors.

        Args:
            title: Diagram title.
            legend: Whether to create a legend for the plot.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Plotting objects.
        """
        # deliberately ignore initial nodes to raise if not skipped
        node_plot_params = {
            NodeType.final: ("tab:gray", "o", "Hub"),
            NodeType.pickup: ("tab:blue", "s", "Pickup"),
            NodeType.delivery: ("tab:purple", "s", "Delivery"),
            NodeType.freight: ("tab:green", "D", "Freight"),  # can be p/d/d-p/m
            NodeType.station: ("tab:red", "p", "Station"),
        }
        # prepare figure and axis
        plt.rc("text", usetex=False)
        font = {"family": "serif", "size": 24}
        plt.rc("font", **font)
        fig, ax = plt.subplots()
        fig.set_size_inches(18.5, 10.5, forward=True)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        if title:
            ax.set_title(title, pad=12)
        # set axis limits
        x_lim = (self._x_min - self._edge_pad, self._x_max + self._edge_pad)
        ax.set_xlim(x_lim)
        y_lim = (self._y_min - self._edge_pad, self._y_max + self._edge_pad)
        ax.set_ylim(y_lim)
        if self.streets is None:
            ax.grid(True, alpha=0.5)
        else:
            self.streets.plot(ax)
            ax.set_aspect("equal")
        # plot all nodes
        for node in self.nodes:
            # skip writing initial nodes (already covered by hubs)
            if node.type == NodeType.initial:
                continue
            color, marker, _ = node_plot_params[node.type]
            ax.scatter(
                node.location[0],
                node.location[1],
                s=360,
                alpha=1.0,
                edgecolors="k",
                c=color,
                marker=marker,
            )
            fig_txt = ax.text(
                node.location[0],
                node.location[1],
                str(NodeName.index(node.name)),
                bbox={"facecolor": "none", "alpha": 0},
                ha="center",
                va="center",
                color="w",
                fontweight="normal",
            )
            fig_txt.set_path_effects(
                [
                    path_effects.Stroke(linewidth=3, foreground="black"),
                    path_effects.Normal(),
                ]
            )

        # add legend
        present_types = {n.type for n in self.nodes if n.type != NodeType.initial}
        if legend:
            legend_elements: list[Line2D] = []
            for n_type, (color, marker, name) in node_plot_params.items():
                if n_type in present_types:
                    legend_elements.append(
                        Line2D(
                            [0],
                            [1],
                            color="w",
                            markersize=16,
                            markeredgecolor="k",
                            alpha=1.0,
                            label=name,
                            marker=marker,
                            markerfacecolor=color,
                        )
                    )
            # legend_elements is never completely empty, this is fine
            ax.legend(
                handles=legend_elements,
                loc="best",
                framealpha=0.7,
                edgecolor="k",
                facecolor="w",
            )
        return fig, ax

    def plot_network(
        self,
        title: str = "",
        legend: bool = False,
        show: bool = True,
        outfile: str = "",
    ) -> None:
        """
        Plot the network nodes, with each node type in a unique color and marker.

        Args:
            title: Diagram title. Default is empty.
            legend: Whether to create a legend for the plot. Default is False.
            show: Whether to show the plot. Default is True.
            outfile: File name to save the plot figure.
        """
        self._plot_base(title=title, legend=legend)
        if outfile:
            plt.savefig(Path(outfile), bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        plt.close()

    def plot_route(
        self,
        routes: dict[str, list[str]],
        title: str = "",
        legend: bool = False,
        show: bool = True,
        outfile: str = "",
    ) -> None:
        """
        Plot the network nodes, with each node type in a unique color and marker.
        Then, highlight the agent routes between them using different colored arrows.

        Args:
            routes: Dict of agent routes. A route is an array of node names.
            title: Diagram title. Default is empty.
            legend: Whether to create a legend for the plot. Default is False
            show: Whether to show the plot. Default is True.
            outfile: File name to save the plot figure.
        """
        _, ax = self._plot_base(title=title, legend=False)  # always disable
        # plot route as lines between nodes
        a_colors = self._agent_colors()
        a_handles = []
        for i, (a_name, r) in enumerate(routes.items()):
            # ignore dummy routes
            if len(r) < 2:
                continue
            a_color = a_colors[(i % len(a_colors))]
            a_handles.append(Line2D([0], [0], color=a_color, lw=2.0, label=a_name))

            for j in range(len(r) - 1):
                path = self.path(r[j], r[j + 1], a_name)
                ax.plot(
                    *zip(*path, strict=True),
                    c=a_color,
                    linewidth=2.0,
                    alpha=0.80,
                    zorder=-1,
                )
                # one arrow per trip, on its longest straight part
                (x1, y1), (x2, y2) = max(
                    itertools.pairwise([path[0], *path]), key=lambda p: math.dist(*p)
                )
                ax.arrow(
                    x1,
                    y1,
                    0.3 * (x2 - x1),
                    0.3 * (y2 - y1),
                    head_width=100,
                    head_length=200,
                    ec=a_color,
                    fc=a_color,
                    zorder=0,
                )
        if legend and a_handles:
            node_legend = ax.get_legend()
            if node_legend is not None:
                ax.add_artist(node_legend)
            ax.legend(
                handles=a_handles,
                loc="best",
                framealpha=0.7,
                edgecolor="k",
                facecolor="w",
                title="Routes",
            )
        if outfile:
            plt.savefig(outfile, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        plt.close()
