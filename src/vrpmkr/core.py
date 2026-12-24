"""
Basic data classes for EV/generic VRP and DARP problems.
Covers customer requests, energy consumption/charging models, load-capacity
models, shuttle agents, charging stations, and depot nodes. All classes implement
from_dict/to_dict methods for JSON (de)serialization.
"""

from __future__ import annotations

import copy
import itertools
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from dataclasses import InitVar, asdict, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from .network import DrivingCycle

# --------------------------------------------------
# Readability and validation
# --------------------------------------------------


class SpeedUnit(StrEnum):
    """Unit of a travel speed value."""

    M_S = "m_s"
    KM_H = "km_h"


class TimeUnit(StrEnum):
    """Unit of a time/duration value."""

    H = "h"
    M = "m"
    S = "s"


class PowerUnit(StrEnum):
    """Unit of a charging power value."""

    KW = "kW"
    W = "W"


# Unit conversion factors to (m/s and hours), avoiding repeated divisions.
_KM_H_TO_M_S = 1.0 / 3.6
_MIN_TO_H = 1.0 / 60.0
_SEC_TO_H = 1.0 / 3600.0


class Validator:
    """Validation helpers, raises ValueError when a validation fails."""

    @staticmethod
    def is_non_negative(n: str, v: float) -> None:
        """Ensure a numeric value is non-negative.

        Args:
            n: Name for error message.
            v: Value to validate.
        """
        if v < 0:
            raise ValueError(f"{n} cannot be negative, but was {v}")

    @staticmethod
    def is_non_negative_list(n: str, v: list[float]) -> None:
        """Ensure all numeric values in a list are non-negative.

        Args:
            n: Name for error message.
            v: Values to validate.
        """
        negatives = [(i, val) for i, val in enumerate(v) if val < 0]
        if negatives:
            raise ValueError(
                f"{n} cannot be negative, but was {[val for _, val in negatives]} at\nindices {[i for i, _ in negatives]}"
            )

    @staticmethod
    def is_non_positive_list(n: str, v: list[float]) -> None:
        """Ensure all numeric values in a list are non-positive.

        Args:
            n: Name for error message.
            v: Values to validate.
        """
        positives = [(i, val) for i, val in enumerate(v) if val > 0]
        if positives:
            raise ValueError(
                f"{n} cannot be positive, but was {[val for _, val in positives]} at\nindices {[i for i, _ in positives]}"
            )

    @staticmethod
    def is_less_equal(n1: str, v1: float, n2: str, v2: float) -> None:
        """Ensure v1 is less than or equal to v2.

        Args:
            n1: Name of the first value for error message.
            v1: First numeric value.
            n2: Name of the second value for error message.
            v2: Second numeric value.
        """
        if v2 < v1:
            raise ValueError(f"{n1} ({v1}) must be less than or equal to {n2} ({v2})")

    @staticmethod
    def is_between(n: str, v: float, lb: float, ub: float) -> None:
        """Ensure a value is within an inclusive range [lb, ub].

        Args:
            n: Name for error message.
            v: Value to validate.
            lb: Lower bound (inclusive).
            ub: Upper bound (inclusive).
        """
        if not (lb <= v <= ub):
            raise ValueError(f"{n} ({v}) must be between [{lb}, {ub}]")

    @staticmethod
    def is_exclusively_between(n: str, v: float, lb: float, ub: float) -> None:
        """Ensure a value is within an exclusive range (lb, ub).

        Args:
            n: Name for error message.
            v: Value to validate.
            lb: Lower bound (excluded).
            ub: Upper bound (excluded).
        """
        if not (lb < v < ub):
            raise ValueError(f"{n} ({v}) must be between ({lb}, {ub})")

    @staticmethod
    def is_increasing(n: str, v: list[float]) -> None:
        """Ensure all values in a list are increasing.

        Args:
            n: Name for error message.
            v: Values to validate.
        """
        indices = [i for i in range(len(v) - 1) if v[i + 1] <= v[i]]
        if indices:
            raise ValueError(
                f"{n} must be increasing, but was not at indices {[i for i in indices]}"
            )

    @staticmethod
    def is_positive(n: str, v: float) -> None:
        """Ensure a numeric value is positive.

        Args:
            n: Name for error message.
            v: Value to validate.
        """
        if v <= 0:
            raise ValueError(f"{n} must be positive, but was {v}")

    @staticmethod
    def is_non_empty_dict(n: str, v: Mapping) -> None:
        """Ensure a Dict is not empty.

        Args:
            n: Name for error message.
            v: Dict to validate.
        """
        if not isinstance(v, dict) or len(v) == 0:
            raise ValueError(f"{n} must be a non-empty dictionary")

    @staticmethod
    def is_non_empty_list(n: str, v: list) -> None:
        """Ensure a list is not empty.

        Args:
            n: Name for error message.
            v: List to validate.
        """
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError(f"{n} must be a non-empty list")

    @staticmethod
    def is_numeric_list(n: str, v: list) -> None:
        """Ensure all values in a list are numeric.

        Args:
            n: Name for error message.
            v: Values to validate.
        """
        invalid = [i for i, val in enumerate(v) if not isinstance(val, (int, float))]
        if invalid:
            raise ValueError(f"{n} must be numeric at indices {invalid}")

    @staticmethod
    def is_same_set_list(n: str, v: list[list]) -> None:
        """Ensure all lists contain the same set of values.

        Args:
            n: Name for error message.
            v: Lists to validate.
        """
        if not v:
            return
        reference = set(v[0])
        invalid = [
            i for i, values in enumerate(v[1:], start=1) if set(values) != reference
        ]
        if invalid:
            raise ValueError(f"{n} must contain the same values at indices {invalid}")

    @staticmethod
    def sums_to(n: str, v: list[float], total: float, tol: float = 1.0e-9) -> None:
        """Ensure numeric values sum to the requested total within a tolerance.

        Args:
            n: Name for error message.
            v: Values to validate.
            total: Required sum.
            tol: Absolute tolerance.
        """
        if abs(sum(v) - total) > tol:
            raise ValueError(f"{n} must add up to {total}, but was {sum(v)}")

    @staticmethod
    def is_instance(n: str, v: object, expected_type: type | tuple[type, ...]) -> None:
        """Ensure a value is an instance of the expected type(s).

        Args:
            n: Name for error message.
            v: Value to validate.
            expected_type: Expected type, or tuple of acceptable types.
        """
        if not isinstance(v, expected_type):
            expected_name = (
                expected_type.__name__
                if isinstance(expected_type, type)
                else " | ".join(t.__name__ for t in expected_type)
            )
            raise ValueError(  # noqa: TRY004 -- Validator raises ValueError uniformly
                f"{n} must be an instance of {expected_name}, got {type(v).__name__}"
            )

    @staticmethod
    def is_in(n: str, v: object, allowed: Collection[object]) -> None:
        """Ensure a value is a member of the given collection.

        Args:
            n: Name for error message.
            v: Value to validate.
            allowed: Collection of allowed values (checked via `in`).
        """
        if v not in allowed:
            raise ValueError(f"{n} ({v!r}) must be one of {sorted(map(repr, allowed))}")

    @staticmethod
    def any_positive(n: str, v: list[float]) -> None:
        """Ensure at least one value in a list is strictly positive.

        Args:
            n: Name for error message.
            v: Values to validate.
        """
        if all(val <= 0 for val in v):
            raise ValueError(f"at least one of {n} must be positive, but was {v}")

    @staticmethod
    def has_exact_keys(n: str, d: dict, expected_keys: set) -> None:
        """Ensure a Dict has exactly the expected set of keys (no more, no
        fewer).

        Args:
            n: Name for error message.
            d: Dict to validate.
            expected_keys: The exact set of keys d must have.
        """
        missing = expected_keys - set(d)
        unknown = set(d) - expected_keys
        if missing:
            raise ValueError(f"{n} is missing keys: {sorted(missing)}")
        if unknown:
            raise ValueError(f"{n} contains unknown keys: {sorted(unknown)}")


# --------------------------------------------------
# Core: request, energy/load models, agent
# --------------------------------------------------


class RequestKind(StrEnum):
    """
    Discriminator for concrete request classes, used for (de)serialization dispatch.
    """

    PASSENGER = "passenger"
    FREIGHT = "freight"


class BaseRequest:
    """
    Shared (non-dataclass) mixin for PassengerRequest and FreightRequest. Provides
    common naming/serialization-dispatch helpers. Each concrete request class remains
    an independent dataclass (their field sets differ structurally: passenger requests
    are two-node with two time windows, freight requests are single-node with one time
    window), but both expose a `.service_time` (total dwell/service time contribution)
    and a `.peak_load` (the largest load an agent must be able to carry to serve this
    request, regardless of kind) so downstream code can treat them uniformly where
    needed.
    """

    KIND: ClassVar[RequestKind]

    @staticmethod
    def make_name(idx: int) -> str:
        """
        Create a request name from its index using the format "request_<idx>".

        Args:
            idx (int): Index of the request.
        """
        return f"request_{idx}"

    @classmethod
    def from_dict(cls, data: dict) -> PassengerRequest | FreightRequest:
        """
        Create a concrete request (PassengerRequest or FreightRequest) from a
        Dict (e.g., loaded from json), dispatching on the stored "kind" key.
        """
        data_copy = dict(data)
        kind = RequestKind(data_copy.pop("kind", RequestKind.PASSENGER))
        if kind == RequestKind.PASSENGER:
            return PassengerRequest(**data_copy)
        return FreightRequest(**data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the request."""
        raise NotImplementedError


@dataclass
class PassengerRequest(BaseRequest):
    """
    Represents a passenger (DARP-like) request with its data: a distinct pickup and
    delivery location, each with its own time window.

    Attributes:
        pickup_location: (x,y) tuple. pickup location coordinates in meters.
        delivery_location: (x,y) tuple. delivery location coordinates in meters.
        pickup_node_idx: Index (0, 1, 2, ...) of the pickup node in the network
            (time/distance) matrices.
        delivery_node_idx: Index (0, 1, 2, ...) of the delivery node in the network
            (time/distance) matrices.
        load_psg: number of passengers to be transported.
        service_time: request service time in minutes.
        tw_pickup_early: Time window lower bound, start of service (earliest arrival) at
            pickup.
        tw_pickup_late: Time window upper bound (>= tw_pickup_early), latest start of
            service at pickup.
        tw_delivery_early: Time window lower bound, start of service (earliest arrival)
            at delivery.
        tw_delivery_late: Time window upper bound (>= tw_delivery_early), latest start
            of service at delivery.
    """

    KIND: ClassVar[RequestKind] = RequestKind.PASSENGER

    pickup_location: tuple[float, float]
    delivery_location: tuple[float, float]
    pickup_node_idx: int
    delivery_node_idx: int
    load_psg: int
    service_time: float = 1.0
    tw_pickup_early: float = 0.0
    tw_pickup_late: float = 50.0
    tw_delivery_early: float = 50.0
    tw_delivery_late: float = 100.0

    def __post_init__(self) -> None:
        """Run some validations on the request attributes."""
        for name in (
            "pickup_node_idx",
            "delivery_node_idx",
            "load_psg",
            "service_time",
            "tw_pickup_early",
            "tw_pickup_late",
            "tw_delivery_early",
            "tw_delivery_late",
        ):
            Validator.is_non_negative(name, getattr(self, name))
        for n1, n2 in (
            ("tw_pickup_early", "tw_pickup_late"),
            ("tw_pickup_late", "tw_delivery_early"),
            ("tw_delivery_early", "tw_delivery_late"),
        ):
            Validator.is_less_equal(n1, getattr(self, n1), n2, getattr(self, n2))

    @classmethod
    def from_dict(cls, data: dict) -> PassengerRequest:
        """
        Create a PassengerRequest from a Dict (e.g., loaded from json).
        Expected keys match the dataclass field names ("kind" is ignored/optional).
        """
        data_copy = {k: v for k, v in data.items() if k != "kind"}
        return cls(**data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the request."""
        return {"kind": str(self.KIND), **asdict(self)}

    @property
    def peak_load(self) -> float:
        """The largest load an agent must be able to carry to serve this
        request -- for a passenger request, simply the passenger count."""
        return float(self.load_psg)


@dataclass
class FreightRequest(BaseRequest):
    """
    Represents a freight request with its data: a single node visited once, at which
    the agent may deliver load (decreasing its carried load) and/or pick up load
    (increasing its carried load), within a single time window. Delivery and pickup
    are checked independently and sequentially (delivery is always performed before
    pickup at the same stop), and the request's total service time is the sum of both
    operations' individual service times.

    Used to model VRP-with-backhaul (pickup only), pure-delivery/linehaul (delivery
    only), and mixed delivery-then-pickup (VRPMDP/general VRPPD) problems, depending on
    which of load_pickup/load_delivery is non-zero.

    Attributes:
        location: (x,y) tuple. Node location coordinates in meters.
        node_idx: Index (0, 1, 2, ...) of the node in the network (time/distance)
            matrices.
        load_pickup: Load (kg) picked up at this node (increases the agent's carried
            load). Zero for a pure-delivery stop.
        load_delivery: Load (kg) delivered at this node (decreases the agent's carried
            load). Zero for a pure-pickup (backhaul) stop.
        service_time_delivery: Service time (min) for the delivery operation, if any.
        service_time_pickup: Service time (min) for the pickup operation, if any.
        tw_early: Time window lower bound, start of service (earliest arrival).
        tw_late: Time window upper bound (>= tw_early), latest start of service.
            Service itself may end later.
    """

    KIND: ClassVar[RequestKind] = RequestKind.FREIGHT

    location: tuple[float, float]
    node_idx: int
    load_pickup: float = 0.0
    load_delivery: float = 0.0
    service_time_delivery: float = 0.0
    service_time_pickup: float = 0.0
    tw_early: float = 0.0
    tw_late: float = 500.0

    def __post_init__(self) -> None:
        """Run some validations on the request attributes."""
        for name in (
            "node_idx",
            "load_pickup",
            "load_delivery",
            "service_time_delivery",
            "service_time_pickup",
            "tw_early",
            "tw_late",
        ):
            Validator.is_non_negative(name, getattr(self, name))
        Validator.is_less_equal("tw_early", self.tw_early, "tw_late", self.tw_late)
        Validator.any_positive(
            "load_pickup/load_delivery", [self.load_pickup, self.load_delivery]
        )

    @property
    def service_time(self) -> float:
        """Total dwell time at the node: delivery service then pickup service."""
        return self.service_time_delivery + self.service_time_pickup

    @property
    def net_load_delta(self) -> float:
        """Net change in the agent's carried load after visiting (pickup - delivery)."""
        return self.load_pickup - self.load_delivery

    @property
    def peak_load(self) -> float:
        """The largest load an agent must be able to carry to serve this request;
        the larger of the pickup/delivery amounts, since delivery happens *first*
        and the agent must already be carrying at least that much."""
        return max(self.load_pickup, self.load_delivery)

    @property
    def is_pickup_only(self) -> bool:
        """True if this stop only picks up load (backhaul-style); False otherwise."""
        return self.load_pickup > 0.0 and self.load_delivery <= 0.0

    @property
    def is_delivery_only(self) -> bool:
        """True if this stop only delivers load (linehaul-style); False otherwise."""
        return self.load_delivery > 0.0 and self.load_pickup <= 0.0

    @property
    def is_mixed(self) -> bool:
        """True if this stop both delivers and picks up load; False otherwise."""
        return self.load_pickup > 0.0 and self.load_delivery > 0.0

    @classmethod
    def from_dict(cls, data: dict) -> FreightRequest:
        """
        Create a FreightRequest from a Dict (e.g., loaded from json).
        Expected keys match the dataclass field names ("kind" is ignored/optional).
        """
        data_copy = {k: v for k, v in data.items() if k != "kind"}
        return cls(**data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the request."""
        return {"kind": str(self.KIND), **asdict(self)}


"""Type alias for all request kinds."""
AnyRequest = PassengerRequest | FreightRequest


@dataclass
class EnergyConsumptionModel:
    """
    Energy consumption model for the electric mobility shuttle.

    Attributes:
        mass_no_load: Mass of the agent without load, only driver (kg).
        mass_per_passenger: Mass per passenger unit (kg).
        mass_per_equipment: Mass per equipment unit (kg).
        gravitational_acceleration: Gravitational acceleration (m/s^2).
        coeff_rolling_resistance: Coefficient of rolling resistance (dimensionless).
        coeff_aerodynamic_drag: Coefficient of aerodynamic drag (dimensionless).
        air_density: Air density (kg/m^3).
        frontal_surface_area: Frontal surface area of the agent (m^2).
        drivetrain_efficiency: Drivetrain efficiency (dimensionless).
        battery_capacity_kWh: Agent battery capacity (kWh).
    """

    mass_no_load: float = 3000.0  # kg
    mass_passenger: float = 80.0  # kg per passenger
    gravitational_acceleration: float = 9.81  # m/s^2
    coeff_rolling_resistance: float = 0.02  # dimensionless
    coeff_aerodynamic_drag: float = 0.48  # dimensionless
    air_density: float = 1.2041  # kg/m^3
    frontal_surface_area: float = 3.1  # m^2
    drivetrain_efficiency: float = 0.89  # dimensionless
    battery_capacity_kWh: float = 44.0  # kWh

    def __post_init__(self) -> None:
        """
        Cache the inverse of drivetrain efficiency and battery capacity, avoiding
        repeated divisions. Values are stored as plain (non-field) instance attributes,
        so they are excluded from equality, repr, and to_dict/asdict methods.
        """
        for name in (
            "mass_no_load",
            "mass_passenger",
            "gravitational_acceleration",
            "coeff_rolling_resistance",
            "coeff_aerodynamic_drag",
            "air_density",
            "frontal_surface_area",
        ):
            Validator.is_non_negative(name, getattr(self, name))
        Validator.is_between(
            "drivetrain_efficiency", self.drivetrain_efficiency, 0.1, 1.0
        )
        Validator.is_between(
            "battery_capacity_kWh", self.battery_capacity_kWh, 1.0, float("inf")
        )
        self._drivetrain_efficiency_inv = 1.0 / self.drivetrain_efficiency
        self._battery_capacity_inv = 1.0 / self.battery_capacity_kWh

    @staticmethod
    def _to_energy_model_units(
        trip_segments: list[tuple[float, float]],
        speed_unit: SpeedUnit,
        time_unit: TimeUnit,
    ) -> list[tuple[float, float]]:
        """
        Convert a list of (speed, time) trip segments to the energy discharge model
        units (m/s, hours).

        Args:
            trip_segments: List of (speed, time) tuples in the given units.
            speed_unit: Unit of the given speeds.
            time_unit: Unit of the given times.

        Returns:
            list[tuple[float, float]]: Segments converted to (m/s, hours).
        """
        if speed_unit == SpeedUnit.KM_H:
            trip_segments = [(v * _KM_H_TO_M_S, t) for v, t in trip_segments]
        if time_unit == TimeUnit.M:
            trip_segments = [(v, t * _MIN_TO_H) for v, t in trip_segments]
        elif time_unit == TimeUnit.S:
            trip_segments = [(v, t * _SEC_TO_H) for v, t in trip_segments]
        return trip_segments

    def _passenger_mass(self, nr_psg: float) -> float:
        """
        Mass of the passenger load.

        Args:
            nr_psg: Number of current passengers.

        Returns:
            float: Mass of the passenger load.
        """
        return nr_psg * self.mass_passenger

    def _mass_total(self, nr_psg: float) -> float:
        """
        Total mass of the agent, including passenger and equipment loads.

        Args:
            nr_psg: Number of current passengers.
        Returns:
            float: Total agent mass.
        """
        return self.mass_no_load + (nr_psg * self.mass_passenger)

    def consumed_soc_per_trip(
        self,
        trip_segments: list[tuple[float, float]],
        speed_unit: SpeedUnit = SpeedUnit.M_S,
        time_unit: TimeUnit = TimeUnit.H,
        mass_load: float = 0.0,
    ) -> float:
        """
        Get the consumed normalized energy (SoC drop) for a trip of multiple segments.

        Args:
            trip_segments: List of tuples containing (speed, time) for each segment.
            speed_unit: Unit of given speeds.
            time_unit: Unit of given times.
            mass_load: Current load mass in kg.
        Returns:
            float: Total consumed normalized energy (SoC drop) for the entire trip.
        """
        Validator.is_non_negative("mass_load", mass_load)
        Validator.is_non_negative_list(
            "speed: trip_segments[:,0]", [v[0] for v in trip_segments]
        )
        Validator.is_non_negative_list(
            "time: trip_segments[:,1]", [v[1] for v in trip_segments]
        )
        # convert units if necessary
        trip_segments = self._to_energy_model_units(
            trip_segments, speed_unit, time_unit
        )
        sum_mass_speeds = sum(v * t for v, t in trip_segments)
        sum_drag_speeds = sum(v**3 * t for v, t in trip_segments)
        mass_total = self.mass_no_load + mass_load
        rolling_term = (
            self.gravitational_acceleration
            * self.coeff_rolling_resistance
            * mass_total
            * sum_mass_speeds
        )
        drag_term = (
            0.5
            * self.coeff_aerodynamic_drag
            * self.air_density
            * self.frontal_surface_area
            * sum_drag_speeds
        )
        return (
            (rolling_term + drag_term)
            * 1.0e-3
            * self._drivetrain_efficiency_inv
            * self._battery_capacity_inv
        )

    def consumed_soc_per_trip_psg(
        self,
        trip_segments: list[tuple[float, float]],
        speed_unit: SpeedUnit = SpeedUnit.M_S,
        time_unit: TimeUnit = TimeUnit.H,
        nr_psg: float = 0,
    ) -> float:
        """
        Get the consumed normalized energy (SoC drop) for a trip of multiple segments.

        Args:
            trip_segments: List of tuples containing (speed, time) for each segment.
            speed_unit: Unit of given speeds.
            time_unit: Unit of given times.
            nr_psg: Number of passengers.
        Returns:
            float: Total consumed normalized energy (SoC drop) for the entire trip.
        """
        Validator.is_non_negative("nr_psg", nr_psg)
        return self.consumed_soc_per_trip(
            trip_segments, speed_unit, time_unit, self._passenger_mass(nr_psg)
        )

    @classmethod
    def from_dict(cls, data: dict) -> EnergyConsumptionModel:
        """
        Create a EnergyConsumptionModel from a Dict (e.g., loaded from json).
        Expected keys match the dataclass field names.
        """
        return cls(**data)

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the object.
        """
        return asdict(self)


@dataclass
class EnergyChargingModel:
    """
    Piecewise-linear energy charging model for the charging stations.

    Attributes:
        pwl_charging_data: List of (charging time, battery level) points, starting at
            (0.0, 0.0). Must be increasing up to (max charge time, max battery level).
        power_unit: Unit of the given battery level values.
        time_unit: Unit of the given charging time values.
    """

    pwl_charging_data: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.0, 0.0), (1.0, 100.0)]
    )
    power_unit: PowerUnit = PowerUnit.KW
    time_unit: TimeUnit = TimeUnit.H

    def __post_init__(self) -> None:
        """
        Verify given PWL data, then compute max_battery_level, breakpoints, and slopes.

        Raises:
            ValueError: If the charging data is invalid (e.g., not enough points,
                not starting at (0.0, 0.0), not increasing).
        """
        if len(self.pwl_charging_data) < 2:
            raise ValueError("Charging data must have at least two points.")
        Validator.is_non_negative_list(
            "time: pwl_charging_data[:][0]", [v[0] for v in self.pwl_charging_data]
        )
        Validator.is_non_negative_list(
            "battery_level: pwl_charging_data[:][1]",
            [v[1] for v in self.pwl_charging_data],
        )
        Validator.is_increasing(
            "time: pwl_charging_data[:][0]", [v[0] for v in self.pwl_charging_data]
        )
        Validator.is_increasing(
            "battery_level: pwl_charging_data[:][1]",
            [v[1] for v in self.pwl_charging_data],
        )
        t0, b0 = self.pwl_charging_data[0]
        if not (abs(t0) < 1.0e-9 and abs(b0) < 1.0e-9):
            raise ValueError("Charging data must start with (0.0, 0.0).")

        # compute breakpoints in (minutes, normalized SoC)
        self.max_battery_level = max(b for _, b in self.pwl_charging_data)
        breakpoints = copy.deepcopy(self.pwl_charging_data)
        breakpoints[0] = (0.0, 0.0)  # ensure first point is exactly (0.0, 0.0)
        time_factor = {TimeUnit.H: 60.0, TimeUnit.S: 1.0 / 60.0, TimeUnit.M: 1.0}[
            self.time_unit
        ]  # convert to minutes if needed
        self._breakpoints = [
            (t * time_factor, b / self.max_battery_level) for t, b in breakpoints
        ]
        if self.power_unit == PowerUnit.W:
            self.max_battery_level *= 1.0e-3  # convert to kW if needed
        self._slopes = [
            (y2 - y1) / (x2 - x1)
            for (x1, y1), (x2, y2) in itertools.pairwise(self._breakpoints)
        ]
        self._slopes_inv = [1 / s for s in self._slopes]

    def breakpoints(self) -> list[tuple[float, float]]:
        """Get the charging breakpoints (min, SoC)."""
        return self._breakpoints

    def slopes(self) -> list[float]:
        """Get the charging slopes."""
        return self._slopes

    def breakpoints_slopes(self) -> tuple[list[tuple[float, float]], list[float]]:
        """
        Get the charging breakpoints (min, SoC) and slopes.

        Returns:
            tuple: A tuple containing the charging breakpoints and slopes.
        """
        return self._breakpoints, self._slopes

    def _time_at_soc(self, soc: float) -> float:
        """
        Get the charging time (min) for the given normalized SoC between [0,1].

        Args:
            soc: Normalized state of charge (SoC) between [0.0, 1.0].

        Returns:
            float: Charging time in minutes.
        """
        if soc <= self._breakpoints[0][1]:
            return self._breakpoints[0][0]
        if soc >= self._breakpoints[-1][1]:
            return self._breakpoints[-1][0]
        # find the segment where the soc lies
        idx = next(i for i, (_, b) in enumerate(self._breakpoints) if b >= soc) - 1
        return (
            self._breakpoints[idx][0]
            + (soc - self._breakpoints[idx][1]) * self._slopes_inv[idx]
        )

    def charging_time(self, soc_start: float, soc_end: float) -> float:
        """
        Calculate the charging time (min) required to go from soc_start to soc_end.

        Args:
            soc_start: Starting state of charge between [0.0, 1.0].
            soc_end: Ending state of charge between [0.0, 1.0].
        Returns:
            float: Charging time in minutes.
        """
        Validator.is_between("soc_start", soc_start, 0.0, 1.0)
        Validator.is_between("soc_end", soc_end, soc_start, 1.0)
        if (soc_end - soc_start) <= 1.0e-9:
            return 0.0
        return self._time_at_soc(soc_end) - self._time_at_soc(soc_start)

    def charging_value(self, soc_start: float, charge_time: float) -> float:
        """
        Calculate the total charge after charging from soc_start for charge_time (min).

        Args:
            soc_start: Starting state of charge between [0.0, 1.0].
            charge_time: Charging time in minutes.
        Returns:
            float: Final charge in SoC between [0.0, 1.0].
        """
        Validator.is_between("soc_start", soc_start, 0.0, 1.0)
        Validator.is_non_negative("charge_time", charge_time)
        if charge_time <= 1.0e-9:
            return soc_start
        final_time = self._time_at_soc(soc_start) + charge_time
        if final_time >= self._breakpoints[-1][0]:
            return 1.0  # fully charged
        # find the segment where the time lies
        idx = (
            next(i for i, (t, _) in enumerate(self._breakpoints) if t >= final_time) - 1
        )
        return (
            self._breakpoints[idx][1]
            + (final_time - self._breakpoints[idx][0]) * self._slopes[idx]
        )

    def __repr__(self) -> str:
        """Return a string representation of the energy charging model."""
        return (
            f"pwl_charging_data={self.pwl_charging_data},\n"
            f"max_battery_level={self.max_battery_level}(kW),\n"
            f"soc_charging_data={self._breakpoints},\nsoc_slopes={self._slopes}"
        )

    @classmethod
    def from_dict(cls, data: dict) -> EnergyChargingModel:
        """
        Create an EnergyChargingModel from a dictionary.
        Expected keys: pwl_charging_data, power_unit (optional), time_unit (optional).
        """
        pwl = data.get("pwl_charging_data")
        if pwl is None:
            raise ValueError(
                "pwl_charging_data is required to construct EnergyChargingModel"
            )
        return cls(
            pwl_charging_data=[tuple(point) for point in pwl],
            power_unit=PowerUnit(data.get("power_unit", PowerUnit.KW)),
            time_unit=TimeUnit(data.get("time_unit", TimeUnit.H)),
        )

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the charging model.
        """
        return {
            "pwl_charging_data": copy.deepcopy(self.pwl_charging_data),
            "power_unit": str(self.power_unit),
            "time_unit": str(self.time_unit),
        }


@dataclass
class LoadCapacityModel:
    """
    Load capacity model.

    Attributes:
        min_load: Minimum load capacity of the agent.
        max_load: Maximum load capacity of the agent.
    """

    min_load: float = 0.0
    max_load: float = 8.0

    def __post_init__(self) -> None:
        Validator.is_non_negative("min_load", self.min_load)
        Validator.is_non_negative("max_load", self.max_load)
        Validator.is_less_equal("min_load", self.min_load, "max_load", self.max_load)

    def can_carry(self, load: float) -> bool:
        """
        Check if the given load can be carried by the agent. A negative load (e.g.
        delivering more than is currently carried) is a legitimate infeasibility,
        not an error, so it returns False rather than raising.

        Args:
            load: Load to check.
        """
        return self.min_load <= load <= self.max_load

    @classmethod
    def from_dict(cls, data: dict) -> LoadCapacityModel:
        """Create a LoadCapacityModel from a dictionary."""
        return cls(**data)

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the load model.
        """
        return asdict(self)


class AgentKind(StrEnum):
    """
    Discriminator for concrete agent classes (PassengerAgent/FreightAgent), used for
    (de)serialization dispatch and default-preset selection. Problems are exclusive:
    a single instance uses agents of exactly one kind.
    """

    PASSENGER = "passenger"
    FREIGHT = "freight"


@dataclass
class BaseAgent(ABC):
    """
    Abstract base for transport agents. Concrete agents (built-in
    PassengerAgent/FreightAgent, or user-supplied custom classes) must
    implement can_carry, max_load, energy_per_trip, to_dict, and from_dict --
    internal code (the constructive heuristic, feasibility validators,
    plotting) only ever calls this public interface, never a concrete
    class's internals directly.

    Attributes:
        location: Tuple representing the initial (x, y) coordinates of the agent,
            matching its dispatching depot's location.
        node_idx: Index of the initial node in the network (time/distance) matrices,
            matching its dispatching depot's node_idx.
        depot_name: Name of the depot this agent is dispatched from (and returns to).
        soc_beg: Initial SoC (or other normalized resource level in [0,1] --
            fuel fraction, etc.) at the starting location.
        soc_min: Minimum operational SoC/resource level during travel.
        service_time: Service time at charging/replenishment stations.
        cost_dispatch: Cost for dispatching the agent in euros.
        cost_per_km_opr: Cost in euros per driven meter of operation, including labor,
            insurance, and maintenance.
        max_shift_h: Maximum total elapsed time (hours) from the instant the
            agent leaves its initial depot until it returns to it. Covers the whole
            duty/working period, including waiting and charging time (not just moving
            time). Agents may idle at the initial depot to delay departure.
        max_cost: Maximum cost in euros that the agent may cause: dispatch, operation,
            and charging, without penalties for waiting or delays. None (default) =
            no limit.
        compatible_station_kinds: Which station kinds (see BaseStation.kind) this
            agent can be replenished at. None (default) = every kind is
            compatible. An empty list = no station
            is compatible at all (e.g., a short-range agent that must always
            return to its depot). A populated list = exactly those kinds.
        driving_cycle: This agent's own driving cycle, overriding the
            network-wide nominal one (see Network.__init__) for this agent
            specifically. None (default) = no override, uses the nominal
            cycle -- this is the common case; a real override should stay
            rare, both because most fleets genuinely share one cycle and
            because request time windows are always sized against the
            nominal cycle regardless of any agent's own override (see
            InstanceMaker.sample_requests's driving_cycle/nominal-cycle
            parameter), so a large mismatch between an agent's own cycle and
            the nominal one can make that agent's windows tighter or looser
            than intended, not just its energy consumption.
    """

    KIND: ClassVar[AgentKind]
    AGENT_TYPE: ClassVar[str]
    LOAD_UNIT_LABEL: ClassVar[str] = "load"

    location: tuple[float, float]
    node_idx: int
    depot_name: str = ""
    soc_beg: float = 1.0
    soc_min: float = 0.25
    service_time: float = 1.0
    cost_dispatch: float = 40.0
    cost_per_km_opr: float = 1.02
    max_shift_h: float = 8.0
    max_cost: float | None = None
    compatible_station_kinds: list[str] | None = None
    driving_cycle: DrivingCycle | None = None

    def __post_init__(self) -> None:
        """Verify common agent data. Concrete subclasses call this explicitly
        (via super().__post_init__()) from their own __post_init__."""
        for name in (
            "node_idx",
            "service_time",
            "cost_dispatch",
            "cost_per_km_opr",
            "max_shift_h",
        ):
            Validator.is_non_negative(name, getattr(self, name))
        Validator.is_between("soc_min", self.soc_min, 0.0, 1.0)
        if self.max_cost is not None:
            Validator.is_positive("max_cost", self.max_cost)

    def can_use_station(self, station: BaseStation) -> bool:
        """
        Whether the agent can be replenished at a station (see
        compatible_station_kinds).

        Args:
            station: The station to check.
        """
        kinds = self.compatible_station_kinds
        return kinds is None or station.kind in kinds

    @abstractmethod
    def can_carry(self, load: float) -> bool:
        """Whether this agent can carry the given load (in its own native
        load unit -- passenger count, kg, ...; see LOAD_UNIT_LABEL)."""

    @property
    @abstractmethod
    def max_load(self) -> float:
        """This agent's maximum load capacityconstructive, in its own native load unit."""

    @abstractmethod
    def energy_per_trip(
        self, segments: list[tuple[float, float]], load: float
    ) -> float:
        """
        Return the fraction of this agent's resource (SoC-like, in [0,1]:
        battery charge, fuel fraction, ...) consumed traveling a trip, given
        its raw speed/duration segment breakdown and the load carried.

        Args:
            segments: List of (speed_m_s, time_min) segments describing the
                trip (agent-independent geometry/driving-cycle data, already
                computed once per node pair and shared across every agent --
                see Network.segments).
            load: Load carried during the trip, in this agent's own native
                load unit (passenger count, kg, ...).

        Returns:
            float: Resource fraction consumed by this trip (>= 0.0).
        """

    @staticmethod
    def make_name(idx: int) -> str:
        """
        Create an agent name from a given index using the format "agent_<idx>".

        Args:
            idx (int): Index of the agent.
        """
        return f"agent_{idx}"

    def _base_to_dict(self) -> dict:
        """
        Common field dict shared by every concrete agent's to_dict()
        implementation -- not a substitute for it (to_dict/from_dict are
        still abstract, and every concrete class owns its own), just a
        documented helper to avoid retyping the shared fields.
        """
        return {
            "agent_type": self.AGENT_TYPE,
            "kind": str(self.KIND),
            "location": self.location,
            "node_idx": self.node_idx,
            "depot_name": self.depot_name,
            "soc_beg": self.soc_beg,
            "soc_min": self.soc_min,
            "service_time": self.service_time,
            "cost_dispatch": self.cost_dispatch,
            "cost_per_km_opr": self.cost_per_km_opr,
            "max_shift_h": self.max_shift_h,
            "max_cost": self.max_cost,
            "compatible_station_kinds": self.compatible_station_kinds,
            "driving_cycle": (
                self.driving_cycle.to_dict() if self.driving_cycle is not None else None
            ),
        }

    @abstractmethod
    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the agent. Must
        include an "agent_type" key matching AGENT_TYPE, used to dispatch
        from_dict on reload (see the agent registry in generator.py)."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> BaseAgent:
        """Create this concrete agent class from a Dict produced by
        to_dict(). Dispatch across concrete classes (by "agent_type") happens
        one level up, via the registry -- this from_dict only ever needs to
        handle its own class's data shape."""


@dataclass
class _ElectricAgent(BaseAgent):
    """
    Shared implementation for the built-in electric agent presets
    (PassengerAgent, FreightAgent): LoadCapacityModel + EnergyConsumptionModel
    composition, exposed through BaseAgent's abstract public API. This is an
    internal implementation-sharing detail, not part of the public API --
    still abstract itself (energy_per_trip is left to PassengerAgent/
    FreightAgent, since passenger-count vs. kg load semantics differ).

    Attributes:
        mass_no_load: Mass of the agent when not carrying any load.
            Ignored if discharge_model is given.
        battery_capacity_kWh: Agent battery capacity in kWh.
            Ignored if discharge_model is given.
    """

    load_model_in: InitVar[LoadCapacityModel | None] = None
    load_model: LoadCapacityModel = field(init=False)
    mass_no_load: float = 2500.0
    battery_capacity_kWh: float = 44.0
    discharge_model_in: InitVar[EnergyConsumptionModel | None] = None
    discharge_model: EnergyConsumptionModel = field(init=False)

    def __post_init__(
        self,
        load_model_in: LoadCapacityModel | None,
        discharge_model_in: EnergyConsumptionModel | None,
    ) -> None:
        super().__post_init__()
        Validator.is_non_negative("mass_no_load", self.mass_no_load)
        Validator.is_non_negative("battery_capacity_kWh", self.battery_capacity_kWh)
        self.load_model = (
            load_model_in if load_model_in is not None else self._default_load_model()
        )
        if discharge_model_in is None:
            self.discharge_model = self._default_discharge_model()
        else:
            self.discharge_model = copy.deepcopy(discharge_model_in)
        # keep mass/battery in sync with (possibly overriding) the discharge model
        self.mass_no_load = self.discharge_model.mass_no_load
        self.battery_capacity_kWh = self.discharge_model.battery_capacity_kWh
        if self.driving_cycle is None:
            self.driving_cycle = self._default_driving_cycle()

    def _default_load_model(self) -> LoadCapacityModel:
        """Default load-capacity model, overridable per concrete agent subclass."""
        return LoadCapacityModel()

    def _default_discharge_model(self) -> EnergyConsumptionModel:
        """Default energy-consumption model, overridable per concrete agent subclass."""
        return EnergyConsumptionModel(
            mass_no_load=self.mass_no_load,
            battery_capacity_kWh=self.battery_capacity_kWh,
        )

    def _default_driving_cycle(self) -> DrivingCycle | None:
        """Default driving-cycle override, overridable per concrete agent
        subclass. None (the base default) means "no override, always track
        the network's nominal cycle" -- see BaseAgent.driving_cycle's
        docstring for why that's the safer default for PassengerAgent."""
        return None

    def can_carry(self, load: float) -> bool:
        return self.load_model.can_carry(load)

    @property
    def max_load(self) -> float:
        return self.load_model.max_load

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the agent."""
        return {
            **self._base_to_dict(),
            "load_model": self.load_model.to_dict(),
            "discharge_model": self.discharge_model.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> _ElectricAgent:
        """Create this concrete electric-agent class from a Dict (e.g.
        loaded from JSON). Handles nested models (load_model, discharge_model,
        driving_cycle) using their respective from_dict methods."""
        data_copy = {k: v for k, v in data.items() if k not in ("agent_type", "kind")}
        load_model = data_copy.pop("load_model", None)
        if load_model is not None:
            load_model = LoadCapacityModel.from_dict(load_model)
        discharge_model = data_copy.pop("discharge_model", None)
        if discharge_model is not None:
            discharge_model = EnergyConsumptionModel.from_dict(discharge_model)
        driving_cycle = data_copy.pop("driving_cycle", None)
        if driving_cycle is not None:
            from .network import DrivingCycle

            driving_cycle = DrivingCycle.from_dict(driving_cycle)
        return cls(
            load_model_in=load_model,
            discharge_model_in=discharge_model,
            driving_cycle=driving_cycle,
            **data_copy,
        )


@dataclass
class PassengerAgent(_ElectricAgent):
    """
    Passenger-carrying agent for DARP/passenger-VRP style problems, servicing
    PassengerRequests. Default field values model a VW ID Buzz-like electric
    shuttle (6-passenger capacity, ~77 kWh battery).
    """

    KIND: ClassVar[AgentKind] = AgentKind.PASSENGER
    AGENT_TYPE: ClassVar[str] = "passenger_default"
    LOAD_UNIT_LABEL: ClassVar[str] = "passengers"

    mass_no_load: float = 2500.0
    battery_capacity_kWh: float = 77.0

    def _default_load_model(self) -> LoadCapacityModel:
        return LoadCapacityModel(min_load=0.0, max_load=6.0)

    def energy_per_trip(
        self, segments: list[tuple[float, float]], load: float
    ) -> float:
        return self.discharge_model.consumed_soc_per_trip_psg(
            segments, speed_unit=SpeedUnit.M_S, time_unit=TimeUnit.M, nr_psg=load
        )


@dataclass
class FreightAgent(_ElectricAgent):
    """
    Freight-carrying agent for VRPB/VRPL/VRPMDP/VRPPD-style problems, servicing
    FreightRequests. Default field values model a light-duty electric delivery
    truck (~1200 kg capacity, ~120 kWh battery, larger frontal area/mass than a
    passenger shuttle, ~10h duty cycle vs. a passenger shuttle's ~8h). Values
    based on the VW e-Crafter but with a bigger battery (compared to 35 kWh).
    """

    KIND: ClassVar[AgentKind] = AgentKind.FREIGHT
    AGENT_TYPE: ClassVar[str] = "freight_default"
    LOAD_UNIT_LABEL: ClassVar[str] = "kg"
    mass_no_load: float = 3000.0
    battery_capacity_kWh: float = 120.0
    cost_dispatch: float = 50.0
    cost_per_km_opr: float = 1.08
    max_shift_h: float = 10.0

    def _default_load_model(self) -> LoadCapacityModel:
        return LoadCapacityModel(min_load=0.0, max_load=1_200.0)

    def _default_discharge_model(self) -> EnergyConsumptionModel:
        return EnergyConsumptionModel(
            mass_no_load=self.mass_no_load,
            battery_capacity_kWh=self.battery_capacity_kWh,
            coeff_aerodynamic_drag=0.55,
            frontal_surface_area=5.1,
        )

    def _default_driving_cycle(self) -> DrivingCycle:
        from .network import DrivingCycle as _DrivingCycle

        return _DrivingCycle.cadc_freight()

    def energy_per_trip(
        self, segments: list[tuple[float, float]], load: float
    ) -> float:
        return self.discharge_model.consumed_soc_per_trip(
            segments, speed_unit=SpeedUnit.M_S, time_unit=TimeUnit.M, mass_load=load
        )


@dataclass
class LinearFreightAgent(BaseAgent):
    """
    Freight agent whose energy use depends only on the distance, neither on its speed nor
    on its load. This is the usual assumption of E-VRPTW benchmark instances, such as
    those of Schneider et al. (2014).

    Attributes:
        load_capacity: Maximum load, in the load unit of the requests.
        battery_capacity: Usable battery capacity, in any energy unit.
        consumption_per_km: Energy used per km, in the same energy unit.
    """

    KIND: ClassVar[AgentKind] = AgentKind.FREIGHT
    AGENT_TYPE: ClassVar[str] = "freight_linear"
    LOAD_UNIT_LABEL: ClassVar[str] = "units"

    load_capacity: float = 200.0
    battery_capacity: float = 100.0
    consumption_per_km: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        Validator.is_positive("load_capacity", self.load_capacity)
        Validator.is_positive("battery_capacity", self.battery_capacity)
        Validator.is_non_negative("consumption_per_km", self.consumption_per_km)

    def can_carry(self, load: float) -> bool:
        return 0.0 <= load <= self.load_capacity

    @property
    def max_load(self) -> float:
        return self.load_capacity

    def energy_per_trip(
        self, segments: list[tuple[float, float]], load: float
    ) -> float:
        distance_km = sum(speed * minutes * 60.0 for speed, minutes in segments) * 1e-3
        return distance_km * self.consumption_per_km / self.battery_capacity

    def to_dict(self) -> dict:
        return self._base_to_dict() | {
            "load_capacity": self.load_capacity,
            "battery_capacity": self.battery_capacity,
            "consumption_per_km": self.consumption_per_km,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LinearFreightAgent:
        data = {k: v for k, v in data.items() if k not in ("agent_type", "kind")}
        if data.get("driving_cycle") is not None:
            from .network import DrivingCycle as _DrivingCycle

            data["driving_cycle"] = _DrivingCycle.from_dict(data["driving_cycle"])
        return cls(**data)


"""Type alias for all agent kinds."""
AnyAgent = PassengerAgent | FreightAgent | LinearFreightAgent


# --------------------------------------------------
# Physical network nodes
# --------------------------------------------------


@dataclass
class BaseStation(ABC):
    """
    Abstract base for replenishment stations (charging, battery swap,
    refueling, ...). Concrete stations (built-in or user-supplied) must
    implement replenish_time, replenish_value, to_dict, and from_dict --
    internal code only ever calls this public interface.

    Attributes:
        location: Tuple representing the (x, y) coordinates of the station.
        node_idx: Index of the station node in the network (time/distance)
            matrices.
        cost_per_min: Levelized cost of a visit in euros per minute.
        kind: Compatibility tag matched against an agent's
            compatible_station_kinds (see BaseAgent). Defaults to this
            class's DEFAULT_KIND, but is an instance field (not a ClassVar)
            so individual stations can be tagged more finely -- e.g., two
            ChargingStation instances distinguishing "CCS_150kW" vs
            "CCS_50kW" while both still being ChargingStation
            (STATION_TYPE="charging") for (de)serialization purposes. kind
            and STATION_TYPE are deliberately separate: STATION_TYPE says
            which class to instantiate on reload; kind says which agents may
            use this particular instance.
    """

    STATION_TYPE: ClassVar[str]
    DEFAULT_KIND: ClassVar[str] = ""

    location: tuple[float, float]
    node_idx: int
    cost_per_min: float = 0.0
    kind: str = ""

    def __post_init__(self) -> None:
        """Verify common station data and default kind to DEFAULT_KIND if not
        explicitly given. Concrete subclasses call this explicitly (via
        super().__post_init__()) from their own __post_init__."""
        Validator.is_non_negative("node_idx", self.node_idx)
        Validator.is_non_negative("cost_per_min", self.cost_per_min)
        if not self.kind:
            self.kind = self.DEFAULT_KIND

    @abstractmethod
    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        """
        Return the dwell time (min) needed to replenish an agent's
        resource level from resource_start to resource_end (both in [0,1]).
        """

    @abstractmethod
    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        """
        Return the resulting resource level (in [0,1]) after dwelling for
        dwell_time (min) starting from resource_start.
        """

    @staticmethod
    def make_name(idx: int) -> str:
        """
        Create a station name from its index using the format "station_<idx>".

        Args:
            idx (int): Index of the station.
        """
        return f"station_{idx}"

    def _base_to_dict(self) -> dict:
        """Common field dict shared by every concrete station's to_dict()
        implementation -- see BaseAgent._base_to_dict for the same pattern."""
        return {
            "station_type": self.STATION_TYPE,
            "location": self.location,
            "node_idx": self.node_idx,
            "cost_per_min": self.cost_per_min,
            "kind": self.kind,
        }

    @abstractmethod
    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the station.
        Must include a "station_type" key matching STATION_TYPE, used to
        dispatch from_dict on reload (see the station registry in
        generator.py)."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> BaseStation:
        """Create this concrete station class from a Dict produced by
        to_dict()."""


@dataclass
class ChargingStation(BaseStation):
    """
    Represents an SoC-curve-based charging station (CS).

    Attributes:
        charge_model: Energy charging model. Defaults to rapid charging adopted
            from Montoya et al. 2017.
    """

    STATION_TYPE: ClassVar[str] = "charging"
    DEFAULT_KIND: ClassVar[str] = "charging"

    cost_per_min: float = 0.40
    charge_model_in: InitVar[EnergyChargingModel | None] = None
    charge_model: EnergyChargingModel = field(init=False)

    def __post_init__(self, charge_model_in: EnergyChargingModel | None) -> None:
        super().__post_init__()
        if charge_model_in is None:
            # rapid charging from Montoya et al. (2017)
            self.charge_model = EnergyChargingModel(
                pwl_charging_data=[
                    (0.0, 0.0),
                    (0.31, 13.6),
                    (0.39, 15.2),
                    (0.51, 16.0),
                ],
                power_unit=PowerUnit.KW,
                time_unit=TimeUnit.H,
            )
        else:
            self.charge_model = copy.deepcopy(charge_model_in)

    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        return self.charge_model.charging_time(resource_start, resource_end)

    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        return self.charge_model.charging_value(resource_start, dwell_time)

    @classmethod
    def from_dict(cls, data: dict) -> ChargingStation:
        """
        Create a ChargingStation from a Dict (e.g., loaded from json).
        Handles nested model (charge_model) using its respective from_dict methods.
        """
        data_copy = {k: v for k, v in data.items() if k not in ("station_type",)}
        charge_model = data_copy.pop("charge_model", None)
        if charge_model is not None:
            charge_model = EnergyChargingModel.from_dict(charge_model)
        return cls(charge_model_in=charge_model, **data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the CS."""
        return {**self._base_to_dict(), "charge_model": self.charge_model.to_dict()}


@dataclass
class BatterySwapStation(BaseStation):
    """
    Represents a battery-swap station: a near-fixed dwell time regardless of
    the agent's current resource level, resetting it to full (1.0).

    Attributes:
        swap_duration_min: Fixed dwell time (min) for a swap.
    """

    STATION_TYPE: ClassVar[str] = "battery_swap"
    DEFAULT_KIND: ClassVar[str] = "battery_swap"

    cost_per_min: float = 10.0
    swap_duration_min: float = 5.0

    def __post_init__(self) -> None:
        super().__post_init__()
        Validator.is_non_negative("swap_duration_min", self.swap_duration_min)

    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        Validator.is_between("resource_start", resource_start, 0.0, 1.0)
        Validator.is_between("resource_end", resource_end, resource_start, 1.0)
        if (resource_end - resource_start) <= 1.0e-9:
            return 0.0
        return self.swap_duration_min

    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        Validator.is_between("resource_start", resource_start, 0.0, 1.0)
        Validator.is_non_negative("dwell_time", dwell_time)
        return 1.0 if dwell_time + 1.0e-9 >= self.swap_duration_min else resource_start

    @classmethod
    def from_dict(cls, data: dict) -> BatterySwapStation:
        """Create a BatterySwapStation from a Dict (e.g., loaded from json)."""
        data_copy = {k: v for k, v in data.items() if k not in ("station_type",)}
        return cls(**data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the station."""
        return {**self._base_to_dict(), "swap_duration_min": self.swap_duration_min}


@dataclass
class RefuelStation(BaseStation):
    """
    Represents a refueling station: near-instant, replenishment time is
    proportional to the resource amount needed (a fast fill rate, unlike an
    SoC-curve-based charging station's tapering rate).

    Attributes:
        fill_duration_min: Dwell time (min) needed for a full (0.0 -> 1.0)
            refuel; partial refuels scale proportionally.
    """

    STATION_TYPE: ClassVar[str] = "refuel"
    DEFAULT_KIND: ClassVar[str] = "refuel"

    cost_per_min: float = 80.0
    fill_duration_min: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        Validator.is_non_negative("fill_duration_min", self.fill_duration_min)

    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        Validator.is_between("resource_start", resource_start, 0.0, 1.0)
        Validator.is_between("resource_end", resource_end, resource_start, 1.0)
        return (resource_end - resource_start) * self.fill_duration_min

    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        Validator.is_between("resource_start", resource_start, 0.0, 1.0)
        Validator.is_non_negative("dwell_time", dwell_time)
        added = (
            dwell_time / self.fill_duration_min if self.fill_duration_min > 0 else 1.0
        )
        return min(1.0, resource_start + added)

    @classmethod
    def from_dict(cls, data: dict) -> RefuelStation:
        """Create a RefuelStation from a Dict (e.g., loaded from json)."""
        data_copy = {k: v for k, v in data.items() if k not in ("station_type",)}
        return cls(**data_copy)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation of the station."""
        return {**self._base_to_dict(), "fill_duration_min": self.fill_duration_min}


"""Type alias for all built-in station kinds."""
AnyStation = ChargingStation | BatterySwapStation | RefuelStation


@dataclass
class DepotNode:
    """
    Represents a hub (depot) node with its properties.

    Attributes:
        location: (x,y) tuple. hub coordinates in meters.
        node_idx: Index (0, 1, 2, ...) of the hub in network (time/distance) matrices.
        closing_time: Latest time (min) at which agents may return, or None (default)
            if there is no limit.
    """

    location: tuple[float, float]
    node_idx: int
    closing_time: float | None = None

    def __post_init__(self) -> None:
        Validator.is_non_negative("node_idx", self.node_idx)
        if self.closing_time is not None:
            Validator.is_non_negative("closing_time", self.closing_time)

    @staticmethod
    def make_name(idx: int) -> str:
        """
        Create a depot name from its index using the format "depot_<idx>".

        Args:
            idx (int): Index of the depot.
        """
        return f"depot_{idx}"

    @classmethod
    def from_dict(cls, data: dict) -> DepotNode:
        """
        Create a DepotNode from a Dict (e.g., loaded from json).
        Expected keys match the dataclass field names.
        """
        return cls(**data)

    def to_dict(self) -> dict:
        """
        Return a JSON-serializable dict representation of the depot.
        """
        return asdict(self)
