"""
Driving cycles: how fast vehicles really drive, including the time they stand still.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache

import numpy as np

from .core import Validator

# (speed in m/s, share of the time) for each speed of a phase
Phase = tuple[tuple[float, float], ...]
# (speed in m/s, travel time in min per m) for each speed of a phase
Pace = tuple[tuple[float, float], ...]

# Seconds spent at 0, 10, 20, ... km/h in the low, medium, high, and extra-high phase of
# the WLTC, class 3b (UN GTR 15, Annex 1). The speed of every second is split between the
# two closest steps, which keeps the duration and distance of each phase exact.
_WLTC_SECONDS: tuple[tuple[float, ...], ...] = (
    (172.62, 75.41, 138.61, 97.7, 61.98, 35.7, 6.98),
    (52.72, 20.83, 44.45, 40.33, 60.12, 96.43, 74.45, 37.29, 6.38),
    (33.13, 16.44, 36.81, 34.87, 35.54, 36.28, 59.87, 40.53, 70.72, 56.8, 34.01),
    (
        *(9.61, 9.16, 8.05, 6.97, 6.55, 13.2, 19.23, 18.6),
        *(16.22, 24.88, 26.58, 53.68, 56.54, 53.12, 0.61),
    ),
)
# Share of the distance on side streets (low phase) by trip length (m). The rest is on
# main roads (medium phase). Measured for the fastest routes on prototypes of a grid city
# and an old town.
_WLTC_SIDE_STREETS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (400.0, 0.6),
    (800.0, 0.4),
    (1_500.0, 0.2),
    (4_000.0, 0.1),
    (8_000.0, 0.05),
)


class TrafficLevel(StrEnum):
    """How dense the traffic is. In light traffic, the next faster phase applies."""

    DENSE = "dense"
    LIGHT = "light"


@dataclass(frozen=True)
class DrivingCycle:
    """
    Speeds of a vehicle in one or more phases, from slow side streets to highways.

    On a street map, the kind of road selects the phase (see RoadClass.cycle_phase), and
    the speed limit of the street caps it. On straight-line trips, the length of the trip
    decides how its distance is split over the phases. A cap keeps the time at a
    standstill and the distance driven at each speed.

    Attributes:
        phases: Phases from slow to fast, each with its speeds (m/s, 0 = standing) and
            their shares of the time.
        anchors: Only for straight-line trips: shares of the distance in each phase, by
            trip length (m). Interpolated in between.
        speed_limit_km_h: Only for straight-line trips: speed limit. None = no limit.
    """

    phases: tuple[Phase, ...]
    anchors: tuple[tuple[float, tuple[float, ...]], ...] = ((0.0, (1.0,)),)
    speed_limit_km_h: float | None = None

    def __post_init__(self) -> None:
        phases = tuple(tuple((float(v), float(s)) for v, s in p) for p in self.phases)
        anchors = tuple((float(d), tuple(map(float, s))) for d, s in self.anchors)
        object.__setattr__(self, "phases", phases)  # also hashable if given as lists
        object.__setattr__(self, "anchors", anchors)
        Validator.is_non_empty_list("phases", list(phases))
        for i, phase in enumerate(phases):
            Validator.is_non_negative_list(
                f"speeds of phase {i}", [v for v, _ in phase]
            )
            shares = [share for _, share in phase]
            Validator.is_non_negative_list(f"time shares of phase {i}", shares)
            Validator.sums_to(f"time shares of phase {i}", shares, 1.0)
            if not any(v > 0.0 and share > 0.0 for v, share in phase):
                raise ValueError(f"phase {i} never moves")
        Validator.is_non_empty_list("anchors", list(anchors))
        distances = [distance for distance, _ in anchors]
        Validator.is_non_negative_list("anchor distances", distances)
        Validator.is_increasing("anchor distances", distances)
        for distance, split in anchors:
            if len(split) != len(phases):
                raise ValueError(f"the anchor at {distance} m needs a share per phase")
            Validator.is_non_negative_list(f"shares at {distance} m", list(split))
            Validator.sums_to(f"shares at {distance} m", list(split), 1.0)
        if self.speed_limit_km_h is not None:
            Validator.is_positive("speed_limit_km_h", self.speed_limit_km_h)

    @classmethod
    def wltc(cls) -> DrivingCycle:
        """
        The Worldwide harmonized Light vehicles Test Cycle, class 3b. Straight-line trips
        are city trips with a speed limit of 50 km/h: the longer, the more on main roads.
        """
        return cls(
            phases=tuple(
                tuple(
                    (10.0 * i / 3.6, seconds / math.fsum(phase))
                    for i, seconds in enumerate(phase)
                )
                for phase in _WLTC_SECONDS
            ),
            anchors=tuple((d, (s, 1.0 - s, 0.0, 0.0)) for d, s in _WLTC_SIDE_STREETS),
            speed_limit_km_h=50.0,
        )

    @classmethod
    def constant(cls, speed_m_s: float = 10.0) -> DrivingCycle:
        """The same speed on every trip and road, unless a speed limit is lower."""
        Validator.is_positive("speed_m_s", speed_m_s)
        return cls(phases=(((speed_m_s, 1.0),),))

    def segments_from_dist(self, distance_m: float) -> list[tuple[float, float]]:
        """
        Return the time (min) spent at each speed (m/s) on a straight-line trip, in dense
        traffic and without a top speed. See DrivingProfile for both.
        """
        return DrivingProfile(self).segments(distance_m)

    def time_from_dist(self, distance_m: float) -> float:
        """Return the total time (min) of a straight-line trip, see segments_from_dist."""
        return sum(t for _, t in self.segments_from_dist(distance_m))

    @classmethod
    def from_dict(cls, data: dict) -> DrivingCycle:
        """Create a driving cycle from the output of to_dict()."""
        return cls(**data)

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return {
            "phases": [[list(speed) for speed in phase] for phase in self.phases],
            "anchors": [[distance, list(split)] for distance, split in self.anchors],
            "speed_limit_km_h": self.speed_limit_km_h,
        }


@lru_cache(maxsize=1024)
def _pace(phase: Phase, cap_m_s: float) -> Pace:
    """
    Travel time per meter at each speed of a phase, with a cap. The distance driven at
    each speed stays the same, and so does the time at a standstill.
    """
    mean_speed = sum(v * share for v, share in phase)
    minutes: dict[float, float] = {}
    for v, share in phase:
        capped = min(v, cap_m_s)
        slower = v / capped if v > 0.0 else 1.0
        time = slower * share / mean_speed / 60.0
        minutes[capped] = minutes.get(capped, 0.0) + time
    return tuple((v, t) for v, t in sorted(minutes.items()) if t > 0.0)


def combine(parts: Iterable[tuple[Pace, float]]) -> list[tuple[float, float]]:
    """
    Return the time (min) spent at each speed (m/s) on a trip.

    Args:
        parts: The pace and length (m) of each part of the trip.
    """
    minutes: dict[float, float] = {}
    for pace, length in parts:
        if length > 1.0e-9:
            for speed, minutes_per_m in pace:
                minutes[speed] = minutes.get(speed, 0.0) + length * minutes_per_m
    return sorted(minutes.items()) or [(0.0, 0.0)]


@dataclass(frozen=True)
class DrivingProfile:
    """
    Everything that decides how fast an agent travels on a given road. Agents with equal
    profiles take the same routes.

    Attributes:
        cycle: Driving cycle.
        max_speed_km_h: Top speed of the agent. None = no limit.
        traffic: Traffic level of the scenario.
    """

    cycle: DrivingCycle
    max_speed_km_h: float | None = None
    traffic: TrafficLevel = TrafficLevel.DENSE

    def pace(self, phase: int, speed_limit_km_h: float | None) -> Pace:
        """
        Return the travel time per meter at each speed.

        Args:
            phase: Index of the phase in dense traffic. A cycle with fewer phases uses
                its fastest one instead.
            speed_limit_km_h: Speed limit of the road, if any.
        """
        if self.traffic == TrafficLevel.LIGHT:
            phase += 1
        phase = min(phase, len(self.cycle.phases) - 1)
        caps = [v for v in (speed_limit_km_h, self.max_speed_km_h) if v is not None]
        return _pace(self.cycle.phases[phase], min(caps, default=math.inf) / 3.6)

    def simplified(
        self, roads: Iterable[tuple[int, float | None]] | None = None
    ) -> DrivingProfile:
        """
        Leave out a top speed that has no effect, so that agents that drive alike have
        equal profiles.

        Args:
            roads: Phase and speed limit of all roads. None = straight-line trips.
        """
        if roads is None:
            limit = self.cycle.speed_limit_km_h
            used = [any(column) for column in zip(*self._splits, strict=True)]
            roads = [(i, limit) for i, is_used in enumerate(used) if is_used]
        free = replace(self, max_speed_km_h=None)
        same = all(self.pace(*road) == free.pace(*road) for road in roads)
        return free if same else self

    @property
    def _splits(self) -> list[tuple[float, ...]]:
        """Shares of the phases at each anchor of the cycle."""
        return [split for _, split in self.cycle.anchors]

    def _straight_parts(
        self, distances_m: np.ndarray | float
    ) -> list[tuple[Pace, np.ndarray]]:
        """Pace and length of the part of straight-line trips in each phase."""
        at = [distance for distance, _ in self.cycle.anchors]
        return [
            (
                self.pace(i, self.cycle.speed_limit_km_h),
                np.interp(distances_m, at, shares) * distances_m,
            )
            for i, shares in enumerate(zip(*self._splits, strict=True))
        ]

    def segments(self, distance_m: float) -> list[tuple[float, float]]:
        """Return the time (min) spent at each speed (m/s) on a straight-line trip."""
        return combine(
            (pace, float(length)) for pace, length in self._straight_parts(distance_m)
        )

    def times_min(self, distances_m: np.ndarray) -> np.ndarray:
        """Return the total times (min) of straight-line trips."""
        times = np.zeros_like(distances_m, dtype=float)
        for pace, lengths in self._straight_parts(distances_m):
            times += lengths * sum(t for _, t in pace)
        return times
