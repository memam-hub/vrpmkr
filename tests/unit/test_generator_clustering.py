"""Unit tests: sampling of clusters and of locations in them."""

import itertools
import math

import pytest

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.spec import RequestDistanceClass

pytestmark = pytest.mark.unit


class TestSetupClusters:
    def test_random_type_has_no_clusters(self, maker) -> None:
        maker._setup_clusters(ScenarioType.RANDOM, 20)
        assert maker._clusters is None
        assert maker._mix_ratio == 1.0

    def test_clustered_type_populates_clusters(self, maker) -> None:
        maker._setup_clusters(ScenarioType.CLUSTERED, 20)
        assert maker._clusters is not None
        assert (
            maker.CLUSTER_COUNT_MIN <= len(maker._clusters) <= maker.CLUSTER_COUNT_MAX
        )
        assert maker._mix_ratio == 1.0

    def test_mixed_type_sets_mix_ratio_within_range_and_has_clusters(
        self, maker
    ) -> None:
        maker._setup_clusters(ScenarioType.MIXED, 20)
        lo, hi = maker.MIX_RATIO_RANGE
        assert lo <= maker._mix_ratio <= hi
        assert maker._clusters is not None

    def test_cluster_count_scales_with_requests_up_to_max(self) -> None:
        small = InstanceMaker(seed=42)
        small._setup_clusters(ScenarioType.CLUSTERED, 4)
        large = InstanceMaker(seed=42)
        large._setup_clusters(ScenarioType.CLUSTERED, 400)
        assert len(small._clusters) <= len(large._clusters)
        assert len(large._clusters) == large.CLUSTER_COUNT_MAX


class TestSampleClusterWeights:
    @pytest.mark.parametrize("nr_clusters", [1, 4, 6])
    def test_every_cluster_gets_a_share_of_the_requests(
        self, maker, nr_clusters
    ) -> None:
        weights = maker._sample_cluster_weights(nr_clusters)
        assert len(weights) == nr_clusters
        assert sum(weights) == pytest.approx(1.0)
        assert min(weights) > 0.01


class TestSampleClusterCenter:
    def test_center_within_edge_margin(self, maker) -> None:
        center = maker._sample_cluster_center([], sigma_m=300.0)
        grid_extent = maker._nr_blocks * maker.BLOCK_SIZE
        margin = min(maker.CLUSTER_EDGE_MARGIN_M, grid_extent / 2 - 1.0)
        lo = maker._grid_min + margin
        hi = maker._grid_min + grid_extent - margin
        assert lo - 1.0 <= center[0] <= hi + 1.0
        assert lo - 1.0 <= center[1] <= hi + 1.0

    def test_center_respects_separation_from_existing_cluster(self, maker) -> None:
        sigma_m = 300.0
        existing = [{"center": (10_000.0, 10_000.0), "sigma_m": sigma_m}]
        center = maker._sample_cluster_center(existing, sigma_m=sigma_m)
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * sigma_m
        min_sep = maker.CLUSTER_MIN_SEPARATION_FACTOR * (radius + radius)
        assert math.dist(center, existing[0]["center"]) >= min_sep - 1.0


class TestSampleWithinCluster:
    def test_point_is_near_the_center_of_its_cluster(self, maker) -> None:
        center = (10_000.0, 10_000.0)
        maker._clusters = [{"center": center, "sigma_m": 300.0, "weight": 1.0}]
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * 300.0
        for _ in range(50):
            assert math.dist(maker._sample_within_cluster(), center) <= radius + 1.0

    def test_point_is_on_the_map(self, maker) -> None:
        low = maker._grid_min
        high = low + maker._nr_blocks * maker.BLOCK_SIZE
        corner = {"center": (low, high), "sigma_m": 300.0, "weight": 1.0}
        maker._clusters = [corner]
        for _ in range(50):
            assert all(low <= v <= high for v in maker._sample_within_cluster())

    def test_weighted_selection_favors_heavier_cluster(self, maker) -> None:
        maker._clusters = [
            {"center": (12_000.0, 12_000.0), "sigma_m": 200.0, "weight": 0.95},
            {"center": (18_000.0, 18_000.0), "sigma_m": 200.0, "weight": 0.05},
        ]
        draws = [maker._sample_within_cluster() for _ in range(200)]
        near_heavy = sum(
            1 for pt in draws if math.dist(pt, (12_000.0, 12_000.0)) < 1_000.0
        )
        assert near_heavy > 150  # overwhelming majority from the heavy cluster


class TestSampleRequestLocations:
    @pytest.mark.parametrize("distance", list(RequestDistanceClass))
    def test_distance_is_in_the_range_of_its_class(self, maker, distance) -> None:
        maker._type = ScenarioType.RANDOM
        maker._clusters = None
        pickup, delivery = maker._sample_request_locations(distance)
        low, high = maker._DIST_CLASS_RANGES_M[distance]
        if distance == RequestDistanceClass.FAR:  # as far as the map allows
            high = math.inf
        assert low - 1.0 <= math.dist(pickup, delivery) <= high + 1.0

    def test_pickup_respects_cluster_family_when_clustered(self, maker) -> None:
        maker._type = ScenarioType.CLUSTERED
        maker._clusters = [
            {"center": (10_000.0, 10_000.0), "sigma_m": 300.0, "weight": 1.0}
        ]
        p_loc, _ = maker._sample_request_locations(RequestDistanceClass.NEAR)
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * 300.0
        assert math.dist(p_loc, (10_000.0, 10_000.0)) <= radius + 1.0


@pytest.mark.parametrize(("nr_requests", "min_gap_m"), [(20, 500.0), (100, 250.0)])
def test_stops_keep_a_distance_that_shrinks_with_their_number(
    maker, nr_requests, min_gap_m
) -> None:
    instance = maker.generate_one(
        ScenarioSize.CUSTOM,
        ScenarioType.CLUSTERED,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.VRPL,
        custom_counts={
            "max_agents": 30,
            "requests": nr_requests,
            "stations": 5,
            "duplicates": 5,
        },
    )
    places = [r.location for r in instance.scenario.requests.values()]
    gaps = [math.dist(a, b) for a, b in itertools.combinations(places, 2)]
    assert min_gap_m <= min(gaps) < 1.5 * min_gap_m
