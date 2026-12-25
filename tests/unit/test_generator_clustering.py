"""
Unit tests for the clustering/location-sampling redesign internals:
_setup_clusters, _sample_cluster_weights, _sample_cluster_center,
_sample_within_cluster, _sample_request_locations.
"""

import math

import pytest

from vrpmkr import InstanceMaker
from vrpmkr.generator import ScenarioType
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

    def test_cluster_weights_sum_to_one(self, maker) -> None:
        maker._setup_clusters(ScenarioType.CLUSTERED, 40)
        assert sum(c["weight"] for c in maker._clusters) == pytest.approx(1.0)

    def test_cluster_count_scales_with_requests_up_to_max(self) -> None:
        small = InstanceMaker(seed=42)
        small._setup_clusters(ScenarioType.CLUSTERED, 4)
        large = InstanceMaker(seed=42)
        large._setup_clusters(ScenarioType.CLUSTERED, 400)
        assert len(small._clusters) <= len(large._clusters)
        assert len(large._clusters) == large.CLUSTER_COUNT_MAX


class TestSampleClusterWeights:
    def test_weights_sum_to_one(self, maker) -> None:
        assert sum(maker._sample_cluster_weights(5)) == pytest.approx(1.0)

    def test_returns_k_weights(self, maker) -> None:
        assert len(maker._sample_cluster_weights(4)) == 4

    def test_single_cluster_gets_full_weight(self, maker) -> None:
        assert maker._sample_cluster_weights(1) == pytest.approx([1.0])

    def test_no_weight_collapses_near_zero(self, maker) -> None:
        # the +0.15 floor before normalizing should keep every share
        # meaningfully above zero even for a larger k
        weights = maker._sample_cluster_weights(6)
        assert all(w > 0.01 for w in weights)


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
    def test_point_within_truncation_radius_of_its_cluster(self, maker) -> None:
        maker._clusters = [
            {"center": (10_000.0, 10_000.0), "sigma_m": 300.0, "weight": 1.0}
        ]
        pt = maker._sample_within_cluster()
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * 300.0
        assert math.dist(pt, (10_000.0, 10_000.0)) <= radius + 1.0

    def test_point_within_grid_bounds(self, maker) -> None:
        maker._clusters = [
            {"center": (10_000.0, 10_000.0), "sigma_m": 300.0, "weight": 1.0}
        ]
        pt = maker._sample_within_cluster()
        grid_lo = maker._grid_min
        grid_hi = maker._grid_min + maker._nr_blocks * maker.BLOCK_SIZE
        assert grid_lo <= pt[0] <= grid_hi
        assert grid_lo <= pt[1] <= grid_hi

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
    def test_near_class_distance_within_range(self, maker) -> None:
        maker._type = ScenarioType.RANDOM
        maker._clusters = None
        p_loc, d_loc = maker._sample_request_locations(RequestDistanceClass.NEAR)
        lo, hi = maker._DIST_CLASS_RANGES_M[RequestDistanceClass.NEAR]
        assert lo - 1.0 <= math.dist(p_loc, d_loc) <= hi + 1.0

    def test_intermediate_class_distance_within_range(self, maker) -> None:
        maker._type = ScenarioType.RANDOM
        maker._clusters = None
        p_loc, d_loc = maker._sample_request_locations(
            RequestDistanceClass.INTERMEDIATE
        )
        lo, hi = maker._DIST_CLASS_RANGES_M[RequestDistanceClass.INTERMEDIATE]
        assert lo - 1.0 <= math.dist(p_loc, d_loc) <= hi + 1.0

    def test_far_class_distance_at_least_lower_bound(self, maker) -> None:
        maker._type = ScenarioType.RANDOM
        maker._clusters = None
        p_loc, d_loc = maker._sample_request_locations(RequestDistanceClass.FAR)
        lo, _ = maker._DIST_CLASS_RANGES_M[RequestDistanceClass.FAR]
        assert math.dist(p_loc, d_loc) >= lo - 1.0

    def test_pickup_respects_cluster_family_when_clustered(self, maker) -> None:
        maker._type = ScenarioType.CLUSTERED
        maker._clusters = [
            {"center": (10_000.0, 10_000.0), "sigma_m": 300.0, "weight": 1.0}
        ]
        p_loc, _ = maker._sample_request_locations(RequestDistanceClass.NEAR)
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * 300.0
        assert math.dist(p_loc, (10_000.0, 10_000.0)) <= radius + 1.0
