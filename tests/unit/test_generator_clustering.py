"""
Unit tests for the clustering/location-sampling redesign internals:
_setup_clusters, _sample_cluster_weights, _sample_cluster_center,
_sample_within_cluster, _sample_request_locations.
"""

import math

import pytest

from evrpgen import DepotNode, InstanceMaker
from evrpgen.generator import ScenarioStress, ScenarioType
from evrpgen.instance import RequestDistanceClass

pytestmark = pytest.mark.unit


class TestSetupClusters:
    def test_random_type_has_no_clusters(self, maker) -> None:
        maker._setup_clusters(ScenarioType.RANDOM, ScenarioStress.NORMAL, 20, {})
        assert maker._clusters is None
        assert maker._mix_ratio == 1.0

    def test_clustered_type_populates_clusters(self, maker) -> None:
        maker._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 20, {})
        assert maker._clusters is not None
        assert (
            maker.CLUSTER_COUNT_MIN <= len(maker._clusters) <= maker.CLUSTER_COUNT_MAX
        )
        assert maker._mix_ratio == 1.0

    def test_mixed_type_sets_mix_ratio_within_range_and_has_clusters(
        self, maker
    ) -> None:
        maker._setup_clusters(ScenarioType.MIXED, ScenarioStress.NORMAL, 20, {})
        lo, hi = maker.MIX_RATIO_RANGE
        assert lo <= maker._mix_ratio <= hi
        assert maker._clusters is not None

    def test_cluster_weights_sum_to_one(self, maker) -> None:
        maker._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 40, {})
        assert sum(c["weight"] for c in maker._clusters) == pytest.approx(1.0)

    def test_cluster_count_scales_with_requests_up_to_max(self) -> None:
        small = InstanceMaker(seed=42)
        small._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 4, {})
        large = InstanceMaker(seed=42)
        large._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 400, {})
        assert len(small._clusters) <= len(large._clusters)
        assert len(large._clusters) == large.CLUSTER_COUNT_MAX

    def test_stress_uses_smaller_sigma_than_normal_for_matching_weights(self) -> None:
        # same seed -> same cluster-weight draws -> comparing same-index
        # clusters isolates the sigma scaling difference specifically
        m_normal = InstanceMaker(seed=7)
        m_normal._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 20, {})
        m_stress = InstanceMaker(seed=7)
        m_stress._setup_clusters(ScenarioType.CLUSTERED, ScenarioStress.STRESS, 20, {})
        for c_normal, c_stress in zip(m_normal._clusters, m_stress._clusters):
            assert c_normal["weight"] == pytest.approx(c_stress["weight"])
            assert c_stress["sigma_m"] < c_normal["sigma_m"]

    def test_stress_biases_centers_farther_from_depots_on_average(self) -> None:
        # statistical, not single-seed: stress mode explicitly tries several
        # candidates and keeps the farthest-from-every-depot one
        depots = {"depot_1": DepotNode(location=(11_000.0, 11_000.0), node_idx=0)}
        depot_loc = depots["depot_1"].location
        normal_dists, stress_dists = [], []
        for seed in range(15):
            m_normal = InstanceMaker(seed=seed)
            m_normal._setup_clusters(
                ScenarioType.CLUSTERED, ScenarioStress.NORMAL, 20, depots
            )
            normal_dists.append(
                min(math.dist(c["center"], depot_loc) for c in m_normal._clusters)
            )
            m_stress = InstanceMaker(seed=seed)
            m_stress._setup_clusters(
                ScenarioType.CLUSTERED, ScenarioStress.STRESS, 20, depots
            )
            stress_dists.append(
                min(math.dist(c["center"], depot_loc) for c in m_stress._clusters)
            )
        assert sum(stress_dists) / len(stress_dists) > sum(normal_dists) / len(
            normal_dists
        )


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
        center = maker._sample_cluster_center(
            [], sigma_m=300.0, depot_locs=[], stress=ScenarioStress.NORMAL
        )
        grid_extent = maker._nr_blocks * maker.BLOCK_SIZE
        margin = min(maker.CLUSTER_EDGE_MARGIN_M, grid_extent / 2 - 1.0)
        lo = maker._grid_min + margin
        hi = maker._grid_min + grid_extent - margin
        assert lo - 1.0 <= center[0] <= hi + 1.0
        assert lo - 1.0 <= center[1] <= hi + 1.0

    def test_center_respects_separation_from_existing_cluster(self, maker) -> None:
        sigma_m = 300.0
        existing = [{"center": (10_000.0, 10_000.0), "sigma_m": sigma_m}]
        center = maker._sample_cluster_center(
            existing, sigma_m=sigma_m, depot_locs=[], stress=ScenarioStress.NORMAL
        )
        radius = maker.CLUSTER_TRUNCATION_SIGMAS * sigma_m
        min_sep = maker.CLUSTER_MIN_SEPARATION_FACTOR * (radius + radius)
        assert math.dist(center, existing[0]["center"]) >= min_sep - 1.0

    def test_stress_returns_farthest_of_its_own_candidates(self, maker) -> None:
        # rebuild the exact candidate set _sample_cluster_center would see
        # (same rng draws), and confirm the returned center really is the
        # max-min-distance-to-depots one among them, not just "farther on
        # average" -- a precise, not just statistical, check
        depot_locs = [(9_000.0, 9_000.0), (19_000.0, 5_000.0)]
        sigma_m = 300.0
        grid_extent = maker._nr_blocks * maker.BLOCK_SIZE
        margin = min(maker.CLUSTER_EDGE_MARGIN_M, grid_extent / 2 - 1.0)
        lo = maker._grid_min + margin
        hi = maker._grid_min + grid_extent - margin

        rng_copy = maker._rng.__class__()
        rng_copy.setstate(maker._rng.getstate())
        candidates = []
        for _ in range(maker.CLUSTER_STRESS_CANDIDATES * 100):
            pt = (rng_copy.uniform(lo, hi), rng_copy.uniform(lo, hi))
            candidates.append(pt)
            if len(candidates) >= maker.CLUSTER_STRESS_CANDIDATES:
                break
        expected = max(
            candidates, key=lambda pt: min(math.dist(pt, d) for d in depot_locs)
        )

        center = maker._sample_cluster_center(
            [], sigma_m=sigma_m, depot_locs=depot_locs, stress=ScenarioStress.STRESS
        )
        assert center == pytest.approx(expected)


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
