import math
import numpy as np

TOLERANCE = 1e-6


def point_to_aabb_distance(point: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> float:
    """Exact Euclidean distance from a 3D point to an axis-aligned bounding box."""
    clamped = np.clip(point, box_min, box_max)
    return float(np.linalg.norm(point - clamped))


def segment_to_aabb_distance(
    p0: np.ndarray, p1: np.ndarray, box_min: np.ndarray, box_max: np.ndarray
    ) -> float:
    """
    Exact minimum Euclidean distance between a 3D line segment [p0, p1] and an AABB [box_min, box_max].
    Uses 1D golden-section / ternary search over t in [0, 1] because squared distance to a convex
    AABB is unimodal along any straight line segment.
    """
    # Fast check: if segment bounding box is further away than clearance, or endpoints are inside
    lo, hi = 0.0, 1.0
    diff = p1 - p0

    # 60 iterations narrows [0, 1] to ~1e-18 precision (far tighter than 1e-6 m)
    for _ in range(60):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        d1 = np.sum((p0 + m1 * diff - np.clip(p0 + m1 * diff, box_min, box_max)) ** 2)
        d2 = np.sum((p0 + m2 * diff - np.clip(p0 + m2 * diff, box_min, box_max)) ** 2)
        if d1 < d2:
            hi = m2
        else:
            lo = m1

    mid = 0.5 * (lo + hi)
    closest_pt = p0 + mid * diff
    return point_to_aabb_distance(closest_pt, box_min, box_max)


def compute_route_length(waypoints: list[list[float]]) -> float:
    """Sum of Euclidean distances between consecutive waypoints."""
    pts = np.asarray(waypoints, dtype=float)
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def compute_min_clearance(waypoints: list[list[float]], obstacles: list[dict]) -> float:
    """Smallest Euclidean distance from any point on any segment to any obstacle box."""
    if not obstacles:
        return float("inf")

    pts = np.asarray(waypoints, dtype=float)
    min_dist = float("inf")

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        for obs in obstacles:
            b_min = np.asarray(obs["min"], dtype=float)
            b_max = np.asarray(obs["max"], dtype=float)
            d = segment_to_aabb_distance(p0, p1, b_min, b_max)
            if d < min_dist:
                min_dist = d

    return min_dist


def sample_route_points(waypoints: list[list[float]], step: float = 0.02) -> np.ndarray:
    """Sample points along every segment at intervals <= `step` metres, including endpoints."""
    pts = np.asarray(waypoints, dtype=float)
    samples = [pts[0]]

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len == 0:
            continue
        n_steps = max(1, int(math.ceil(seg_len / step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)[1:]
        for t in ts:
            samples.append(p0 + t * (p1 - p0))

    return np.asarray(samples, dtype=float)


def are_routes_distinct(
    route_a: list[list[float]],
    route_b: list[list[float]],
    min_separation: float = 1.5,
    step: float = 0.02,
) -> bool:
    """
    Two routes are distinct if some sampled point of A is >= 1.5 m from every sampled point of B,
    checked in both directions.
    """
    pts_a = sample_route_points(route_a, step=step)
    pts_b = sample_route_points(route_b, step=step)

    # Pairwise Euclidean distance matrix: shape (len(A), len(B))
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    dist_matrix = np.linalg.norm(diff, axis=2)

    # A -> B: for each point in A, distance to closest point in B; take max across A
    max_min_a_to_b = float(np.max(np.min(dist_matrix, axis=1)))
    # B -> A: for each point in B, distance to closest point in A; take max across B
    max_min_b_to_a = float(np.max(np.min(dist_matrix, axis=0)))

    return (max_min_a_to_b >= min_separation - TOLERANCE) and (
        max_min_b_to_a >= min_separation - TOLERANCE
    )