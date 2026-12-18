from collections import deque
import heapq
import math
import numpy as np
from src.geometry import (
    TOLERANCE,
    are_routes_distinct,
    point_to_aabb_distance,
    sample_route_points,
    segment_to_aabb_distance,
)


def _point_clearance(pt: np.ndarray, obstacles: list[dict]) -> float:
    if not obstacles:
        return float("inf")
    return min(
        point_to_aabb_distance(
            pt, np.asarray(o["min"], dtype=float), np.asarray(o["max"], dtype=float)
        )
        for o in obstacles
    )


def _segment_is_clear(
    p0: np.ndarray,
    p1: np.ndarray,
    obstacles: list[dict],
    req_clearance: float,
    b_min: np.ndarray,
    b_max: np.ndarray,
    max_alt: float,
) -> bool:
    """Exact segment check used during greedy line-of-sight smoothing."""
    if (
        np.any(p0 < b_min - TOLERANCE)
        or np.any(p0 > b_max + TOLERANCE)
        or np.any(p1 < b_min - TOLERANCE)
        or np.any(p1 > b_max + TOLERANCE)
    ):
        return False
    if p0[2] > max_alt + TOLERANCE or p1[2] > max_alt + TOLERANCE:
        return False

    for obs in obstacles:
        d = segment_to_aabb_distance(
            p0, p1, np.asarray(obs["min"], dtype=float), np.asarray(obs["max"], dtype=float)
        )
        if d < req_clearance - TOLERANCE:
            return False
    return True


def _edge_is_clear_fast(
    p0: np.ndarray,
    p1: np.ndarray,
    obstacles: list[dict],
    req_clearance: float,
) -> bool:
    """Fast vectorized 9-point edge check for short 0.5m grid steps inside A*."""
    if not obstacles:
        return True
    ts = np.linspace(0.0, 1.0, 9)[:, None]
    pts = p0 + ts * (p1 - p0)
    for obs in obstacles:
        o_min = np.asarray(obs["min"], dtype=float)
        o_max = np.asarray(obs["max"], dtype=float)
        clamped = np.clip(pts, o_min, o_max)
        dists = np.linalg.norm(pts - clamped, axis=1)
        if np.any(dists < req_clearance - TOLERANCE):
            return False
    return True


def check_feasibility(constraints: dict, obstacles: list[dict], grid_step: float = 0.25) -> dict:
    """
    Deterministically checks whether a valid path can exist.
    Returns {'feasible': True} or {'feasible': False, 'code': ..., 'reason': ...}.
    """
    start = np.asarray(constraints["start"], dtype=float)
    goal = np.asarray(constraints["goal"], dtype=float)
    b_min = np.asarray(constraints["bounds"]["min"], dtype=float)
    b_max = np.asarray(constraints["bounds"]["max"], dtype=float).copy()
    max_alt = float(constraints["max_altitude"])
    max_dist = float(constraints["max_distance"])
    req_clearance = float(constraints["clearance"])

    b_max[2] = min(b_max[2], max_alt)

    # 1. Validate start and goal
    for label, pt in [("Start", start), ("Goal", goal)]:
        if np.any(pt < b_min - TOLERANCE) or np.any(pt > b_max + TOLERANCE):
            return {
                "feasible": False,
                "code": "START_OR_GOAL_INVALID",
                "reason": f"{label} point {pt.tolist()} lies outside allowed bounds or max_altitude ({max_alt} m).",
            }
        clr = _point_clearance(pt, obstacles)
        if clr < req_clearance - TOLERANCE:
            return {
                "feasible": False,
                "code": "START_OR_GOAL_INVALID",
                "reason": f"{label} point {pt.tolist()} violates minimum clearance ({clr:.3f} m < {req_clearance} m).",
            }

    # 2. Straight-line Euclidean distance lower bound
    straight_dist = float(np.linalg.norm(goal - start))
    if straight_dist > max_dist + TOLERANCE:
        return {
            "feasible": False,
            "code": "DISTANCE_LIMIT",
            "reason": f"Minimum straight-line distance ({straight_dist:.3f} m) exceeds max_distance ({max_dist} m).",
        }

    # 3. 3D Grid BFS connectivity check with clearance-inflated obstacles
    effective_clearance = max(0.0, req_clearance - grid_step * 0.5)

    xs = np.arange(b_min[0], b_max[0] + 1e-9, grid_step)
    ys = np.arange(b_min[1], b_max[1] + 1e-9, grid_step)
    zs = np.arange(b_min[2], b_max[2] + 1e-9, grid_step)

    if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
        return {
            "feasible": False,
            "code": "START_OR_GOAL_INVALID",
            "reason": "Allowed spatial volume is empty under current bounds and altitude constraints.",
        }

    nx, ny, nz = len(xs), len(ys), len(zs)
    blocked = np.zeros((nx, ny, nz), dtype=bool)

    grid_pts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    for obs in obstacles:
        o_min = np.asarray(obs["min"], dtype=float)
        o_max = np.asarray(obs["max"], dtype=float)
        clamped = np.clip(grid_pts, o_min, o_max)
        dists = np.linalg.norm(grid_pts - clamped, axis=-1)
        blocked |= dists < effective_clearance - TOLERANCE

    def nearest_idx(pt: np.ndarray) -> tuple[int, int, int]:
        ix = int(np.argmin(np.abs(xs - pt[0])))
        iy = int(np.argmin(np.abs(ys - pt[1])))
        iz = int(np.argmin(np.abs(zs - pt[2])))
        return (ix, iy, iz)

    s_idx = nearest_idx(start)
    g_idx = nearest_idx(goal)
    blocked[s_idx] = False
    blocked[g_idx] = False

    visited = np.zeros((nx, ny, nz), dtype=bool)
    visited[s_idx] = True
    q = deque([s_idx])

    while q:
        cx, cy, cz = q.popleft()
        if (cx, cy, cz) == g_idx:
            return {"feasible": True}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
                    if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                        if not blocked[nx_i, ny_i, nz_i] and not visited[nx_i, ny_i, nz_i]:
                            visited[nx_i, ny_i, nz_i] = True
                            q.append((nx_i, ny_i, nz_i))

    return {
        "feasible": False,
        "code": "WALL_SEPARATES_START_GOAL",
        "reason": "Obstacles inflated by required clearance completely partition the space between start and goal.",
    }


def smooth_waypoints(
    raw_waypoints: list[list[float]],
    constraints: dict,
    obstacles: list[dict],
) -> list[list[float]]:
    """
    Greedy line-of-sight shortcutting: removes redundant intermediate grid points
    while preserving exact obstacle clearance, bounds, and altitude constraints.
    """
    pts = [np.asarray(p, dtype=float) for p in raw_waypoints]
    if len(pts) <= 2:
        return [[round(float(c), 4) for c in p] for p in pts]

    b_min = np.asarray(constraints["bounds"]["min"], dtype=float)
    b_max = np.asarray(constraints["bounds"]["max"], dtype=float)
    max_alt = float(constraints["max_altitude"])
    req_clearance = float(constraints["clearance"])

    smoothed = [pts[0]]
    curr_idx = 0

    while curr_idx < len(pts) - 1:
        next_idx = curr_idx + 1
        for candidate_idx in range(len(pts) - 1, curr_idx, -1):
            if _segment_is_clear(
                pts[curr_idx],
                pts[candidate_idx],
                obstacles,
                req_clearance,
                b_min,
                b_max,
                max_alt,
            ):
                next_idx = candidate_idx
                break
        smoothed.append(pts[next_idx])
        curr_idx = next_idx

    while len(smoothed) > 30:
        del smoothed[1]

    return [[round(float(c), 4) for c in p] for p in smoothed]


def _astar_single_route(
    constraints: dict,
    obstacles: list[dict],
    existing_routes: list[list[list[float]]],
    clearance_weight: float = 0.0,
    corridor_bias: str = "auto",
    grid_step: float = 0.5,
) -> list[list[float]] | None:
    """Runs fast 3D 26-connected A* with clearance rewards and repulsion from existing routes."""
    start = np.asarray(constraints["start"], dtype=float)
    goal = np.asarray(constraints["goal"], dtype=float)
    b_min = np.asarray(constraints["bounds"]["min"], dtype=float)
    b_max = np.asarray(constraints["bounds"]["max"], dtype=float).copy()
    max_alt = float(constraints["max_altitude"])
    req_clearance = float(constraints["clearance"])

    b_max[2] = min(b_max[2], max_alt)

    def build_axis(lo: float, hi: float, s_val: float, g_val: float) -> np.ndarray:
        base = list(np.arange(lo, hi + 1e-9, grid_step))
        for v in (s_val, g_val):
            if lo - TOLERANCE <= v <= hi + TOLERANCE:
                base.append(float(v))
        return np.asarray(sorted(set(round(x, 5) for x in base)), dtype=float)

    xs = build_axis(b_min[0], b_max[0], start[0], goal[0])
    ys = build_axis(b_min[1], b_max[1], start[1], goal[1])
    zs = build_axis(b_min[2], b_max[2], start[2], goal[2])

    nx, ny, nz = len(xs), len(ys), len(zs)
    grid_pts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)

    clearance_grid = np.full((nx, ny, nz), np.inf, dtype=float)
    for obs in obstacles:
        o_min = np.asarray(obs["min"], dtype=float)
        o_max = np.asarray(obs["max"], dtype=float)
        clamped = np.clip(grid_pts, o_min, o_max)
        dists = np.linalg.norm(grid_pts - clamped, axis=-1)
        clearance_grid = np.minimum(clearance_grid, dists)

    blocked = clearance_grid < req_clearance - TOLERANCE

    penalty_grid = np.zeros((nx, ny, nz), dtype=float)
    for route in existing_routes:
        r_pts = sample_route_points(route, step=0.5)
        for rp in r_pts:
            dists = np.linalg.norm(grid_pts - rp, axis=-1)
            mask = dists < 2.2
            penalty_grid[mask] += 6.0 * (2.2 - dists[mask])

    mid_y = 0.5 * (b_min[1] + b_max[1])
    if corridor_bias == "+y":
        penalty_grid += np.maximum(0.0, mid_y - grid_pts[:, :, :, 1]) * 1.5
    elif corridor_bias == "-y":
        penalty_grid += np.maximum(0.0, grid_pts[:, :, :, 1] - mid_y) * 1.5
    elif corridor_bias == "top":
        penalty_grid += np.maximum(0.0, (b_max[2] * 0.6) - grid_pts[:, :, :, 2]) * 1.5

    def find_idx(pt: np.ndarray) -> tuple[int, int, int]:
        return (
            int(np.argmin(np.abs(xs - pt[0]))),
            int(np.argmin(np.abs(ys - pt[1]))),
            int(np.argmin(np.abs(zs - pt[2]))),
        )

    s_idx = find_idx(start)
    g_idx = find_idx(goal)
    blocked[s_idx] = False
    blocked[g_idx] = False

    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    g_score = {s_idx: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    open_heap = [(float(np.linalg.norm(goal - start)), 0.0, s_idx)]
    closed = set()
    expansions = 0

    while open_heap and expansions < 15000:
        _, curr_g, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        expansions += 1

        if curr == g_idx:
            path = [goal.tolist()]
            node = curr
            while node in came_from:
                node = came_from[node]
                if node == s_idx:
                    break
                path.append([float(xs[node[0]]), float(ys[node[1]]), float(zs[node[2]])])
            path.append(start.tolist())
            path.reverse()
            return smooth_waypoints(path, constraints, obstacles)

        closed.add(curr)
        cx, cy, cz = curr
        curr_pt = grid_pts[cx, cy, cz]

        for dx, dy, dz in neighbors:
            nx_i, ny_i, nz_i = cx + dx, cy + dy, cz + dz
            if not (0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz):
                continue
            nxt = (nx_i, ny_i, nz_i)
            if nxt in closed or blocked[nx_i, ny_i, nz_i]:
                continue

            nxt_pt = grid_pts[nx_i, ny_i, nz_i]
            if not _edge_is_clear_fast(curr_pt, nxt_pt, obstacles, req_clearance):
                continue

            step_dist = float(np.linalg.norm(nxt_pt - curr_pt))
            clr = float(clearance_grid[nx_i, ny_i, nz_i])
            clr_cost = (clearance_weight / max(clr, 0.1)) * step_dist if math.isfinite(clr) else 0.0
            pen_cost = float(penalty_grid[nx_i, ny_i, nz_i]) * step_dist

            tentative_g = curr_g + step_dist + clr_cost + pen_cost
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                came_from[nxt] = curr
                h = float(np.linalg.norm(goal - nxt_pt))
                heapq.heappush(open_heap, (tentative_g + h, tentative_g, nxt))

    return None


def generate_candidate_routes(
    constraints: dict,
    obstacles: list[dict],
    existing_valid_routes: list[list[list[float]]],
    strategy: str = "balanced",
    clearance_weight: float = 0.0,
    corridor_bias: str = "auto",
) -> list[list[list[float]]]:
    """
    Generates up to 3 distinct candidate routes in one planning attempt.
    """
    candidates: list[list[list[float]]] = []
    known = list(existing_valid_routes)

    biases = [corridor_bias, "+y", "-y", "top"] if corridor_bias == "auto" else [corridor_bias]
    weight = 2.5 if strategy == "high_clearance" and clearance_weight == 0.0 else clearance_weight

    for bias in biases:
        if len(known) >= 3:
            break
        route = _astar_single_route(
            constraints=constraints,
            obstacles=obstacles,
            existing_routes=known,
            clearance_weight=weight,
            corridor_bias=bias,
        )
        if route is not None:
            if all(are_routes_distinct(route, prev) for prev in known):
                candidates.append(route)
                known.append(route)

    return candidates