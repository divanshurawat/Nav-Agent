import numpy as np
from src.geometry import TOLERANCE, compute_min_clearance, compute_route_length


def validate_route(waypoints: list[list[float]], constraints: dict, obstacles: list[dict]) -> dict:
    """
    Validates a route against all scene constraints.
    Returns a dict with status ('valid'/'invalid'), computed metrics, and failed_checks.
    """
    failed_checks = []

    if not waypoints or len(waypoints) < 2 or len(waypoints) > 30:
        return {
            "status": "invalid",
            "length_m": 0.0,
            "min_clearance_m": 0.0,
            "checks": {
                "obstacle_clearance": False,
                "bounds": False,
                "altitude": False,
                "distance": False,
            },
            "failed_checks": ["bounds"],
        }

    pts = np.asarray(waypoints, dtype=float)
    start = np.asarray(constraints["start"], dtype=float)
    goal = np.asarray(constraints["goal"], dtype=float)
    b_min = np.asarray(constraints["bounds"]["min"], dtype=float)
    b_max = np.asarray(constraints["bounds"]["max"], dtype=float)
    max_alt = float(constraints["max_altitude"])
    max_dist = float(constraints["max_distance"])
    req_clearance = float(constraints["clearance"])

    # 1. Bounds check (start/goal match + every point inside [b_min, b_max])
    endpoints_ok = (
        np.linalg.norm(pts[0] - start) <= TOLERANCE
        and np.linalg.norm(pts[-1] - goal) <= TOLERANCE
    )
    inside_bounds = bool(
        np.all(pts >= b_min - TOLERANCE) and np.all(pts <= b_max + TOLERANCE) and endpoints_ok
    )
    if not inside_bounds:
        failed_checks.append("bounds")

    # 2. Altitude check (z <= max_altitude)
    altitude_ok = bool(np.all(pts[:, 2] <= max_alt + TOLERANCE))
    if not altitude_ok:
        failed_checks.append("altitude")

    # 3. Distance check
    length_m = compute_route_length(waypoints)
    distance_ok = bool(length_m <= max_dist + TOLERANCE)
    if not distance_ok:
        failed_checks.append("distance")

    # 4. Obstacle clearance check
    min_clearance_m = compute_min_clearance(waypoints, obstacles)
    clearance_ok = bool(min_clearance_m >= req_clearance - TOLERANCE)
    if not clearance_ok:
        failed_checks.append("obstacle_clearance")

    is_valid = len(failed_checks) == 0
    return {
        "status": "valid" if is_valid else "invalid",
        "length_m": round(length_m, 3),
        "min_clearance_m": round(min_clearance_m, 3),
        "raw_length_m": length_m,
        "raw_min_clearance_m": min_clearance_m,
        "checks": {
            "obstacle_clearance": clearance_ok,
            "bounds": inside_bounds,
            "altitude": altitude_ok,
            "distance": distance_ok,
        },
        "failed_checks": failed_checks,
    }


def rank_routes(valid_routes: list[dict], preference: str) -> list[dict]:
    """
    Ranks valid routes according to Section 4 tie-breaking rules:
    - Primary values within 0.001 m are treated as tied (bucketed to 3 decimals).
    - Secondary metric breaks ties.
    - Fewer waypoints breaks remaining ties.
    - Lexicographic waypoint order breaks final ties.
    """

    def sort_key(r: dict):
        len_bucket = round(r["raw_length_m"], 3)
        clr_bucket = round(r["raw_min_clearance_m"], 3)
        if preference == "clearance":
            return (-clr_bucket, len_bucket, len(r["waypoints"]), r["waypoints"])
        # Default: 'shortest'
        return (len_bucket, -clr_bucket, len(r["waypoints"]), r["waypoints"])

    sorted_routes = sorted(valid_routes, key=sort_key)
    for idx, r in enumerate(sorted_routes, start=1):
        r["id"] = f"R{idx}"
        r["rank"] = idx
    return sorted_routes