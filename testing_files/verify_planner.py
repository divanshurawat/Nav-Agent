import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.planner import check_feasibility, generate_candidate_routes
from src.validator import rank_routes, validate_route

for case_name in ["case_a.json", "case_b.json", "case_c.json"]:
    with open(ROOT / "src" / "datasets" / case_name, encoding="utf-8") as f:
        scene = json.load(f)

    feas = check_feasibility(scene, scene["obstacles"])
    print(f"\n=== {case_name} | Feasibility: {feas} ===")
    if not feas["feasible"]:
        continue

    candidates = generate_candidate_routes(scene, scene["obstacles"], existing_valid_routes=[])
    valid = []
    for c in candidates:
        v = validate_route(c, scene, scene["obstacles"])
        if v["status"] == "valid":
            v["waypoints"] = c
            valid.append(v)

    ranked = rank_routes(valid, scene["preference"])
    for r in ranked:
        print(f"  {r['id']} (rank {r['rank']}): len={r['length_m']}m, clr={r['min_clearance_m']}m, pts={r['waypoints']}")