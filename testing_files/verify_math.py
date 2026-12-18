import json

import sys
from pathlib import Path

# Resolve project root (parent of testing_files/)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry import are_routes_distinct
from src.validator import validate_route

with open("src/datasets/case_a.json") as f:
    scene = json.load(f)

with open("src/examples/sample_result_case_a.json") as f:
    sample = json.load(f)

for r in sample["routes"]:
    res = validate_route(r["waypoints"], scene, scene["obstacles"])
    print(r["id"], "Expected:", r["length_m"], r["min_clearance_m"], "| Got:", res["length_m"], res["min_clearance_m"], res["status"])

x1 = sample["rejected_routes"][0]["waypoints"]
print("X1 validation:", validate_route(x1, scene, scene["obstacles"]))

r1 = sample["routes"][0]["waypoints"]
r2 = sample["routes"][1]["waypoints"]
r3 = sample["routes"][2]["waypoints"]
print("R1 vs R2 distinct:", are_routes_distinct(r1, r2))
print("R1 vs R3 distinct:", are_routes_distinct(r1, r3))
print("R2 vs R3 distinct:", are_routes_distinct(r2, r3))