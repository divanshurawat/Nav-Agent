import json
from pathlib import Path
import re
from src.geometry import are_routes_distinct
from src.planner import check_feasibility, generate_candidate_routes
from src.validator import validate_route

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "update_constraints",
            "description": (
                "Update active navigation constraints or preference based on the user's request. "
                "Only pass fields that the user explicitly asked to change; untouched fields remain preserved."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "clearance"],
                        "description": "Optimization goal: 'shortest' distance or greatest 'clearance'.",
                    },
                    "max_altitude": {
                        "type": "number",
                        "description": "New maximum Z altitude cap in metres.",
                    },
                    "max_distance": {
                        "type": "number",
                        "description": "New maximum total route distance in metres.",
                    },
                    "clearance": {
                        "type": "number",
                        "description": "New minimum obstacle clearance in metres.",
                    },
                    "load_obstacles_from_case": {
                        "type": "string",
                        "description": (
                            "Whenever the user mentions another case (e.g. 'Use case B obstacles'), "
                            "pass 'case_b.json' (or the referenced case name) here to load its obstacles."
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feasibility",
            "description": (
                "Check whether a valid path can mathematically exist under the current constraints and obstacles. "
                "Always call this before planning or after changing obstacles/altitude/clearance."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_and_validate_routes",
            "description": (
                "Generate candidate 3D routes using deterministic A* search and validate every segment "
                "against bounds, altitude, distance, obstacle clearance, and distinctness (>= 1.5 m separation)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": ["balanced", "high_clearance"],
                        "description": "Use 'high_clearance' when preference is 'clearance', otherwise 'balanced'.",
                    },
                    "clearance_weight": {
                        "type": "number",
                        "description": "Weight for obstacle clearance reward (0.0 for shortest, 2.0-5.0 for clearance).",
                    },
                    "corridor_bias": {
                        "type": "string",
                        "enum": ["auto", "+y", "-y", "top"],
                        "description": "Directional bias to explore distinct corridors around obstacles. Prefer 'auto'.",
                    },
                },
                "required": ["strategy"],
            },
        },
    },
]


class ToolExecutor:
    def __init__(self, state: dict, scene_dir: Path, logger):
        self.state = state
        self.scene_dir = scene_dir
        self.logger = logger

    def execute_with_retry(self, tool_name: str, args: dict, max_retries: int = 3) -> dict:
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                result = self._dispatch(tool_name, args)
                self.logger(
                    {
                        "event": "tool_call",
                        "tool": tool_name,
                        "args": args,
                        "retry_attempt": attempt,
                        "outcome": "success",
                        "result_summary": result,
                    }
                )
                return result
            except Exception as exc:
                last_err = str(exc)
                self.logger(
                    {
                        "event": "tool_retry",
                        "tool": tool_name,
                        "args": args,
                        "retry_attempt": attempt,
                        "error": last_err,
                    }
                )
        raise RuntimeError(f"Tool '{tool_name}' failed after {max_retries} retries: {last_err}")

    def _dispatch(self, tool_name: str, args: dict) -> dict:
        if tool_name == "update_constraints":
            return self._tool_update_constraints(args)
        if tool_name == "check_feasibility":
            return self._tool_check_feasibility()
        if tool_name == "plan_and_validate_routes":
            return self._tool_plan_and_validate(args)
        raise ValueError(f"Unknown tool: {tool_name}")

    def _tool_update_constraints(self, args: dict) -> dict:
        c = self.state["constraints"]
        if args.get("preference") in ("shortest", "clearance"):
            self.state["preference"] = args["preference"]
        if args.get("max_altitude") is not None:
            c["max_altitude"] = float(args["max_altitude"])
        if args.get("max_distance") is not None:
            c["max_distance"] = float(args["max_distance"])
        if args.get("clearance") is not None:
            c["clearance"] = float(args["clearance"])

        case_ref = args.get("load_obstacles_from_case")
        if case_ref:
            target_file = self._resolve_case_file(case_ref)
            with open(target_file, encoding="utf-8") as f:
                other_scene = json.load(f)
            self.state["obstacles"] = other_scene["obstacles"]
            c["obstacle_ids"] = [o["id"] for o in other_scene["obstacles"]]
            if "id" in other_scene:
                self.state["scene_id"] = str(other_scene["id"])

        # Clear previously planned routes for this request when constraints change
        self.state["valid_routes"] = []
        self.state["rejected_routes"] = []
        self.state["feasibility"] = None
        return {
            "status": "updated",
            "preference": self.state["preference"],
            "constraints": c,
        }

    def _resolve_case_file(self, case_ref: str) -> Path:
        cleaned = case_ref.strip().lower()
        if cleaned.endswith(".json"):
            candidate = self.scene_dir / case_ref.strip()
            if candidate.exists():
                return candidate
        m = re.search(r"([a-z0-9_]+)$", cleaned)
        token = m.group(1) if m else cleaned
        for name in (f"case_{token}.json", f"{token}.json"):
            candidate = self.scene_dir / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not resolve scene file for '{case_ref}' in {self.scene_dir}")

    def _tool_check_feasibility(self) -> dict:
        res = check_feasibility(self.state["constraints"], self.state["obstacles"])
        self.state["feasibility"] = res
        return res

    def _tool_plan_and_validate(self, args: dict) -> dict:
        if self.state["attempts"] >= 12:
            return {"status": "budget_exhausted", "attempts": self.state["attempts"]}

        self.state["attempts"] += 1
        attempt_num = self.state["attempts"]

        strategy = args.get("strategy", "balanced")
        clearance_weight = float(args.get("clearance_weight", 0.0))
        corridor_bias = args.get("corridor_bias", "auto")

        existing_waypoints = [r["waypoints"] for r in self.state["valid_routes"]]
        # If no routes have been discovered yet in this request, always allow exploring all corridors
        effective_bias = "auto" if len(existing_waypoints) == 0 else corridor_bias

        candidates = generate_candidate_routes(
            constraints=self.state["constraints"],
            obstacles=self.state["obstacles"],
            existing_valid_routes=existing_waypoints,
            strategy=strategy,
            clearance_weight=clearance_weight,
            corridor_bias=effective_bias,
        )

        # If a specific single bias returned fewer than 3 total routes, sweep remaining corridors in the same attempt
        if effective_bias != "auto" and len(existing_waypoints) + len(candidates) < 3:
            extra = generate_candidate_routes(
                constraints=self.state["constraints"],
                obstacles=self.state["obstacles"],
                existing_valid_routes=existing_waypoints + candidates,
                strategy=strategy,
                clearance_weight=clearance_weight,
                corridor_bias="auto",
            )
            candidates.extend(extra)

        newly_valid = 0
        for idx, wps in enumerate(candidates, start=1):
            val = validate_route(wps, self.state["constraints"], self.state["obstacles"])
            self.logger(
                {
                    "event": "validation",
                    "attempt": attempt_num,
                    "candidate": idx,
                    "status": val["status"],
                    "length_m": val["length_m"],
                    "min_clearance_m": val["min_clearance_m"],
                    "failed_checks": val["failed_checks"],
                }
            )
            if val["status"] == "valid":
                if all(are_routes_distinct(wps, r["waypoints"]) for r in self.state["valid_routes"]):
                    val["waypoints"] = wps
                    self.state["valid_routes"].append(val)
                    newly_valid += 1
            else:
                rej_id = f"X{len(self.state['rejected_routes']) + 1}"
                self.state["rejected_routes"].append(
                    {
                        "id": rej_id,
                        "waypoints": wps,
                        "failed_checks": val["failed_checks"],
                    }
                )

        return {
            "attempt": attempt_num,
            "newly_valid_count": newly_valid,
            "total_distinct_valid_count": len(self.state["valid_routes"]),
            "valid_routes_summary": [
                {
                    "length_m": r["length_m"],
                    "min_clearance_m": r["min_clearance_m"],
                    "waypoints_count": len(r["waypoints"]),
                }
                for r in self.state["valid_routes"]
            ],
            "rejected_count": len(self.state["rejected_routes"]),
        }