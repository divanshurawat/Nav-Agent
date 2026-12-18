from datetime import datetime, timezone
import json
from pathlib import Path
import jsonschema
from src.tools import TOOL_SCHEMAS, ToolExecutor
from src.validator import rank_routes

SYSTEM_PROMPT = """/no_think
You are an autonomous 3D drone navigation agent.
Follow these exact steps using tools:
1. If the user asks to change ANY setting—such as 'Use case B obstacles' (pass load_obstacles_from_case="case_b.json"), altitude cap (max_altitude), distance limit (max_distance), clearance, or 'greatest clearance' (preference="clearance")—call `update_constraints` FIRST with ALL requested changes.
2. Call `check_feasibility`. If `feasible` is false, stop calling tools and explain why.
3. Call `plan_and_validate_routes` with `corridor_bias="auto"` (and `strategy="high_clearance"`, `clearance_weight=3.0` if preference is 'clearance').
4. Once `total_distinct_valid_count` reaches 3 (or feasibility is false), stop calling tools and write a concise final explanation quoting the exact `length_m` and `min_clearance_m` of R1."""


def load_schema() -> dict:
    root = Path(__file__).resolve().parents[1]
    for candidate in (
        root / "schema" / "result.schema.json",
        root / "src" / "schema" / "result.schema.json",
        root / "result.schema.json",
    ):
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("result.schema.json not found.")


def run_navigation_agent(
    scene_path: Path,
    request_text: str,
    session_path: Path | None,
    log_path: Path,
    llm_client,
) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_event(payload: dict):
        entry = {"ts": datetime.now(timezone.utc).isoformat(), **payload}
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(entry) + "\n")

    # 1. Load scene JSON
    with open(scene_path, encoding="utf-8") as f:
        scene = json.load(f)

    required_scene_keys = {"id", "bounds", "start", "goal", "max_altitude", "max_distance", "clearance", "obstacles"}
    if not isinstance(scene, dict) or not required_scene_keys.issubset(scene.keys()):
        raise ValueError("Malformed scene JSON: missing required fields.")

    # 2. Load existing session state if present, otherwise initialize from scene
    if session_path and session_path.exists():
        with open(session_path, encoding="utf-8") as sf:
            persisted = json.load(sf)
        state = {
            "scene_id": str(persisted.get("scene_id", scene["id"])),
            "preference": persisted.get("preference", scene.get("preference", "shortest")),
            "constraints": persisted["constraints"],
            "obstacles": persisted["obstacles"],
            "valid_routes": [],
            "rejected_routes": [],
            "attempts": 0,
            "feasibility": None,
        }
    else:
        state = {
            "scene_id": str(scene["id"]),
            "preference": scene.get("preference", "shortest"),
            "constraints": {
                "bounds": scene["bounds"],
                "start": scene["start"],
                "goal": scene["goal"],
                "max_altitude": scene["max_altitude"],
                "max_distance": scene["max_distance"],
                "clearance": scene["clearance"],
                "obstacle_ids": [o["id"] for o in scene["obstacles"]],
            },
            "obstacles": scene["obstacles"],
            "valid_routes": [],
            "rejected_routes": [],
            "attempts": 0,
            "feasibility": None,
        }

    executor = ToolExecutor(state=state, scene_dir=scene_path.parent, logger=log_event)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Active scene_id: {state['scene_id']}\n"
                f"Current preference: {state['preference']}\n"
                f"Current constraints: {json.dumps(state['constraints'])}\n"
                f"User request: {request_text}"
            ),
        },
    ]

    final_llm_text = ""
    for _ in range(16):
        msg = llm_client.chat(messages=messages, tools=TOOL_SCHEMAS)
        tool_calls = getattr(msg, "tool_calls", None)

        if not tool_calls:
            final_llm_text = (getattr(msg, "content", None) or "").strip()
            break

        messages.append(
            {
                "role": "assistant",
                "content": getattr(msg, "content", None) or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
            tool_out = executor.execute_with_retry(fn_name, parsed_args, max_retries=3)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_out),
                }
            )

    # Save updated session state if --session was provided
    if session_path:
        session_path.parent.mkdir(parents=True, exist_ok=True)
        with open(session_path, "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "scene_id": state["scene_id"],
                    "preference": state["preference"],
                    "constraints": state["constraints"],
                    "obstacles": state["obstacles"],
                },
                sf,
                indent=2,
            )

    result = _assemble_result(state, request_text, final_llm_text)
    log_event({"event": "decision_summary", "status": result["status"], "explanation": result["explanation"]})
    return result


def _assemble_result(state: dict, request_text: str, llm_explanation: str) -> dict:
    c = state["constraints"]
    constraints_applied = {
        "start": c["start"],
        "goal": c["goal"],
        "max_altitude": c["max_altitude"],
        "max_distance": c["max_distance"],
        "clearance": c["clearance"],
        "obstacle_ids": c["obstacle_ids"],
    }

    ranked = rank_routes(state["valid_routes"], state["preference"])[:3]
    formatted_routes = [
        {
            "id": r["id"],
            "rank": r["rank"],
            "waypoints": r["waypoints"],
            "length_m": r["length_m"],
            "min_clearance_m": r["min_clearance_m"],
            "validation": {
                "status": "valid",
                "checks": r["checks"],
            },
        }
        for r in ranked
    ]

    feas = state.get("feasibility")
    shortfall = None

    if len(formatted_routes) == 3:
        status = "ok"
    elif 1 <= len(formatted_routes) <= 2:
        status = "partial"
        if state["attempts"] >= 12:
            shortfall = {
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": f"Found {len(formatted_routes)} distinct valid route(s) before reaching the 12-attempt limit.",
            }
        else:
            shortfall = {
                "kind": "proven",
                "code": "FEWER_DISTINCT_ROUTES_EXIST",
                "reason": f"Only {len(formatted_routes)} distinct valid corridor(s) separated by >= 1.5 m exist under current constraints.",
            }
    elif feas and not feas.get("feasible", True):
        status = "infeasible"
        shortfall = {
            "kind": "proven",
            "code": feas.get("code", "WALL_SEPARATES_START_GOAL"),
            "reason": feas.get("reason", "No valid path exists between start and goal."),
        }
    else:
        status = "not_found"
        shortfall = {
            "kind": "budget_exhausted",
            "code": "SEARCH_BUDGET_EXHAUSTED",
            "reason": "No valid route was found within the 12-attempt planning budget.",
        }

    recommended_id = formatted_routes[0]["id"] if formatted_routes else None

    if formatted_routes:
        top = formatted_routes[0]
        metric_summary = (
            f"{top['id']} is recommended ({state['preference']}): "
            f"length {top['length_m']} m, minimum clearance {top['min_clearance_m']} m."
        )
        explanation = f"{llm_explanation} ({metric_summary})" if llm_explanation else metric_summary
    else:
        reason_text = shortfall["reason"] if shortfall else "No valid route found."
        explanation = f"{llm_explanation} ({reason_text})" if llm_explanation else reason_text

    result = {
        "schema_version": "1.0",
        "scene_id": state["scene_id"],
        "request": request_text,
        "status": status,
        "preference": state["preference"],
        "constraints_applied": constraints_applied,
        "routes": formatted_routes,
        "recommended_route_id": recommended_id,
        "attempts": state["attempts"],
        "max_attempts": 12,
        "explanation": explanation,
    }

    if state["rejected_routes"]:
        result["rejected_routes"] = state["rejected_routes"]
    if shortfall is not None:
        result["shortfall"] = shortfall

    return result


def build_error_result(scene_id: str, request_text: str, code: str, message: str) -> dict:
    return {
        "schema_version": "1.0",
        "scene_id": scene_id or "unknown",
        "request": request_text,
        "status": "error",
        "preference": None,
        "constraints_applied": None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": 0,
        "max_attempts": 12,
        "error": {"code": code, "message": message},
        "explanation": f"Execution failed with {code}: {message}",
    }


def validate_against_schema(result: dict):
    schema = load_schema()
    jsonschema.validate(instance=result, schema=schema)