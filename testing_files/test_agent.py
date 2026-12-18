import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import run_navigation_agent, validate_against_schema
from src.tools import ToolExecutor


def _resolve_scene(name: str) -> Path:
    for folder in (ROOT / "datasets", ROOT / "src" / "datasets"):
        p = folder / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {name} in datasets/ or src/datasets/")


class StubLLMClient:
    """Deterministic offline LLM stub emitting scripted tool calls."""

    def __init__(self, scripted_turns: list[dict]):
        self.turns = list(scripted_turns)
        self.idx = 0

    def chat(self, messages: list[dict], tools: list[dict]):
        if self.idx >= len(self.turns):
            return SimpleNamespace(content="Completed planning.", tool_calls=None)
        turn = self.turns[self.idx]
        self.idx += 1

        if "tool_calls" in turn:
            calls = []
            for i, tc in enumerate(turn["tool_calls"]):
                calls.append(
                    SimpleNamespace(
                        id=f"call_{self.idx}_{i}",
                        function=SimpleNamespace(
                            name=tc["name"],
                            arguments=json.dumps(tc.get("args", {})),
                        ),
                    )
                )
            return SimpleNamespace(content="", tool_calls=calls)

        return SimpleNamespace(content=turn.get("content", "Done."), tool_calls=None)


def test_1_successful_run_and_session_handoff(tmp_path):
    """Covers successful 3-route planning (Case A) and session-based replanning (Case B)."""
    scene_a = _resolve_scene("case_a.json")
    session_file = tmp_path / "session.json"
    log_a = tmp_path / "run_a.jsonl"

    stub_a = StubLLMClient(
        [
            {"tool_calls": [{"name": "check_feasibility"}]},
            {"tool_calls": [{"name": "plan_and_validate_routes", "args": {"strategy": "balanced"}}]},
            {"content": "Found 3 distinct routes for Case A and selected the shortest."},
        ]
    )

    res_a = run_navigation_agent(
        scene_path=scene_a,
        request_text="Find three routes and recommend the shortest.",
        session_path=session_file,
        log_path=log_a,
        llm_client=stub_a,
    )
    validate_against_schema(res_a)
    assert res_a["status"] == "ok"
    assert len(res_a["routes"]) == 3
    assert res_a["recommended_route_id"] == "R1"
    assert res_a["routes"][0]["length_m"] <= res_a["routes"][1]["length_m"]

    # Session follow-up: Case B obstacles + altitude cap 4m
    log_b = tmp_path / "run_b.jsonl"
    stub_b = StubLLMClient(
        [
            {
                "tool_calls": [
                    {
                        "name": "update_constraints",
                        "args": {"load_obstacles_from_case": "case B", "max_altitude": 4},
                    }
                ]
            },
            {"tool_calls": [{"name": "check_feasibility"}]},
            {"tool_calls": [{"name": "plan_and_validate_routes", "args": {"strategy": "balanced"}}]},
            {"content": "Replanned under Case B obstacles and 4 m altitude cap."},
        ]
    )

    res_b = run_navigation_agent(
        scene_path=scene_a,
        request_text="Use case B obstacles and limit altitude to 4 m.",
        session_path=session_file,
        log_path=log_b,
        llm_client=stub_b,
    )
    validate_against_schema(res_b)
    assert res_b["status"] == "ok"
    assert res_b["constraints_applied"]["max_altitude"] == 4.0
    assert res_b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert all(wp[2] <= 4.0 for r in res_b["routes"] for wp in r["waypoints"])


def test_2_invalid_route_rejected_and_retried(tmp_path):
    """Simulates generator returning an invalid route through O1 on attempt 1, then recovering on attempt 2."""
    scene_a = _resolve_scene("case_a.json")
    log_path = tmp_path / "retry.jsonl"

    stub = StubLLMClient(
        [
            {"tool_calls": [{"name": "check_feasibility"}]},
            {"tool_calls": [{"name": "plan_and_validate_routes", "args": {"strategy": "balanced"}}]},
            {"tool_calls": [{"name": "plan_and_validate_routes", "args": {"strategy": "balanced"}}]},
            {"content": "Rejected colliding route and found 3 valid alternatives."},
        ]
    )

    from src import planner as real_planner

    call_count = {"n": 0}

    def scripted_generator(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Direct line through obstacle O1 -> must be rejected by validator
            return [[[1, 5, 2], [9, 5, 2]]]
        return real_planner.generate_candidate_routes(*args, **kwargs)

    with patch("src.tools.generate_candidate_routes", side_effect=scripted_generator):
        res = run_navigation_agent(
            scene_path=scene_a,
            request_text="Find three routes and recommend the shortest.",
            session_path=None,
            log_path=log_path,
            llm_client=stub,
        )

    validate_against_schema(res)
    assert res["status"] == "ok"
    assert res["attempts"] == 2
    assert len(res["rejected_routes"]) == 1
    assert "obstacle_clearance" in res["rejected_routes"][0]["failed_checks"]


def test_3_infeasible_scene(tmp_path):
    """Covers Case C where a wall completely partitions start and goal."""
    scene_c = _resolve_scene("case_c.json")
    log_path = tmp_path / "infeasible.jsonl"

    stub = StubLLMClient(
        [
            {"tool_calls": [{"name": "check_feasibility"}]},
            {"content": "Scene C is infeasible because a full-span wall blocks all paths."},
        ]
    )

    res = run_navigation_agent(
        scene_path=scene_c,
        request_text="Find three routes.",
        session_path=None,
        log_path=log_path,
        llm_client=stub,
    )

    validate_against_schema(res)
    assert res["status"] == "infeasible"
    assert res["routes"] == []
    assert res["recommended_route_id"] is None
    assert res["shortfall"]["kind"] == "proven"
    assert res["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"


def test_4_malformed_input_cli(tmp_path):
    """Covers malformed scene JSON via CLI: writes valid error JSON and exits with code 0."""
    bad_scene = tmp_path / "bad_scene.json"
    bad_scene.write_text("{not valid json", encoding="utf-8")
    out_file = tmp_path / "error_out.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "--scene",
            str(bad_scene),
            "--request",
            "Find routes",
            "--out",
            str(out_file),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    validate_against_schema(data)
    assert data["status"] == "error"
    assert data["error"]["code"] == "MALFORMED_INPUT"


def test_5_simulated_tool_failure_and_bounded_retries(tmp_path):
    """Covers bounded 3-retry recovery and exhaustion raising RuntimeError -> TOOL_FAILURE."""
    scene_a = _resolve_scene("case_a.json")
    log_path = tmp_path / "tool_fail.jsonl"

    # Part A: Transient failure recovers on retry #2
    stub_recover = StubLLMClient(
        [
            {"tool_calls": [{"name": "check_feasibility"}]},
            {"tool_calls": [{"name": "plan_and_validate_routes", "args": {"strategy": "balanced"}}]},
            {"content": "Recovered after transient tool error."},
        ]
    )

    flaky_calls = {"n": 0}

    def flaky_check(*args, **kwargs):
        flaky_calls["n"] += 1
        if flaky_calls["n"] == 1:
            raise IOError("Simulated transient sensor/planner glitch")
        return {"feasible": True}

    with patch("src.tools.check_feasibility", side_effect=flaky_check):
        res_ok = run_navigation_agent(
            scene_path=scene_a,
            request_text="Find three routes.",
            session_path=None,
            log_path=log_path,
            llm_client=stub_recover,
        )
    validate_against_schema(res_ok)
    assert res_ok["status"] == "ok"
    assert flaky_calls["n"] == 2

    # Part B: Persistent tool failure stops after 3 retries
    stub_fail = StubLLMClient([{"tool_calls": [{"name": "check_feasibility"}]}])
    with patch("src.tools.check_feasibility", side_effect=IOError("Permanent tool crash")):
        with pytest.raises(RuntimeError, match="failed after 3 retries"):
            run_navigation_agent(
                scene_path=scene_a,
                request_text="Find three routes.",
                session_path=None,
                log_path=log_path,
                llm_client=stub_fail,
            )