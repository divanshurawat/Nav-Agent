import argparse
import json
from pathlib import Path
import sys
from dotenv import load_dotenv
from src.agent import build_error_result, run_navigation_agent, validate_against_schema
from src.llm_client import LLMClient


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="VAVETEK Autonomous 3D Navigation AI Agent")
    parser.add_argument("--scene", required=True, help="Path to scene JSON file")
    parser.add_argument("--request", required=True, help="Natural language navigation request")
    parser.add_argument("--out", required=True, help="Output result JSON file path")
    parser.add_argument("--session", required=False, default=None, help="Optional session state JSON path")
    args = parser.parse_args()

    scene_path = Path(args.scene)
    out_path = Path(args.out)
    session_path = Path(args.session) if args.session else None
    log_path = Path("logs") / f"{out_path.stem}.jsonl"

    scene_id = scene_path.stem if scene_path.exists() else "unknown"

    try:
        if not scene_path.exists():
            raise ValueError(f"Scene file not found: {scene_path}")

        llm_client = LLMClient()
        result = run_navigation_agent(
            scene_path=scene_path,
            request_text=args.request,
            session_path=session_path,
            log_path=log_path,
            llm_client=llm_client,
        )
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        result = build_error_result(scene_id, args.request, "MALFORMED_INPUT", str(exc))
    except RuntimeError as exc:
        msg = str(exc)
        err_code = "TOOL_FAILURE" if "Tool '" in msg else "LLM_FAILURE"
        result = build_error_result(scene_id, args.request, err_code, msg)
    except Exception as exc:
        result = build_error_result(scene_id, args.request, "OTHER", str(exc))

    # Guarantee schema compliance before writing
    validate_against_schema(result)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())