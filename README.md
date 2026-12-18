# Autonomous 3D Navigation AI Agent

An LLM-driven 3D drone navigation agent that interprets natural-language routing instructions, manages multi-turn session constraints, invokes deterministic 3D path-planning and exact geometric validation tools, self-corrects on invalid candidates, and outputs schema-validated JSON reports.

## 1. Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env