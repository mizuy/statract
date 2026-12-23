#!/usr/bin/env bash
# Check the example analysis with Lean, export the plan, and run it with statract.
set -euo pipefail
cd "$(dirname "$0")"
lake build
lake exe export > plans/bleeding.json
cd ..
uv run python formal/executor/run.py formal/plans/bleeding.json --demo --out formal/out
