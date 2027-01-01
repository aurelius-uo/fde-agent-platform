#!/usr/bin/env python3
"""Run the golden eval set and print measured results as JSON."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evals import run_evals  # noqa: E402
from app.main import agent  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(run_evals(agent), indent=2))
