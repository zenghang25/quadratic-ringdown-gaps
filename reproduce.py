"""Regenerate the manuscript's tables, empirical checks and figures from the included extracts."""
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

root = Path(__file__).resolve().parent
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
for program in ("pilot.py", "profile_check.py", "experiment.py", "search_check.py",
                "coherent_injections.py", "model_diagnostics.py", "excitation_sensitivity.py",
                "sector_holdout.py", "offgrid_calibration.py", "extended_checks.py", "overtone442.py",
                "make_figures.py", "verify_identities.py"):
    print(f"Running {program}", flush=True)
    subprocess.run([sys.executable, str(root / "repro" / program)], cwd=root, env=env, check=True)

# Keep the exact executing interpreter even when another Python patch release
# produces identical numerical records. This file describes this run only.
runtime = {"implementation": platform.python_implementation(), "python": platform.python_version(),
           "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")}}
(root / "RUN_ENVIRONMENT.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
