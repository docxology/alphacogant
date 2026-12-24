"""Regression checks for the installed-wheel smoke gate."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = ROOT / "scripts" / "smoke_installed.py"


def test_smoke_gate_has_no_optimizable_assertions() -> None:
    tree = ast.parse(SMOKE_SCRIPT.read_text(encoding="utf-8"))
    assertions = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assertions == []


def test_smoke_requirement_fails_under_python_optimization() -> None:
    command = (
        "import runpy; "
        f"module = runpy.run_path({str(SMOKE_SCRIPT)!r}); "
        "module['_require'](False, 'optimized smoke check failed')"
    )
    environment = dict(os.environ, PYTHONOPTIMIZE="1")
    result = subprocess.run(
        [sys.executable, "-O", "-c", command],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )
    assert result.returncode != 0
    assert "optimized smoke check failed" in result.stderr
