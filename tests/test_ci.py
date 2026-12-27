"""The Hub PR checks run without a simulator or a push trigger."""

from pathlib import Path

import yaml


def test_cpu_ci():
    path = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"pull_request", "workflow_dispatch"}
    job = workflow["jobs"]["test"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "git+https://github.com/tsinghua-fib-lab/chamber.git" in commands
    assert "ruff check ." in commands and "pytest -q" in commands
    assert "CHAMBER_REGISTRY=$PWD chamber datasets registry --check" in commands
