"""Run the Hub CPU checks on main, pull requests and manual dispatch."""

from pathlib import Path

import yaml


def test_cpu_ci():
    path = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["on"]["push"] == {"branches": ["main"]}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["test"]
    assert job.get("permissions", workflow["permissions"]) == {"contents": "read"}
    actions = [step for step in job["steps"] if "uses" in step]
    assert [step["uses"] for step in actions] == [
        "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803",
        "astral-sh/setup-uv@08807647e7069bb48b6ef5acd8ec9567f424441b",
    ]
    assert actions[0]["with"]["persist-credentials"] == "false"
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "git+https://github.com/tsinghua-fib-lab/chamber.git" in commands
    assert "ruff check ." in commands and "pytest -q" in commands
    assert "CHAMBER_REGISTRY=$PWD chamber datasets registry --check" in commands
