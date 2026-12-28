"""Exercise every Hub dataset's local worker environment without launching a simulator."""

import ast
import json
import os
from pathlib import Path
from string import Template

import pytest
from chamber.gpu.pool import GpuLease
from chamber.rollout.worker_spec import WorkerSpec, subprocess_worker_factory
from chamber.sdk.subprocess_env import _allowed
from chamber.spec.resolve import resolve_task

ROOT = Path(__file__).resolve().parents[1]
DATASETS = json.loads((ROOT / "registry.json").read_text())
CANARIES = {"OPENAI_API_KEY", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY"}
DYNAMIC_ADAPTER_ENVS = (
    "RUABENCH_KIT_CACHE",
    "RUABENCH_COMPILER_TMP_ROOT",
    "RUABENCH_BUFFER_DIR",
    "RUABENCH_TEXTURE_CACHE",
    "RUABENCH_SEED_CACHE_ROOT",
    "RUABENCH_OVERLAY",
    "RUABENCH_COLLECTION_STARTUP_TIMEOUT_S",
)


def _referenced_env_keys(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text())
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            is_env_call = (
                isinstance(fn, ast.Attribute)
                and (
                    (isinstance(fn.value, ast.Name) and fn.value.id == "os" and fn.attr == "getenv")
                    or (
                        isinstance(fn.value, ast.Attribute)
                        and fn.value.attr == "environ"
                        and fn.attr == "get"
                    )
                )
            )
            if (
                is_env_call
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "environ"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            keys.add(node.slice.value)
    return keys


@pytest.mark.parametrize("dataset", DATASETS, ids=lambda dataset: dataset["name"])
def test_worker_env_contract(dataset):
    task = resolve_task(ROOT / dataset["tasks"][0]["path"])
    assert task.meta.kind == "world"
    runtime = task.runtime
    paths = runtime.get("prepend_path", {})
    overrides = runtime.get("env", {})
    inputs = set(runtime.get("required_env", ()))
    for entries in paths.values():
        for entry in entries:
            inputs.update(Template(entry).get_identifiers())

    host = {key: f"/host/{key}" for key in inputs | paths.keys() | overrides.keys()}
    host.update({key: f"canary-{key}" for key in CANARIES})
    spec = WorkerSpec.from_task(task, sandbox="local")
    lease = GpuLease("lease", "trial", "policy", (), 0)
    worker = subprocess_worker_factory(base_env=host)(spec, lease, "worker")
    env = worker.env
    assert CANARIES.isdisjoint(env)
    for key in inputs | overrides.keys():
        assert env[key] == overrides.get(key, host[key])
    for key, entries in paths.items():
        expected = [Template(entry).substitute(host) for entry in entries]
        actual = env[key].split(os.pathsep)
        assert actual[: len(expected)] == expected
        assert host[key] in actual


def test_every_adapter_env_var_is_allowed_by_chamber():
    stripped = {}
    for py_path in sorted(ROOT.glob("*/*.py")):
        if py_path.parent.name == "tests":
            continue
        for key in sorted(_referenced_env_keys(py_path)):
            if not _allowed(key):
                stripped.setdefault(key, []).append(str(py_path.relative_to(ROOT)))
    for key in DYNAMIC_ADAPTER_ENVS:
        if not _allowed(key):
            stripped.setdefault(key, []).append("ruabench/adapter.py")
    assert stripped == {}, f"Chamber subprocess_env strips adapter env vars: {stripped}"


def test_ruabench_declares_verify_timeout_for_dynamic_finish():
    spec = WorkerSpec.from_task(
        ROOT / "ruabench/tasks/ruabench-pick-parcel-single", sandbox="local"
    )
    assert spec.verify_timeout_s == 900


def test_ruabench_declares_episode_timeout_for_long_rollouts():
    task = resolve_task(ROOT / "ruabench/tasks/ruabench-pick-parcel-single")
    assert task.runtime["episode_timeout_s"] == 1800
    assert WorkerSpec.from_task(task, sandbox="local").episode_timeout_s == 1800
