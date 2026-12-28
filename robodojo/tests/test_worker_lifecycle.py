"""No Kit imports, EULA prompts or graphics hardware needed."""

import asyncio
import os
import random
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ADAPTER = Path(__file__).resolve().parents[1] / "adapter.py"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    module = runpy.run_path(str(ADAPTER))
    factory = module["make_world"]
    scratch = tmp_path / "worker"
    scratch.mkdir()
    seed = tmp_path / "shared"
    shader = seed / "test-key" / "cache" / "shader"
    shader.parent.mkdir(parents=True)
    shader.write_bytes(b"compiled")
    (tmp_path / "env_cfg").mkdir()
    (tmp_path / "env_cfg/arx_x5.yml").touch()
    monkeypatch.setenv("ROBODOJO_ROOT", str(tmp_path))
    monkeypatch.delenv("ROBODOJO_EXTS", raising=False)
    monkeypatch.setenv("CHAMBER_WORKER_SCRATCH", str(scratch))
    monkeypatch.setenv("ROBODOJO_SHADER_SEED", str(seed))
    monkeypatch.setenv("ROBODOJO_SHADER_KEY", "test-key")
    monkeypatch.setenv("ROBODOJO_KIT_ARGS", "")
    monkeypatch.setenv("CUDA_CACHE_PATH", "previous")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    monkeypatch.setenv("ACCEPT_EULA", "Y")
    monkeypatch.setenv("PXR_WORK_THREAD_LIMIT", "8")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.chdir(tmp_path)
    state = SimpleNamespace(factory=factory, events=[], seed=shader, fail=False)

    class Launcher:
        def __init__(self, **kwargs):
            state.flags = kwargs["kit_args"].split()
            state.root = Path(state.flags[state.flags.index("--portable-root") + 1])
            state.cuda = os.environ["CUDA_CACHE_PATH"]
            self.app = self

        def close(self, skip_cleanup):
            assert skip_cleanup
            state.events.append(("app", state.root.exists()))

    def environment(root, task_name, app, num_envs, *, record_video):
        state.video = record_video
        if state.fail:
            raise RuntimeError("startup")
        return SimpleNamespace(
            close=lambda: state.events.append(("env", state.root.exists()))
        )

    for name, stub in {
        "curobo": SimpleNamespace(),
        "env.camera_manager.capture.render_sync": SimpleNamespace(
            zero_delay_kit_args=lambda: ""
        ),
        "isaaclab.app": SimpleNamespace(AppLauncher=Launcher),
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setitem(factory.__globals__, "_environment", environment)
    monkeypatch.setitem(factory.__globals__, "_cache_reward_reads", lambda env: None)
    return state


@pytest.mark.parametrize(
    "root", [None, "", "  ", "absent", "env_cfg/arx_x5.yml", "worker"]
)
def test_invalid_checkout_fails_before_kit(runtime, monkeypatch, tmp_path, root):
    if root is None:
        monkeypatch.delenv("ROBODOJO_ROOT")
    else:
        monkeypatch.setenv("ROBODOJO_ROOT", root)
    with pytest.raises(RuntimeError, match="ROBODOJO_ROOT") as exc:
        runtime.factory("demo", isolate_shader_cache=True)
    assert "env_cfg/arx_x5.yml" in str(exc.value)
    assert Path.cwd() == tmp_path and not hasattr(runtime, "flags")
    assert not list((tmp_path / "worker").iterdir())


def test_curobo_version_preflight_precedes_kit(runtime, monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "curobo")
    message = "setuptools-scm was unable to detect version for /src/curobo."
    (tmp_path / "curobo.py").write_text(f"raise LookupError({message!r})")
    with pytest.raises(
        RuntimeError, match="SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO"
    ) as exc:
        runtime.factory("demo", isolate_shader_cache=True)
    assert isinstance(exc.value.__cause__, LookupError)
    assert str(exc.value.__cause__) == message
    assert not hasattr(runtime, "flags")
    assert not list((tmp_path / "worker").iterdir())


def test_late_curobo_version_error_reaches_worker_stderr(runtime, monkeypatch, capsys):
    # Simulate a package that is not discoverable until Kit adds its paths.
    monkeypatch.delitem(sys.modules, "curobo")
    monkeypatch.setattr(
        runtime.factory.__globals__["importlib"].util, "find_spec", lambda name: None
    )
    error = LookupError("setuptools-scm was unable to detect version for /src/cuRobo.")
    monkeypatch.setitem(
        runtime.factory.__globals__, "_environment", Mock(side_effect=error)
    )
    with pytest.raises(RuntimeError, match="cuRobo") as exc:
        runtime.factory("demo", isolate_shader_cache=True)
    assert exc.value.__cause__ is error
    assert "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO" in capsys.readouterr().err
    assert runtime.events == [("app", False)]


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'omni.kit.usd'"),
        RuntimeError("Could not resolve isaacsim.asset.importer.urdf-2.4.31"),
    ],
)
def test_kit_extension_diagnostic_preserves_cause(runtime, monkeypatch, error):
    monkeypatch.setattr(
        sys.modules["isaaclab.app"], "AppLauncher", Mock(side_effect=error)
    )
    argv = sys.argv
    with pytest.raises(RuntimeError, match="ROBODOJO_EXTS") as exc:
        runtime.factory("demo", isolate_shader_cache=True)
    assert exc.value.__cause__ is error
    assert "Isaac Lab" in str(exc.value)
    assert "isaacsim.asset.importer.urdf" in str(exc.value)
    assert sys.argv is argv and os.environ["CUDA_CACHE_PATH"] == "previous"
    assert not list(Path(os.environ["CHAMBER_WORKER_SCRATCH"]).iterdir())


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA setup failed"),
        ModuleNotFoundError("No module named 'isaaclab'"),
        LookupError("cuRobo planner not found"),
        LookupError("setuptools-scm was unable to detect version for /src/other."),
    ],
)
def test_unrelated_startup_errors_propagate(runtime, monkeypatch, error):
    monkeypatch.setattr(
        sys.modules["isaaclab.app"], "AppLauncher", Mock(side_effect=error)
    )
    with pytest.raises(type(error)) as exc:
        runtime.factory("demo")
    assert exc.value is error


def test_local_extension_folder_reaches_kit(runtime, monkeypatch, tmp_path):
    extensions = tmp_path / "extensions"
    extensions.mkdir()
    monkeypatch.setenv("ROBODOJO_EXTS", str(extensions))
    world = runtime.factory("demo")
    try:
        assert runtime.flags[runtime.flags.index("--ext-folder") + 1] == str(extensions)
    finally:
        world.close()


def test_isolation_and_teardown_order(runtime):
    roots = []
    for _ in range(2):
        world = runtime.factory("demo", isolate_shader_cache=True)
        roots.append(runtime.root)
        assert Path(runtime.cuda).parent == runtime.root
        assert (runtime.root / "cache/shader").read_bytes() == b"compiled"
        (runtime.root / "cache/shader").write_bytes(b"worker")
        assert not runtime.video
        world.close()
        world.close()
        assert not runtime.root.exists()
        assert os.environ["CUDA_CACHE_PATH"] == "previous"
    assert roots[0] != roots[1]
    assert runtime.seed.read_bytes() == b"compiled"
    assert runtime.events == [("env", True), ("app", False)] * 2


def test_cache_removed_before_immediate_exit(runtime, monkeypatch):
    def immediate_exit(self, skip_cleanup):
        assert skip_cleanup
        assert runtime.events == [("env", True)]
        assert not runtime.root.exists()
        assert os.environ["CUDA_CACHE_PATH"] == "previous"
        raise SystemExit

    monkeypatch.setattr(
        sys.modules["isaaclab.app"].AppLauncher, "close", immediate_exit
    )
    world_type = runtime.factory.__globals__["RoboDojoWorld"]
    world = world_type("demo", isolate_shader_cache=True)
    assert runtime.root.is_dir()
    with pytest.raises(SystemExit):
        world.close()


def test_missing_layouts_identifies_task_and_bank(runtime):
    world = runtime.factory("lift_pot")
    world.env.seed_manager = SimpleNamespace(seed_list=[])
    bank = Path(os.environ["ROBODOJO_ROOT"]) / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
    try:
        with pytest.raises(RuntimeError, match="lift_pot") as exc:
            world.reset_batch([0])
        assert str(bank) in str(exc.value)
    finally:
        world.close()


@pytest.fixture
def layout_world(runtime, monkeypatch):
    class UnStableError(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "utils.cluttered_generator",
        SimpleNamespace(UnStableError=UnStableError),
    )
    world = runtime.factory("make_toast")
    env = world.env
    env.seed_manager = SimpleNamespace(seed_list=list(range(30)))
    env.rejected = {0, 2}
    env.calls = []

    def reset(seed, options):
        random.seed(seed[0])
        env.calls.append(seed)
        env.unstable_envs = set()
        env.success = [s not in env.rejected for s in seed]
        env.end_flag = [not ok for ok in env.success]
        env.support_checked = [False] * len(seed)
        if not any(env.success):
            raise UnStableError

    env.reset = reset
    env.run_reward = lambda: None
    world._observe = lambda render=True: [
        {"proprio": [0] * 14} for _ in range(world.num_envs)
    ]
    try:
        yield world
    finally:
        world.close()


def test_first_valid_layouts_are_stable_across_order_and_wrap(layout_world):
    world = layout_world
    before = random.getstate()
    assert world.reset(1)["info"] == {"seed": 1, "layout_index": 1, "layout": 3}
    assert random.getstate() == before
    assert world.env.calls == [[0], [1], [2], [3]]
    assert world.reset(25)["info"]["layout"] == 1
    assert world.reset(24)["info"]["layout"] == 26
    assert world.reset(1)["info"]["layout"] == 3


def test_mixed_batch_skips_rejected_lanes_and_respects_filtered_bank(layout_world):
    world = layout_world
    world.num_envs = 2
    world.env.seed_manager.seed_list = [0, 1, 2, 8, 9]
    obs = world.reset_batch([1, 0])
    assert [o["info"]["layout"] for o in obs] == [8, 1]
    with pytest.raises(RuntimeError, match="exhausted"):
        world.reset_batch([2, 3])


def test_duplicate_bank_id_cannot_fill_two_slots(layout_world):
    layout_world.env.seed_manager.seed_list = [1, 1]
    with pytest.raises(RuntimeError, match="duplicate physical layout"):
        layout_world.reset(1)


def test_rejected_support_discard_is_replaced_before_policy_reset(layout_world):
    world = layout_world
    world.task_name = "make_kong"
    env = world.env
    env.check_support_arm_stable = lambda: None
    env.step_lim = 3

    def discard(holds, env_idx_list):
        assert len(holds) == 1 and env_idx_list == [0]
        env.support_checked[0] = True
        if env.calls[-1] == [1]:
            env.unstable_envs.add(0)

    env.take_action_batch = discard
    assert world.reset(0)["info"]["layout"] == 3
    assert env.calls == [[0], [1], [2], [3], [3]]
    assert env.support_checked == [False]


def test_public_detail_keeps_scene_goal_and_excludes_private_info(runtime):
    instruction = runtime.factory.__globals__["_instruction"]
    goal = "Pick up two slices of bread."
    detail = "Fully open both grippers and return both arms to their initial poses."
    raw = {
        "instruction": goal,
        "extra_info": {"detailed_instruction": detail, "hidden": 42},
    }
    assert instruction(raw) == f"{goal}\n\n{detail}"
    assert instruction({"instruction": goal}) == goal


def test_failed_start_cleanup_and_original_defaults(runtime, capsys):
    runtime.fail = True
    with pytest.raises(RuntimeError, match="startup"):
        runtime.factory("demo", isolate_shader_cache=True)
    assert "RuntimeError: startup" in capsys.readouterr().err
    assert not runtime.root.exists()
    assert runtime.events == [("app", False)]
    runtime.fail = False
    world = runtime.factory("demo", record_video=True)
    assert runtime.video
    assert runtime.cuda == "previous"
    assert runtime.root == Path.cwd() / "kit"
    world.close()


def test_failed_start_flushes_traceback_before_immediate_exit(
    runtime, monkeypatch, capsys
):
    def immediate_exit(self, skip_cleanup):
        assert skip_cleanup
        raise SystemExit(0)

    monkeypatch.setattr(
        sys.modules["isaaclab.app"].AppLauncher, "close", immediate_exit
    )
    runtime.fail = True
    with pytest.raises(SystemExit):
        runtime.factory("demo", isolate_shader_cache=True)
    assert "RuntimeError: startup" in capsys.readouterr().err
    assert not runtime.root.exists()


def test_environment_stubs_missing_client_server(tmp_path, monkeypatch):
    module = runpy.run_path(str(ADAPTER))
    monkeypatch.setattr(module["importlib"].util, "find_spec", lambda name: None)
    for mod in ("client_server", "client_server.ws", "client_server.ws.model_client"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(OmegaConf=None))

    def fail_after_stub(*args, **kwargs):
        raise RuntimeError("reached_eval_env")

    monkeypatch.setitem(
        sys.modules,
        "src.eval_client",
        SimpleNamespace(eval_env=SimpleNamespace(WsModelClient=None)),
    )
    monkeypatch.setitem(
        sys.modules,
        "task.RoboDojo.task_registry",
        SimpleNamespace(task_config_path=fail_after_stub),
    )
    monkeypatch.setitem(
        sys.modules,
        "utils.load_file",
        SimpleNamespace(load_yaml=fail_after_stub),
    )
    monkeypatch.setitem(
        sys.modules,
        "utils.pipeline_utils",
        SimpleNamespace(
            process_config=fail_after_stub, process_randomization=fail_after_stub
        ),
    )
    with pytest.raises(RuntimeError, match="reached_eval_env"):
        module["_environment"](tmp_path, "align_blocks", object(), 1)
    assert (
        sys.modules["client_server.ws.model_client"].WsModelClient
        is module["_LocalPolicy"]
    )


def test_recording_flags_preserve_capture(runtime):
    cfg = {"save_video": True, "debug_video": True, "observation": {"collect_freq": 30}}
    recording = runtime.factory.__globals__["_recording"]
    recording(cfg, False)
    assert cfg == {
        "save_video": False,
        "debug_video": False,
        "observation": {"collect_freq": 30},
    }
    recording(cfg, True)
    assert cfg["save_video"] and cfg["debug_video"]


def test_conflicting_root_fails_before_launch(runtime, monkeypatch):
    monkeypatch.setenv("ROBODOJO_KIT_ARGS", "--portable-root /shared")
    with pytest.raises(ValueError, match="conflicts"):
        runtime.factory("demo", isolate_shader_cache=True)
    assert runtime.events == []
    assert os.environ["CUDA_CACHE_PATH"] == "previous"
    assert not list(Path(os.environ["CHAMBER_WORKER_SCRATCH"]).iterdir())


def test_failed_lane_binding_cleans_cache_before_app_close(runtime):
    with pytest.raises(AttributeError, match="scene_manager"):
        runtime.factory("demo", isolate_shader_cache=True, isolation=object())
    assert runtime.events == [("env", True), ("app", False)]
    assert not runtime.root.exists()


def test_same_gpu_boot_gate_covers_cache_preparation(tmp_path):
    from chamber.engines.isaacsim.kit import worker_shader_cache
    from chamber.rollout.single_pool import BootGate

    async def run():
        gate = BootGate(1)
        live = set()
        roots = []
        other_gpu = asyncio.Event()

        async def start(gpu):
            async with gate.hold(SimpleNamespace(gpu_indices=[gpu])):
                assert gpu not in live
                live.add(gpu)
                env = {"CHAMBER_WORKER_SCRATCH": str(tmp_path)}
                with worker_shader_cache(environ=env) as root:
                    roots.append(root)
                    if len(live) == 2:
                        other_gpu.set()
                    await other_gpu.wait()
                    await asyncio.sleep(0)
                live.remove(gpu)

        await asyncio.gather(start(0), start(0), start(1))
        assert len(set(roots)) == 3
        assert all(not root.exists() for root in roots)

    asyncio.run(asyncio.wait_for(run(), 3))
