"""No Kit imports, EULA prompts or graphics hardware needed."""

import asyncio
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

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
    monkeypatch.setenv("ROBODOJO_ROOT", str(tmp_path))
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
        "env.camera_manager.capture.render_sync": SimpleNamespace(
            zero_delay_kit_args=lambda: ""
        ),
        "isaaclab.app": SimpleNamespace(AppLauncher=Launcher),
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setitem(factory.__globals__, "_environment", environment)
    monkeypatch.setitem(factory.__globals__, "_cache_reward_reads", lambda env: None)
    return state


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

    monkeypatch.setattr(sys.modules["isaaclab.app"].AppLauncher, "close", immediate_exit)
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


def test_failed_start_cleanup_and_original_defaults(runtime):
    runtime.fail = True
    with pytest.raises(RuntimeError, match="startup"):
        runtime.factory("demo", isolate_shader_cache=True)
    assert not runtime.root.exists()
    assert runtime.events == [("app", False)]
    runtime.fail = False
    world = runtime.factory("demo", record_video=True)
    assert runtime.video
    assert runtime.cuda == "previous"
    assert runtime.root == Path.cwd() / "kit"
    world.close()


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
