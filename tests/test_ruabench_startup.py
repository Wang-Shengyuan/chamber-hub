"""Kit cache isolation and reset-only rendering without Isaac Sim."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

ADAPTER = runpy.run_path(str(Path(__file__).parents[1] / "ruabench/adapter.py"))


@pytest.fixture
def seed(tmp_path, monkeypatch):
    root = tmp_path / "seed"
    for role in ("physics", "renderer"):
        cache = root / role / "shadercache"
        cache.mkdir(parents=True)
        (cache / "db").write_text(role)
        (cache / "db").chmod(0o444)
        cache.chmod(0o555)
    monkeypatch.delenv("RUABENCH_ROOT", raising=False)
    monkeypatch.setenv("RUABENCH_SEED_CACHE_ROOT", str(root))
    monkeypatch.setenv("CHAMBER_WORKER_ID", "ruabench-pick-parcel-single-w12")
    monkeypatch.setenv("CHAMBER_WORKER_SCRATCH", str(tmp_path))
    for key in ("KIT_CACHE", "COMPILER_TMP_ROOT", "BUFFER_DIR", "TEXTURE_CACHE"):
        monkeypatch.delenv("RUABENCH_" + key, raising=False)
    with patch.dict(os.environ):
        yield root
    for cache in root.glob("*/shadercache"):
        cache.chmod(0o755)


def test_read_only_seed_is_copied_per_worker_even_with_empty_override(
    seed, tmp_path, monkeypatch
):
    for worker in ("first", "second"):
        scratch = tmp_path / worker
        scratch.mkdir()
        monkeypatch.setenv("CHAMBER_WORKER_SCRATCH", str(scratch))
        if worker == "second":
            monkeypatch.setenv("RUABENCH_KIT_CACHE", "")
        ADAPTER["_runtime"]()
        kit = Path(os.environ["RUABENCH_KIT_CACHE"])
        assert kit == scratch / "kit"
        for role in ("physics", "renderer"):
            db = kit / role / "shadercache/db"
            assert db.read_text() == role
            assert db.stat().st_mode & 0o200 and db.parent.stat().st_mode & 0o200
            db.write_text(worker)
            assert (seed / role / "shadercache/db").read_text() == role
        ADAPTER["_runtime"]()
        assert db.read_text() == worker


def test_scene_overrides_generic_seed(seed, tmp_path):
    scene = seed / "kit-pick-parcel-single"
    for role in ("physics", "renderer"):
        (scene / role).mkdir(parents=True)
        (scene / role / "db").write_text("custom")
    ADAPTER["_runtime"]()
    for role in ("physics", "renderer"):
        assert (tmp_path / "kit" / role / "db").read_text() == "custom"


def test_nonempty_explicit_cache_wins(seed, tmp_path, monkeypatch):
    explicit = str(tmp_path / "custom")
    monkeypatch.setenv("RUABENCH_KIT_CACHE", explicit)
    ADAPTER["_runtime"]()
    assert os.environ["RUABENCH_KIT_CACHE"] == explicit
    assert not (tmp_path / "kit").exists()


def frame(visible):
    depth = np.full((1, 40, 60), 0.4)
    depth[:, :20] = 0.04  # Near objects outside the gripper region.
    depth[:, -10:, :20] = 0.05 if visible else np.nan
    depth[:, -10:, 20:30] = 0
    return {"images": {"wrist": {"depth": depth}}}


class SDK:
    def reset(self, *, seeds):
        return self.observe(), {"seed": seeds}


class Manual(ADAPTER["_ManualTools"], SDK):
    def __init__(self, visible_after):
        self._offline = True
        self.config = NS(
            task_id="C-TR-01", environment=NS(simulation=NS(physics_hz=100))
        )
        self.steps = 50
        self.visible_after = visible_after
        self.renders = []
        self.renderer = NS(wait_initial=self.render)

    def render(self, poses, **options):
        # The SDK takes a plain pose list outside a visual reset. A mapping
        # requires reset_visual_paths and must not be used for a fresh frame.
        assert poses == self.render_poses()
        self.renders.append(options["sim_time_s"])

    def observe(self):
        return frame(len(self.renders) >= self.visible_after)

    def render_poses(self):
        return []

    render_visuals = render_frame_processors = render_poses


@pytest.mark.parametrize("retries", [0, 1, 3])
def test_reset_retries_render_only_at_frozen_time(retries):
    env = Manual(retries)
    obs, info = env.reset(seeds=[7])
    assert ADAPTER["_gripper_visible"](obs)
    assert env.renders == [0.5] * retries and env.steps == 50
    assert info == {"seed": [7]}


def test_missing_gripper_fails_reset_after_bounded_retries():
    env = Manual(4)
    with pytest.raises(RuntimeError, match="gripper missing"):
        env.reset(seeds=[0])
    assert env.renders == [0.5] * 3 and env.steps == 50


@pytest.mark.parametrize("offline,task", [(False, "C-TR-01"), (True, "C-TR-02")])
def test_unverified_views_and_online_clocks_are_untouched(offline, task):
    env = Manual(4)
    env._offline, env.config.task_id = offline, task
    env.reset(seeds=[0])
    assert not env.renders
