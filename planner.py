"""CrowdNav (SARL) wrapper for the arena_planners bridge."""

from __future__ import annotations

import configparser
import hashlib
import os
import pathlib
from collections.abc import Mapping

import numpy as np
from arena_planners.sdk import load_manifest, main_loop
from policy import SARLPolicy
from state import FullState, JointState, ObservableState

_V_PREF: float = 1.0
_RADIUS: float = 0.3
_TIME_STEP: float = 0.25
_SENSING_HORIZON_M: float = 10.0
_SENSING_HORIZON_SQ: float = _SENSING_HORIZON_M * _SENSING_HORIZON_M
_MAX_NEARBY_HUMANS: int = 24
_HF_REPO = "arena-rosnav/cd-sarl"
_HF_FILENAME = "rl_model.pth"
_EXPECTED_SHA256 = "d1a3da16736809bf3e0f90a5743630972d9f4ac3fa2c7ef2f833244eff1ac4b8"

_policy: SARLPolicy | None = None


def _resolve_weights_path(explicit: pathlib.Path | None = None) -> pathlib.Path:
    """Locate trained SARL weights from model/rl_model.pth or pre-populated HF cache; raise RuntimeError if absent."""
    if explicit is not None:
        if not explicit.is_file() or explicit.stat().st_size == 0:
            raise RuntimeError(f"CrowdNav trained weights missing or empty at {explicit}")
        return explicit

    local_dest = pathlib.Path(__file__).parent / "model" / _HF_FILENAME
    if local_dest.is_file() and local_dest.stat().st_size > 0:
        return local_dest

    hf_weights_dir = os.environ.get("ARENA_HF_WEIGHTS_DIR", "")
    if hf_weights_dir:
        for cand in (
            pathlib.Path(hf_weights_dir) / "cd-sarl" / _HF_FILENAME,
            pathlib.Path(hf_weights_dir) / "crowdnav" / _HF_FILENAME,
            pathlib.Path(hf_weights_dir) / _HF_FILENAME,
        ):
            if cand.is_file() and cand.stat().st_size > 0:
                return cand

    hub_roots: list[pathlib.Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        hub_roots.append(pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        hub_roots.append(pathlib.Path(os.environ["HF_HOME"]).expanduser() / "hub")
    repo_dir_name = "models--" + _HF_REPO.replace("/", "--")
    for hub_root in hub_roots:
        snaps = hub_root / repo_dir_name / "snapshots"
        if snaps.is_dir():
            for cand in sorted(snaps.glob(f"*/{_HF_FILENAME}")):
                if cand.is_file() and cand.stat().st_size > 0:
                    if hashlib.sha256(cand.read_bytes()).hexdigest() == _EXPECTED_SHA256:
                        return cand

    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=_HF_REPO, filename=_HF_FILENAME)
        if isinstance(cached, str):
            cpath = pathlib.Path(cached)
            if cpath.is_file() and cpath.stat().st_size > 0:
                if hashlib.sha256(cpath.read_bytes()).hexdigest() == _EXPECTED_SHA256:
                    return cpath
    except Exception:
        pass

    raise RuntimeError(f"CrowdNav trained weights missing at {local_dest} (expected {_HF_REPO}/{_HF_FILENAME}); refusing to run with random weights. Run `arena feature planners add crowdnav` or pre-populate HF_HOME.")


def _build_policy(weights_path: pathlib.Path | None = None, *, device: str | None = None) -> SARLPolicy:
    import torch

    resolved_weights = _resolve_weights_path(weights_path)
    config_path = pathlib.Path(__file__).parent / "configs" / "policy.config"
    if not config_path.is_file():
        raise RuntimeError(f"CrowdNav policy.config missing at {config_path}")

    config = configparser.RawConfigParser()
    config.read(str(config_path))
    p = SARLPolicy()
    p.configure(config)

    env_device = os.environ.get("ARENA_CROWDNAV_DEVICE", "").strip()
    target_device = torch.device(device if device is not None else (env_device or "cpu"))
    if target_device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("ARENA_CROWDNAV_THREADS", "1")))
    try:
        state_dict = torch.load(str(resolved_weights), map_location=target_device, weights_only=True)
    except TypeError:
        state_dict = torch.load(str(resolved_weights), map_location=target_device)
    except Exception as exc:
        raise RuntimeError(f"CrowdNav failed loading checkpoint {resolved_weights}: {exc}") from exc

    if not isinstance(state_dict, Mapping) or len(state_dict) == 0:
        raise RuntimeError(f"CrowdNav checkpoint {resolved_weights} does not contain a non-empty state_dict")

    try:
        p.model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(f"CrowdNav strict state_dict load failed for {resolved_weights}: {exc}") from exc

    p.model.to(target_device)
    p.model.eval()
    p.set_device(target_device)
    p.set_phase("test")
    p.time_step = _TIME_STEP
    p.query_env = False
    return p


def _ensure_policy() -> SARLPolicy:
    global _policy
    if _policy is None:
        _policy = _build_policy()
    return _policy


def _filter_nearby_humans(px: float, py: float, peds: object) -> list[ObservableState]:
    if peds is None:
        return []
    if isinstance(peds, np.ndarray):
        if peds.size == 0:
            return []
        arr = peds.reshape(1, -1) if peds.ndim == 1 else peds
        dx = arr[:, 1] - px
        dy = arr[:, 2] - py
        d2 = dx * dx + dy * dy
        idx = np.flatnonzero(d2 <= _SENSING_HORIZON_SQ)
        if idx.size == 0:
            return []
        if idx.size > _MAX_NEARBY_HUMANS:
            idx = idx[np.argsort(d2[idx], kind="mergesort")[:_MAX_NEARBY_HUMANS]]
        return [ObservableState(float(r[1]), float(r[2]), float(r[3]), float(r[4]), _RADIUS) for r in arr[idx]]

    if not peds:
        return []
    h_sq = _SENSING_HORIZON_SQ
    nearby = [
        (d2, ped)
        for ped in peds  # type: ignore[union-attr]
        if (d2 := (ped[1] - px) * (ped[1] - px) + (ped[2] - py) * (ped[2] - py)) <= h_sq
    ]
    if not nearby:
        return []
    if len(nearby) > _MAX_NEARBY_HUMANS:
        nearby.sort(key=lambda item: item[0])
        nearby = nearby[:_MAX_NEARBY_HUMANS]
    return [ObservableState(float(p[1]), float(p[2]), float(p[3]), float(p[4]), _RADIUS) for _, p in nearby]


def step(features: dict) -> list[float]:
    """Map features dict to CrowdNav action, return [vx, vy] (holonomic)."""
    pol = _ensure_policy()

    robot_pose = features.get("robot_pose")
    robot_state = features.get("robot_state")
    if robot_pose is None or robot_state is None:
        return [0.0, 0.0]
    px, py, theta = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    vx, vy = float(robot_state[2]), float(robot_state[3])

    goal_pose = features.get("goal_pose")
    if goal_pose is None:
        return [0.0, 0.0]
    gx, gy = float(goal_pose[0]), float(goal_pose[1])

    self_state = FullState(px, py, vx, vy, _RADIUS, gx, gy, _V_PREF, theta)
    human_states = _filter_nearby_humans(px, py, features.get("pedestrians"))
    joint_state = JointState(self_state, human_states)
    action = pol.predict(joint_state)
    return [float(action.vx), float(action.vy)]


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    del episode_id, initial_state
    if _policy is not None:
        _policy.action_space = None
        _policy._action_table = None


if __name__ == "__main__":
    manifest = load_manifest(pathlib.Path(__file__).parent / "planner.yaml")
    _ensure_policy()
    main_loop(step, manifest=manifest, on_reset=on_reset)
