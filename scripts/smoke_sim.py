"""Headless Isaac Sim smoke test: launch kit on the RTX 5090, register the DROID
env, load scene 1, double-reset, and dump the observation structure (so we can
wire the policy client). No policy server needed."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args([])
args.enable_cameras = True
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import sim_evals.environments  # noqa: E402,F401  (registers "DROID")
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

print(">>> device:", args.device)
env_cfg = parse_env_cfg("DROID", device=args.device, num_envs=1, use_fabric=True)
env_cfg.set_scene(1)
env = gym.make("DROID", cfg=env_cfg)

obs, _ = env.reset()
obs, _ = env.reset()  # second render cycle loads materials
print(">>> RESET OK")
print(">>> top obs type:", type(obs))
if isinstance(obs, dict):
    print(">>> obs keys:", list(obs.keys()))
    pol = obs.get("policy", obs)
    if isinstance(pol, dict):
        for k, v in pol.items():
            shape = tuple(v.shape) if hasattr(v, "shape") else None
            print(f"      policy[{k!r}]: {type(v).__name__} shape={shape}")
print(">>> max_episode_length:", env.env.max_episode_length)

env.close()
simulation_app.close()
print(">>> SMOKE OK")
