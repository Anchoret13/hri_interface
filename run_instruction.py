"""Thin, robust HRI seam: type an instruction -> watch the rollout.

Wraps the verified DROID pi0.5 loop into one reusable function and a CLI.
Differences from run_eval.py that matter operationally:
  * per-step progress + timing printed UNBUFFERED (so a run is observable live),
  * a hard `max_steps` cap,
  * writes the video BEFORE teardown, then `os._exit(0)` to sidestep the known
    Isaac Sim `simulation_app.close()` shutdown hang.

The policy server (openpi, torch) must already be serving on localhost:8000.
No front-end yet (per project scope) — CLI + function only.
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import tyro

# Launched lazily inside main so AppLauncher args don't fight tyro.
_SCENE_INSTRUCTION = {
    1: "put the cube in the bowl",
    2: "put the can in the mug",
    3: "put banana in the bin",
}


# Project root = .../HAND/HRI (this file is at <proj>/hri_interface/run_instruction.py).
_PROJ_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = str(_PROJ_ROOT / "outputs")


def run_instruction(scene: int = 1, instruction: str | None = None,
                    max_steps: int = 0, headless: bool = True,
                    out_dir: str = _DEFAULT_OUT) -> str:
    """Reset the DROID env on `scene`, roll out the torch policy under
    `instruction`, record frames, return the saved rollout video path.

    max_steps=0 means use the env's max_episode_length.
    """
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args, _ = parser.parse_known_args([])
    args.enable_cameras = True
    args.headless = headless
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import mediapy
    import torch

    import sim_evals.environments  # noqa: F401  registers "DROID"
    from isaaclab_tasks.utils import parse_env_cfg
    from sim_evals.inference.droid_jointpos import Client as DroidJointPosClient

    if instruction is None:
        instruction = _SCENE_INSTRUCTION.get(scene, _SCENE_INSTRUCTION[1])
    print(f">>> scene={scene} instruction={instruction!r} headless={headless}", flush=True)

    env_cfg = parse_env_cfg("DROID", device=args.device, num_envs=1, use_fabric=True)
    env_cfg.set_scene(scene)
    env = gym.make("DROID", cfg=env_cfg)

    t0 = time.time()
    obs, _ = env.reset()
    obs, _ = env.reset()  # second render cycle loads materials
    print(f">>> double reset done in {time.time()-t0:.1f}s", flush=True)

    client = DroidJointPosClient()
    cap = max_steps if max_steps > 0 else int(env.env.max_episode_length)
    print(f">>> stepping up to {cap} steps", flush=True)

    video_dir = Path(out_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(video_dir / f"scene{scene}.mp4")

    frames = []
    with torch.no_grad():
        for step in range(cap):
            ts = time.time()
            ret = client.infer(obs, instruction)
            frames.append(ret["viz"])
            action = torch.tensor(ret["action"])[None]
            obs, _, term, trunc, _ = env.step(action)
            if step % 10 == 0 or step < 3:
                print(f">>> step {step:4d}/{cap}  ({time.time()-ts:.2f}s/step)", flush=True)
            if term or trunc:
                print(f">>> episode ended (term={bool(term)} trunc={bool(trunc)}) at step {step}", flush=True)
                break

    mediapy.write_video(video_path, frames, fps=15)
    print(f">>> WROTE VIDEO: {video_path}  ({len(frames)} frames)", flush=True)
    return video_path


def main(scene: int = 1, instruction: str | None = None, max_steps: int = 0,
         headless: bool = True, out_dir: str = _DEFAULT_OUT) -> None:
    code = 0
    try:
        path = run_instruction(scene, instruction, max_steps, headless, out_dir)
        print(f">>> DONE: {path}", flush=True)
    except BaseException:  # noqa: BLE001 - always exit cleanly past the kit hang
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        # Always sidestep the Isaac Sim simulation_app.close() shutdown hang,
        # even on error — otherwise the process wedges in kit teardown.
        os._exit(code)


if __name__ == "__main__":
    tyro.cli(main)
