"""Thinnest HRI preview front-end: pick a scene, type an instruction, watch the
DROID pi0.5 rollout.

Design (kept deliberately minimal and modular, per project scope):
  * The UI process only imports gradio + stdlib. It never imports Isaac Sim or
    torch, so it cannot destabilise the vf0s sim/policy stack.
  * Each "Run" launches run_instruction.py as a SUBPROCESS. That subprocess does
    the kit launch + rollout and `os._exit(0)`s past the Isaac Sim shutdown hang,
    so the Gradio server stays alive across runs.
  * Requires the openpi torch policy server already serving on localhost:8000.

A rendering/annotation/intent-visualisation layer can wrap `_run_rollout` later
without touching the UI.
"""
import os
import socket
import subprocess
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
PROJ_ROOT = HERE.parent                # .../HAND/HRI  (hri_interface/ is one level down)
UI_RUNS = PROJ_ROOT / "outputs" / "ui"  # videos land in the project's outputs/
PYTHON = sys.executable  # the vf0s interpreter running this app

SCENES = {
    "1 — put the cube in the bowl": 1,
    "2 — put the can in the mug": 2,
    "3 — put banana in the bin": 3,
}
DEFAULT_INSTRUCTION = {
    1: "put the cube in the bowl",
    2: "put the can in the mug",
    3: "put banana in the bin",
}


def _server_up(host="localhost", port=8000) -> bool:
    try:
        socket.create_connection((host, port), 2).close()
        return True
    except OSError:
        return False


def _run_rollout(scene_label: str, instruction: str, max_steps: int):
    scene = SCENES[scene_label]
    instruction = (instruction or "").strip() or DEFAULT_INSTRUCTION[scene]
    if not _server_up():
        return None, "❌ Policy server not reachable on localhost:8000. Start it first."

    cmd = [
        PYTHON, "-u", str(HERE / "run_instruction.py"),
        "--scene", str(scene),
        "--instruction", instruction,
        "--max-steps", str(int(max_steps)),
        "--out-dir", str(UI_RUNS),
    ]
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, timeout=1800)
    # run_instruction prints ">>> WROTE VIDEO: <path>"
    video_path = None
    for line in proc.stdout.splitlines():
        if line.startswith(">>> WROTE VIDEO:"):
            video_path = line.split(":", 1)[1].split("(")[0].strip()
            break
    if video_path and not os.path.isabs(video_path):
        video_path = str(HERE / video_path)
    if video_path and os.path.exists(video_path):
        return video_path, f"✅ Done: {instruction!r} on scene {scene}\n{video_path}"
    tail = "\n".join(proc.stdout.splitlines()[-15:])
    return None, f"❌ No video produced (exit {proc.returncode}).\n{tail}"


def _on_scene_change(scene_label: str):
    return DEFAULT_INSTRUCTION[SCENES[scene_label]]


with gr.Blocks(title="DROID pi0.5 — HRI rollout preview") as demo:
    gr.Markdown("# DROID pi0.5 — type an instruction, watch the rollout\n"
                "Drives a simulated Franka in Isaac Sim via the openpi torch policy server (:8000).")
    with gr.Row():
        with gr.Column(scale=1):
            scene = gr.Dropdown(list(SCENES), value=list(SCENES)[0], label="Scene")
            instruction = gr.Textbox(value=DEFAULT_INSTRUCTION[1], label="Instruction", lines=2)
            max_steps = gr.Slider(20, 450, value=200, step=10,
                                  label="Max steps (0/450 = full episode)")
            run_btn = gr.Button("Run rollout", variant="primary")
            status = gr.Textbox(label="Status", lines=4, interactive=False)
        with gr.Column(scale=1):
            video = gr.Video(label="Rollout", autoplay=True)

    scene.change(_on_scene_change, scene, instruction)
    run_btn.click(_run_rollout, [scene, instruction, max_steps], [video, status])


if __name__ == "__main__":
    UI_RUNS.mkdir(parents=True, exist_ok=True)
    demo.queue(max_size=4).launch(
        server_name="0.0.0.0", server_port=7860, show_error=True,
        # Videos live under <proj>/outputs/, outside the cwd — whitelist it so
        # Gradio 6 is allowed to serve them (else InvalidPathError on display).
        allowed_paths=[str(PROJ_ROOT / "outputs")],
    )
