# hri_interface

Type an instruction → watch a **DROID pi0.5** policy drive a simulated Franka in **Isaac Sim**, zero-shot.
Policy = pi0.5 (joint-position) served by openpi's PyTorch backend; sim = [`arhanjain/sim-evals`](https://github.com/arhanjain/sim-evals).

## Run

Two terminals (each auto-activates the `vf0s` conda env via `env.sh`):

```bash
bash start_server.sh     # Terminal 1: policy server on :8000  (loads ~7 GB, ~40 s)
bash start_ui.sh         # Terminal 2: UI  →  open http://localhost:7860
```

In the UI: pick a scene, type an instruction, click **Run**, watch the rollout.

One-off from the CLI instead (server must be up):

```bash
source env.sh
python run_instruction.py --scene 1 --instruction "put the cube in the bowl" --max-steps 200
# → writes a video under ../outputs/
```

Scenes: `1` cube→bowl · `2` can→mug · `3` banana→bin.
The video shows the policy's own camera views (external + wrist, side by side).

## Files
| | |
|---|---|
| `run_instruction.py` | `run_instruction(scene, instruction) -> video_path` + CLI |
| `hri_app.py` | the Gradio UI |
| `start_server.sh` / `start_ui.sh` | launchers |
| `env.sh` | activates `vf0s`, sets Isaac Sim / torch flags |
| `smoke_client.py`, `scripts/` | smoke tests + checkpoint downloader |
| `constraints.txt` | dependency pins |

Prereqs: the `vf0s` conda env (sim-evals + openpi + Isaac Sim 5.0 installed) and the converted torch
checkpoint at `~/.cache/openpi/pi05_droid_jointpos_polaris_pytorch`.
