#!/usr/bin/env bash
# Terminal 2: the HRI rollout-preview UI on http://localhost:7860.
# Needs the policy server (start_server.sh) already running.
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
source "$HERE/env.sh"
cd "$HERE"
exec python hri_app.py
