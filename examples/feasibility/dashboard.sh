#!/usr/bin/env bash
# Live dashboard loop (top tmux pane). Renders overview from queue + results.
cd "$(dirname "${BASH_SOURCE[0]}")"
while true; do
    clear
    ~/miniforge3/bin/python dashboard.py || echo "(dashboard error)"
    sleep 10
done
