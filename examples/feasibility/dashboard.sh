#!/usr/bin/env bash
#
# Live dashboard for BitLinear MX feasibility study.
# Run this in a separate tmux pane/window while study.py runs.
#
# Usage:
#   ./dashboard.sh                      # watches overview.txt + status.json in cwd
#   ./dashboard.sh /path/to/workdir      # watches in a specific directory
#   ./dashboard.sh /path/to/overview.txt /path/to/status.json
#
# Or from within tmux:
#   tmux split-window -h 'bash dashboard.sh'

set -euo pipefail

if [ $# -ge 2 ]; then
    OVERVIEW_FILE="$1"
    STATUS_FILE="$2"
elif [ $# -ge 1 ]; then
    OVERVIEW_FILE="$1/overview.txt"
    STATUS_FILE="$1/status.json"
else
    OVERVIEW_FILE="overview.txt"
    STATUS_FILE="status.json"
fi

echo "BitLinear MX Feasibility Study — Live Dashboard"
echo "  Overview: $OVERVIEW_FILE"
echo "  Status:   $STATUS_FILE"
echo "  Press Ctrl-C to exit"
echo ""

while true; do
    clear
    echo "BitLinear MX Feasibility Study — $(date '+%H:%M:%S')"
    echo ""

    if [ -f "$OVERVIEW_FILE" ]; then
        cat "$OVERVIEW_FILE"
    else
        echo "  Waiting for overview data... (start study.py first)"
    fi

    echo ""
    echo "  LIVE STATUS:"
    if [ -f "$STATUS_FILE" ]; then
        if command -v python3 &>/dev/null; then
            python3 -c "
import json, sys
try:
    s = json.load(open('$STATUS_FILE'))
    print(f\"  Config:   {s['config']}\")
    print(f\"  Phase:    {s['phase']}\")
    print(f\"  Step:     {s['step']}/{s['total_steps']}\")
    print(f\"  Loss:     {s['loss']:.4f}\")
    print(f\"  ms/step:  {s['ms_per_step']:.1f}\")
    print(f\"  Elapsed:  {s['elapsed_s']:.0f}s\")
    print(f\"  Updated:  {s['timestamp']}\")
except Exception as e:
    print(f'  (reading status: {e})')
" 2>/dev/null || echo "  (status file not ready)"
        else
            cat "$STATUS_FILE"
        fi
    else
        echo "  (no status file yet)"
    fi

    echo ""
    echo "  Refreshing every 2s... (Ctrl-C to exit)"

    sleep 2
done
