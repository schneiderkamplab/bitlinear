#!/usr/bin/env bash
#
# Launch the feasibility study in tmux with a live dashboard.
#
# Usage:
#   ./run.sh --smoke --wandb-offline
#   ./run.sh --model /path/to/olmo --data /path/to/dolci --epochs 1
#
# All args are forwarded to study.py.
# Creates two tmux panes:
#   - Top:    live dashboard (overview table + status)
#   - Bottom: study.py output (progress bars, logs)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="bitlinear-mx"

tmux kill-session -t "$SESSION" 2>/dev/null || true

tmux new-session -d -s "$SESSION" -c "$SCRIPT_DIR" \
    "bash $SCRIPT_DIR/dashboard.sh $SCRIPT_DIR"

sleep 0.5

tmux split-window -v -t "$SESSION" -c "$SCRIPT_DIR" \
    "python3 $SCRIPT_DIR/study.py $*; echo 'Study complete. Press Enter to exit.'; read"

sleep 0.5

tmux select-pane -t "$SESSION":1.1

echo "Started tmux session '$SESSION' with dashboard."
echo "  Attach:  tmux attach -t $SESSION"
echo "  Detach:  Ctrl-B then D"
