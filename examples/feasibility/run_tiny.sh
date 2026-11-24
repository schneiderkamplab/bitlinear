#!/usr/bin/env bash
#
# Launch the tiny-model calibration queue in tmux with a live dashboard.
# Same layout/resumability as run.sh, but: session 'bitlinear-tiny',
# queue_tiny.txt, runner_tiny.sh, DASH_QUEUE env for the dashboard.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="bitlinear-tiny"

tmux kill-session -t "$SESSION" 2>/dev/null || true

tmux new-session -d -s "$SESSION" -c "$SCRIPT_DIR" \
    "env DASH_QUEUE=queue_tiny.txt bash $SCRIPT_DIR/dashboard.sh"

sleep 0.5

tmux split-window -v -t "$SESSION" -c "$SCRIPT_DIR" \
    "bash $SCRIPT_DIR/runner_tiny.sh; echo 'Runner complete. Press Enter to exit.'; read"

sleep 0.5
tmux select-pane -t "$SESSION":1.1

echo "Started tmux session '$SESSION'."
echo "  Attach:  tmux attach -t $SESSION"
echo "  Detach:  Ctrl-B then D"
