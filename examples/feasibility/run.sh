#!/usr/bin/env bash
#
# Launch the overnight queue in tmux with a live dashboard.
#   - Top pane:    dashboard (queue table + heartbeat)
#   - Bottom pane: runner.sh (walks queue.txt, resumable)
#
# Re-running this script restarts the queue safely: done units are skipped,
# the interrupted unit resumes from its last 250-step checkpoint.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="bitlinear-mx7b"

tmux kill-session -t "$SESSION" 2>/dev/null || true

tmux new-session -d -s "$SESSION" -c "$SCRIPT_DIR" \
    "bash $SCRIPT_DIR/dashboard.sh"

sleep 0.5

tmux split-window -v -t "$SESSION" -c "$SCRIPT_DIR" \
    "bash $SCRIPT_DIR/runner.sh; echo 'Runner complete. Press Enter to exit.'; read"

sleep 0.5
tmux select-pane -t "$SESSION":1.1

echo "Started tmux session '$SESSION'."
echo "  Attach:  tmux attach -t $SESSION"
echo "  Detach:  Ctrl-B then D"
