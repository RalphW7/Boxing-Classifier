#!/bin/bash
# Double-click to start Punch Cam. Close this window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")"
PORT=8001
( sleep 1.5; open "http://localhost:$PORT/camera/" ) &
echo ""
echo "Punch Cam is running at http://localhost:$PORT/camera/"
echo "Click 'Start camera' in the browser and allow camera access."
echo "Close this window to stop it."
echo ""
python3 -m http.server $PORT
