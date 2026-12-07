#!/bin/sh

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv/bin/python" ]; then
    printf 'Could not find the project Python environment at %s/.venv\n' "$SCRIPT_DIR"
    printf 'Create it and install dependencies using the README instructions.\n'
    read -r -p "Press Return to close this window..."
    exit 1
fi

".venv/bin/python" "eye_blink_detector.py" "$@"
status=$?
read -r -p "Detector closed. Press Return to close this window..."
exit "$status"
