#!/bin/bash
# Run with: bash run.sh
set -e

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

# Install API dependencies if needed
"$PYTHON" -m pip install -r requirements_api.txt -q

# Create runtime directories
mkdir -p uploads outputs

# Open browser once server is ready
(sleep 1.5 && (open http://localhost:8000 || xdg-open http://localhost:8000) >/dev/null 2>&1) &

# Start the server
"$PYTHON" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
