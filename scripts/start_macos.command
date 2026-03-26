#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
