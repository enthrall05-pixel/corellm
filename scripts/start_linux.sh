# ╔══════════════════╗
# ║  Created by G/C  ║
# ╚══════════════════╝
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Use venv if it exists, otherwise create one
if [ ! -f "$ROOT_DIR/venv/bin/activate" ]; then
    echo "Creating venv..."
    python3 -m venv "$ROOT_DIR/venv"
fi

source "$ROOT_DIR/venv/bin/activate"
pip install -q -r requirements.txt
uvicorn app.server:app --host 127.0.0.1 --port 8000
