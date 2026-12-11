#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v python3.11 >/dev/null 2>&1 || { echo 'Python 3.11 is required.'; exit 1; }
command -v npm >/dev/null 2>&1 || { echo 'Node.js 20.19+ or 22.12+ is required.'; exit 1; }
python3.11 -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
npm install
echo 'Setup complete. Start backend and frontend in separate terminals; see README.md.'
