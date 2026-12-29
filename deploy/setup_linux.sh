#!/usr/bin/env bash
# RobotOps ground-copilot kit: Linux setup.
# Run from the repo root:  bash deploy/setup_linux.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
if ! "$PY" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)'; then
  echo "Python 3.10 - 3.13 is required (found: $("$PY" --version 2>&1))." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Creating .venv ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing packages (CPU torch, transformers, peft, opencv) ..."
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deploy/requirements.txt

mkdir -p deploy_out
echo "Running the doctor ..."
python deploy/doctor.py --out deploy_out/doctor.txt

echo
echo "Setup finished. Next commands:"
echo "  .venv/bin/python deploy/selftest.py --tiny"
echo "  .venv/bin/python deploy/bench_local.py --limit 3"
echo "  .venv/bin/python deploy/copilot.py --camera 0 --mode guard"
