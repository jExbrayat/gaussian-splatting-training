#!/usr/bin/env bash
# Run the Kaggle client using its local venv.
set -euo pipefail
cd "$(dirname "$0")"
exec ./.venv/bin/python kaggle_client.py "$@"
