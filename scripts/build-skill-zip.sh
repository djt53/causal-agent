#!/usr/bin/env bash
# Package skills/causal-lab/ as dist/causal-lab.zip for claude.ai / ChatGPT upload.
# The zip has a single top-level causal-lab/ folder, as both platforms expect.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/causal-lab.zip
(cd skills && zip -rq ../dist/causal-lab.zip causal-lab \
  -x '*/__pycache__/*' '*.pyc' '*/.DS_Store' 'causal-lab/test_causal_lab.py')
echo "built dist/causal-lab.zip ($(du -h dist/causal-lab.zip | cut -f1))"
