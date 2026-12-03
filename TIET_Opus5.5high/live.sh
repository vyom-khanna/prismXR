#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE/code${PYTHONPATH:+:$PYTHONPATH}"
exec "${PRISM_PYTHON:-python}" -m prism.live "$@"
