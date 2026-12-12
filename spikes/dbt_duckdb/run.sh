#!/usr/bin/env bash
# Rebuild the venv from the lock file, then seed, run and test the toy dbt project.
set -euo pipefail
cd "$(dirname "$0")"
export DBT_PROFILES_DIR="$PWD"
export DBT_SEND_ANONYMOUS_USAGE_STATS=false

step() {
  local name="$1"; shift
  local start end
  start=$(perl -MTime::HiRes=time -e 'printf "%.3f", time')
  "$@"
  end=$(perl -MTime::HiRes=time -e 'printf "%.3f", time')
  timings+=("$(printf '%-8s %6.2fs' "$name" "$(echo "$end - $start" | bc)")")
}

timings=()
rm -rf .venv target logs toy.duckdb
step venv    uv venv --python 3.12 .venv
step install uv pip install --python .venv/bin/python -r requirements.txt
step seed    .venv/bin/dbt seed
step run     .venv/bin/dbt run
step test    .venv/bin/dbt test

echo "=== versions"
.venv/bin/python -c 'import platform, importlib.metadata as m; print("python", platform.python_version()); [print(p, m.version(p)) for p in ("dbt-core", "dbt-duckdb", "duckdb")]'
echo "=== timings"
printf '%s\n' "${timings[@]}"
echo "=== PASS"
