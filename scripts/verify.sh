#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select a Python runner with the core geospatial + test stack installed.
# Prefers an existing interpreter; falls back to an isolated `uv run --no-project`
# environment so clean checkouts verify without mutating the repository tree.
PY_CMD=()
for candidate in "${PYTHON:-}" python3 python; do
  [[ -z "$candidate" ]] && continue
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import numpy, pandas, pyarrow, geopandas, scipy, shapely, pyproj, pytest" >/dev/null 2>&1; then
      PY_CMD=("$(command -v "$candidate")")
      break
    fi
  fi
done
if [[ ${#PY_CMD[@]} -eq 0 ]]; then
  if command -v uv >/dev/null 2>&1; then
    PY_CMD=(
      uv run --no-project
      --with geopandas --with numpy --with pandas --with pyarrow
      --with pyproj --with scipy --with shapely --with pytest
      -- python
    )
  else
    echo "FAIL: no python3 with required packages and no uv fallback found" >&2
    exit 1
  fi
fi

echo "==> [1/7] Syntax check (py_compile)"
"${PY_CMD[@]}" -m py_compile src/*.py tests/*.py
echo "PASS: syntax check"

echo "==> [2/7] Lint check (ruff)"
if command -v ruff >/dev/null 2>&1; then
  ruff check src tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check src tests
else
  echo "FAIL: ruff not found (install ruff or uv)" >&2
  exit 1
fi
echo "PASS: ruff lint"

echo "==> [3/7] Unit, invariant & data-integrity tests (pytest)"
PYTHONPATH="$ROOT/src" "${PY_CMD[@]}" -m pytest -q tests
echo "PASS: pytest"

echo "==> [4/7] Notebook JSON, CLI --help & diagnostics smoke check"
"${PY_CMD[@]}" - <<'PY'
import json
from pathlib import Path

for nb in sorted(Path("notebooks").glob("*.ipynb")):
    obj = json.loads(nb.read_text())
    assert obj.get("nbformat") == 4, f"{nb}: unexpected nbformat"
PY
for script in \
  src/audit_crosscheck.py \
  src/audit_sheet.py \
  src/audit_summary.py \
  src/census_diagnostics.py \
  src/count_labels.py \
  src/evaluate.py \
  src/pilot_check.py \
  src/postprocess.py \
  src/prepare_dataset.py \
  src/release_table.py \
  src/season.py; do
  PYTHONPATH="$ROOT/src" "${PY_CMD[@]}" "$script" --help >/dev/null
done
PYTHONPATH="$ROOT/src" "${PY_CMD[@]}" src/census_diagnostics.py --data-dir data >/dev/null
echo "PASS: notebooks, CLI --help & census_diagnostics"

echo "==> [5/7] Markdown relative link check"
"${PY_CMD[@]}" - <<'PY'
import re
from pathlib import Path

errors = []
for md in sorted(Path(".").rglob("*.md")):
    if ".git" in md.parts:
        continue
    text = md.read_text()
    for _label, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        if not (md.parent / rel).resolve().exists():
            errors.append(f"{md}: dead link -> {target}")
if errors:
    raise SystemExit("\n".join(errors))
PY
echo "PASS: markdown relative links"

echo "==> [6/7] Local-CI guard (no billable hosted workflow triggers)"
if [[ -d .github/workflows ]]; then
  if grep -rnE '(ubuntu-latest|macos-latest|windows-latest)' .github/workflows | grep -vq 'workflow_dispatch'; then
    if grep -rnE '^\s*(push|pull_request|schedule|merge_group)\s*:' .github/workflows >/dev/null 2>&1; then
      echo "FAIL: billable hosted GitHub Actions trigger detected" >&2
      exit 1
    fi
  fi
fi
echo "PASS: local-CI guard"

echo "==> [7/7] Privacy, absolute path, and secret leak scan"
LEAK_PATTERN='(/Users/|/home/|@gmail\.com|@yahoo\.com|@outlook\.com|tailscale|ovh\.us|40\.160\.|agentbox|dulalm5|macmini|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})'
if grep -rnEi --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=.pytest_cache --exclude-dir=.venv --exclude="verify.sh" "$LEAK_PATTERN" .; then
  echo "FAIL: privacy/path/secret leak detected above" >&2
  exit 1
fi
echo "PASS: privacy/path/secret scan"

echo "ALL CHECKS PASSED"
