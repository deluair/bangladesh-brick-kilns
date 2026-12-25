#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select a Python interpreter that has the core geospatial + test stack installed.
PYTHON_BIN=""
for candidate in "${PYTHON:-}" python3 python; do
  [[ -z "$candidate" ]] && continue
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import numpy, pandas, pyarrow, geopandas, scipy, shapely, pyproj, pytest" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  fi
done
if [[ -z "$PYTHON_BIN" ]]; then
  echo "FAIL: no python3 interpreter found with required packages (numpy, pandas, pyarrow, geopandas, scipy, shapely, pyproj, pytest)" >&2
  exit 1
fi

echo "==> [1/6] Syntax check (py_compile)"
"$PYTHON_BIN" -m py_compile src/*.py tests/*.py
echo "PASS: syntax check"

echo "==> [2/6] Lint check (ruff)"
if command -v ruff >/dev/null 2>&1; then
  ruff check src tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check src tests
else
  echo "FAIL: ruff not found (install ruff or uv)" >&2
  exit 1
fi
echo "PASS: ruff lint"

echo "==> [3/6] Unit & data-integrity tests (pytest)"
PYTHONPATH="$ROOT/src" "$PYTHON_BIN" -m pytest -q tests
echo "PASS: pytest"

echo "==> [4/6] Notebook JSON & CLI smoke check"
"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

for nb in sorted(Path("notebooks").glob("*.ipynb")):
    obj = json.loads(nb.read_text())
    assert obj.get("nbformat") == 4, f"{nb}: unexpected nbformat"
PY
for script in src/audit_crosscheck.py src/audit_sheet.py src/audit_summary.py src/count_labels.py src/evaluate.py src/pilot_check.py src/postprocess.py src/prepare_dataset.py src/release_table.py src/season.py; do
  "$PYTHON_BIN" "$script" --help >/dev/null
done
echo "PASS: notebooks & CLI --help"

echo "==> [5/6] Markdown relative link check"
"$PYTHON_BIN" - <<'PY'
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

echo "==> [6/6] Privacy, absolute path, and secret leak scan"
LEAK_PATTERN='(/Users/|/home/|@gmail\.com|@yahoo\.com|@outlook\.com|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})'
if grep -rnE --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=.pytest_cache --exclude="verify.sh" "$LEAK_PATTERN" .; then
  echo "FAIL: privacy/path/secret leak detected above" >&2
  exit 1
fi
echo "PASS: privacy/path/secret scan"

echo "ALL CHECKS PASSED"
