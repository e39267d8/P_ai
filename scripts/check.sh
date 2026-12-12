#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AI_DIR="$REPO_ROOT/ai"

echo "==> Secret check (.env tracked or sk- key pattern)"
cd "$REPO_ROOT"
if git ls-files | grep -E '(^|/)\.env($|\.)' | grep -vE '\.env\.example$'; then
  echo "ERROR: Tracked .env file detected." >&2
  exit 1
fi

if git grep -nE 'sk-[A-Za-z0-9_-]{16,}' -- ':(exclude)*.lock' >/dev/null 2>&1; then
  echo "ERROR: Potential API key detected:" >&2
  git grep -nE 'sk-[A-Za-z0-9_-]{16,}' -- ':(exclude)*.lock' >&2
  exit 1
fi

cd "$AI_DIR"
echo "==> uv sync --locked"
uv sync --locked

echo "==> Content schema validation"
uv run python -m gradsim_ai.apps.validate_content --content-dir ../content

echo "==> Eval suite & anti-contamination validation"
uv run python -m gradsim_ai.apps.eval_loader --suites-dir eval/suites --personas-dir ../content/personas --prompts-dir ../prompts

echo "==> ruff check"
uv run ruff check

echo "==> ruff format --check"
uv run ruff format --check

echo "==> pyright"
uv run pyright

echo "==> pytest"
uv run pytest

echo "==> import-linter"
uv run lint-imports

echo "All checks passed."
