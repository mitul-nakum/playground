#!/usr/bin/env bash
# ==============================================================================
# run_tests.sh: Test runner wrapper for django-tdd-pro
#
# Requirements handled:
# 1. Detects the active virtual environment (.venv/bin/activate or venv/bin/activate)
# 2. Checks if pytest is configured (pytest.ini or pyproject.toml)
#    - If so, runs pytest forwarding all passed arguments
#    - Otherwise falls back to python manage.py test
# 3. Preserves and returns the exact exit code for automated Red/Green phase verification.
# ==============================================================================

# Do not set -e here because we must capture test failure exit codes cleanly.
set -o pipefail

# ------------------------------------------------------------------------------
# 1. Detect and activate virtual environment
# ------------------------------------------------------------------------------
if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source ".venv/bin/activate"
elif [ -f "venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "venv/bin/activate"
elif [ -f "../.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "../.venv/bin/activate"
elif [ -f "../venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "../venv/bin/activate"
elif [ -n "$VIRTUAL_ENV" ] && [ -d "$VIRTUAL_ENV" ]; then
    # Existing virtual environment already active in current shell
    :
fi

# Detect preferred Python executable (defaults to python, falls back to python3)
PYTHON_CMD="python"
if ! command -v "$PYTHON_CMD" >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
fi

# ------------------------------------------------------------------------------
# 2. Determine whether pytest is configured
# ------------------------------------------------------------------------------
USE_PYTEST=false

if [ -f "pytest.ini" ] || [ -f "../pytest.ini" ]; then
    USE_PYTEST=true
elif [ -f "pyproject.toml" ] || [ -f "../pyproject.toml" ]; then
    # Check if pyproject.toml configures pytest or if pytest is available
    USE_PYTEST=true
fi

# ------------------------------------------------------------------------------
# 3. Run tests with forwarded arguments and return the exact exit code
# ------------------------------------------------------------------------------
EXIT_CODE=0

if [ "$USE_PYTEST" = true ]; then
    if command -v pytest >/dev/null 2>&1; then
        pytest "$@"
        EXIT_CODE=$?
    elif "$PYTHON_CMD" -m pytest --version >/dev/null 2>&1; then
        "$PYTHON_CMD" -m pytest "$@"
        EXIT_CODE=$?
    elif [ -f "manage.py" ]; then
        "$PYTHON_CMD" manage.py test "$@"
        EXIT_CODE=$?
    elif [ -f "../manage.py" ]; then
        "$PYTHON_CMD" ../manage.py test "$@"
        EXIT_CODE=$?
    else
        pytest "$@"
        EXIT_CODE=$?
    fi
else
    if [ -f "manage.py" ]; then
        "$PYTHON_CMD" manage.py test "$@"
        EXIT_CODE=$?
    elif [ -f "../manage.py" ]; then
        "$PYTHON_CMD" ../manage.py test "$@"
        EXIT_CODE=$?
    else
        if command -v pytest >/dev/null 2>&1; then
            pytest "$@"
            EXIT_CODE=$?
        else
            "$PYTHON_CMD" -m unittest "$@"
            EXIT_CODE=$?
        fi
    fi
fi

# Return the exact exit code for automated Red/Green phase verification
exit "$EXIT_CODE"
