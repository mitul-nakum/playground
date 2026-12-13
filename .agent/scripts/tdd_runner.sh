#!/usr/bin/env bash
# ==============================================================================
# tdd_runner.sh: Unified Zero-Configuration TDD Test Runner
#
# Automatically discovers and executes tests for:
# - Flutter / Dart (flutter analyze, flutter test --no-pub)
# - Python / Django (pytest --reuse-db -q or python manage.py test --keepdb -v 2)
# - PostgreSQL / Database (migration drift check, readiness, psql execution)
#
# Supports sub-second targeted test routing via file paths (.dart, .py, .sql),
# monorepo directory discovery, virtual environment activation, dry-run previews,
# and outputs strict [TDD: RED - FAILED] or [TDD: GREEN - PASSED] status.
# ==============================================================================

set -uo pipefail

START_TIME=$(date +%s)

# ------------------------------------------------------------------------------
# 1. Parse Arguments & Flags
# ------------------------------------------------------------------------------
SHOW_HELP=false
DRY_RUN=false
WATCH_MODE=false
ONLY_STACK=""
TARGET_FILE=""
EXTRA_ARGS=()

show_help() {
    cat << 'EOF'
Usage: .agent/scripts/tdd_runner.sh [OPTIONS] [file_path] [-- extra_args]

Unified zero-configuration TDD test runner enforcing strict Red -> Green -> Refactor.

Options:
  --flutter-only      Run only Flutter/Dart tests
  --django-only       Run only Python/Django tests and database checks
  --postgres-only     Run only PostgreSQL database and migration checks
  --watch             Continuous watch mode: re-run tests on file change
  --dry-run           Preview detected stacks and commands without executing
  --help, -h          Show this help message and exit

Arguments:
  [file_path]         Target specific file path (.dart, .py, .sql) for instant test routing

Examples:
  .agent/scripts/tdd_runner.sh
  .agent/scripts/tdd_runner.sh --dry-run
  .agent/scripts/tdd_runner.sh test/widget_test.dart
  .agent/scripts/tdd_runner.sh apps/users/tests/test_models.py
  .agent/scripts/tdd_runner.sh schema/V1__init.sql
  .agent/scripts/tdd_runner.sh --django-only -- --keepdb
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            show_help
            exit 0
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --watch)
            WATCH_MODE=true
            shift
            ;;
        --flutter-only)
            ONLY_STACK="flutter"
            shift
            ;;
        --django-only)
            ONLY_STACK="django"
            shift
            ;;
        --postgres-only)
            ONLY_STACK="postgres"
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            if [[ -z "$TARGET_FILE" && ! "$1" =~ ^-- ]]; then
                TARGET_FILE="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

# Route stack automatically based on file extension if provided
if [[ -n "$TARGET_FILE" ]]; then
    case "$TARGET_FILE" in
        *.dart)
            ONLY_STACK="flutter"
            ;;
        *.py)
            ONLY_STACK="django"
            ;;
        *.sql)
            ONLY_STACK="postgres"
            ;;
    esac
fi

# ------------------------------------------------------------------------------
# 2. Project & Monorepo Discovery
# ------------------------------------------------------------------------------
WORKSPACE_ROOT="$(pwd)"

# Detect Flutter Project Root
FLUTTER_ROOT=""
if [[ -z "$ONLY_STACK" || "$ONLY_STACK" == "flutter" ]]; then
    if [[ -f "$WORKSPACE_ROOT/pubspec.yaml" ]]; then
        FLUTTER_ROOT="$WORKSPACE_ROOT"
    else
        # Search nested directories (e.g. mobile/, app/, frontend/)
        for candidate in mobile app frontend client; do
            if [[ -f "$WORKSPACE_ROOT/$candidate/pubspec.yaml" ]]; then
                FLUTTER_ROOT="$WORKSPACE_ROOT/$candidate"
                break
            fi
        done
        if [[ -z "$FLUTTER_ROOT" ]]; then
            FOUND_PUBSPEC="$(find "$WORKSPACE_ROOT" -maxdepth 3 -name pubspec.yaml -not -path '*/.*/*' 2>/dev/null | head -n 1 || true)"
            if [[ -n "$FOUND_PUBSPEC" ]]; then
                FLUTTER_ROOT="$(dirname "$FOUND_PUBSPEC")"
            fi
        fi
    fi
fi

# Detect Python/Django Project Root
DJANGO_ROOT=""
if [[ -z "$ONLY_STACK" || "$ONLY_STACK" == "django" || "$ONLY_STACK" == "postgres" ]]; then
    if [[ -f "$WORKSPACE_ROOT/manage.py" || -f "$WORKSPACE_ROOT/pytest.ini" || -f "$WORKSPACE_ROOT/pyproject.toml" ]]; then
        DJANGO_ROOT="$WORKSPACE_ROOT"
    else
        # Search nested directories (e.g. backend/, server/, api/, app/)
        for candidate in backend server api app; do
            if [[ -f "$WORKSPACE_ROOT/$candidate/manage.py" || -f "$WORKSPACE_ROOT/$candidate/pytest.ini" ]]; then
                DJANGO_ROOT="$WORKSPACE_ROOT/$candidate"
                break
            fi
        done
        if [[ -z "$DJANGO_ROOT" ]]; then
            FOUND_MANAGE="$(find "$WORKSPACE_ROOT" -maxdepth 3 -name manage.py -not -path '*/.*/*' 2>/dev/null | head -n 1 || true)"
            if [[ -n "$FOUND_MANAGE" ]]; then
                DJANGO_ROOT="$(dirname "$FOUND_MANAGE")"
            fi
        fi
    fi
fi

# ------------------------------------------------------------------------------
# 3. Virtual Environment Detection for Python
# ------------------------------------------------------------------------------
VENV_ACTIVATE=""
PYTHON_CMD="python"
if [[ -n "$DJANGO_ROOT" ]]; then
    for candidate in "$DJANGO_ROOT/.venv" "$DJANGO_ROOT/venv" "$DJANGO_ROOT/env" "$WORKSPACE_ROOT/.venv" "$WORKSPACE_ROOT/venv"; do
        if [[ -f "$candidate/bin/activate" ]]; then
            VENV_ACTIVATE="$candidate/bin/activate"
            if [[ -x "$candidate/bin/python" ]]; then
                PYTHON_CMD="$candidate/bin/python"
            fi
            break
        fi
    done
fi

# Fallback python command resolution
if command -v python >/dev/null 2>&1; then
    PYTHON_CMD="python"
elif [[ -x "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/Current/bin/python3" ]]; then
    PYTHON_CMD="/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/Current/bin/python3"
elif [[ -x "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/bin/python3" ]]; then
    PYTHON_CMD="/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
fi

# Manage.py execution command resolution (supports executable mock scripts and direct python)
MANAGE_EXEC="$PYTHON_CMD manage.py"
if [[ -n "$DJANGO_ROOT" && -x "$DJANGO_ROOT/manage.py" ]]; then
    MANAGE_EXEC="./manage.py"
fi

# ------------------------------------------------------------------------------
# 4. Construct Commands per Stack
# ------------------------------------------------------------------------------
COMMANDS=()
DESCRIPTIONS=()

# --- PostgreSQL & Migration Checks ---
if [[ -z "$ONLY_STACK" || "$ONLY_STACK" == "postgres" ]]; then
    if [[ "$ONLY_STACK" == "postgres" || -z "$TARGET_FILE" ]]; then
        # 1. pg_isready connectivity check if postgres host configured
        if command -v pg_isready >/dev/null 2>&1 && [[ -n "${PGHOST:-}" || -n "${DATABASE_URL:-}" ]]; then
            DESCRIPTIONS+=("PostgreSQL Connection Check")
            COMMANDS+=("pg_isready -q")
        fi

        # 2. Django migration integrity checks (catch uncreated migrations / schema drift)
        if [[ -n "$DJANGO_ROOT" && -f "$DJANGO_ROOT/manage.py" ]]; then
            DESCRIPTIONS+=("Django Migration Drift Check (makemigrations --check --dry-run)")
            COMMANDS+=("cd '$DJANGO_ROOT' && $MANAGE_EXEC makemigrations --check --dry-run")

            DESCRIPTIONS+=("Django Database Readiness Check (check --database default)")
            COMMANDS+=("cd '$DJANGO_ROOT' && $MANAGE_EXEC check --database default")
        fi
    fi

    # 3. SQL file execution via psql
    if [[ "$TARGET_FILE" == *.sql ]]; then
        DESCRIPTIONS+=("PostgreSQL Query & Syntax Verification (psql --set ON_ERROR_STOP=1)")
        PG_TARGET_CONN="${DATABASE_URL:-${PGDATABASE:-postgres}}"
        COMMANDS+=("psql --set ON_ERROR_STOP=1 '$PG_TARGET_CONN' -f '$TARGET_FILE'")
    fi
fi

# --- Python / Django Checks ---
if [[ -z "$ONLY_STACK" || "$ONLY_STACK" == "django" ]]; then
    if [[ -n "$DJANGO_ROOT" ]]; then
        # Determine whether pytest is available
        USE_PYTEST=false
        VENV_DIR=""
        if [[ -n "$VENV_ACTIVATE" ]]; then
            VENV_DIR="$(dirname "$(dirname "$VENV_ACTIVATE")")"
            if [[ -x "$VENV_DIR/bin/pytest" ]]; then
                USE_PYTEST=true
            fi
        fi
        if [[ "$USE_PYTEST" == false ]]; then
            if [[ -f "$DJANGO_ROOT/pytest.ini" ]] || [[ -f "$WORKSPACE_ROOT/pytest.ini" ]]; then
                if command -v pytest >/dev/null 2>&1 || "$PYTHON_CMD" -m pytest --version >/dev/null 2>&1; then
                    USE_PYTEST=true
                fi
            fi
        fi

        # Build Python test invocation
        if [[ "$USE_PYTEST" == true ]]; then
            PYTEST_EXEC="pytest"
            if [[ -n "$VENV_DIR" && -x "$VENV_DIR/bin/pytest" ]]; then
                PYTEST_EXEC="$VENV_DIR/bin/pytest"
            fi
            if [[ -n "$TARGET_FILE" && "$TARGET_FILE" == *.py ]]; then
                DESCRIPTIONS+=("Python/Django Pytest Target: $TARGET_FILE")
                COMMANDS+=("cd '$DJANGO_ROOT' && $PYTEST_EXEC '$TARGET_FILE' ${EXTRA_ARGS[*]:-}")
            else
                DESCRIPTIONS+=("Python/Django Pytest Suite")
                COMMANDS+=("cd '$DJANGO_ROOT' && $PYTEST_EXEC --reuse-db -q ${EXTRA_ARGS[*]:-}")
            fi
        else
            if [[ -f "$DJANGO_ROOT/manage.py" ]]; then
                if [[ -n "$TARGET_FILE" && "$TARGET_FILE" == *.py ]]; then
                    DESCRIPTIONS+=("Django Manage.py Test Target: $TARGET_FILE")
                    COMMANDS+=("cd '$DJANGO_ROOT' && $MANAGE_EXEC test '$TARGET_FILE' ${EXTRA_ARGS[*]:-}")
                else
                    DESCRIPTIONS+=("Django Manage.py Test Suite")
                    COMMANDS+=("cd '$DJANGO_ROOT' && $MANAGE_EXEC test --keepdb -v 2 ${EXTRA_ARGS[*]:-}")
                fi
            fi
        fi
    fi
fi

# --- Flutter / Dart Checks ---
if [[ -z "$ONLY_STACK" || "$ONLY_STACK" == "flutter" ]]; then
    if [[ -n "$FLUTTER_ROOT" ]]; then
        if [[ -z "$TARGET_FILE" ]]; then
            DESCRIPTIONS+=("Flutter Static Analysis (flutter analyze --no-pub)")
            COMMANDS+=("cd '$FLUTTER_ROOT' && flutter analyze --no-pub")

            DESCRIPTIONS+=("Flutter Test Suite (flutter test --no-pub)")
            COMMANDS+=("cd '$FLUTTER_ROOT' && flutter test --no-pub ${EXTRA_ARGS[*]:-}")
        else
            DESCRIPTIONS+=("Flutter Test Target: $TARGET_FILE")
            COMMANDS+=("cd '$FLUTTER_ROOT' && flutter test --no-pub '$TARGET_FILE' ${EXTRA_ARGS[*]:-}")
        fi
    fi
fi

# ------------------------------------------------------------------------------
# 5. Handle Dry-Run Mode
# ------------------------------------------------------------------------------
if [[ "$DRY_RUN" == true ]]; then
    echo "========================================================================"
    echo " [tdd_runner] DRY-RUN MODE: Detected Configuration & Execution Plan"
    echo "========================================================================"
    if [[ -n "$FLUTTER_ROOT" ]]; then
        echo "  [stack: flutter] Root: $FLUTTER_ROOT"
    fi
    if [[ -n "$DJANGO_ROOT" ]]; then
        echo "  [stack: django] Root: $DJANGO_ROOT"
        if [[ -n "$VENV_ACTIVATE" ]]; then
            echo "  [stack: django] Virtualenv: $VENV_ACTIVATE"
        fi
    fi
    if [[ -n "$TARGET_FILE" ]]; then
        echo "  [target file] Routing exclusively to: $TARGET_FILE"
    fi

    echo ""
    echo "Planned Test Commands (${#COMMANDS[@]}):"
    for i in "${!COMMANDS[@]}"; do
        echo "  $((i + 1)). ${DESCRIPTIONS[$i]}"
        echo "     Command: ${COMMANDS[$i]}"
    done

    if [[ ${#COMMANDS[@]} -eq 0 ]]; then
        echo "  [notice] No testable stacks or target files detected."
    fi
    echo "========================================================================"
    exit 0
fi

# ------------------------------------------------------------------------------
# 6. Execute Test Commands
# ------------------------------------------------------------------------------
run_suite() {
    local overall_status=0
    local step_start
    local step_end

    echo "========================================================================"
    echo " [tdd_runner] Executing Unified TDD Test Suite"
    if [[ -n "$VENV_ACTIVATE" ]]; then
        # shellcheck disable=SC1090
        source "$VENV_ACTIVATE"
    fi

    for i in "${!COMMANDS[@]}"; do
        echo ""
        echo "--- Running: ${DESCRIPTIONS[$i]} ---"
        echo "Command: ${COMMANDS[$i]}"
        step_start=$(date +%s)

        eval "${COMMANDS[$i]}"
        local step_exit=$?
        step_end=$(date +%s)
        local step_duration=$((step_end - step_start))

        if [[ $step_exit -ne 0 ]]; then
            echo ""
            echo "  [FAILED] Step failed with exit code $step_exit (${step_duration}s)"
            overall_status=$step_exit
            break
        else
            echo "  [PASSED] Step completed in ${step_duration}s"
        fi
    done

    local end_time=$(date +%s)
    local total_duration=$((end_time - START_TIME))

    echo ""
    echo "========================================================================"
    if [[ $overall_status -eq 0 ]]; then
        echo " [TDD: GREEN - PASSED] All tests passed (${total_duration}s)"
        echo "========================================================================"
        return 0
    else
        echo " [TDD: RED - FAILED] Test failure detected (Exit code $overall_status, ${total_duration}s)"
        echo "========================================================================"
        return $overall_status
    fi
}

if [[ "$WATCH_MODE" == true ]]; then
    echo "[tdd_runner] Starting watch mode. Press [CTRL+C] to stop."
    while true; do
        run_suite || true
        sleep 2
    done
else
    run_suite
    exit $?
fi
