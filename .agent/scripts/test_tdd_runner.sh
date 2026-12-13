#!/usr/bin/env bash
# ==============================================================================
# test_tdd_runner.sh: Self-Test Suite for Unified TDD Runner (tdd_runner.sh)
#
# Validates:
# 1. CLI & Help Flag Check (flags: --flutter-only, --django-only, --postgres-only,
#    --watch, and file path pass-through, exits 0).
# 2. Stack Auto-Detection (Flutter pubspec/test, Python manage.py/pytest,
#    and Postgres migration drift checks).
# 3. Targeted File Routing (.dart, .py, .sql execution routing).
# 4. Exit Code Propagation & TDD Banners ([TDD: RED - FAILED], [TDD: GREEN - PASSED]).
# ==============================================================================

set -o pipefail

# ------------------------------------------------------------------------------
# Locate tdd_runner.sh
# ------------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/tdd_runner.sh" ]; then
    TDD_RUNNER="$SCRIPT_DIR/tdd_runner.sh"
elif [ -f ".agent/scripts/tdd_runner.sh" ]; then
    TDD_RUNNER="$(pwd)/.agent/scripts/tdd_runner.sh"
else
    TDD_RUNNER="$SCRIPT_DIR/tdd_runner.sh"
fi

echo "========================================================================"
echo " Running Unified TDD Runner Verification Suite"
echo " Runner Path: $TDD_RUNNER"
echo "========================================================================"

FAILURES=0

assert_true() {
    local desc="$1"
    local condition="$2"
    if eval "$condition"; then
        echo "  [PASS] $desc"
    else
        echo "  [FAIL] $desc"
        FAILURES=$((FAILURES + 1))
    fi
}

assert_output_contains() {
    local desc="$1"
    local output="$2"
    local expected="$3"
    if echo "$output" | grep -qiE -- "$expected"; then
        echo "  [PASS] $desc"
    else
        echo "  [FAIL] $desc (Expected pattern: '$expected')"
        FAILURES=$((FAILURES + 1))
    fi
}

assert_output_not_contains() {
    local desc="$1"
    local output="$2"
    local unexpected="$3"
    if ! echo "$output" | grep -qiE -- "$unexpected"; then
        echo "  [PASS] $desc"
    else
        echo "  [FAIL] $desc (Found unexpected pattern: '$unexpected')"
        FAILURES=$((FAILURES + 1))
    fi
}

# Setup isolated sandbox
TMP_DIR="$(mktemp -d -t test_tdd_runner_XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

# ------------------------------------------------------------------------------
# Test 1: CLI & Help Flag Check
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 1: CLI & Help Flag Check ---"

assert_true "tdd_runner.sh exists and has executable permissions" \
    "[ -f '$TDD_RUNNER' ] && [ -x '$TDD_RUNNER' ]"

if [ -x "$TDD_RUNNER" ]; then
    HELP_OUTPUT="$("$TDD_RUNNER" --help 2>&1)"
    HELP_EXIT=$?
else
    HELP_OUTPUT=""
    HELP_EXIT=1
fi

assert_true "--help flag exits with code 0" \
    "[ $HELP_EXIT -eq 0 ]"

assert_output_contains "--help documents --flutter-only" \
    "$HELP_OUTPUT" "--flutter-only"

assert_output_contains "--help documents --django-only" \
    "$HELP_OUTPUT" "--django-only"

assert_output_contains "--help documents --postgres-only" \
    "$HELP_OUTPUT" "--postgres-only"

assert_output_contains "--help documents --watch" \
    "$HELP_OUTPUT" "--watch"

assert_output_contains "--help documents target file path pass-through" \
    "$HELP_OUTPUT" "(\[file_path\]|file path|target)"

# ------------------------------------------------------------------------------
# Test 2: Stack Auto-Detection Tests
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 2: Stack Auto-Detection Tests ---"

# 2a: Flutter Stack Detection
MOCK_FLUTTER="$TMP_DIR/mock_flutter"
mkdir -p "$MOCK_FLUTTER/test"
touch "$MOCK_FLUTTER/pubspec.yaml"
touch "$MOCK_FLUTTER/test/sample_test.dart"

FLUTTER_DRY_OUTPUT="$(cd "$MOCK_FLUTTER" && "$TDD_RUNNER" --dry-run 2>&1 || true)"
assert_output_contains "Flutter detection identifies Flutter stack" \
    "$FLUTTER_DRY_OUTPUT" "flutter"

assert_output_contains "Flutter detection generates 'flutter test --no-pub'" \
    "$FLUTTER_DRY_OUTPUT" "flutter test .*--no-pub|flutter test --no-pub"

# 2b: Python/Django Stack Detection with Pytest
MOCK_DJANGO="$TMP_DIR/mock_django"
mkdir -p "$MOCK_DJANGO/.venv/bin"
touch "$MOCK_DJANGO/manage.py"
touch "$MOCK_DJANGO/pytest.ini"
cat << 'EOF' > "$MOCK_DJANGO/.venv/bin/activate"
export VIRTUAL_ENV="mock_venv"
EOF
chmod +x "$MOCK_DJANGO/.venv/bin/activate"
cat << 'EOF' > "$MOCK_DJANGO/.venv/bin/pytest"
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$MOCK_DJANGO/.venv/bin/pytest"

DJANGO_PYTEST_OUTPUT="$(cd "$MOCK_DJANGO" && "$TDD_RUNNER" --dry-run 2>&1 || true)"
assert_output_contains "Python/Django detection notes virtualenv activation" \
    "$DJANGO_PYTEST_OUTPUT" "(\.venv|venv|virtualenv)"

assert_output_contains "Python/Django detection selects pytest when available" \
    "$DJANGO_PYTEST_OUTPUT" "pytest"

# 2c: Fallback to manage.py test when pytest is absent
rm -f "$MOCK_DJANGO/pytest.ini" "$MOCK_DJANGO/.venv/bin/pytest"
DJANGO_MANAGE_OUTPUT="$(cd "$MOCK_DJANGO" && "$TDD_RUNNER" --dry-run 2>&1 || true)"
assert_output_contains "Python/Django falls back to manage.py test when pytest absent" \
    "$DJANGO_MANAGE_OUTPUT" "manage\.py test"

# 2d: PostgreSQL & Migration Integrity Detection
assert_output_contains "Detects and plans makemigrations --check --dry-run" \
    "$DJANGO_MANAGE_OUTPUT" "makemigrations --check --dry-run"

assert_output_contains "Detects and plans database check" \
    "$DJANGO_MANAGE_OUTPUT" "check --database default"

# ------------------------------------------------------------------------------
# Test 3: Targeted File Routing Test
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 3: Targeted File Routing Test ---"

# Target .dart file
DART_ROUTING_OUTPUT="$(cd "$MOCK_FLUTTER" && "$TDD_RUNNER" --dry-run test/widget_test.dart 2>&1 || true)"
assert_output_contains "Passing .dart routes to flutter test for that file" \
    "$DART_ROUTING_OUTPUT" "flutter test.*widget_test\.dart"

assert_output_not_contains "Passing .dart does not execute django/pytest" \
    "$DART_ROUTING_OUTPUT" "manage\.py|pytest"

# Target .py file
PY_ROUTING_OUTPUT="$(cd "$MOCK_DJANGO" && "$TDD_RUNNER" --dry-run apps/core/tests/test_models.py 2>&1 || true)"
assert_output_contains "Passing .py routes to python test runner for that file" \
    "$PY_ROUTING_OUTPUT" "test_models\.py"

assert_output_not_contains "Passing .py does not execute flutter" \
    "$PY_ROUTING_OUTPUT" "flutter"

# Target .sql file
MOCK_SQL="$TMP_DIR/mock_sql"
mkdir -p "$MOCK_SQL"
touch "$MOCK_SQL/verify_schema.sql"

SQL_ROUTING_OUTPUT="$(cd "$MOCK_SQL" && DATABASE_URL="postgres://localhost:5432/testdb" "$TDD_RUNNER" --dry-run verify_schema.sql 2>&1 || true)"
assert_output_contains "Passing .sql routes to psql with ON_ERROR_STOP=1" \
    "$SQL_ROUTING_OUTPUT" "psql.*ON_ERROR_STOP=1"

# ------------------------------------------------------------------------------
# Test 4: Exit Code Propagation Test (Red vs. Green Enforcement)
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 4: Exit Code Propagation Test ---"

# Test 4a: Simulated Failure (RED Phase)
MOCK_FAIL="$TMP_DIR/mock_fail"
mkdir -p "$MOCK_FAIL"
cat << 'EOF' > "$MOCK_FAIL/manage.py"
#!/usr/bin/env bash
echo "Simulated assertion failure in Django tests" >&2
exit 1
EOF
chmod +x "$MOCK_FAIL/manage.py"

FAIL_OUTPUT="$(cd "$MOCK_FAIL" && "$TDD_RUNNER" --django-only 2>&1 || true)"
(cd "$MOCK_FAIL" && "$TDD_RUNNER" --django-only >/dev/null 2>&1)
FAIL_EXIT=$?

assert_true "Failing test returns non-zero exit code" \
    "[ $FAIL_EXIT -ne 0 ]"

assert_output_contains "Failing test outputs [TDD: RED - FAILED]" \
    "$FAIL_OUTPUT" "\[TDD: RED - FAILED\]"

# Test 4b: Simulated Success (GREEN Phase)
MOCK_PASS="$TMP_DIR/mock_pass"
mkdir -p "$MOCK_PASS"
cat << 'EOF' > "$MOCK_PASS/manage.py"
#!/usr/bin/env bash
echo "All 42 tests passed"
exit 0
EOF
chmod +x "$MOCK_PASS/manage.py"

PASS_OUTPUT="$(cd "$MOCK_PASS" && "$TDD_RUNNER" --django-only 2>&1 || true)"
(cd "$MOCK_PASS" && "$TDD_RUNNER" --django-only >/dev/null 2>&1)
PASS_EXIT=$?

assert_true "Passing test returns exit code 0" \
    "[ $PASS_EXIT -eq 0 ]"

assert_output_contains "Passing test outputs [TDD: GREEN - PASSED]" \
    "$PASS_OUTPUT" "\[TDD: GREEN - PASSED\]"

# ------------------------------------------------------------------------------
# Final Test Summary
# ------------------------------------------------------------------------------
echo ""
echo "========================================================================"
if [ "$FAILURES" -eq 0 ]; then
    echo " ALL TDD RUNNER SELF-TESTS PASSED (100%)"
    echo "========================================================================"
    exit 0
else
    echo " SELF-TEST FAILED: $FAILURES assertion(s) failed."
    echo "========================================================================"
    exit 1
fi
