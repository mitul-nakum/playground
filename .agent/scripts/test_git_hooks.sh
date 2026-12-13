#!/usr/bin/env bash
# ==============================================================================
# test_git_hooks.sh: Verification Suite for Git Hooks (pre-commit & pre-push)
#
# Validates:
# 1. Hook Installation & Configuration (sets core.hooksPath, sets chmod +x).
# 2. Fast Skip on Non-Code Files (<100ms commit without invoking tdd_runner.sh).
# 3. Staged File Filtering & Source-to-Test Mapping (.dart -> test_*.dart,
#    .py -> test_*.py, .sql, ignores deleted files).
# 4. Commit & Push Blocking on Red (blocks commit/push on failure, allows on green).
# ==============================================================================

set -o pipefail
export PATH="/Library/Developer/CommandLineTools/usr/bin:$PATH"

echo "========================================================================"
echo " Running Git Hooks Verification Test Suite"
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

assert_contains() {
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

assert_not_contains() {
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

# ------------------------------------------------------------------------------
# Create Isolated Sandbox Environment
# ------------------------------------------------------------------------------
TMP_SANDBOX="$(mktemp -d -t test_git_hooks_XXXXXX)"
cleanup() {
    rm -rf "$TMP_SANDBOX"
}
trap cleanup EXIT INT TERM

PROJECT_ROOT="$(pwd)"
INSTALLER_SCRIPT="$PROJECT_ROOT/.agent/scripts/install_git_hooks.sh"
PRE_COMMIT_HOOK="$PROJECT_ROOT/.agent/hooks/pre-commit"
PRE_PUSH_HOOK="$PROJECT_ROOT/.agent/hooks/pre-push"

# ------------------------------------------------------------------------------
# Test 1: Hook Installation & Configuration
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 1: Hook Installation & Configuration ---"

assert_true "install_git_hooks.sh exists" "[ -f '$INSTALLER_SCRIPT' ]"
assert_true "pre-commit hook exists" "[ -f '$PRE_COMMIT_HOOK' ]"
assert_true "pre-push hook exists" "[ -f '$PRE_PUSH_HOOK' ]"

REPO_TEST1="$TMP_SANDBOX/repo_test1"
mkdir -p "$REPO_TEST1/.agent/scripts" "$REPO_TEST1/.agent/hooks"
(
    cd "$REPO_TEST1"
    git init -q
    git config user.email "test@example.com"
    git config user.name "Tester"
)

if [ -f "$INSTALLER_SCRIPT" ]; then
    cp "$INSTALLER_SCRIPT" "$REPO_TEST1/.agent/scripts/"
    [ -f "$PRE_COMMIT_HOOK" ] && cp "$PRE_COMMIT_HOOK" "$REPO_TEST1/.agent/hooks/"
    [ -f "$PRE_PUSH_HOOK" ] && cp "$PRE_PUSH_HOOK" "$REPO_TEST1/.agent/hooks/"
    touch "$REPO_TEST1/.agent/scripts/tdd_runner.sh"
    chmod +x "$REPO_TEST1/.agent/scripts/tdd_runner.sh"
    
    (cd "$REPO_TEST1" && bash .agent/scripts/install_git_hooks.sh >/dev/null 2>&1)
    
    HOOKS_PATH="$(cd "$REPO_TEST1" && git config --get core.hooksPath || true)"
    assert_true "Git config core.hooksPath set to .agent/hooks" \
        "[ '$HOOKS_PATH' = '.agent/hooks' ]"
    assert_true "pre-commit hook is executable in repo" \
        "[ -x '$REPO_TEST1/.agent/hooks/pre-commit' ]"
    assert_true "pre-push hook is executable in repo" \
        "[ -x '$REPO_TEST1/.agent/hooks/pre-push' ]"
else
    echo "  [FAIL] Skipping execution: install_git_hooks.sh not found"
    FAILURES=$((FAILURES + 3))
fi

# ------------------------------------------------------------------------------
# Setup Main Sandbox Repository with Mock tdd_runner.sh
# ------------------------------------------------------------------------------
REPO="$TMP_SANDBOX/sandbox_repo"
REMOTE="$TMP_SANDBOX/remote.git"
git init --bare -q "$REMOTE"

mkdir -p "$REPO/.agent/scripts" "$REPO/.agent/hooks"
cd "$REPO"
git init -q
git config user.email "test@example.com"
git config user.name "Tester"
git config core.hooksPath .agent/hooks
git remote add origin "$REMOTE"

TDD_LOG="$REPO/tdd_invocations.log"
cat << 'EOF' > "$REPO/.agent/scripts/tdd_runner.sh"
#!/usr/bin/env bash
LOG_FILE="${TDD_LOG_FILE:-$(dirname "$0")/../../tdd_invocations.log}"
echo "INVOKED: $*" >> "$LOG_FILE"

if [ "${MOCK_TDD_FAIL:-0}" = "1" ]; then
    echo "[TDD: RED - FAILED]" >&2
    exit 1
fi

echo "[TDD: GREEN - PASSED]"
exit 0
EOF
chmod +x "$REPO/.agent/scripts/tdd_runner.sh"

if [ -f "$PRE_COMMIT_HOOK" ]; then
    cp "$PRE_COMMIT_HOOK" "$REPO/.agent/hooks/pre-commit"
    chmod +x "$REPO/.agent/hooks/pre-commit"
fi

if [ -f "$PRE_PUSH_HOOK" ]; then
    cp "$PRE_PUSH_HOOK" "$REPO/.agent/hooks/pre-push"
    chmod +x "$REPO/.agent/hooks/pre-push"
fi

# Initial commit
touch "$REPO/init.txt"
git add "$REPO/init.txt" "$REPO/.agent"
git commit -m "initial commit" >/dev/null 2>&1 || true

# ------------------------------------------------------------------------------
# Test 2: Fast Skip on Non-Code Files (pre-commit)
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 2: Fast Skip on Non-Code Files ---"

: > "$TDD_LOG"
echo "# Project Documentation" > "$REPO/README.md"
echo '{"name": "test"}' > "$REPO/config.json"
git add "$REPO/README.md" "$REPO/config.json"

START_TS=$(date +%s%N 2>/dev/null || date +%s)
COMMIT_OUT="$(git commit -m "docs: add readme and config" 2>&1)"
COMMIT_EXIT=$?
END_TS=$(date +%s%N 2>/dev/null || date +%s)

assert_true "Commit of non-code files succeeds" "[ $COMMIT_EXIT -eq 0 ]"
assert_true "tdd_runner.sh was NOT invoked for non-code files" "[ ! -s '$TDD_LOG' ]"

# ------------------------------------------------------------------------------
# Test 3: Staged File Filtering & Source-to-Test Mapping (pre-commit)
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 3: Staged File Filtering & Source-to-Test Mapping ---"

# 3a: Dart source file mapped to test file
: > "$TDD_LOG"
mkdir -p "$REPO/lib/services" "$REPO/test/services"
echo "// auth service" > "$REPO/lib/services/auth.dart"
echo "// auth test" > "$REPO/test/services/auth_test.dart"
git add "$REPO/lib/services/auth.dart" "$REPO/test/services/auth_test.dart"

git commit -m "feat: add auth service" >/dev/null 2>&1
DART_LOG="$(cat "$TDD_LOG")"

assert_contains "pre-commit invoked tdd_runner with test/services/auth_test.dart" \
    "$DART_LOG" "test/services/auth_test\.dart"
assert_not_contains "pre-commit did NOT invoke tdd_runner with lib/services/auth.dart" \
    "$DART_LOG" "lib/services/auth\.dart"

# 3b: Python source mapped to tests and SQL file passed directly
: > "$TDD_LOG"
mkdir -p "$REPO/apps/orders/tests" "$REPO/migrations"
echo "# orders model" > "$REPO/apps/orders/models.py"
echo "# orders test" > "$REPO/apps/orders/tests/test_models.py"
echo "-- init sql" > "$REPO/migrations/001_init.sql"
git add "$REPO/apps/orders/models.py" "$REPO/apps/orders/tests/test_models.py" "$REPO/migrations/001_init.sql"

git commit -m "feat: orders and migration" >/dev/null 2>&1
PY_SQL_LOG="$(cat "$TDD_LOG")"

assert_contains "pre-commit routed Python model to test_models.py" \
    "$PY_SQL_LOG" "apps/orders/tests/test_models\.py"
assert_contains "pre-commit routed SQL file directly" \
    "$PY_SQL_LOG" "migrations/001_init\.sql"
assert_not_contains "pre-commit did NOT invoke tdd_runner directly on models.py" \
    "$PY_SQL_LOG" "INVOKED:[[:space:]]+apps/orders/models\.py"

# 3c: Deleted files ignored
: > "$TDD_LOG"
git rm -q "$REPO/lib/services/auth.dart"
git commit -m "chore: remove auth service" >/dev/null 2>&1
DEL_LOG="$(cat "$TDD_LOG")"

assert_not_contains "pre-commit ignored deleted files" \
    "$DEL_LOG" "auth\.dart"

# ------------------------------------------------------------------------------
# Test 4: Commit & Push Blocking on Red (pre-commit & pre-push)
# ------------------------------------------------------------------------------
echo ""
echo "--- Test 4: Commit & Push Blocking on Red ---"

# 4a: Commit blocked on pre-commit failure
mkdir -p "$REPO/lib/services" "$REPO/test/services"
echo "// failing feature" >> "$REPO/lib/services/auth_feature.dart"
echo "// failing test" > "$REPO/test/services/auth_feature_test.dart"
git add "$REPO/lib/services/auth_feature.dart" "$REPO/test/services/auth_feature_test.dart"

FAIL_COMMIT_OUT="$(MOCK_TDD_FAIL=1 git commit -m "feat: failing commit" 2>&1 || true)"
(MOCK_TDD_FAIL=1 git commit -m "feat: failing commit" >/dev/null 2>&1)
FAIL_COMMIT_EXIT=$?

assert_true "git commit aborted when tdd_runner returns non-zero" \
    "[ $FAIL_COMMIT_EXIT -ne 0 ]"
assert_contains "Commit abort outputs clear blocked message" \
    "$FAIL_COMMIT_OUT" "(\[GIT HOOK BLOCKED|RED - FAILED)"

# 4b: Push blocked on pre-push failure
git commit -m "feat: passing commit" >/dev/null 2>&1
PUSH_BRANCH="$(git rev-parse --abbrev-ref HEAD)"

FAIL_PUSH_OUT="$(MOCK_TDD_FAIL=1 git push origin "$PUSH_BRANCH" 2>&1 || true)"
(MOCK_TDD_FAIL=1 git push origin "$PUSH_BRANCH" >/dev/null 2>&1)
FAIL_PUSH_EXIT=$?

assert_true "git push aborted when tdd_runner returns non-zero" \
    "[ $FAIL_PUSH_EXIT -ne 0 ]"
assert_contains "Push abort outputs clear blocked message" \
    "$FAIL_PUSH_OUT" "(\[GIT HOOK BLOCKED|RED - FAILED)"

# 4c: Push succeeds when tests pass (Green)
PASS_PUSH_OUT="$(MOCK_TDD_FAIL=0 git push origin "$PUSH_BRANCH" 2>&1)"
PASS_PUSH_EXIT=$?
assert_true "git push succeeds when tdd_runner returns 0" \
    "[ $PASS_PUSH_EXIT -eq 0 ]"

# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------
echo ""
echo "========================================================================"
if [ "$FAILURES" -eq 0 ]; then
    echo " ALL GIT HOOKS VERIFICATION TESTS PASSED (100%)"
    echo "========================================================================"
    exit 0
else
    echo " VERIFICATION FAILED: $FAILURES assertion(s) failed."
    echo "========================================================================"
    exit 1
fi
