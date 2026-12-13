#!/usr/bin/env bash
# ==============================================================================
# test_install_stack_skills.sh: Verification Suite for Stack Skills Installer
#
# Validates:
# 1. Skill Directory & File Existence (django-pro, python-pro, flutter-expert,
#    postgres-best-practices or postgresql).
# 2. YAML Frontmatter Validation (starts with ---, has name: and description:).
# 3. Stack-Specific TDD Override Verification (Strict TDD section, flutter test,
#    pytest/manage.py test, EXPLAIN ANALYZE / reversibility).
# 4. Clean Workspace Check (No temporary clone directories left behind).
# ==============================================================================

set -o pipefail

# ------------------------------------------------------------------------------
# Target Directory Resolution
# ------------------------------------------------------------------------------
TARGET_DIR=".agent/skills"
if [ "$1" = "--global" ]; then
    TARGET_DIR="$HOME/.antigravity/skills"
elif [ -n "$1" ]; then
    TARGET_DIR="$1"
elif [ ! -d "$TARGET_DIR" ] && [ -d "../skills" ]; then
    TARGET_DIR="../skills"
fi

echo "========================================================================"
echo " Running Skills Installation Verification Suite"
echo " Target Directory: $TARGET_DIR"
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

# ------------------------------------------------------------------------------
# 1. Skill Directory & File Existence
# ------------------------------------------------------------------------------
echo ""
echo "--- Checking Skill Directory & File Existence ---"

assert_true "Target skills directory exists ($TARGET_DIR)" \
    "[ -d '$TARGET_DIR' ]"

assert_true "SKILL.md exists and is non-empty for django-pro" \
    "[ -s '$TARGET_DIR/django-pro/SKILL.md' ]"

assert_true "SKILL.md exists and is non-empty for python-pro" \
    "[ -s '$TARGET_DIR/python-pro/SKILL.md' ]"

assert_true "SKILL.md exists and is non-empty for flutter-expert" \
    "[ -s '$TARGET_DIR/flutter-expert/SKILL.md' ]"

assert_true "SKILL.md exists and is non-empty for postgres-best-practices or postgresql" \
    "[ -s '$TARGET_DIR/postgres-best-practices/SKILL.md' ] || [ -s '$TARGET_DIR/postgresql/SKILL.md' ]"

# ------------------------------------------------------------------------------
# 2. YAML Frontmatter Validation
# ------------------------------------------------------------------------------
echo ""
echo "--- Checking YAML Frontmatter Validation ---"

validate_frontmatter() {
    local skill_file="$1"
    local skill_name
    skill_name="$(basename "$(dirname "$skill_file")")"

    if [ ! -f "$skill_file" ]; then
        echo "  [FAIL] $skill_name: File $skill_file does not exist"
        FAILURES=$((FAILURES + 1))
        return
    fi

    # Check starts with ---
    local first_line
    first_line="$(head -n 1 "$skill_file" | tr -d '\r')"
    if [ "$first_line" != "---" ]; then
        echo "  [FAIL] $skill_name: SKILL.md does not start with '---' (Found: '$first_line')"
        FAILURES=$((FAILURES + 1))
        return
    fi

    # Extract frontmatter between first and second '---'
    local frontmatter
    frontmatter="$(awk 'NR>1 {if ($0 ~ /^---[[:space:]]*$/) exit; print}' "$skill_file")"

    if [ -z "$frontmatter" ]; then
        echo "  [FAIL] $skill_name: Empty frontmatter or closing '---' missing"
        FAILURES=$((FAILURES + 1))
        return
    fi

    if echo "$frontmatter" | grep -q "^name:"; then
        echo "  [PASS] $skill_name: Contains valid 'name:' in frontmatter"
    else
        echo "  [FAIL] $skill_name: Missing 'name:' in frontmatter"
        FAILURES=$((FAILURES + 1))
    fi

    if echo "$frontmatter" | grep -q "^description:"; then
        echo "  [PASS] $skill_name: Contains valid 'description:' in frontmatter"
    else
        echo "  [FAIL] $skill_name: Missing 'description:' in frontmatter"
        FAILURES=$((FAILURES + 1))
    fi
}

for skill in django-pro python-pro flutter-expert postgres-best-practices postgresql; do
    if [ -f "$TARGET_DIR/$skill/SKILL.md" ]; then
        validate_frontmatter "$TARGET_DIR/$skill/SKILL.md"
    fi
done

# ------------------------------------------------------------------------------
# 3. Stack-Specific TDD Override Verification
# ------------------------------------------------------------------------------
echo ""
echo "--- Checking Stack-Specific TDD Overrides ---"

# Flutter skills validation
check_flutter_tdd() {
    local skill_file="$1"
    local skill_name
    skill_name="$(basename "$(dirname "$skill_file")")"

    if [ ! -f "$skill_file" ]; then
        echo "  [FAIL] $skill_name: File missing for Flutter TDD check"
        FAILURES=$((FAILURES + 1))
        return
    fi

    assert_true "$skill_name: Contains '## Strict TDD Override (Red-Green-Refactor)'" \
        "grep -q '## Strict TDD Override (Red-Green-Refactor)' '$skill_file'"

    assert_true "$skill_name: Mandates 'flutter test' (unit/widget/bloc/provider tests)" \
        "grep -qi 'flutter test' '$skill_file' && grep -qiE 'widget|unit|bloc|provider' '$skill_file'"

    assert_true "$skill_name: Requires failing test before UI or state implementation" \
        "grep -qiE 'UI|state' '$skill_file' && grep -qiE 'failing test|Red phase|before.*implement' '$skill_file'"
}

# Python/Django skills validation
check_python_tdd() {
    local skill_file="$1"
    local skill_name
    skill_name="$(basename "$(dirname "$skill_file")")"

    if [ ! -f "$skill_file" ]; then
        echo "  [FAIL] $skill_name: File missing for Python/Django TDD check"
        FAILURES=$((FAILURES + 1))
        return
    fi

    assert_true "$skill_name: Contains '## Strict TDD Override (Red-Green-Refactor)'" \
        "grep -q '## Strict TDD Override (Red-Green-Refactor)' '$skill_file'"

    assert_true "$skill_name: Mandates pytest or python manage.py test" \
        "grep -qE 'pytest|manage\.py test' '$skill_file'"

    assert_true "$skill_name: Mandates failing test before models, views, serializers, or services" \
        "grep -qiE 'models?|views?|serializers?|services?' '$skill_file' && grep -qiE 'failing test|Red phase|before.*implement' '$skill_file'"
}

# PostgreSQL skills validation
check_postgres_tdd() {
    local skill_file="$1"
    local skill_name
    skill_name="$(basename "$(dirname "$skill_file")")"

    if [ ! -f "$skill_file" ]; then
        echo "  [FAIL] $skill_name: File missing for PostgreSQL TDD check"
        FAILURES=$((FAILURES + 1))
        return
    fi

    assert_true "$skill_name: Contains '## Strict TDD Override (Red-Green-Refactor)'" \
        "grep -q '## Strict TDD Override (Red-Green-Refactor)' '$skill_file'"

    assert_true "$skill_name: Mandates migration reversibility tests" \
        "grep -qiE 'migration.*reversib|reversib.*migration|rollback' '$skill_file'"

    assert_true "$skill_name: Mandates query plan verification (EXPLAIN ANALYZE)" \
        "grep -q 'EXPLAIN ANALYZE' '$skill_file'"

    assert_true "$skill_name: Mandates constraint and index assertions before schema/query changes" \
        "grep -qiE 'constraint|index' '$skill_file' && grep -qiE 'schema|query' '$skill_file'"
}

if [ -f "$TARGET_DIR/flutter-expert/SKILL.md" ]; then
    check_flutter_tdd "$TARGET_DIR/flutter-expert/SKILL.md"
else
    echo "  [FAIL] flutter-expert: Not found to verify Flutter TDD override"
    FAILURES=$((FAILURES + 1))
fi

for py_skill in django-pro python-pro; do
    if [ -f "$TARGET_DIR/$py_skill/SKILL.md" ]; then
        check_python_tdd "$TARGET_DIR/$py_skill/SKILL.md"
    else
        echo "  [FAIL] $py_skill: Not found to verify Python/Django TDD override"
        FAILURES=$((FAILURES + 1))
    fi
done

found_pg=false
for pg_skill in postgres-best-practices postgresql; do
    if [ -f "$TARGET_DIR/$pg_skill/SKILL.md" ]; then
        check_postgres_tdd "$TARGET_DIR/$pg_skill/SKILL.md"
        found_pg=true
        break
    fi
done
if [ "$found_pg" = false ]; then
    echo "  [FAIL] PostgreSQL skill: Neither postgres-best-practices nor postgresql found for TDD check"
    FAILURES=$((FAILURES + 1))
fi

# ------------------------------------------------------------------------------
# 4. Clean Workspace Check
# ------------------------------------------------------------------------------
echo ""
echo "--- Checking Clean Workspace ---"

assert_true "No temporary clone directories in /tmp (antigravity_awesome_skills_*)" \
    "[ -z \"\$(find /tmp -maxdepth 1 -type d -name 'antigravity_awesome_skills_*' 2>/dev/null)\" ]"

assert_true "No leftover repo clone in current directory" \
    "[ ! -d 'antigravity-awesome-skills' ] && [ ! -d '.temp_skills_clone' ]"

# ------------------------------------------------------------------------------
# Summary & Exit Code
# ------------------------------------------------------------------------------
echo ""
echo "========================================================================"
if [ "$FAILURES" -eq 0 ]; then
    echo " ALL VERIFICATION ASSERTIONS PASSED (100%)"
    echo "========================================================================"
    exit 0
else
    echo " VERIFICATION FAILED: $FAILURES assertion(s) failed."
    echo "========================================================================"
    exit 1
fi
