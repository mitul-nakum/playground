#!/usr/bin/env bash
# ==============================================================================
# install_stack_skills.sh: Sparse Git installer for Antigravity Stack Skills
#
# Fetches Flutter, PostgreSQL, and Python/Django skills from
# https://github.com/sickn33/antigravity-awesome-skills into .agent/skills/
# (or ~/.antigravity/skills/ if --global is passed), using Git sparse-checkout,
# and injects stack-specific TDD overrides.
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Parse Arguments & Target Directory
# ------------------------------------------------------------------------------
REPO_URL="https://github.com/sickn33/antigravity-awesome-skills.git"
TARGET_DIR=".agent/skills"

for arg in "$@"; do
    case "$arg" in
        --global)
            TARGET_DIR="$HOME/.antigravity/skills"
            ;;
        --help|-h)
            echo "Usage: $0 [--global] [custom_target_dir]"
            exit 0
            ;;
        *)
            if [[ "$arg" != --* ]]; then
                TARGET_DIR="$arg"
            fi
            ;;
    esac
done

if [ "$TARGET_DIR" = ".agent/skills" ] && [ ! -d ".agent" ] && [ -d "../skills" ]; then
    TARGET_DIR="../skills"
fi

echo "========================================================================"
echo " Antigravity Stack Skills Installer"
echo " Target Directory: $TARGET_DIR"
echo "========================================================================"

mkdir -p "$TARGET_DIR"

# ------------------------------------------------------------------------------
# 2. Temporary Directory with Automatic Cleanup
# ------------------------------------------------------------------------------
TMP_DIR="$(mktemp -d -t antigravity_awesome_skills_XXXXXX)"
cleanup() {
    local exit_code=$?
    echo "[installer] Cleaning up temporary directory $TMP_DIR..."
    rm -rf "$TMP_DIR"
    exit $exit_code
}
trap cleanup EXIT INT TERM

REPO_DIR="$TMP_DIR/repo"

# ------------------------------------------------------------------------------
# 3. Clone Repository Metadata with Blob-less Sparse Checkout
# ------------------------------------------------------------------------------
echo "[installer] Initializing sparse clone of $REPO_URL..."
git clone --depth 1 --filter=blob:none --sparse "$REPO_URL" "$REPO_DIR"

# ------------------------------------------------------------------------------
# 4. Discover and Match Target Skills from Remote Tree
# ------------------------------------------------------------------------------
echo "[installer] Discovering skills in remote tree (HEAD:skills)..."

# Fixed targets as specified:
# Python / Django: django-pro, python-pro, python-development-python-scaffold
# Flutter / Dart: flutter-expert (plus dynamic discovery of flutter* / dart*)
# PostgreSQL / Database: postgres-best-practices, postgresql, database-design
FIXED_TARGETS=(
    "django-pro"
    "python-pro"
    "python-development-python-scaffold"
    "flutter-expert"
    "postgres-best-practices"
    "postgresql"
    "database-design"
)

# Fetch available folder names in skills/
AVAILABLE_SKILLS=()
while IFS= read -r skill_name; do
    if [ -n "$skill_name" ]; then
        AVAILABLE_SKILLS+=("$skill_name")
    fi
done < <(git -C "$REPO_DIR" ls-tree -d --name-only HEAD:skills)

MATCHED_SKILLS=()

# Match fixed targets if available upstream
for target in "${FIXED_TARGETS[@]}"; do
    for avail in "${AVAILABLE_SKILLS[@]}"; do
        if [ "$avail" = "$target" ]; then
            # Avoid duplicate entries
            if [[ ! " ${MATCHED_SKILLS[*]:-} " =~ " ${avail} " ]]; then
                MATCHED_SKILLS+=("$avail")
            fi
        fi
    done
done

# Dynamic discovery for any additional flutter* or dart* skills
for avail in "${AVAILABLE_SKILLS[@]}"; do
    if [[ "$avail" =~ ^(flutter|dart) ]]; then
        if [[ ! " ${MATCHED_SKILLS[*]:-} " =~ " ${avail} " ]]; then
            MATCHED_SKILLS+=("$avail")
        fi
    fi
done

echo "[installer] Matched ${#MATCHED_SKILLS[@]} skills to install:"
for s in "${MATCHED_SKILLS[@]}"; do
    echo "  - $s"
done

# ------------------------------------------------------------------------------
# 5. Sparse Checkout Set & Copy Skills
# ------------------------------------------------------------------------------
SPARSE_PATHS=()
for s in "${MATCHED_SKILLS[@]}"; do
    SPARSE_PATHS+=("skills/$s")
done

echo "[installer] Setting sparse checkout for matched paths..."
git -C "$REPO_DIR" sparse-checkout set "${SPARSE_PATHS[@]}"

echo "[installer] Copying skills to $TARGET_DIR..."
for s in "${MATCHED_SKILLS[@]}"; do
    SRC_DIR="$REPO_DIR/skills/$s"
    DEST_DIR="$TARGET_DIR/$s"
    if [ -d "$SRC_DIR" ]; then
        mkdir -p "$DEST_DIR"
        cp -R "$SRC_DIR/"* "$DEST_DIR/"
        echo "  [installed] $s -> $DEST_DIR"
    else
        echo "  [warning] Source directory $SRC_DIR not found, skipping."
    fi
done

# ------------------------------------------------------------------------------
# 6. Inject Stack-Specific TDD Overrides into SKILL.md
# ------------------------------------------------------------------------------
echo "[installer] Injecting stack-specific TDD overrides..."

FLUTTER_TDD_BLOCK=$(cat << 'EOF'

## Strict TDD Override (Red-Green-Refactor)

> [!IMPORTANT]
> **MANDATORY TDD ENFORCEMENT: FLUTTER & DART**
> You must strictly execute the Red-Green-Refactor cycle for all Flutter and Dart features. Use `.agent/scripts/tdd_runner.sh` as the default test runner command for verifying Red and Green phases.

1. **Phase 1 (Red)**:
   - NEVER write or modify UI or state implementation (widgets, state management, BLoC, Provider, Riverpod, controllers) before writing a failing test first.
   - Author unit, widget, bloc, or provider tests using `flutter test` (`testWidgets`, `blocTest`, unit test cases).
   - Execute `.agent/scripts/tdd_runner.sh <test_file.dart>` (or `flutter test`) and confirm the test fails with `[TDD: RED - FAILED]` for the expected reason before writing any feature code.
2. **Phase 2 (Green)**:
   - Write the minimal, idiomatic Dart/Flutter widget or state logic strictly required to make the test pass.
   - Re-run `.agent/scripts/tdd_runner.sh` (or `flutter test`) and confirm `[TDD: GREEN - PASSED]` (Green status, exit code 0).
3. **Phase 3 (Refactor)**:
   - Optimize widget rebuilds, extract reusable components, enforce clean architecture, and clean up duplication while keeping all tests green.
EOF
)

PYTHON_TDD_BLOCK=$(cat << 'EOF'

## Strict TDD Override (Red-Green-Refactor)

> [!IMPORTANT]
> **MANDATORY TDD ENFORCEMENT: PYTHON & DJANGO**
> You must strictly execute the Red-Green-Refactor cycle for all Python and Django development. Use `.agent/scripts/tdd_runner.sh` as the default test runner command for verifying Red and Green phases.

1. **Phase 1 (Red)**:
   - NEVER write or modify implementation code (models, views, serializers, or services) before writing a failing test first.
   - Author comprehensive unit and integration tests using `pytest` or `python manage.py test`.
   - Execute `.agent/scripts/tdd_runner.sh <test_file.py>` (or `pytest` / `python manage.py test`) and confirm the new test fails with `[TDD: RED - FAILED]` for the expected reason before implementing features.
2. **Phase 2 (Green)**:
   - Write the minimal, idiomatic Python/Django code necessary to make the test pass.
   - Re-run `.agent/scripts/tdd_runner.sh` (or `pytest` / `python manage.py test`) and confirm `[TDD: GREEN - PASSED]` (green status, exit code 0).
3. **Phase 3 (Refactor)**:
   - Optimize queries (prevent N+1 queries with `select_related`/`prefetch_related`), add type hints (`typing`), and ensure PEP 8 compliance while keeping all tests green.
EOF
)

POSTGRES_TDD_BLOCK=$(cat << 'EOF'

## Strict TDD Override (Red-Green-Refactor)

> [!IMPORTANT]
> **MANDATORY TDD ENFORCEMENT: POSTGRESQL & DATABASE DESIGN**
> You must strictly execute the Red-Green-Refactor cycle for all database schema, query, and migration tasks. Use `.agent/scripts/tdd_runner.sh` as the default test runner command for verifying Red and Green phases.

1. **Phase 1 (Red)**:
   - Author constraint, index, and schema test assertions before applying any schema or query changes.
   - Author migration reversibility tests (validating both forward migration and backward rollback).
   - Perform query plan verification: run `EXPLAIN ANALYZE` on targeted queries to verify query plans, identify sequential scans, and establish performance baselines.
   - Execute `.agent/scripts/tdd_runner.sh --postgres-only` (or `<file.sql>`) and confirm `[TDD: RED - FAILED]` on missing constraints, missing indexes, un-reversible migrations, or slow query plans.
2. **Phase 2 (Green)**:
   - Author the minimal migration DDL, constraint definition, index creation, or SQL query required to satisfy assertions.
   - Verify migration applies cleanly, test rollback reversibility, and re-run `.agent/scripts/tdd_runner.sh` to confirm `[TDD: GREEN - PASSED]` (exit code 0).
3. **Phase 3 (Refactor)**:
   - Optimize index definitions (B-Tree, GIN, partial indexes), re-check `EXPLAIN ANALYZE` execution costs, and verify query efficiency under load while keeping all tests passing.
EOF
)

inject_tdd() {
    local skill_name="$1"
    local skill_file="$TARGET_DIR/$skill_name/SKILL.md"

    if [ ! -f "$skill_file" ]; then
        return
    fi

    if grep -q "## Strict TDD Override (Red-Green-Refactor)" "$skill_file"; then
        echo "  [skip] $skill_name: TDD override already present."
        return
    fi

    case "$skill_name" in
        flutter*|dart*)
            echo "$FLUTTER_TDD_BLOCK" >> "$skill_file"
            echo "  [injected] Flutter TDD override -> $skill_name/SKILL.md"
            ;;
        django*|python*)
            echo "$PYTHON_TDD_BLOCK" >> "$skill_file"
            echo "  [injected] Python/Django TDD override -> $skill_name/SKILL.md"
            ;;
        postgres*|postgresql*|database*)
            echo "$POSTGRES_TDD_BLOCK" >> "$skill_file"
            echo "  [injected] PostgreSQL TDD override -> $skill_name/SKILL.md"
            ;;
        *)
            echo "  [notice] $skill_name: Unmatched stack category, skipping override injection."
            ;;
    esac
}

for s in "${MATCHED_SKILLS[@]}"; do
    inject_tdd "$s"
done

echo ""
echo "========================================================================"
echo " Stack Skills Successfully Installed into $TARGET_DIR"
echo "========================================================================"
