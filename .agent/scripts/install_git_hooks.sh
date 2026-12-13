#!/usr/bin/env bash
# ==============================================================================
# .agent/scripts/install_git_hooks.sh: Git Hooks Installer & Activator
#
# Configures the local Git repository to activate version-controlled hooks in
# .agent/hooks (pre-commit and pre-push) by setting git config core.hooksPath.
# ==============================================================================

set -euo pipefail

export PATH="/Library/Developer/CommandLineTools/usr/bin:$PATH"

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

echo "========================================================================"
echo " Installing and Activating Antigravity Git Hooks"
echo " Target Repository: $REPO_ROOT"
echo "========================================================================"

# 1. Verify tdd_runner.sh exists
TDD_RUNNER=".agent/scripts/tdd_runner.sh"
if [[ ! -f "$TDD_RUNNER" ]]; then
    echo "[install_git_hooks] Error: $TDD_RUNNER not found!" >&2
    exit 1
fi
chmod +x "$TDD_RUNNER"

# 2. Ensure hooks directory exists and hooks are executable
mkdir -p .agent/hooks

if [[ -f ".agent/hooks/pre-commit" ]]; then
    chmod +x .agent/hooks/pre-commit
    echo "  [ok] Set executable permissions on .agent/hooks/pre-commit"
else
    echo "  [warning] .agent/hooks/pre-commit not found!" >&2
fi

if [[ -f ".agent/hooks/pre-push" ]]; then
    chmod +x .agent/hooks/pre-push
    echo "  [ok] Set executable permissions on .agent/hooks/pre-push"
else
    echo "  [warning] .agent/hooks/pre-push not found!" >&2
fi

# 3. Ensure git repository is initialized
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "[install_git_hooks] Initializing git repository..."
    git init -q
fi

# 4. Configure core.hooksPath to point to .agent/hooks
echo "[install_git_hooks] Configuring core.hooksPath -> .agent/hooks..."
git config core.hooksPath .agent/hooks

ACTIVE_HOOKS_PATH="$(git config --get core.hooksPath || true)"
echo "========================================================================"
echo " Git Hooks Successfully Installed & Activated!"
echo " Active core.hooksPath: $ACTIVE_HOOKS_PATH"
echo "========================================================================"
