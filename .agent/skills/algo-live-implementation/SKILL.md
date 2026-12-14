---
name: algo-live-implementation
description: >-
  Implements a production live MetaTrader 5 trading algorithm from a validated tick
  simulator across the ParaSparsh Grid stack — live engine package, subprocess worker,
  Django models/migrations, setting schemas/forms, Sneat dashboard & diagnostics UI,
  Telegram alerts, and 100% simulator-to-live parity tests — orchestrated via /swarm.
---

# Live MT5 Algorithm Implementation from Tick Simulation (`/swarm`)

Use this skill when taking a validated tick simulator (`trading/<name>_simulator.py` and `docs/<name>_strategy.md` produced by `algo-tick-simulation`) and implementing the production live MT5 algorithm across the Django dashboard, database, and worker stack.

## Non-Negotiable Production Invariants

1. **100% Simulator-to-Live Mathematical Parity**
   - Reuse or share the exact causal tick/indicator core from `trading/<name>_simulator.py` inside `trading/<name>_algo/` (`__init__.py`, `<name>_core.py`, `engine.py`, `sizing.py`, `diagnostics.py`).
   - Do not alter validated entry, exit, or sizing math during porting; prove tick-for-tick signal and SL/TP level parity via automated `unittest` parity tests.

2. **MT5 IPC Safety, Broker Stops & Process Concurrency**
   - **MT5 Lock**: Every `MetaTrader5` API call must execute inside `with mt5_lock:` (`CrossProcessMT5Lock` from `config/settings.py`). Preserve per-thread re-entrancy.
   - **Broker Constraints**: Clamp SL/TP modifications and order placement against broker `stops_level`, `freeze_level`, symbol `point`/`digits`, `volume_min`/`volume_max`/`volume_step`, and cent-account contract sizes (`docs/06_stops_level_and_risk_management.md`).
   - **SQLite WAL & Non-Blocking Startup**: Persist worker DB updates via `execute_with_db_retry` / `save_with_retry` (`trading/bot_manager.py`). Keep worker initialization asynchronous (`is_ready` handshake) and never block Django HTTP requests.
   - **Exception & Secret Hygiene**: Follow `docs/Production Exception Handling Standard.md` — use `logger.error(..., exc_info=True)` and record critical events via `trading/account_logger.py` and `trading/system_logger.py` (`SystemEventLog`). Never put silent `except: pass` in trading-critical paths, and never log MT5 passwords or Telegram tokens.

3. **HTML5 `NumberInput` `min`/`step` Alignment (Mandatory)**
   - Keep numeric defaults and step constraints mathematically aligned (`Decimal(min) % Decimal(step) == 0`, `(Decimal(val) - step_base) % Decimal(step) == 0`) across `trading/models.py`, `config/settings.yaml` (`symbol_settings`), `trading/forms.py`, `trading/setting_schemas.py`, and Bulk Edit `fieldSteps` in `templates/trading/account_list.html`.

## Companion Skills to Activate by Layer

Workers must read and apply the matching workspace skills from `.agent/skills/`:

- **Live Engine, Performance & Risk**: `python-pro`, `python-development-python-scaffold`, `python-performance-optimization`, `error-handling-patterns`, `risk-manager`
- **Database Schema, Migrations & SQLite Optimization**: `database-design`, `database-migration`, `database-optimizer`, `sql-optimization-patterns`
- **Django Backend, Forms, Worker & API Security**: `django-pro`, `django-tdd-pro`, `devops-troubleshooter`, `backend-security-coder`
- **Dashboard UI/UX, Diagnostics & Charts**: `ui-ux-designer`, `kpi-dashboard-design`, `javascript-pro`, `modern-javascript-patterns`, `frontend-security-coder`
- **Testing, Log Forensics & Final Security Audit**: `python-testing-patterns`, `unit-testing-test-generate`, `debugger`, `debugging-strategies`, `error-detective`, `security-auditor`

---

## `/swarm` Execution Workflow

When invoked, run `/swarm` in isolated git worktrees with these exact worker roles and model assignments:

### 1. Live Engine Package, Worker Dispatch & Parity TDD
- **Worker**: `engine-architect` | **Model**: `Gemini 4 Neon Medium`
- **Skills to load**: `python-pro`, `python-development-python-scaffold`, `python-performance-optimization`, `error-handling-patterns`, `risk-manager`, `python-testing-patterns`, `unit-testing-test-generate`
- **Responsibilities**:
  1. Write failing `stdlib unittest` tests first in `tests/test_<name>_algo.py` using `MockTick`/`MockPosition` covering:
     - **Simulator-to-live parity**: feeding identical tick streams into `trading/<name>_simulator.py` and `trading/<name>_algo/engine.py` yields identical entries, TP1/partial closes, break-even shifts, trailing SL updates, and lot sizes.
     - **Live execution edge cases**: `mt5_lock` acquisition, broker `stops_level` minimum distance clamping, state reconstruction from open MT5 positions after worker restart, retcode/requote rejection handling, and bounded `O(1)` memory buffers.
  2. Implement `trading/<name>_algo/` (`__init__.py`, `<name>_core.py`, `engine.py`, `sizing.py`, `diagnostics.py`).
  3. Wire worker startup/loop dispatch in `trading/worker.py`, per-account file logging in `trading/account_logger.py`, and structured trade/alert formatting in `trading/telegram_notify.py` (plus `paras_sparsh_node/` config sync if applicable).

### 2. Database Schema, Migrations, Settings Registry & Django Views
- **Worker**: `backend-integrator` | **Model**: `Gemini 4 Hydrogen Medium`
- **Skills to load**: `database-design`, `database-migration`, `database-optimizer`, `sql-optimization-patterns`, `django-pro`, `django-tdd-pro`, `backend-security-coder`
- **Responsibilities**:
  1. Add the new `ALGORITHM_CHOICES` key and prefixed strategy fields (populated with the frozen defaults from `algo-tick-simulation`) to `TradingAccount` in `trading/models.py`; generate clean migrations via `python manage.py makemigrations`.
  2. Register defaults and symbol presets in `config/settings.yaml` and `config/settings.py`.
  3. Register all fields in `trading/setting_schemas.py` (`SETTING_GROUPS`) so Compare Settings, Bulk Edit, Copy Settings, Excel Export, and Change History stay automatically synchronized.
  4. Configure form fields, clean validation, and aligned `forms.NumberInput` widgets in `trading/forms.py`, and expose live diagnostic/status JSON endpoints in `trading/views.py`, `trading/api_views.py`, `trading/urls.py`, and `dashboard/views.py` without N+1 queries.

### 3. Account Forms, Live Diagnostics & Sneat Dashboard UI/UX
- **Worker**: `ui-integrator` | **Model**: `Gemini 4 Hydrogen Medium`
- **Skills to load**: `ui-ux-designer`, `kpi-dashboard-design`, `javascript-pro`, `modern-javascript-patterns`, `frontend-security-coder`
- **Responsibilities**:
  1. Add the collapsible strategy configuration card and dynamic `algorithm_type` JS toggles in `templates/trading/account_form.html`.
  2. Update `templates/trading/account_list.html` (algorithm badge rendering + `fieldSteps` map synced with `trading/forms.py`) and `templates/dashboard/home.html`.
  3. Build the live real-time diagnostics panel (regime/signal state, gate checklist, active position management, and Chart.js / HTML5 Canvas visualization in `static/js/` if needed) in `templates/trading/account_detail.html` with XSS-safe DOM updates.
  4. Validate all numeric inputs and Django checks:
     ```bash
     python -m unittest tests/test_form_widgets.py
     python manage.py check
     ```

### 4. Final Independent Production, Parity & Security Review
- **Worker**: `final-reviewer` | **Model**: `Gemini 4 Neon Medium`
- **Skills to load**: `security-auditor`, `devops-troubleshooter`, `error-detective`, `django-tdd-pro`
- **Responsibilities**:
  1. Perform a **read-only** audit of the complete `git diff`, migration files, and full verification output:
     ```bash
     python manage.py check
     python -m unittest tests/test_form_widgets.py
     python -m unittest tests/test_<name>_simulator.py
     python -m unittest tests/test_<name>_algo.py
     ```
  2. Verify: 100% simulator-to-live parameter/math parity, every MT5 call inside `with mt5_lock:`, worker DB writes wrapped in retry helpers, zero silent `except: pass`, zero secret/credential leakage, complete `setting_schemas.py` + `fieldSteps` synchronization, and up-to-date documentation in `docs/`.

### 5. Swarm Worktree & Temporary Branch Cleanup (Mandatory)
- Once all worker changes are merged into the active working branch (e.g. `btc` or `main`), **always** terminate every worker with `swarm(action="kill")` so temporary worktrees are removed.
- Verify with `git worktree list` and `git branch` that no leftover `swarm-*` worktrees or temporary `swarm-*` branches remain; if any remain, remove them (`git worktree remove --force <path>` and `git branch -D <branch>`).
