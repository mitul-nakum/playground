---
name: postgres-best-practices
description: "Postgres performance optimization and best practices from Supabase. Use this skill when writing, reviewing, or optimizing Postgres queries, schema designs, or database configurations."
risk: critical
source: community
date_added: "2026-02-27"
---

# Supabase Postgres Best Practices

Community-bundled Postgres guide attributed to Supabase; upstream maintenance and example performance numbers are not independently certified. Contains rules across 8 categories, prioritized by impact to guide automated query optimization and schema design.

## When to Use
Reference these guidelines when:
- Writing SQL queries or designing schemas
- Implementing indexes or query optimization
- Reviewing database performance issues
- Configuring connection pooling or scaling
- Optimizing for Postgres-specific features
- Working with Row-Level Security (RLS)

## Rule Categories by Priority

| Priority | Category | Impact | Prefix |
|----------|----------|--------|--------|
| 1 | Query Performance | CRITICAL | `query-` |
| 2 | Connection Management | CRITICAL | `conn-` |
| 3 | Security & RLS | CRITICAL | `security-` |
| 4 | Schema Design | HIGH | `schema-` |
| 5 | Concurrency & Locking | MEDIUM-HIGH | `lock-` |
| 6 | Data Access Patterns | MEDIUM | `data-` |
| 7 | Monitoring & Diagnostics | LOW-MEDIUM | `monitor-` |
| 8 | Advanced Features | LOW | `advanced-` |

## How to Use

Read individual rule files for detailed explanations and SQL examples:

```
rules/query-missing-indexes.md
rules/query-partial-indexes.md
rules/_sections.md
```

Each rule file contains:
- Brief explanation of why it matters
- Incorrect SQL example with explanation
- Correct SQL example with explanation
- Optional EXPLAIN output or metrics
- Additional context and references
- Supabase-specific notes (when applicable)

## Full Compiled Document

For the complete guide with all rules expanded: `AGENTS.md`

### When to Use
This skill is applicable to execute the workflow or actions described in the overview.

## Limitations
- Use this skill only when the task clearly matches the scope described above.
- Do not treat the output as a substitute for environment-specific validation, testing, or expert review.
- Stop and ask for clarification if required inputs, permissions, safety boundaries, or success criteria are missing.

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
