---
name: database-design
description: "Database design principles and decision-making. Schema design, indexing strategy, ORM selection, serverless databases."
risk: safe
source: community
date_added: "2026-02-27"
---

# Database Design

> **Learn to THINK, not copy SQL patterns.**

## 🎯 Selective Reading Rule

**Read ONLY files relevant to the request!** Check the content map, find what you need.

| File | Description | When to Read |
|------|-------------|--------------|
| `database-selection.md` | PostgreSQL vs Neon vs Turso vs SQLite | Choosing database |
| `orm-selection.md` | Drizzle vs Prisma vs Kysely | Choosing ORM |
| `schema-design.md` | Normalization, PKs, relationships | Designing schema |
| `indexing.md` | Index types, composite indexes | Performance tuning |
| `optimization.md` | N+1, EXPLAIN ANALYZE | Query optimization |
| `migrations.md` | Safe migrations, serverless DBs | Schema changes |

---

## ⚠️ Core Principle

- ASK user for database preferences when unclear
- Choose database/ORM based on CONTEXT
- Don't default to PostgreSQL for everything

---

## Decision Checklist

Before designing schema:

- [ ] Asked user about database preference?
- [ ] Chosen database for THIS context?
- [ ] Considered deployment environment?
- [ ] Planned index strategy?
- [ ] Defined relationship types?

---

## Anti-Patterns

❌ Default to PostgreSQL for simple apps (SQLite may suffice)
❌ Skip indexing
❌ Use SELECT * in production
❌ Store JSON when structured data is better
❌ Ignore N+1 queries

## When to Use
Use when selecting a database model, reviewing schema relationships and indexes, or assessing a proposed schema with the bundled advisory tools.

## Schema helper

`scripts/schema_validator.py` is a read-only heuristic inventory, not a Prisma or Drizzle parser. Missing schemas, unsupported formats and heuristic-only results return nonzero with `passed: false` and `analysis_complete: false`. Use the project-local ORM validator for syntax and type checks; review migration and constraint semantics separately.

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
