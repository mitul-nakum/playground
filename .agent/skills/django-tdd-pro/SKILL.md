---
name: django-tdd-pro
description: >-
  Enforce strict Test-Driven Development (TDD), Django ORM optimization, and architecture
  standards for Python, Django, DRF (Django REST Framework), models, views,
  serializers, services, selectors, querysets, managers, and backend tasks.
---

# Django TDD Pro

`django-tdd-pro` enforces strict Test-Driven Development (TDD), high-performance Django ORM patterns, clean separation of concerns, and security standards across Python and Django projects.

---

## 1. Strict TDD Workflow (Red -> Green -> Refactor)

> [!IMPORTANT]
> **IRON RULE: TEST FIRST, NO EXCEPTIONS.**
> NEVER write or modify implementation code (models, views, serializers, services, selectors, tasks) before writing a failing test first. Any code change without a preceding failing test is a violation of this standard.

The agent must strictly execute all three phases in sequence:

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  Phase 1: RED   │  ───> │ Phase 2: GREEN  │  ───> │Phase 3: REFACTOR│
│ Write failing   │       │ Minimal code to │       │ Optimize queries│
│ test & run      │       │ pass the test   │       │ & add typing    │
└─────────────────┘       └─────────────────┘       └─────────────────┘
```

### Phase 1 (Red)
- **Action**: Write unit/integration tests using `pytest` or `python manage.py test`.
- **Target Coverage**: Cover edge cases, input validation, permission boundaries, and expected return payloads.
- **Execution**: Execute `.agent/skills/django-tdd-pro/scripts/run_tests.sh` on the newly written test.
- **Verification**: Confirm the new test fails for the expected reason (e.g., `AssertionError`, missing model/attribute, HTTP 404/400 instead of 200), rather than a syntax error or broken test harness.

### Phase 2 (Green)
- **Action**: Write the minimal, idiomatic Python/Django code required to make the test pass.
- **Guideline**: Do not write speculative, un-tested code. Keep changes strictly focused on satisfying the failing assertions.
- **Execution**: Re-run `.agent/skills/django-tdd-pro/scripts/run_tests.sh`.
- **Verification**: Verify that the test runner returns an exit code of 0 (green status) and that no existing tests regress.

### Phase 3 (Refactor)
- **Action**: Optimize database queries, eliminate duplication, enforce strict type hints, and improve code structure while keeping all tests green.
- **Guideline**: Address N+1 queries, streamline query paths, extract domain logic into services/selectors, and add docstrings.
- **Execution**: Re-run `.agent/skills/django-tdd-pro/scripts/run_tests.sh` after each refactoring step to ensure zero regressions.

---

## 2. Django & Python Architecture Standards

### Python Standards
- **Strict Type Annotations**: Require type annotations (`typing`) across all function signatures, parameters, and return types (e.g., `def calculate_order_total(order_id: int, discount: Optional[Decimal] = None) -> Decimal:`).
- **PEP 8 Compliance**: Enforce PEP 8 style: 4-space indentation, standard naming conventions (`snake_case` for variables and functions, `PascalCase` for classes, `UPPER_SNAKE` for constants), and maximum line lengths within 88–100 characters.
- **Docstrings**: Provide clear docstrings explaining the purpose, arguments, return values, and exceptions raised for all business logic, services, and selector functions.

### ORM & Database Performance Standards
- **Prevent N+1 Queries**:
  - Explicitly use `select_related` for single-valued relationships (`ForeignKey`, `OneToOneField`) to perform SQL `JOIN`s in a single database round-trip.
  - Explicitly use `prefetch_related` for multi-valued relationships (`ManyToManyField`, reverse `ForeignKey`) using separate optimized batch lookups or `Prefetch` objects.
  - Never access un-prefetched related model attributes inside loops or serializers.
- **Field Indexing**:
  - Add `db_index=True` on model fields frequently targeted by `.filter()`, `.exclude()`, or `.order_by()`.
  - Use `Meta.indexes` with `models.Index` for multi-column (composite) indexes or functional indexes.
- **Efficient Query Operations**:
  - Prefer `.values()`, `.values_list()`, `.only()`, or `.defer()` when full model instance hydration is unnecessary.
  - Use bulk database operations (`bulk_create`, `bulk_update`, `.update()`) instead of iteratively saving instances in Python loops.

### Business Logic Isolation
- **Thin Views & Serializers**:
  - Keep views, ViewSets, and APIViews focused solely on HTTP handling: request parsing, authentication/permission checks, delegating to domain services/selectors, and returning formatted responses.
  - Serializers must focus strictly on input validation and serialization/deserialization.
- **Dedicated Services & Selectors**:
  - Place complex domain logic, data mutations, background task triggers, and multi-step operations into dedicated service modules (e.g., `services.py` or `services/` package).
  - Place complex queries, reporting data aggregation, and filters into dedicated selector modules (e.g., `selectors.py` or `selectors/` package).
  - Encapsulate reusable model queries in custom `models.QuerySet` and `models.Manager` classes.

### Security & Permissions
- **Tenant & User Scoping**: Always scope `get_queryset()` in views and ViewSets to the authenticated user (`request.user`) or the current tenant. Never expose unfiltered `.objects.all()` on user-scoped endpoints.
- **Object-Level Permissions**: Enforce object-level permission checks (e.g., `self.check_object_permissions(request, obj)`) to prevent Insecure Direct Object References (IDOR).
- **Atomic Mutations**: Wrap multi-entity state changes in `django.db.transaction.atomic()` to guarantee transactional integrity.

---

## 3. Practical Architecture Blueprint

### Selector & Service Implementation Pattern

```python
# selectors.py
from typing import Optional
from django.db.models import QuerySet
from .models import Invoice

def get_invoices_for_user(*, user_id: int) -> QuerySet[Invoice]:
    """
    Retrieve user-scoped invoices with related client pre-joined and items prefetched.
    Prevents N+1 database queries.
    """
    return (
        Invoice.objects.filter(user_id=user_id)
        .select_related("client")
        .prefetch_related("items__product")
        .order_by("-issue_date")
    )
```

```python
# services.py
from decimal import Decimal
from typing import Dict, Any
from django.db import transaction
from .models import Invoice, InvoiceItem

@transaction.atomic
def create_invoice_with_items(
    *,
    user_id: int,
    client_id: int,
    items_data: list[Dict[str, Any]]
) -> Invoice:
    """
    Create an invoice and associated line items atomically.
    """
    invoice = Invoice.objects.create(
        user_id=user_id,
        client_id=client_id,
    )
    items = [
        InvoiceItem(
            invoice=invoice,
            product_id=item["product_id"],
            quantity=item["quantity"],
            unit_price=Decimal(str(item["unit_price"])),
        )
        for item in items_data
    ]
    InvoiceItem.objects.bulk_create(items)
    return invoice
```

```python
# views.py
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from .selectors import get_invoices_for_user
from .services import create_invoice_with_items
from .serializers import InvoiceListSerializer, InvoiceCreateSerializer

class InvoiceListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        invoices = get_invoices_for_user(user_id=request.user.id)
        serializer = InvoiceListSerializer(invoices, many=True)
        return Response(serializer.data, status=status.HTTP_200_OK)

    def post(self, request: Request) -> Response:
        serializer = InvoiceCreateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        invoice = create_invoice_with_items(
            user_id=request.user.id,
            client_id=serializer.validated_data["client_id"],
            items_data=serializer.validated_data["items"],
        )
        return Response(InvoiceListSerializer(invoice).data, status=status.HTTP_201_CREATED)
```

---

## 4. Automated Test Runner Script

Use `.agent/scripts/tdd_runner.sh` (or `.agent/skills/django-tdd-pro/scripts/run_tests.sh`) to execute tests and monitor exit codes throughout the Red -> Green -> Refactor cycle:

```bash
# Run all tests via the unified TDD runner
.agent/scripts/tdd_runner.sh

# Run specific test file for sub-second feedback
.agent/scripts/tdd_runner.sh tests/test_invoices.py

# Run specific test function / method
.agent/skills/django-tdd-pro/scripts/run_tests.sh tests/test_invoices.py::test_create_invoice_requires_authenticated_user

# Run with Django test options
.agent/scripts/tdd_runner.sh --django-only -- --keepdb
```

The script:
1. Detects and activates `.venv/bin/activate` or `venv/bin/activate` if present.
2. Checks if `pytest` is configured via `pytest.ini` or `pyproject.toml`; runs `pytest` with passed arguments if configured, or falls back to `python manage.py test`.
3. Returns the exact exit code so the agent can verify test failure (Red) and test success (Green) reliably.

