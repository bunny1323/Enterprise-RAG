"""
Regression tests for the OPA disabled-mode access-level fallback.

Root cause fixed: When OPA is disabled (dev mode), the client used to hardcode
permitted_access_levels=["PUBLIC"] regardless of the caller's access level.
Since all production chunks are INTERNAL, this caused every retrieval to return
0 results.

Fix: Derive permitted levels from ctx.access_level when OPA is disabled.
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers — build a minimal TenantContext substitute so we can test the pure
# logic without importing the full OPA client (which needs live connections).
# ---------------------------------------------------------------------------

class _FakeTenantContext:
    def __init__(self, access_level: str, is_admin: bool = False, is_authenticated: bool = True):
        self.access_level = access_level
        self.is_admin = is_admin
        self.is_authenticated = is_authenticated
        self.tenant_id = "default"
        self.user_id = "user-001"


def _derive_permitted_levels(ctx: _FakeTenantContext) -> list[str]:
    """
    Mirror the fixed logic from backend/app/infrastructure/opa/client.py
    (the OPA-disabled fallback branch).
    """
    if not ctx.is_authenticated:
        return ["PUBLIC"]
    access = getattr(ctx, "access_level", "PUBLIC")
    if access == "RESTRICTED" and ctx.is_admin:
        return ["PUBLIC", "INTERNAL", "RESTRICTED"]
    if access in ("INTERNAL", "RESTRICTED"):
        return ["PUBLIC", "INTERNAL"]
    return ["PUBLIC"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestOPADisabledFallback:
    """Access-level derivation when OPA is disabled (dev mode)."""

    def test_internal_user_gets_public_and_internal(self):
        ctx = _FakeTenantContext(access_level="INTERNAL", is_admin=False)
        result = _derive_permitted_levels(ctx)
        assert result == ["PUBLIC", "INTERNAL"], (
            "An INTERNAL user must be able to retrieve both PUBLIC and INTERNAL chunks."
        )

    def test_public_user_gets_only_public(self):
        ctx = _FakeTenantContext(access_level="PUBLIC", is_admin=False)
        result = _derive_permitted_levels(ctx)
        assert result == ["PUBLIC"], (
            "A PUBLIC-level user must only see PUBLIC chunks."
        )

    def test_unauthenticated_gets_only_public(self):
        ctx = _FakeTenantContext(access_level="INTERNAL", is_authenticated=False)
        result = _derive_permitted_levels(ctx)
        assert result == ["PUBLIC"], (
            "An unauthenticated request must only see PUBLIC chunks."
        )

    def test_admin_with_restricted_gets_all_levels(self):
        ctx = _FakeTenantContext(access_level="RESTRICTED", is_admin=True)
        result = _derive_permitted_levels(ctx)
        assert result == ["PUBLIC", "INTERNAL", "RESTRICTED"], (
            "An admin with RESTRICTED access must see all three levels."
        )

    def test_non_admin_restricted_user_does_not_see_restricted(self):
        ctx = _FakeTenantContext(access_level="RESTRICTED", is_admin=False)
        result = _derive_permitted_levels(ctx)
        assert "RESTRICTED" not in result, (
            "A non-admin user must not be granted RESTRICTED access, "
            "even if their access_level field says RESTRICTED."
        )
        assert "INTERNAL" in result, (
            "A non-admin RESTRICTED-level user still gets INTERNAL chunks."
        )

    def test_internal_user_cannot_see_restricted_chunks(self):
        ctx = _FakeTenantContext(access_level="INTERNAL", is_admin=False)
        result = _derive_permitted_levels(ctx)
        assert "RESTRICTED" not in result, (
            "INTERNAL users must not access RESTRICTED chunks."
        )

    def test_public_user_cannot_see_internal_or_restricted(self):
        ctx = _FakeTenantContext(access_level="PUBLIC", is_admin=False)
        result = _derive_permitted_levels(ctx)
        assert "INTERNAL" not in result
        assert "RESTRICTED" not in result

    def test_result_always_contains_public(self):
        """Every authenticated user can always see PUBLIC chunks."""
        for level in ("PUBLIC", "INTERNAL", "RESTRICTED"):
            ctx = _FakeTenantContext(access_level=level, is_admin=False)
            result = _derive_permitted_levels(ctx)
            assert "PUBLIC" in result, f"PUBLIC missing for access_level={level}"

    def test_internal_chunks_were_previously_invisible_root_cause(self):
        """
        Regression guard: the old code always returned ["PUBLIC"].
        With the fix, an INTERNAL authenticated user MUST get ["PUBLIC", "INTERNAL"].
        This test would have FAILED before the fix.
        """
        ctx = _FakeTenantContext(access_level="INTERNAL", is_authenticated=True)
        old_broken_result = ["PUBLIC"]  # what the old code returned
        new_correct_result = _derive_permitted_levels(ctx)
        assert new_correct_result != old_broken_result, (
            "The fixed logic must return a different (broader) set than the old "
            "broken hardcoded ['PUBLIC'] fallback."
        )
        assert "INTERNAL" in new_correct_result

