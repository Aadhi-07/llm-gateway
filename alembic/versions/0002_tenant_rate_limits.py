"""Add per-tenant rate limit and daily quota override columns.

Revision ID: 0002_tenant_rate_limits
Revises: 0001_initial_schema
Create Date: 2026-12-15
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0002_tenant_rate_limits"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("tenants", sa.Column("rpm_limit", sa.Integer(), nullable=True))
    op.add_column(
        "tenants", sa.Column("daily_request_quota", sa.Integer(), nullable=True)
    )
    op.add_column("tenants", sa.Column("max_concurrent", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("tenants", "max_concurrent")
    op.drop_column("tenants", "daily_request_quota")
    op.drop_column("tenants", "rpm_limit")
