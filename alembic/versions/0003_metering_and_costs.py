"""Add token metering, model_prices, daily_usage, and monthly_budget_usd.

Revision ID: 0003_metering_and_costs
Revises: 0002_tenant_rate_limits
Create Date: 2026-12-15
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
import uuid

from alembic import op
import sqlalchemy as sa

revision: str = "0003_metering_and_costs"
down_revision: str | Sequence[str] | None = "0002_tenant_rate_limits"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "tenants",
        sa.Column("monthly_budget_usd", sa.Numeric(precision=12, scale=6), nullable=True),
    )

    op.add_column("usage_logs", sa.Column("usage_source", sa.Text(), nullable=True))
    op.add_column(
        "usage_logs",
        sa.Column("cost_usd", sa.Numeric(precision=12, scale=6), nullable=True),
    )
    op.add_column("usage_logs", sa.Column("price_version", sa.Text(), nullable=True))

    model_prices_table = op.create_table(
        "model_prices",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column(
            "input_per_million", sa.Numeric(precision=12, scale=6), nullable=False
        ),
        sa.Column(
            "output_per_million", sa.Numeric(precision=12, scale=6), nullable=False
        ),
        sa.Column("effective_from", sa.Date(), nullable=False),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider",
            "model",
            "effective_from",
            name="uq_model_prices_provider_model_effective_from",
        ),
    )

    op.create_table(
        "daily_usage",
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False),
        sa.Column("errors", sa.Integer(), nullable=False),
        sa.Column("rate_limited", sa.Integer(), nullable=False),
        sa.Column(
            "prompt_tokens",
            sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
            nullable=False,
        ),
        sa.Column(
            "completion_tokens",
            sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
            nullable=False,
        ),
        sa.Column("cost_usd", sa.Numeric(precision=14, scale=6), nullable=False),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"]),
        sa.PrimaryKeyConstraint("tenant_id", "day"),
    )

    # Seed initial placeholder prices (0 USD) without guessing vendor rates.
    # TODO: Update Gemini prices via PUT /admin/prices with Google's current rates.
    op.bulk_insert(
        model_prices_table,
        [
            {
                "id": uuid.uuid4(),
                "provider": "ollama",
                "model": "llama3.2:1b",
                "input_per_million": Decimal("0.000000"),
                "output_per_million": Decimal("0.000000"),
                "effective_from": date(2026, 1, 1),
                "effective_to": None,
            },
            {
                "id": uuid.uuid4(),
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "input_per_million": Decimal("0.000000"),
                "output_per_million": Decimal("0.000000"),
                "effective_from": date(2026, 1, 1),
                "effective_to": None,
            },
        ],
    )


def downgrade() -> None:
    op.drop_table("daily_usage")
    op.drop_table("model_prices")
    op.drop_column("usage_logs", "price_version")
    op.drop_column("usage_logs", "cost_usd")
    op.drop_column("usage_logs", "usage_source")
    op.drop_column("tenants", "monthly_budget_usd")
