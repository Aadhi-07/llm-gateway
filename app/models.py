from datetime import date, datetime, timezone
from decimal import Decimal
import uuid

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Tenant(Base):
    """Customer or user organization owning API keys and usage logs."""

    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    disabled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )
    # Optional per-tenant overrides; NULL falls back to gateway DEFAULT_* settings.
    rpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    daily_request_quota: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    max_concurrent: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    monthly_budget_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6), nullable=True, default=None
    )

    api_keys: Mapped[list["ApiKey"]] = relationship(back_populates="tenant")


class ApiKey(Base):
    """Per-tenant API key stored solely as a SHA-256 hash + 8-char display prefix."""

    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    key_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    key_hash: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    label: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )

    tenant: Mapped[Tenant] = relationship(back_populates="api_keys")


class UsageLog(Base):
    """Per-request telemetry row written asynchronously after each /v1 request."""

    __tablename__ = "usage_logs"
    __table_args__ = (
        # Supports fast per-tenant date-range aggregation for GET /admin/tenants/{id}/usage.
        Index("ix_usage_logs_tenant_id_created_at", "tenant_id", "created_at"),
    )

    # WHY with_variant(Integer, "sqlite"):
    # Postgres uses BIGSERIAL (BigInteger), while SQLite only auto-increments INTEGER PKs.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tenants.id"), nullable=True
    )
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("api_keys.id"), nullable=True
    )
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    time_to_first_chunk_ms: Mapped[float | None] = mapped_column(
        Float, nullable=True, default=None
    )
    prompt_tokens: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    completion_tokens: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    total_tokens: Mapped[int | None] = mapped_column(
        Integer, nullable=True, default=None
    )
    usage_source: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    cost_usd: Mapped[Decimal | None] = mapped_column(
        Numeric(12, 6), nullable=True, default=None
    )
    price_version: Mapped[str | None] = mapped_column(
        Text, nullable=True, default=None
    )
    stream: Mapped[bool] = mapped_column(Boolean, nullable=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False)


class ModelPrice(Base):
    """Per-model token pricing with effective date windows."""

    __tablename__ = "model_prices"
    __table_args__ = (
        UniqueConstraint(
            "provider",
            "model",
            "effective_from",
            name="uq_model_prices_provider_model_effective_from",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    input_per_million: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    output_per_million: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    effective_from: Mapped[date] = mapped_column(Date, nullable=False)
    effective_to: Mapped[date | None] = mapped_column(
        Date, nullable=True, default=None
    )


class DailyUsage(Base):
    """Pre-aggregated per-tenant daily usage and cost rollups."""

    __tablename__ = "daily_usage"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tenants.id"), primary_key=True
    )
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    errors: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rate_limited: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prompt_tokens: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), nullable=False, default=0
    )
    completion_tokens: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), nullable=False, default=0
    )
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(14, 6), nullable=False, default=Decimal("0")
    )
