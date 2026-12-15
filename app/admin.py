from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
from typing import Annotated
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import generate_api_key, require_admin_key
from app.config import settings
from app.db import get_db_session
from app.models import ApiKey, Tenant, UsageLog, utcnow
from app.pricing import upsert_model_price

admin_router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin_key)],
)


class TenantCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Tenant name must not be blank")
        return stripped


class TenantResponse(BaseModel):
    id: uuid.UUID
    name: str
    created_at: datetime
    disabled_at: datetime | None


class TenantSummaryResponse(TenantResponse):
    active_key_count: int


class TenantLimitsOverrides(BaseModel):
    rpm_limit: int | None
    daily_request_quota: int | None
    max_concurrent: int | None
    monthly_budget_usd: Decimal | None


class TenantLimitsUpdateRequest(BaseModel):
    rpm_limit: int | None = Field(default=None, ge=1)
    daily_request_quota: int | None = Field(default=None, ge=1)
    max_concurrent: int | None = Field(default=None, ge=1)
    monthly_budget_usd: Decimal | None = Field(default=None, ge=0)


class TenantDetailResponse(TenantSummaryResponse):
    rpm_limit: int
    daily_request_quota: int
    max_concurrent: int
    monthly_budget_usd: Decimal | None
    overrides: TenantLimitsOverrides


class KeyCreateRequest(BaseModel):
    label: str = Field(min_length=1, max_length=255)

    @field_validator("label")
    @classmethod
    def strip_label(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Key label must not be blank")
        return stripped


class KeyCreateResponse(BaseModel):
    id: uuid.UUID
    tenant_id: uuid.UUID
    label: str
    key_prefix: str
    key: str
    created_at: datetime


class KeyRevokeResponse(BaseModel):
    id: uuid.UUID
    tenant_id: uuid.UUID
    label: str
    key_prefix: str
    revoked_at: datetime


class DailyUsageResponse(BaseModel):
    date: str
    request_count: int
    error_count: int
    rate_limited_count: int
    avg_latency_ms: float
    p95_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    estimated_count: int


class TenantUsageResponse(BaseModel):
    tenant_id: uuid.UUID
    days: int
    daily: list[DailyUsageResponse]


class PriceUpsertRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=128)
    input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)
    effective_from: date | None = None
    effective_to: date | None = None


class ModelPriceResponse(BaseModel):
    id: uuid.UUID
    provider: str
    model: str
    input_per_million: Decimal
    output_per_million: Decimal
    effective_from: date
    effective_to: date | None


class TenantUsageRank(BaseModel):
    tenant_id: uuid.UUID
    tenant_name: str
    requests: int
    cost_usd: float


class UsageSummaryResponse(BaseModel):
    days: int
    total_requests: int
    total_cost_usd: float
    p95_latency_ms: float
    error_rate: float
    fallback_rate: float
    top_tenants_by_cost: list[TenantUsageRank]
    top_tenants_by_requests: list[TenantUsageRank]


def _percentile_cont_95(values: list[float]) -> float:
    """Linearly interpolated 95th percentile matching Postgres percentile_cont(0.95)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = 0.95 * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


async def _get_tenant_or_404(session: AsyncSession, tenant_id: uuid.UUID) -> Tenant:
    tenant = await session.get(Tenant, tenant_id)
    if tenant is None:
        raise HTTPException(status_code=404, detail="Tenant not found")
    return tenant


def _to_tenant_detail(tenant: Tenant, active_key_count: int) -> TenantDetailResponse:
    return TenantDetailResponse(
        id=tenant.id,
        name=tenant.name,
        created_at=tenant.created_at,
        disabled_at=tenant.disabled_at,
        active_key_count=active_key_count,
        rpm_limit=(
            tenant.rpm_limit
            if tenant.rpm_limit is not None
            else settings.default_rpm_limit
        ),
        daily_request_quota=(
            tenant.daily_request_quota
            if tenant.daily_request_quota is not None
            else settings.default_daily_request_quota
        ),
        max_concurrent=(
            tenant.max_concurrent
            if tenant.max_concurrent is not None
            else settings.default_max_concurrent
        ),
        monthly_budget_usd=tenant.monthly_budget_usd,
        overrides=TenantLimitsOverrides(
            rpm_limit=tenant.rpm_limit,
            daily_request_quota=tenant.daily_request_quota,
            max_concurrent=tenant.max_concurrent,
            monthly_budget_usd=tenant.monthly_budget_usd,
        ),
    )


async def _count_active_keys(session: AsyncSession, tenant_id: uuid.UUID) -> int:
    stmt = select(func.count(ApiKey.id)).where(
        ApiKey.tenant_id == tenant_id, ApiKey.revoked_at.is_(None)
    )
    return int((await session.execute(stmt)).scalar_one() or 0)


@admin_router.post(
    "/tenants",
    response_model=TenantResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_tenant(
    payload: TenantCreateRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TenantResponse:
    """Create a new tenant."""
    tenant = Tenant(name=payload.name)
    session.add(tenant)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Tenant name already exists",
        ) from exc
    await session.refresh(tenant)
    return TenantResponse(
        id=tenant.id,
        name=tenant.name,
        created_at=tenant.created_at,
        disabled_at=tenant.disabled_at,
    )


@admin_router.get("/tenants", response_model=list[TenantSummaryResponse])
async def list_tenants(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[TenantSummaryResponse]:
    """List all tenants with their count of active (non-revoked) API keys."""
    active_key_expr = func.count(
        case((ApiKey.revoked_at.is_(None), ApiKey.id))
    )
    stmt = (
        select(Tenant, active_key_expr.label("active_key_count"))
        .outerjoin(ApiKey, ApiKey.tenant_id == Tenant.id)
        .group_by(Tenant.id)
        .order_by(Tenant.created_at.asc())
    )
    rows = (await session.execute(stmt)).all()
    return [
        TenantSummaryResponse(
            id=tenant.id,
            name=tenant.name,
            created_at=tenant.created_at,
            disabled_at=tenant.disabled_at,
            active_key_count=int(active_count or 0),
        )
        for tenant, active_count in rows
    ]


@admin_router.get("/tenants/{tenant_id}", response_model=TenantDetailResponse)
async def get_tenant(
    tenant_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TenantDetailResponse:
    """Return tenant details including effective rate limits and overrides."""
    tenant = await _get_tenant_or_404(session, tenant_id)
    active_count = await _count_active_keys(session, tenant.id)
    return _to_tenant_detail(tenant, active_count)


@admin_router.patch(
    "/tenants/{tenant_id}/limits", response_model=TenantDetailResponse
)
async def update_tenant_limits(
    tenant_id: uuid.UUID,
    payload: TenantLimitsUpdateRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TenantDetailResponse:
    """Update per-tenant rate limits/quotas (null resets a field to defaults)."""
    tenant = await _get_tenant_or_404(session, tenant_id)
    if "rpm_limit" in payload.model_fields_set:
        tenant.rpm_limit = payload.rpm_limit
    if "daily_request_quota" in payload.model_fields_set:
        tenant.daily_request_quota = payload.daily_request_quota
    if "max_concurrent" in payload.model_fields_set:
        tenant.max_concurrent = payload.max_concurrent
    if "monthly_budget_usd" in payload.model_fields_set:
        tenant.monthly_budget_usd = payload.monthly_budget_usd
    await session.commit()
    await session.refresh(tenant)
    active_count = await _count_active_keys(session, tenant.id)
    return _to_tenant_detail(tenant, active_count)


@admin_router.post(
    "/tenants/{tenant_id}/keys",
    response_model=KeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_tenant_key(
    tenant_id: uuid.UUID,
    payload: KeyCreateRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> KeyCreateResponse:
    """Issue a new per-tenant API key and return the plaintext key once."""
    tenant = await _get_tenant_or_404(session, tenant_id)
    raw_key, key_prefix, key_hash = generate_api_key()
    api_key = ApiKey(
        tenant_id=tenant.id,
        key_prefix=key_prefix,
        key_hash=key_hash,
        label=payload.label,
    )
    session.add(api_key)
    await session.commit()
    await session.refresh(api_key)
    return KeyCreateResponse(
        id=api_key.id,
        tenant_id=api_key.tenant_id,
        label=api_key.label,
        key_prefix=api_key.key_prefix,
        key=raw_key,
        created_at=api_key.created_at,
    )


@admin_router.delete("/keys/{key_id}", response_model=KeyRevokeResponse)
async def revoke_key(
    key_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> KeyRevokeResponse:
    """Revoke an API key by setting revoked_at (idempotent)."""
    api_key = await session.get(ApiKey, key_id)
    if api_key is None:
        raise HTTPException(status_code=404, detail="API key not found")
    if api_key.revoked_at is None:
        api_key.revoked_at = utcnow()
        await session.commit()
        await session.refresh(api_key)
    return KeyRevokeResponse(
        id=api_key.id,
        tenant_id=api_key.tenant_id,
        label=api_key.label,
        key_prefix=api_key.key_prefix,
        revoked_at=api_key.revoked_at,
    )


@admin_router.post("/tenants/{tenant_id}/disable", response_model=TenantResponse)
async def disable_tenant(
    tenant_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> TenantResponse:
    """Disable a tenant so all of its keys immediately fail authentication."""
    tenant = await _get_tenant_or_404(session, tenant_id)
    if tenant.disabled_at is None:
        tenant.disabled_at = utcnow()
        await session.commit()
        await session.refresh(tenant)
    return TenantResponse(
        id=tenant.id,
        name=tenant.name,
        created_at=tenant.created_at,
        disabled_at=tenant.disabled_at,
    )


@admin_router.get("/tenants/{tenant_id}/usage", response_model=TenantUsageResponse)
async def get_tenant_usage(
    tenant_id: uuid.UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    days: int = Query(default=30, ge=1, le=90),
) -> TenantUsageResponse:
    """Return daily aggregated requests, latency, tokens, and costs for a tenant."""
    await _get_tenant_or_404(session, tenant_id)
    cutoff = utcnow() - timedelta(days=days)

    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""

    if dialect_name == "postgresql":
        day_bucket = func.date(func.timezone("UTC", UsageLog.created_at))
        stmt = (
            select(
                day_bucket.label("day"),
                func.count(UsageLog.id).label("request_count"),
                func.coalesce(
                    func.sum(case((UsageLog.status >= 400, 1), else_=0)), 0
                ).label("error_count"),
                func.coalesce(
                    func.sum(case((UsageLog.status == 429, 1), else_=0)), 0
                ).label("rate_limited_count"),
                func.avg(UsageLog.latency_ms).label("avg_latency_ms"),
                func.percentile_cont(0.95)
                .within_group(UsageLog.latency_ms)
                .label("p95_latency_ms"),
                func.coalesce(
                    func.sum(func.coalesce(UsageLog.prompt_tokens, 0)), 0
                ).label("prompt_tokens"),
                func.coalesce(
                    func.sum(func.coalesce(UsageLog.completion_tokens, 0)), 0
                ).label("completion_tokens"),
                func.coalesce(
                    func.sum(func.coalesce(UsageLog.total_tokens, 0)), 0
                ).label("total_tokens"),
                func.coalesce(
                    func.sum(func.coalesce(UsageLog.cost_usd, 0)), 0
                ).label("cost_usd"),
                func.coalesce(
                    func.sum(case((UsageLog.usage_source == "estimated", 1), else_=0)),
                    0,
                ).label("estimated_count"),
            )
            .where(UsageLog.tenant_id == tenant_id, UsageLog.created_at >= cutoff)
            .group_by(day_bucket)
            .order_by(day_bucket.asc())
        )
        rows = (await session.execute(stmt)).all()
        daily = [
            DailyUsageResponse(
                date=row.day.isoformat(),
                request_count=int(row.request_count),
                error_count=int(row.error_count),
                rate_limited_count=int(row.rate_limited_count),
                avg_latency_ms=round(float(row.avg_latency_ms or 0.0), 2),
                p95_latency_ms=round(float(row.p95_latency_ms or 0.0), 2),
                prompt_tokens=int(row.prompt_tokens),
                completion_tokens=int(row.completion_tokens),
                total_tokens=int(row.total_tokens),
                cost_usd=round(float(row.cost_usd or 0.0), 6),
                estimated_count=int(row.estimated_count),
            )
            for row in rows
        ]
        return TenantUsageResponse(tenant_id=tenant_id, days=days, daily=daily)

    # SQLite fallback (used only in unit tests when no Postgres instance is configured):
    # SQLite lacks percentile_cont, so aggregate daily rows in Python with the same formula.
    stmt = (
        select(UsageLog)
        .where(UsageLog.tenant_id == tenant_id, UsageLog.created_at >= cutoff)
        .order_by(UsageLog.created_at.asc())
    )
    logs = (await session.execute(stmt)).scalars().all()
    grouped: dict[str, list[UsageLog]] = defaultdict(list)
    for item in logs:
        ts = (
            item.created_at.replace(tzinfo=timezone.utc)
            if item.created_at.tzinfo is None
            else item.created_at.astimezone(timezone.utc)
        )
        grouped[ts.date().isoformat()].append(item)

    daily = []
    for day_str in sorted(grouped.keys()):
        items = grouped[day_str]
        latencies = [entry.latency_ms for entry in items]
        total_cost = sum(
            (Decimal(str(entry.cost_usd)) for entry in items if entry.cost_usd is not None),
            Decimal("0"),
        )
        daily.append(
            DailyUsageResponse(
                date=day_str,
                request_count=len(items),
                error_count=sum(1 for entry in items if entry.status >= 400),
                rate_limited_count=sum(1 for entry in items if entry.status == 429),
                avg_latency_ms=round(sum(latencies) / len(latencies), 2),
                p95_latency_ms=round(_percentile_cont_95(latencies), 2),
                prompt_tokens=sum(entry.prompt_tokens or 0 for entry in items),
                completion_tokens=sum(entry.completion_tokens or 0 for entry in items),
                total_tokens=sum(entry.total_tokens or 0 for entry in items),
                cost_usd=round(float(total_cost), 6),
                estimated_count=sum(
                    1 for entry in items if entry.usage_source == "estimated"
                ),
            )
        )
    return TenantUsageResponse(tenant_id=tenant_id, days=days, daily=daily)


@admin_router.put("/prices", response_model=ModelPriceResponse)
async def set_model_price(
    payload: PriceUpsertRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ModelPriceResponse:
    """Create or update model token pricing effective from a UTC date."""
    effective_from = payload.effective_from or utcnow().date()
    price = await upsert_model_price(
        session,
        provider=payload.provider,
        model=payload.model,
        input_per_million=payload.input_per_million,
        output_per_million=payload.output_per_million,
        effective_from=effective_from,
        effective_to=payload.effective_to,
    )
    return ModelPriceResponse(
        id=price.id,
        provider=price.provider,
        model=price.model,
        input_per_million=price.input_per_million,
        output_per_million=price.output_per_million,
        effective_from=price.effective_from,
        effective_to=price.effective_to,
    )


@admin_router.get("/usage/summary", response_model=UsageSummaryResponse)
async def get_usage_summary(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    days: int = Query(default=7, ge=1, le=90),
) -> UsageSummaryResponse:
    """Return global gateway usage summary and top tenants by cost and requests."""
    cutoff = utcnow() - timedelta(days=days)
    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""

    if dialect_name == "postgresql":
        totals_stmt = select(
            func.count(UsageLog.id).label("total_requests"),
            func.coalesce(func.sum(func.coalesce(UsageLog.cost_usd, 0)), 0).label(
                "total_cost_usd"
            ),
            func.coalesce(
                func.sum(case((UsageLog.status >= 400, 1), else_=0)), 0
            ).label("error_count"),
            func.coalesce(
                func.sum(case((UsageLog.fallback_used.is_(True), 1), else_=0)), 0
            ).label("fallback_count"),
            func.percentile_cont(0.95)
            .within_group(UsageLog.latency_ms)
            .label("p95_latency_ms"),
        ).where(UsageLog.created_at >= cutoff)
        totals = (await session.execute(totals_stmt)).one()
        total_requests = int(totals.total_requests or 0)
        total_cost_usd = round(float(totals.total_cost_usd or 0.0), 6)
        p95_latency_ms = round(float(totals.p95_latency_ms or 0.0), 2)
        error_count = int(totals.error_count or 0)
        fallback_count = int(totals.fallback_count or 0)
    else:
        logs = (
            await session.execute(
                select(UsageLog).where(UsageLog.created_at >= cutoff)
            )
        ).scalars().all()
        total_requests = len(logs)
        total_cost_usd = round(
            float(
                sum(
                    (Decimal(str(r.cost_usd)) for r in logs if r.cost_usd is not None),
                    Decimal("0"),
                )
            ),
            6,
        )
        p95_latency_ms = round(
            _percentile_cont_95([r.latency_ms for r in logs]), 2
        )
        error_count = sum(1 for r in logs if r.status >= 400)
        fallback_count = sum(1 for r in logs if r.fallback_used)

    error_rate = round(error_count / total_requests, 4) if total_requests else 0.0
    fallback_rate = round(fallback_count / total_requests, 4) if total_requests else 0.0

    req_col = func.count(UsageLog.id).label("requests")
    cost_col = func.coalesce(func.sum(func.coalesce(UsageLog.cost_usd, 0)), 0).label(
        "cost_usd"
    )
    tenant_agg_stmt = (
        select(Tenant.id, Tenant.name, req_col, cost_col)
        .join(UsageLog, UsageLog.tenant_id == Tenant.id)
        .where(UsageLog.created_at >= cutoff)
        .group_by(Tenant.id, Tenant.name)
    )
    tenant_rows = (await session.execute(tenant_agg_stmt)).all()
    ranks = [
        TenantUsageRank(
            tenant_id=row.id,
            tenant_name=row.name,
            requests=int(row.requests),
            cost_usd=round(float(row.cost_usd or 0.0), 6),
        )
        for row in tenant_rows
    ]
    top_by_cost = sorted(ranks, key=lambda r: (-r.cost_usd, -r.requests))[:10]
    top_by_requests = sorted(ranks, key=lambda r: (-r.requests, -r.cost_usd))[:10]

    return UsageSummaryResponse(
        days=days,
        total_requests=total_requests,
        total_cost_usd=total_cost_usd,
        p95_latency_ms=p95_latency_ms,
        error_rate=error_rate,
        fallback_rate=fallback_rate,
        top_tenants_by_cost=top_by_cost,
        top_tenants_by_requests=top_by_requests,
    )
