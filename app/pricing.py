from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import logging
import math
import time

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ModelPrice

logger = logging.getLogger("llm_gateway")

_QUANT_6 = Decimal("0.000001")
_MILLION = Decimal("1000000")
_UNPRICED_WARN_COOLDOWN_SECONDS = 3600.0

# In-memory rate-limiter for missing-price warnings: {(provider, model): monotonic_ts}
_unpriced_warned: dict[tuple[str, str], float] = {}


def compute_estimated_tokens(
    prompt_chars: int, completion_chars: int
) -> tuple[int, int, int]:
    """Estimate token counts using ceil(chars / 4) when upstream omits usage."""
    prompt_tokens = math.ceil(prompt_chars / 4) if prompt_chars > 0 else 0
    completion_tokens = math.ceil(completion_chars / 4) if completion_chars > 0 else 0
    return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens


def warn_unpriced_once(
    provider: str, model: str, *, now_mono: float | None = None
) -> None:
    """Log a WARNING for an unpriced (provider, model) at most once per hour."""
    now = now_mono if now_mono is not None else time.monotonic()
    key = (provider, model)
    last_warned = _unpriced_warned.get(key)
    if last_warned is not None and (now - last_warned) < _UNPRICED_WARN_COOLDOWN_SECONDS:
        return
    if len(_unpriced_warned) > 10_000:
        _unpriced_warned.clear()
    _unpriced_warned[key] = now
    logger.warning(
        "No active pricing found for provider=%s model=%s; storing cost_usd=null",
        provider,
        model,
    )


async def lookup_effective_price(
    session: AsyncSession,
    provider: str,
    model: str,
    on_date: date,
) -> ModelPrice | None:
    """Find the price row in effect for (provider, model) on on_date."""
    stmt = (
        select(ModelPrice)
        .where(
            ModelPrice.provider == provider,
            ModelPrice.model == model,
            ModelPrice.effective_from <= on_date,
            or_(ModelPrice.effective_to.is_(None), ModelPrice.effective_to >= on_date),
        )
        .order_by(ModelPrice.effective_from.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def calculate_cost(
    session: AsyncSession,
    *,
    provider: str | None,
    model: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    on_date: date,
) -> tuple[Decimal | None, str | None]:
    """Compute (cost_usd, price_version) for a request on on_date."""
    if (
        not provider
        or not model
        or prompt_tokens is None
        or completion_tokens is None
    ):
        return None, None

    price = await lookup_effective_price(session, provider, model, on_date)
    if price is None:
        warn_unpriced_once(provider, model)
        return None, None

    input_cost = Decimal(prompt_tokens) * Decimal(price.input_per_million)
    output_cost = Decimal(completion_tokens) * Decimal(price.output_per_million)
    total_cost = ((input_cost + output_cost) / _MILLION).quantize(
        _QUANT_6, rounding=ROUND_HALF_UP
    )
    return total_cost, str(price.id)


async def upsert_model_price(
    session: AsyncSession,
    *,
    provider: str,
    model: str,
    input_per_million: Decimal,
    output_per_million: Decimal,
    effective_from: date,
    effective_to: date | None = None,
) -> ModelPrice:
    """Insert or update pricing for (provider, model, effective_from).

    WHY close earlier open-ended rows:
    Setting effective_to = effective_from - 1 day on the previous open row keeps
    historical costs reproducible if a day is ever re-evaluated.
    """
    norm_provider = provider.strip().lower()
    norm_model = model.strip()

    prior_open_stmt = select(ModelPrice).where(
        ModelPrice.provider == norm_provider,
        ModelPrice.model == norm_model,
        ModelPrice.effective_from < effective_from,
        ModelPrice.effective_to.is_(None),
    )
    prior_rows = (await session.execute(prior_open_stmt)).scalars().all()
    for prior in prior_rows:
        prior.effective_to = effective_from - timedelta(days=1)

    existing_stmt = select(ModelPrice).where(
        ModelPrice.provider == norm_provider,
        ModelPrice.model == norm_model,
        ModelPrice.effective_from == effective_from,
    )
    price = (await session.execute(existing_stmt)).scalar_one_or_none()
    if price is None:
        price = ModelPrice(
            provider=norm_provider,
            model=norm_model,
            input_per_million=input_per_million,
            output_per_million=output_per_million,
            effective_from=effective_from,
            effective_to=effective_to,
        )
        session.add(price)
    else:
        price.input_per_million = input_per_million
        price.output_per_million = output_per_million
        price.effective_to = effective_to

    await session.commit()
    await session.refresh(price)
    return price
