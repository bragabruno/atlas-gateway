"""FastAPI dependency providers — the DI wiring for the API layer.

Controllers declare what they need via `Depends(...)` instead of constructing
collaborators, so auth, settings, the provider registry, and services are wired
in one place (the composition root for the request scope). See ADR-016.

Capability collaborators are **config-gated and default OFF** (`app.config`):
each is constructed only when its backing config is present. With the defaults
(no `ATLAS_REDIS_URL`, every `*_enabled` flag off) `get_chat_service` returns a
Mock-only `ChatService(registry)` with no external dependencies — exactly the
pre-wiring behaviour the default and test environments rely on. There is no
Redis/DB/Kafka in those environments, so nothing here may require one to build a
working service.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, cast

import redis.asyncio as redis_async
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

if TYPE_CHECKING:
    import asyncio

    from app.accounting.adapter import AccountingRecorder

from app.cache.exact import ExactCache
from app.config import Settings, get_settings
from app.guardrails.chain import GuardrailChain
from app.guardrails.content_policy import ContentPolicyGuardrail
from app.guardrails.injection import InjectionGuardrail
from app.guardrails.pii import PiiGuardrail
from app.guardrails.size import SizeGuardrail
from app.limits._redis_typing import create_redis_client
from app.limits.budget import MonthlyBudgetEnforcer, monthly_period
from app.limits.ratelimit import TokenBucketRateLimiter
from app.observability.security import record_auth_failure
from app.providers.registry import ProviderRegistry
from app.repositories.api_keys import key_is_active
from app.services.chat_service import (
    BudgetEnforcer,
    ChatService,
    GuardrailRunner,
    RateLimiter,
    ResponseCache,
)
from app.services.embeddings_service import EmbeddingsService
from app.services.models_service import ModelsService

#: Process-wide provider registry, built from runtime config so configured
#: providers (OpenAI/Anthropic/Google, and a local Ollama endpoint) are wired.
#: With no keys / no ollama_base_url this is mock-only — byte-for-byte the prior
#: default — so the test/offline path is unchanged.
_registry = ProviderRegistry.from_settings(get_settings())

#: Default rate-limit bucket when the limiter is enabled (burst / sustained).
_RATE_CAPACITY = 60
_RATE_REFILL_PER_SEC = 1.0

#: Default monthly cap (USD) when budget enforcement is enabled.
_DEFAULT_MONTHLY_CAP_USD = "100.00"


def get_provider_registry() -> ProviderRegistry:
    """Return the process-wide provider registry singleton."""
    return _registry


@lru_cache(maxsize=1)
def _redis_client(url: str) -> redis_async.Redis:
    """Build one process-wide Redis client for the Redis-backed collaborators.

    Cached so the cache, rate limiter, and budget enforcer share a single
    connection pool. Only ever called when `Settings.redis_url` is set, so the
    default/test env (no Redis) never constructs a client. ``decode_responses``
    matches the cache's `str` contract.

    The concrete construction is confined to `app.limits._redis_typing`
    (`create_redis_client`), which pins the loosely-typed `from_url` back to a
    `Redis`, so this builder stays fully typed.
    """
    return create_redis_client(url)


def _build_cache(settings: Settings) -> ResponseCache | None:
    """Construct the exact-match cache, or `None` when not configured (default)."""
    if not settings.cache_enabled or settings.redis_url is None:
        return None
    return ExactCache(_redis_client(settings.redis_url))


def _build_rate_limiter(settings: Settings) -> RateLimiter | None:
    """Construct the token-bucket limiter, or `None` when not enabled.

    Secure-by-default outside dev: stage/prod enable the limiter even without the
    flag (still requires Redis — without it there's nothing to enforce against).
    """
    enabled = settings.rate_limit_enabled or settings.environment != "dev"
    if not enabled or settings.redis_url is None:
        return None
    return TokenBucketRateLimiter(
        _redis_client(settings.redis_url),
        capacity=_RATE_CAPACITY,
        refill_per_sec=_RATE_REFILL_PER_SEC,
    )


def _build_budget(settings: Settings) -> BudgetEnforcer | None:
    """Construct the monthly budget enforcer, or `None` when not enabled.

    Secure-by-default outside dev (still requires Redis to track accrued spend).
    """
    enabled = settings.budget_enabled or settings.environment != "dev"
    if not enabled or settings.redis_url is None:
        return None
    today = date.today()
    period_start = today.replace(day=1)
    return MonthlyBudgetEnforcer(
        _redis_client(settings.redis_url),
        cap_usd=Decimal(_DEFAULT_MONTHLY_CAP_USD),
        period=monthly_period(period_start),
        resets_on=period_start,
    )


def _build_guardrails(settings: Settings) -> GuardrailRunner | None:
    """Construct the guardrail chain, or `None` when not enabled.

    Secure-by-default outside dev: stage/prod build the chain even when the
    `guardrails_enabled` flag is unset, so PII redaction and content screening
    are on by default in real deployments; `dev` stays opt-in so the offline /
    test path is byte-for-byte unchanged.

    Wires the pre-phase request guardrails (size, injection, PII redaction) and
    the post-phase `content_policy` screen (leaked credentials / system prompt)
    over the response. `citation` enforcement still needs a `CitationVerifier`
    injected at the composition root and is wired by its own ticket; `schema`
    repair needs per-route schema.
    """
    if not (settings.guardrails_enabled or settings.environment != "dev"):
        return None
    return GuardrailChain(
        pre=(SizeGuardrail(), InjectionGuardrail(), PiiGuardrail()),
        post=(ContentPolicyGuardrail(),),
    )


#: Process-wide accounting singletons (pool-backed recorder + optional Kafka
#: publisher). Built lazily on the first request that needs them — asyncpg pool
#: creation and producer start are async, so the `lru_cache` idiom used for
#: Redis doesn't fit; a module-level cache with an asyncio lock does.
_accounting: dict[str, object] = {}
_accounting_lock: asyncio.Lock | None = None


async def _build_recorder(settings: Settings) -> AccountingRecorder | None:
    """Construct (once) the accounting recorder, or `None` when not configured.

    Gates on `accounting_enabled` AND `db_url` (the durable record is Postgres;
    Kafka is additive). The publisher is wired only when
    `kafka_bootstrap_servers` is also set, and its producer is started here —
    failures fall back to DB-only recording rather than disabling accounting.
    """
    global _accounting_lock
    if not settings.accounting_enabled or settings.db_url is None:
        return None

    import asyncio

    from app.accounting.adapter import AccountingRecorder, rates_from_seed
    from app.accounting.events import AIOKafkaProducerAdapter, EventPublisher
    from app.accounting.recorder import CallRecorder

    if _accounting_lock is None:
        _accounting_lock = asyncio.Lock()
    async with _accounting_lock:
        cached = _accounting.get("recorder")
        if cached is not None:
            return cached  # type: ignore[return-value]

        import asyncpg  # type: ignore[import-untyped]

        pool = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
            settings.db_url
        )
        _accounting["pool"] = pool

        publisher: EventPublisher | None = None
        if settings.kafka_bootstrap_servers:
            try:
                producer = AIOKafkaProducerAdapter(
                    bootstrap_servers=settings.kafka_bootstrap_servers
                )
                await producer.start()
                publisher = EventPublisher(producer)
            except Exception:
                # Kafka being down must not disable accounting — record to
                # Postgres only (GW-15: events are additive, DB is durable).
                publisher = None

        recorder = AccountingRecorder(
            CallRecorder(pool), rates=rates_from_seed(), publisher=publisher
        )
        _accounting["recorder"] = recorder
        return recorder


async def get_chat_service(
    registry: Annotated[ProviderRegistry, Depends(get_provider_registry)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatService:
    """Build the chat service, wiring only the collaborators that are configured.

    In the default/test env (no Redis URL, all flags off) every builder returns
    `None`, so this is `ChatService(registry)` — a working Mock-only service with
    zero external dependencies, identical to the pre-wiring behaviour.
    """
    return ChatService(
        registry,
        cache=_build_cache(settings),
        rate_limiter=_build_rate_limiter(settings),
        budget=_build_budget(settings),
        guardrails=_build_guardrails(settings),
        recorder=await _build_recorder(settings),
    )


def get_models_service(
    registry: Annotated[ProviderRegistry, Depends(get_provider_registry)],
) -> ModelsService:
    return ModelsService(registry)


def get_embeddings_service(
    registry: Annotated[ProviderRegistry, Depends(get_provider_registry)],
) -> EmbeddingsService:
    return EmbeddingsService(registry)


async def get_db_pool(
    settings: Annotated[Settings, Depends(get_settings)],
) -> object | None:
    """Return the process-wide asyncpg Pool when ATLAS_DB_URL is set, else None.

    The pool is created once and cached in the module-level `_accounting` map
    (shared with the recorder wiring) — previously this created a NEW pool per
    request, leaking connections under load. Imports asyncpg lazily so tests
    and the default env (no DB_URL) never touch it.
    """
    if settings.db_url is None:
        return None

    cached = _accounting.get("pool")
    if cached is not None:
        return cached

    import asyncio

    import asyncpg  # type: ignore[import-untyped]

    global _accounting_lock
    if _accounting_lock is None:
        _accounting_lock = asyncio.Lock()
    async with _accounting_lock:
        cached = _accounting.get("pool")
        if cached is None:
            cached = await asyncpg.create_pool(  # pyright: ignore[reportUnknownMemberType]
                settings.db_url
            )
            _accounting["pool"] = cached
        return cached


# Declared once so FastAPI emits a single `BearerAuth` entry under
# `components.securitySchemes` in the OpenAPI spec; every route that depends on
# `require_api_key` then advertises `security: [{ BearerAuth: [] }]` and Swagger
# UI renders the Authorize button. `auto_error=False` keeps the existing 401
# semantics owned by `require_api_key` (its detail strings are part of the
# external contract — tests assert the status, ADR-016 leaves the body shape to
# the controller).
bearer_scheme = HTTPBearer(
    scheme_name="BearerAuth",
    bearerFormat="Document Research API key",
    description=(
        "Document Research API key sent as `Authorization: Bearer <key>`. Local dev "
        "default is `dev-key`; real deployments source keys from Key Vault."
    ),
    auto_error=False,
)


async def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    pool: Annotated[object | None, Depends(get_db_pool)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)] = None,
) -> str:
    """Authenticate the bearer key.

    DB-authoritative when `auth_db_enabled` is set AND a database is configured:
    the key is validated against `api_keys` (hash + `status='active'` + not past
    `expires_at`), so revocation and expiry take effect at runtime. Otherwise
    (the default / offline / test path) it falls back to the env allowlist
    (`ATLAS_API_KEYS`). Only a key *prefix* is ever logged on failure — never the
    full key (BRA-879/881).
    """
    if credentials is None or credentials.scheme.lower() != "bearer":
        record_auth_failure("missing")
        raise HTTPException(status_code=401, detail="missing bearer token")
    key = credentials.credentials.strip()
    if settings.auth_db_enabled and pool is not None:
        valid = await key_is_active(cast("Any", pool), key)
    else:
        valid = key in settings.api_keys
    if not valid:
        record_auth_failure("invalid", key=key)
        raise HTTPException(status_code=401, detail="invalid api key")
    return key
