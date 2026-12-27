"""FE-6 — GET /v1/usage: per-key token + cost aggregates from call_records.

Returns usage aggregated over the requested window (default: current calendar
month) grouped by (app, model).  Requires a live DB connection
(ATLAS_DB_URL); when not configured, returns 503.

Query params
------------
since : ISO date string (YYYY-MM-DD), optional — defaults to the 1st of the
        current month.  Rows with `created_at >= since` are included.
"""

from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.accounting.adapter import api_key_uuid
from app.api.deps import get_db_pool, require_api_key
from app.config import Settings, get_settings
from app.domain.openai import ErrorEnvelope

router = APIRouter()


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class UsageRow(BaseModel):
    app: str = Field(description="Calling app id (per-API-key label).")
    model: str = Field(description="Provider model id or Document Research alias served.")
    input_tokens: int = Field(description="Sum of prompt tokens over the window.")
    output_tokens: int = Field(description="Sum of completion tokens over the window.")
    total_cost_usd: Decimal = Field(description="Sum of `computed_cost_usd` (USD).")


class UsageResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "since": "2026-06-01",
                "rows": [
                    {
                        "app": "regdoc-qa",
                        "model": "gpt-4o-mini",
                        "input_tokens": 12_345,
                        "output_tokens": 4_567,
                        "total_cost_usd": "1.2345",
                    }
                ],
            }
        }
    )

    since: date = Field(description="Inclusive start of the aggregation window (UTC date).")
    rows: list[UsageRow] = Field(description="One row per (app, model). Sorted by cost desc.")


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

#: Tenant-scoped aggregate: only rows for the authenticated key's deterministic
#: UUID (api_key_uuid(bearer)) are returned. Uses the composite index
#: ``idx_call_records_api_key_id (api_key_id, created_at DESC)``.
_USAGE_SQL = """
SELECT
    app,
    model,
    SUM(input_tokens)  AS input_tokens,
    SUM(output_tokens) AS output_tokens,
    SUM(computed_cost_usd) AS total_cost_usd
FROM call_records
WHERE api_key_id = $1
  AND created_at >= $2::timestamptz
GROUP BY app, model
ORDER BY total_cost_usd DESC
"""

#: Sets the RLS tenant GUC for the current transaction so the row-level-security
#: policy on call_records scopes the read to this key — the database-enforced
#: backstop behind the explicit WHERE filter (BRA-887). `true` = is_local, so the
#: setting is reset at transaction end and the pooled connection carries no
#: tenant state back to the pool.
_SET_TENANT_GUC = "SELECT set_config('atlas.api_key_id', $1, true)"


async def _fetch_usage_rows(pool: Any, api_key_id: uuid.UUID, window_start: date) -> list[Any]:
    """Run the usage aggregate with the RLS tenant GUC set for this key.

    asyncpg's pool hands out a transient connection per call, so the `set_config`
    and the SELECT must share one explicit transaction — otherwise the
    transaction-local GUC wouldn't survive to the query. The WHERE clause still
    scopes the read on its own; the GUC adds the RLS backstop (BRA-887).
    """
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(_SET_TENANT_GUC, str(api_key_id))
        return await conn.fetch(_USAGE_SQL, api_key_id, window_start)


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.get(
    "/v1/usage",
    response_model=UsageResponse,
    tags=["usage"],
    summary="Per-(app, model) usage aggregates",
    description=(
        "Token + cost aggregates from `call_records`, grouped by (app, model) "
        "and sorted by total cost desc. Default window: current calendar month. "
        "Requires `ATLAS_DB_URL`; returns 503 when accounting DB is not configured."
    ),
    responses={
        401: {"model": ErrorEnvelope, "description": "Missing or invalid Bearer key."},
        503: {
            "model": ErrorEnvelope,
            "description": "Accounting DB not configured (`ATLAS_DB_URL` unset).",
        },
    },
)
async def get_usage(
    key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
    since: date | None = None,
    pool: Any = Depends(get_db_pool),
) -> UsageResponse:
    if pool is None:
        raise HTTPException(status_code=503, detail="usage data unavailable: DB not configured")

    window_start = since or date.today().replace(day=1)
    # api_key_uuid is the same deterministic UUIDv5 the accounting recorder
    # writes into call_records.api_key_id, so this lookup matches what was
    # written without a separate api_keys table join.
    api_key_id = api_key_uuid(key)
    rows = await _fetch_usage_rows(pool, api_key_id, window_start)

    return UsageResponse(
        since=window_start,
        rows=[
            UsageRow(
                app=r["app"],
                model=r["model"],
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                total_cost_usd=r["total_cost_usd"],
            )
            for r in rows
        ],
    )
