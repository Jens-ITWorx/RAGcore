"""Liveness and dependency-aware readiness endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ragcore.infrastructure.health import ReadinessChecker, ReadinessResult


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["ragcore"] = "ragcore"


class ReadinessComponent(BaseModel):
    status: Literal["ok", "unavailable"]
    latency_ms: float = Field(ge=0)
    code: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    components: dict[str, ReadinessComponent]


class ReadinessProblem(BaseModel):
    type: str
    title: str
    status: int
    code: str
    detail: str
    trace_id: str
    errors: list[dict[str, str]]


def create_health_router(readiness_checker: ReadinessChecker) -> APIRouter:
    """Create health routes with an explicitly wired readiness checker."""

    health_router = APIRouter(prefix="/health", tags=["health"])

    @health_router.get("/live", response_model=HealthResponse, operation_id="getLiveness")
    async def liveness() -> HealthResponse:
        return HealthResponse()

    @health_router.get(
        "/ready",
        response_model=ReadinessResponse,
        operation_id="getReadiness",
        responses={
            503: {
                "description": "Required dependencies are unavailable.",
                "content": {
                    "application/problem+json": {"schema": ReadinessProblem.model_json_schema()}
                },
            }
        },
    )
    async def readiness(request: Request) -> ReadinessResponse | JSONResponse:
        result = await readiness_checker.check()
        if result.status == "ok":
            return _readiness_response(result)

        trace_id = getattr(request.state, "request_id", "health-readiness")
        problem = ReadinessProblem(
            type="https://ragcore.example.test/problems/dependency-unavailable",
            title="Service not ready",
            status=503,
            code="DEPENDENCY_UNAVAILABLE",
            detail="One or more required dependencies are unavailable.",
            trace_id=trace_id,
            errors=[
                {"component": name, "code": component.code or "DEPENDENCY_UNAVAILABLE"}
                for name, component in result.components.items()
                if component.status != "ok"
            ],
        )
        return JSONResponse(
            status_code=503,
            media_type="application/problem+json",
            content=problem.model_dump(mode="json"),
        )

    return health_router


def _readiness_response(result: ReadinessResult) -> ReadinessResponse:
    return ReadinessResponse(
        status=result.status,
        components={
            name: ReadinessComponent(
                status=component.status,
                latency_ms=component.latency_ms,
                code=component.code,
            )
            for name, component in result.components.items()
        },
    )
