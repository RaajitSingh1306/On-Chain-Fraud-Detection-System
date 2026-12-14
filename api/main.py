from fastapi import FastAPI, Request, Depends
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
import logging

from api.routers import wallet, health, cluster, score, explain
from api.middleware.auth import verify_api_key

logger = logging.getLogger(__name__)

import os

app = FastAPI(
    title="onchain-fraud-gnn API",
    description="On-chain fraud/AML detection using Graph Neural Networks. Research/portfolio only.",
    version="2.0.0",
    docs_url="/docs" if os.environ.get("ENV") != "production" else None,
    redoc_url="/redoc" if os.environ.get("ENV") != "production" else None,
    openapi_url="/openapi.json" if os.environ.get("ENV") != "production" else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
    allow_credentials=False,
)

limiter = Limiter(key_func=get_remote_address, default_limits=[os.environ.get("RATE_LIMIT", "120/minute")])
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"error": "Rate limit exceeded. Try again later."}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):

    return JSONResponse(
        status_code=422,
        content={"error": "Validation failed", "details": exc.errors()}
    )

app.include_router(
    wallet.router,
    prefix="/wallet",
    tags=["wallet"],
)

app.include_router(
    health.router,
    tags=["health"],
)

app.include_router(
    cluster.router,
    prefix="/cluster",
    tags=["cluster"],
)

app.include_router(
    explain.router,
    prefix="/explain",
    tags=["explain"],
)

app.include_router(
    score.router,
    prefix="/score",
    tags=["score"],
)
