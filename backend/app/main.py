"""FastAPI application factory for the AD.ADDER backend service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from backend.app.api.routes import router
from backend.app.core.database import JobDatabase
from backend.app.services.job_manager import AnalysisJobManager
from ml.core.config import AppConfig, load_config


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Construct and configure the AD.ADDER FastAPI application."""
    cfg = config or load_config()
    db = JobDatabase(cfg.paths.database_path)
    manager = AnalysisJobManager(cfg=cfg, db=db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        manager.shutdown()

    application = FastAPI(
        title="AD.ADDER API",
        version=cfg.project.version,
        description="Multimodal anticipation-aware advertisement placement recommendation API.",
        lifespan=lifespan,
    )
    application.state.config = cfg
    application.state.db = db
    application.state.job_manager = manager
    application.include_router(router)
    return application


app = create_app()

