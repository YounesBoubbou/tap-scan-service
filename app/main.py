"""App factory. The only place that decides which storage implementations are used."""

from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.storage.memory import (
    InMemoryImageStore,
    InMemoryJobQueue,
    InMemoryScanRepository,
)


def create_app() -> FastAPI:
    """Build a FastAPI app backed by in-memory storage."""
    application = FastAPI(title="tap-scan-service")
    application.state.scans = InMemoryScanRepository()
    application.state.images = InMemoryImageStore()
    application.state.jobs = InMemoryJobQueue()
    application.include_router(router)
    return application


app = create_app()
