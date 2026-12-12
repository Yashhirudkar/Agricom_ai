"""Root ASGI entrypoint supporting `uvicorn main:app` and `python main.py`."""

from __future__ import annotations

import uvicorn
from app.config.settings import get_settings
from app.main import app, create_app

__all__ = ["app", "create_app"]


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers if not settings.debug else 1,
        reload=settings.debug,
        log_config=None,
    )
