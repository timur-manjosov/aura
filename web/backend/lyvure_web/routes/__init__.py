"""HTTP routes for the web backend."""

from __future__ import annotations

from lyvure_web.routes.auth import router as auth_router
from lyvure_web.routes.billing import router as billing_router
from lyvure_web.routes.dashboard import router as dashboard_router
from lyvure_web.routes.knowledge import router as knowledge_router
from lyvure_web.routes.plans import router as plans_router
from lyvure_web.routes.setup import router as setup_router
from lyvure_web.routes.stripe_webhook import router as stripe_webhook_router

__all__ = [
    "auth_router",
    "billing_router",
    "dashboard_router",
    "knowledge_router",
    "plans_router",
    "setup_router",
    "stripe_webhook_router",
]
