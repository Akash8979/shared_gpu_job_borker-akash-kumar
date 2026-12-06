from __future__ import annotations

from fastapi import APIRouter

from app.views import health

router = APIRouter(tags=["health"])
router.add_api_route("/health", health.get_health, methods=["GET"])
