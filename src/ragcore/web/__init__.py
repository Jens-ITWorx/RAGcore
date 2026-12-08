"""Server-rendered web surface."""

from fastapi import APIRouter

from ragcore.web.answer.routes import router as answer_router
from ragcore.web.control import router as control_router
from ragcore.web.dashboard import router as dashboard_router
from ragcore.web.documents import router as documents_router
from ragcore.web.home import router as home_router
from ragcore.web.jobs import router as jobs_router
from ragcore.web.profiles.rebuilds import router as profile_rebuilds_router
from ragcore.web.profiles.routes import router as profiles_router
from ragcore.web.query_lab.routes import router as query_lab_router
from ragcore.web.sources import router as sources_router
from ragcore.web.system import router as system_router

router = APIRouter()
router.include_router(home_router)
router.include_router(dashboard_router)
router.include_router(control_router)
router.include_router(sources_router)
router.include_router(documents_router)
router.include_router(jobs_router)
router.include_router(system_router)
router.include_router(query_lab_router)
router.include_router(answer_router)
router.include_router(profile_rebuilds_router)
router.include_router(profiles_router)

__all__ = ["router"]
