"""MLPilot Console API (2.5): the data behind the enterprise console's screens.

Compute (overview, clusters, jobs, scheduling, images & environments), Data Lake, Data / Model
Monitoring, Drift Detection, Alerts & Incidents, Batch Jobs, A/B Testing, Release & Rollback,
Deployments (registry, serving, the Deploy Model wizard), Models (registry, compare), Governance and
the Tabular engine overview, and AutoBI (automatic dashboards, Ask MLPilot AI, reports). Every number is computed from records the Hub stores or from MLPilot itself
(drift reports, quality scores, batch scoring, significance tests); nothing is invented. The web
console (``mlpilot/hub/web``, built from ``console/``) is served at ``/``; the previous Command
Center stays at ``/classic``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse, Response

from .abtests import add_abtest_routes
from .autobi import add_autobi_routes
from .compute import add_compute_routes
from .deployments import add_deployment_routes
from .drift import add_drift_routes
from .experiments import add_experiment_routes
from .fleet import add_fleet_routes
from .governance import add_governance_routes
from .images import add_image_routes
from .incidents import add_incident_routes
from .intelligence import add_intelligence_routes
from .jobs import add_job_routes
from .lake import add_lake_routes
from .models import add_model_routes, publish_details
from .scheduling import add_schedule_routes
from .serving import add_serving_routes
from .studio import add_studio_routes
from .tabular import add_tabular_routes
from .workers import add_worker_routes
from .zerogpu import add_zerogpu_routes

WEB = Path(__file__).resolve().parent.parent / "web"
_RESERVED = ("api/", "v1/", "docs", "redoc", "openapi.json", "health", "ui.js", "classic")


def add_console_routes(app, deps):
    for add in (add_compute_routes, add_lake_routes, add_drift_routes, add_incident_routes, add_job_routes,
                add_deployment_routes, add_abtest_routes, add_model_routes, add_fleet_routes, add_schedule_routes,
                add_image_routes, add_governance_routes, add_tabular_routes, add_studio_routes, add_experiment_routes, add_worker_routes,
                add_intelligence_routes, add_zerogpu_routes, add_autobi_routes, add_serving_routes):
        add(app, deps)


def add_console_ui(app):
    """Serve the built console (if present) at ``/`` with client-side routing; the classic UI at ``/classic``."""
    classic = Path(__file__).resolve().parent.parent / "ui.html"

    @app.get("/classic", response_class=HTMLResponse, include_in_schema=False)
    def classic_ui():
        return classic.read_text(encoding="utf-8")

    @app.get("/static/{path:path}", include_in_schema=False)
    def console_static(path: str):
        target = (WEB / "static" / path).resolve()
        if not str(target).startswith(str((WEB / "static").resolve())) or not target.is_file():
            return Response(status_code=404)
        resp = FileResponse(target)
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"     # content-hashed file names
        return resp

    def index():
        page = WEB / "index.html"
        if page.is_file():
            return HTMLResponse(page.read_text(encoding="utf-8"))
        return HTMLResponse(classic.read_text(encoding="utf-8"))      # console not built: the classic UI


    @app.get("/{path:path}", include_in_schema=False)
    def spa_fallback(path: str):
        if path.startswith(_RESERVED):
            return Response(status_code=404)
        f = (WEB / path).resolve()
        if f.is_file() and str(f).startswith(str(WEB.resolve())):
            return FileResponse(f)
        return index()


__all__ = ["add_console_routes", "add_console_ui", "publish_details"]
