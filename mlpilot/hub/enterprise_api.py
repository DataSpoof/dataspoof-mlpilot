"""Admin APIs for enterprise installs: licence and usage, custom roles, directory group mappings, and the
registration of directory sync (SCIM), Power BI feeds, solution packs and model-risk dossiers."""

from __future__ import annotations

import csv
import io

from fastapi import Depends, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from .db import ROLES, CustomRole, GroupMapping, HubSetting, Membership, User, utcnow


class LicenseIn(BaseModel):
    text: str = Field(min_length=20, max_length=20_000)


class CustomRoleIn(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_\-]{1,39}$")
    base: str = Field(pattern="^(viewer|data_scientist|approver|admin)$")
    allow: list[str] = Field(default_factory=list, max_length=20)
    deny: list[str] = Field(default_factory=list, max_length=20)
    description: str | None = Field(default=None, max_length=300)


class GroupMappingIn(BaseModel):
    group: str = Field(min_length=1, max_length=255)
    workspace: str = Field(min_length=1, max_length=100)        # a workspace name, or "*" (with admin: platform admin)
    role: str = Field(pattern=r"^[a-z][a-z0-9_\-]{1,39}$")


class SolutionIn(BaseModel):
    rows: int = Field(default=5000, ge=200, le=200_000)
    seed: int = Field(default=7, ge=0, le=2**31)
    dataset: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    project_id: str | None = None


def add_enterprise_routes(app, d) -> None:
    db, current_user, Session = d.db, d.current_user, d.Session
    from . import licensing
    from .permissions import PERMISSIONS, granted, valid_role
    from .security import AuthError, audit
    from .sessions import require_mfa

    def admin_only(user: User) -> None:
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can do this")

    # ── licence and usage ──────────────────────────────────────────────────
    @app.get("/api/admin/license")
    def license_status(user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        lic = licensing.current(Session)
        usage = licensing.usage_now(session)
        return {"license": lic, "usage": usage, "over": licensing.over_limits(lic, usage),
                "enforced": __import__("os").environ.get("AC_HUB_LICENSE_ENFORCE", "0") in ("1", "true", "yes")}

    @app.put("/api/admin/license")
    def license_install(body: LicenseIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Installing a licence")
        if __import__("os").environ.get("AC_HUB_LICENSE"):
            raise AuthError(409, "The licence is set by AC_HUB_LICENSE on the server; change it there")
        try:
            payload = licensing.verify(body.text)
        except licensing.LicenseError as exc:
            raise AuthError(422, str(exc)) from None
        row = session.get(HubSetting, licensing.SETTING)
        if row is None:
            session.add(HubSetting(key=licensing.SETTING, value=body.text.strip(), updated_at=utcnow()))
        else:
            row.value, row.updated_at = body.text.strip(), utcnow()
        audit(session, user.email or user.subject, "license.installed", details={k: payload.get(k) for k in
                                                                                 ("id", "customer", "plan", "users", "models", "expires")})
        session.commit()
        return licensing.current(Session)

    @app.delete("/api/admin/license")
    def license_remove(user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Removing the licence")
        row = session.get(HubSetting, licensing.SETTING)
        if row is not None:
            session.delete(row)
            audit(session, user.email or user.subject, "license.removed")
            session.commit()
        return licensing.current(Session)

    @app.get("/api/admin/usage-report")
    def usage_report(month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
                     format: str = Query(default="json", pattern="^(json|csv)$"),
                     user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        licensing.snapshot(Session)                 # today's figures are always in the report
        rep = licensing.usage_report(Session, month)
        audit(session, user.email or user.subject, "license.usage_report", details={"month": rep["month"], "sha256": rep["sha256"]})
        session.commit()
        if format == "json":
            return rep
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["# MLPilot usage report", rep["month"], "licence", rep["license"].get("id") or "community",
                    "customer", rep["license"].get("customer") or "", "sha256", rep["sha256"]])
        w.writerow(["day", "users", "models", "predictions_this_month"])
        for row in rep["daily"]:
            w.writerow([row["day"], row.get("users", ""), row.get("models", ""), row.get("predictions_this_month", "")])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="mlpilot-usage-{rep["month"]}.csv"'})

    # ── custom roles ───────────────────────────────────────────────────────
    def role_view(session, r: CustomRole) -> dict:
        return {"id": r.id, "name": r.name, "base": r.base, "allow": r.allow or [], "deny": r.deny or [],
                "description": r.description, "permissions": sorted(granted(session, r.name)),
                "members": session.query(Membership).filter(Membership.role == r.name).count()}

    @app.get("/api/admin/roles")
    def list_roles(user: User = Depends(current_user), session=Depends(db, scope="function")):
        from .permissions import BASE
        return {"permissions": PERMISSIONS,
                "builtin": [{"name": n, "permissions": sorted(BASE[n])} for n in ROLES],
                "custom": [role_view(session, r) for r in session.scalars(select(CustomRole).order_by(CustomRole.name))]}

    @app.put("/api/admin/roles/{name}")
    def save_role(name: str, body: CustomRoleIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Changing roles")
        if body.name != name:
            raise AuthError(422, "The name in the path and the body differ")
        if name in ROLES:
            raise AuthError(422, f"'{name}' is a built-in role")
        unknown = sorted(set(body.allow + body.deny) - set(PERMISSIONS))
        if unknown:
            raise AuthError(422, f"Unknown permissions: {', '.join(unknown)}")
        r = session.scalar(select(CustomRole).where(CustomRole.name == name))
        before = role_view(session, r) if r else None
        if r is None:
            r = CustomRole(name=name)
            session.add(r)
        r.base, r.allow, r.deny, r.description = body.base, sorted(set(body.allow)), sorted(set(body.deny)), body.description
        session.flush()
        audit(session, user.email or user.subject, "role.saved", target=name,
              details={"from": before and {k: before[k] for k in ("base", "allow", "deny")}, "to": body.model_dump(exclude={"description"})})
        session.commit()
        return role_view(session, r)

    @app.delete("/api/admin/roles/{name}")
    def delete_role(name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Changing roles")
        r = session.scalar(select(CustomRole).where(CustomRole.name == name))
        if r is None:
            raise AuthError(404, "Role not found")
        used = session.query(Membership).filter(Membership.role == name).count()
        if used:
            raise AuthError(409, f"{used} membership(s) use '{name}': give those people another role first")
        session.delete(r)
        audit(session, user.email or user.subject, "role.deleted", target=name)
        session.commit()
        return {"deleted": name}

    # ── directory group mappings (SCIM groups and OIDC "groups" claims) ────
    @app.get("/api/admin/group-mappings")
    def list_mappings(user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        return [{"id": m.id, "group": m.group_name, "workspace": m.workspace, "role": m.role}
                for m in session.scalars(select(GroupMapping).order_by(GroupMapping.group_name))]

    @app.put("/api/admin/group-mappings")
    def add_mapping(body: GroupMappingIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Changing directory group mappings")
        if not valid_role(session, body.role):
            raise AuthError(422, f"Unknown role '{body.role}'")
        if body.workspace == "*" and body.role != "admin":
            raise AuthError(422, "Workspace '*' only takes the admin role (platform admins)")
        from .db import Workspace
        if body.workspace != "*" and session.scalar(select(Workspace).where(Workspace.name == body.workspace)) is None:
            raise AuthError(422, f"Workspace '{body.workspace}' doesn't exist")
        m = session.scalar(select(GroupMapping).where(GroupMapping.group_name == body.group, GroupMapping.workspace == body.workspace))
        if m is None:
            m = GroupMapping(group_name=body.group, workspace=body.workspace, role=body.role)
            session.add(m)
        else:
            m.role = body.role
        session.flush()
        from .db import DirectoryGroup
        from .scim import sync_memberships
        g = session.scalar(select(DirectoryGroup).where(DirectoryGroup.display_name == body.group))
        for uid in (g.members if g else []) or []:          # apply to the group's current members now
            u = session.get(User, uid)
            if u is not None:
                sync_memberships(session, u)
        audit(session, user.email or user.subject, "group_mapping.saved", target=body.group, details=body.model_dump())
        session.commit()
        return {"id": m.id, "group": m.group_name, "workspace": m.workspace, "role": m.role}

    @app.delete("/api/admin/group-mappings/{mid}")
    def delete_mapping(mid: int, user: User = Depends(current_user), session=Depends(db, scope="function")):
        admin_only(user)
        require_mfa(user, "Changing directory group mappings")
        m = session.get(GroupMapping, mid)
        if m is None:
            raise AuthError(404, "Mapping not found")
        group = m.group_name
        session.delete(m)
        session.flush()
        from .db import DirectoryGroup
        from .scim import sync_memberships
        g = session.scalar(select(DirectoryGroup).where(DirectoryGroup.display_name == group))
        for uid in (g.members if g else []) or []:
            u = session.get(User, uid)
            if u is not None:
                sync_memberships(session, u)
        audit(session, user.email or user.subject, "group_mapping.deleted", target=group)
        session.commit()
        return {"deleted": mid}

    from .scim import add_scim_routes
    add_scim_routes(app, d)
    from .powerbi import add_powerbi_routes
    add_powerbi_routes(app, d)
    from .performance_api import add_performance_routes
    add_performance_routes(app, d)

    # daily usage snapshot with the scheduler's other due work
    # ── ready-made solutions ────────────────────────────────────────────────
    from .. import solutions as sol

    @app.get("/api/solutions")
    def list_solutions(user: User = Depends(current_user)):
        return sol.catalog()

    @app.post("/api/workspaces/{ws_name}/solutions/{solution_id}/install", status_code=201)
    def install_solution(ws_name: str, solution_id: str, body: SolutionIn, user: User = Depends(current_user),
                         session=Depends(db, scope="function")):
        """Make the solution's sample dataset in the workspace; Quick Start takes it from there."""
        from .permissions import check as check_permission
        ws = d.workspace(session, ws_name)
        d.authorize(session, user, ws, "data_scientist")
        check_permission(session, user, ws, "data.upload")
        try:
            s_ = sol.get(solution_id)
        except KeyError as exc:
            raise AuthError(404, str(exc)) from None
        df = sol.sample(solution_id, rows=body.rows, seed=body.seed)
        ds = d.save_dataset(session, ws, user, df, body.dataset or f"{solution_id}_sample", source=f"solution:{solution_id} (synthetic sample)",
                            project_id=body.project_id)
        audit(session, user.email or user.subject, "solution.installed", workspace=ws.name, target=solution_id,
              details={"dataset": f"{ds.name}:v{ds.version}", "rows": ds.rows})
        return {"solution": s_.info(), "dataset_id": ds.id, "dataset": ds.name, "version": ds.version, "rows": ds.rows,
                "target": s_.target, "id_columns": s_.id_columns}

    # ── model-risk dossier ──────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/models/{model_name}/versions/{version}/risk-dossier")
    def risk_dossier(ws_name: str, model_name: str, version: int, format: str = Query(default="html", pattern="^(html|pdf|json)$"),
                     sensitive: str | None = Query(default=None, max_length=500), user: User = Depends(current_user),
                     session=Depends(db, scope="function")):
        from . import dossier
        from .db import ModelVersion
        ws = d.workspace(session, ws_name)
        d.authorize(session, user, ws, "viewer")
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name,
                                                       ModelVersion.version == version))
        if mv is None:
            raise AuthError(404, f"No version {version} of model '{model_name}'")
        cols = [c.strip() for c in sensitive.split(",") if c.strip()] if sensitive else None
        doc = dossier.build(session, ws, mv, frame_loader=d.load_frame, sensitive=cols)
        audit(session, user.email or user.subject, "model.risk_dossier", workspace=ws.name, target=f"{model_name}:v{version}",
              details={"format": format, "gaps": len(doc["gaps"])})
        session.commit()
        fname = f"{model_name}-v{version}-risk-dossier"
        if format == "json":
            return doc
        if format == "pdf":
            return Response(dossier.to_pdf(doc), media_type="application/pdf",
                            headers={"Content-Disposition": f'attachment; filename="{fname}.pdf"'})
        return Response(dossier.to_html(doc), media_type="text/html; charset=utf-8",
                        headers={"Content-Disposition": f'inline; filename="{fname}.html"',
                                 "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})

    if not hasattr(d, "tick_hooks"):
        d.tick_hooks = []
    d.tick_hooks.append(lambda: licensing.snapshot(Session))


__all__ = ["add_enterprise_routes"]
