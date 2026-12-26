"""SCIM 2.0 directory sync (RFC 7643 / 7644) for Azure AD / Entra ID, Okta, OneLogin, JumpCloud, Google.

The identity provider creates, updates and deactivates Hub users and pushes groups; group membership turns
into workspace roles through **group mappings** (Settings → Directory sync, or ``PUT /api/admin/group-mappings``),
e.g. group ``Finance Analysts`` → workspace ``finance`` as ``analyst``. Roles granted this way are marked
``source=scim`` and are removed again when the person leaves the group; roles an admin set by hand are left
alone.

Deactivating a user (``active: false`` or ``DELETE``) blocks sign-in at once and revokes their API tokens and
browser sessions; the account and its audit history stay.

Base URL ``https://<hub>/scim/v2``; authenticate with a Hub API token that has the ``scim`` scope, created by
a platform admin (Settings → Directory sync).
"""

from __future__ import annotations

from fastapi import Depends, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy import select, update

from .db import ApiToken, DirectoryGroup, GroupMapping, Membership, User, WebSession, Workspace, utcnow

USER = "urn:ietf:params:scim:schemas:core:2.0:User"
GROUP = "urn:ietf:params:scim:schemas:core:2.0:Group"
LIST = "urn:ietf:params:scim:api:messages:2.0:ListResponse"
ERROR = "urn:ietf:params:scim:api:messages:2.0:Error"
PATCH = "urn:ietf:params:scim:api:messages:2.0:PatchOp"
MEDIA = "application/scim+json"


def scim_error(status: int, detail: str, scim_type: str | None = None) -> JSONResponse:
    body = {"schemas": [ERROR], "status": str(status), "detail": detail}
    if scim_type:
        body["scimType"] = scim_type
    return JSONResponse(body, status_code=status, media_type=MEDIA)


def _ok(body, status: int = 200) -> JSONResponse:
    return JSONResponse(body, status_code=status, media_type=MEDIA)


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1", "yes")


def _base(request: Request) -> str:
    return str(request.base_url).rstrip("/") + "/scim/v2"


def user_resource(u: User, request: Request, groups: list[DirectoryGroup] | None = None) -> dict:
    name = u.name or ""
    given, _, family = name.partition(" ")
    out = {"schemas": [USER], "id": u.id, "userName": u.user_name or u.email or u.subject,
           "displayName": u.name, "name": {"formatted": name, "givenName": given, "familyName": family},
           "active": u.active is not False,
           "emails": [{"value": u.email, "type": "work", "primary": True}] if u.email else [],
           "meta": {"resourceType": "User", "created": u.created_at.isoformat(), "location": f"{_base(request)}/Users/{u.id}"}}
    if u.external_id:
        out["externalId"] = u.external_id
    if groups is not None:
        out["groups"] = [{"value": g.id, "display": g.display_name} for g in groups if u.id in (g.members or [])]
    return out


def group_resource(g: DirectoryGroup, request: Request, session) -> dict:
    members = []
    for uid in g.members or []:
        u = session.get(User, uid)
        if u is not None:
            members.append({"value": u.id, "display": u.user_name or u.email or u.name})
    out = {"schemas": [GROUP], "id": g.id, "displayName": g.display_name, "members": members,
           "meta": {"resourceType": "Group", "created": g.created_at.isoformat(), "location": f"{_base(request)}/Groups/{g.id}"}}
    if g.external_id:
        out["externalId"] = g.external_id
    return out


def _apply_user(u: User, body: dict) -> None:
    if "userName" in body and body["userName"]:
        u.user_name = str(body["userName"])[:255]
    if "externalId" in body:
        u.external_id = (str(body["externalId"]) if body["externalId"] else None)
    name = body.get("name") or {}
    display = body.get("displayName") or name.get("formatted") or " ".join(
        x for x in (name.get("givenName"), name.get("familyName")) if x)
    if display:
        u.name = str(display)[:255]
    emails = body.get("emails")
    if isinstance(emails, list) and emails:
        primary = next((e for e in emails if isinstance(e, dict) and e.get("primary")), emails[0])
        if isinstance(primary, dict) and primary.get("value"):
            u.email = str(primary["value"])[:255]
    if not u.email and u.user_name and "@" in u.user_name:
        u.email = u.user_name
    if "active" in body:
        u.active = _bool(body["active"])


def deactivate(session, u: User) -> None:
    """Block sign-in now: the account stays, its tokens and sessions are revoked."""
    u.active = False
    session.execute(update(ApiToken).where(ApiToken.user_id == u.id).values(revoked=True))
    session.execute(update(WebSession).where(WebSession.user_id == u.id).values(revoked=True))


def sync_memberships(session, u: User) -> None:
    """Make the user's SCIM-granted workspace roles match their groups and the group mappings."""
    from .permissions import rank
    groups = [g for g in session.scalars(select(DirectoryGroup)) if u.id in (g.members or [])]
    names = {g.display_name for g in groups}
    desired: dict[str, str] = {}
    for gm in session.scalars(select(GroupMapping).where(GroupMapping.group_name.in_(names or {""}))):
        if gm.workspace == "*":
            continue
        if gm.workspace not in desired or rank(session, gm.role) > rank(session, desired[gm.workspace]):
            desired[gm.workspace] = gm.role
    platform_admin = any(gm.workspace == "*" and gm.role == "admin"
                         for gm in session.scalars(select(GroupMapping).where(GroupMapping.group_name.in_(names or {""}))))
    if platform_admin:
        u.is_admin = True
    by_ws = {w.name: w for w in session.scalars(select(Workspace).where(Workspace.name.in_(set(desired) or {""})))}
    current = {m.workspace_id: m for m in session.scalars(select(Membership).where(Membership.user_id == u.id))}
    wanted_ids = set()
    for ws_name, role in desired.items():
        ws = by_ws.get(ws_name)
        if ws is None:
            continue
        wanted_ids.add(ws.id)
        m = current.get(ws.id)
        if m is None:
            session.add(Membership(user_id=u.id, workspace_id=ws.id, role=role, source="scim"))
        elif m.source == "scim" and m.role != role:
            m.role = role
    for ws_id, m in current.items():
        if m.source == "scim" and ws_id not in wanted_ids:
            session.delete(m)


def _filter(expr: str | None) -> tuple[str, str] | None:
    """``userName eq "a@b.com"`` -> ("username", "a@b.com"). Only ``eq`` is needed by the identity providers."""
    if not expr:
        return None
    parts = expr.strip().split(" ", 2)
    if len(parts) != 3 or parts[1].lower() != "eq":
        raise ValueError(f"Unsupported filter {expr!r}: only 'attribute eq \"value\"' is supported")
    return parts[0].lower(), parts[2].strip().strip('"')


def _members_from(value) -> list[str]:
    if isinstance(value, dict):
        value = [value]
    return [str(m.get("value")) for m in (value or []) if isinstance(m, dict) and m.get("value")]


def add_scim_routes(app, d) -> None:
    db, current_user = d.db, d.current_user
    from .security import audit, token_limits

    def scim_admin(user: User = Depends(current_user)) -> User:
        from .security import AuthError
        if "scim" not in (token_limits().get("scopes") or []):
            raise AuthError(403, "Use a token with the 'scim' scope for directory sync")
        if not user.is_admin:
            raise AuthError(403, "Directory-sync tokens must belong to a platform admin")
        return user

    def page(items: list, start: int, count: int) -> dict:
        start = max(1, start)
        chunk = items[start - 1:start - 1 + max(0, count)]
        return {"schemas": [LIST], "totalResults": len(items), "startIndex": start, "itemsPerPage": len(chunk), "Resources": chunk}

    @app.get("/scim/v2/ServiceProviderConfig")
    def scim_config(_: User = Depends(scim_admin)):
        return _ok({"schemas": ["urn:ietf:params:scim:schemas:core:2.0:ServiceProviderConfig"],
                    "patch": {"supported": True}, "bulk": {"supported": False, "maxOperations": 0, "maxPayloadSize": 0},
                    "filter": {"supported": True, "maxResults": 200}, "changePassword": {"supported": False},
                    "sort": {"supported": False}, "etag": {"supported": False},
                    "authenticationSchemes": [{"type": "oauthbearertoken", "name": "Bearer token",
                                               "description": "A Hub API token with the 'scim' scope"}]})

    @app.get("/scim/v2/ResourceTypes")
    def scim_types(request: Request, _: User = Depends(scim_admin)):
        return _ok(page([{"schemas": ["urn:ietf:params:scim:schemas:core:2.0:ResourceType"], "id": n, "name": n,
                          "endpoint": f"/{n}s", "schema": s} for n, s in (("User", USER), ("Group", GROUP))], 1, 10))

    @app.get("/scim/v2/Schemas")
    def scim_schemas(_: User = Depends(scim_admin)):
        return _ok(page([{"id": USER, "name": "User"}, {"id": GROUP, "name": "Group"}], 1, 10))

    # ── users ──────────────────────────────────────────────────────────────
    @app.get("/scim/v2/Users")
    def scim_users(request: Request, filter: str | None = None, startIndex: int = 1, count: int = 100,
                   _: User = Depends(scim_admin), session=Depends(db, scope="function")):
        try:
            f = _filter(filter)
        except ValueError as exc:
            return scim_error(400, str(exc), "invalidFilter")
        q = select(User).where(User.is_service.is_(False)).order_by(User.created_at)
        if f:
            attr, val = f
            col = {"username": User.user_name, "externalid": User.external_id, "emails.value": User.email,
                   "emails": User.email, "id": User.id}.get(attr)
            if col is None:
                return scim_error(400, f"Filtering on {attr!r} isn't supported", "invalidFilter")
            q = q.where(col == val)
        groups = list(session.scalars(select(DirectoryGroup)))
        return _ok(page([user_resource(u, request, groups) for u in session.scalars(q)], startIndex, min(count, 200)))

    @app.get("/scim/v2/Users/{uid}")
    def scim_user(uid: str, request: Request, _: User = Depends(scim_admin), session=Depends(db, scope="function")):
        u = session.get(User, uid)
        if u is None or u.is_service:
            return scim_error(404, "User not found")
        return _ok(user_resource(u, request, list(session.scalars(select(DirectoryGroup)))))

    @app.post("/scim/v2/Users")
    async def scim_create_user(request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        body = await request.json()
        uname = str(body.get("userName") or "").strip()
        if not uname:
            return scim_error(400, "userName is required", "invalidValue")
        if session.scalar(select(User).where(User.user_name == uname)):
            return scim_error(409, f"A user with userName {uname!r} exists", "uniqueness")
        u = session.scalar(select(User).where(User.email == uname, User.subject.like("pending:%")))
        if u is None:
            from .licensing import enforce
            enforce(session, "users")
            u = User(subject=f"scim:{uname}", active=True)
            session.add(u)
        _apply_user(u, body)
        session.flush()
        audit(session, admin.email or admin.subject, "scim.user_created", target=uname, details={"id": u.id})
        session.commit()
        return _ok(user_resource(u, request, []), 201)

    @app.put("/scim/v2/Users/{uid}")
    async def scim_replace_user(uid: str, request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        u = session.get(User, uid)
        if u is None or u.is_service:
            return scim_error(404, "User not found")
        body = await request.json()
        was_active = u.active is not False
        _apply_user(u, body)
        if was_active and u.active is False:
            deactivate(session, u)
        audit(session, admin.email or admin.subject, "scim.user_updated", target=u.user_name or u.email, details={"active": u.active})
        session.commit()
        return _ok(user_resource(u, request, list(session.scalars(select(DirectoryGroup)))))

    @app.patch("/scim/v2/Users/{uid}")
    async def scim_patch_user(uid: str, request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        u = session.get(User, uid)
        if u is None or u.is_service:
            return scim_error(404, "User not found")
        body = await request.json()
        was_active = u.active is not False
        for op in body.get("Operations") or []:
            kind = str(op.get("op", "")).lower()
            path, value = op.get("path"), op.get("value")
            if kind not in ("replace", "add", "remove"):
                return scim_error(400, f"Unsupported op {op.get('op')!r}", "invalidSyntax")
            if path is None and isinstance(value, dict):             # Okta: {"op": "replace", "value": {"active": false}}
                _apply_user(u, value)
                continue
            p = str(path or "")
            low = p.lower()
            if low == "active":
                u.active = _bool(value)
            elif low in ("username",):
                _apply_user(u, {"userName": value})
            elif low == "displayname":
                _apply_user(u, {"displayName": value})
            elif low == "externalid":
                _apply_user(u, {"externalId": value})
            elif low.startswith("emails"):
                v = value if isinstance(value, list) else [{"value": value, "primary": True}]
                _apply_user(u, {"emails": v})
            elif low.startswith("name."):
                name = {"givenName": (u.name or "").partition(" ")[0], "familyName": (u.name or "").partition(" ")[2]}
                name[p.split(".", 1)[1]] = value if kind != "remove" else ""
                _apply_user(u, {"name": name})
        if was_active and u.active is False:
            deactivate(session, u)
        audit(session, admin.email or admin.subject, "scim.user_updated", target=u.user_name or u.email, details={"active": u.active})
        session.commit()
        return _ok(user_resource(u, request, list(session.scalars(select(DirectoryGroup)))))

    @app.delete("/scim/v2/Users/{uid}")
    def scim_delete_user(uid: str, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        u = session.get(User, uid)
        if u is None or u.is_service:
            return scim_error(404, "User not found")
        deactivate(session, u)
        for g in session.scalars(select(DirectoryGroup)):
            if u.id in (g.members or []):
                g.members = [m for m in g.members if m != u.id]
        sync_memberships(session, u)
        audit(session, admin.email or admin.subject, "scim.user_deactivated", target=u.user_name or u.email)
        session.commit()
        return Response(status_code=204)

    # ── groups ─────────────────────────────────────────────────────────────
    @app.get("/scim/v2/Groups")
    def scim_groups(request: Request, filter: str | None = None, startIndex: int = 1, count: int = 100,
                    excludedAttributes: str | None = None, _: User = Depends(scim_admin), session=Depends(db, scope="function")):
        try:
            f = _filter(filter)
        except ValueError as exc:
            return scim_error(400, str(exc), "invalidFilter")
        q = select(DirectoryGroup).order_by(DirectoryGroup.created_at)
        if f:
            attr, val = f
            col = {"displayname": DirectoryGroup.display_name, "externalid": DirectoryGroup.external_id, "id": DirectoryGroup.id}.get(attr)
            if col is None:
                return scim_error(400, f"Filtering on {attr!r} isn't supported", "invalidFilter")
            q = q.where(col == val)
        rows = [group_resource(g, request, session) for g in session.scalars(q)]
        if excludedAttributes and "members" in excludedAttributes:
            for r in rows:
                r.pop("members", None)
        return _ok(page(rows, startIndex, min(count, 200)))

    @app.get("/scim/v2/Groups/{gid}")
    def scim_group(gid: str, request: Request, _: User = Depends(scim_admin), session=Depends(db, scope="function")):
        g = session.get(DirectoryGroup, gid)
        return _ok(group_resource(g, request, session)) if g else scim_error(404, "Group not found")

    def _set_members(session, g: DirectoryGroup, ids: list[str]) -> None:
        before = set(g.members or [])
        valid = [i for i in dict.fromkeys(ids) if session.get(User, i) is not None]
        g.members = valid
        session.flush()
        for uid in before | set(valid):
            u = session.get(User, uid)
            if u is not None:
                sync_memberships(session, u)

    @app.post("/scim/v2/Groups")
    async def scim_create_group(request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        body = await request.json()
        name = str(body.get("displayName") or "").strip()
        if not name:
            return scim_error(400, "displayName is required", "invalidValue")
        if session.scalar(select(DirectoryGroup).where(DirectoryGroup.display_name == name)):
            return scim_error(409, f"A group named {name!r} exists", "uniqueness")
        g = DirectoryGroup(display_name=name[:255], external_id=body.get("externalId"), members=[])
        session.add(g)
        session.flush()
        _set_members(session, g, _members_from(body.get("members")))
        audit(session, admin.email or admin.subject, "scim.group_created", target=name, details={"members": len(g.members)})
        session.commit()
        return _ok(group_resource(g, request, session), 201)

    @app.put("/scim/v2/Groups/{gid}")
    async def scim_replace_group(gid: str, request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        g = session.get(DirectoryGroup, gid)
        if g is None:
            return scim_error(404, "Group not found")
        body = await request.json()
        if body.get("displayName"):
            g.display_name = str(body["displayName"])[:255]
        _set_members(session, g, _members_from(body.get("members")))
        audit(session, admin.email or admin.subject, "scim.group_updated", target=g.display_name)
        session.commit()
        return _ok(group_resource(g, request, session))

    @app.patch("/scim/v2/Groups/{gid}")
    async def scim_patch_group(gid: str, request: Request, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        g = session.get(DirectoryGroup, gid)
        if g is None:
            return scim_error(404, "Group not found")
        body = await request.json()
        members = list(g.members or [])
        for op in body.get("Operations") or []:
            kind, path, value = str(op.get("op", "")).lower(), str(op.get("path") or ""), op.get("value")
            low = path.lower()
            if low == "displayname" or (not path and isinstance(value, dict) and "displayName" in value):
                g.display_name = str(value if low == "displayname" else value["displayName"])[:255]
            elif low.startswith("members[") and kind == "remove":          # members[value eq "id"]
                target = low.split('"')[1] if '"' in low else ""
                members = [m for m in members if m.lower() != target]
            elif low in ("members", "") and kind == "add":
                members += _members_from(value if low else (value or {}).get("members"))
            elif low == "members" and kind == "remove":
                drop = set(_members_from(value)) if value else set(members)
                members = [m for m in members if m not in drop]
            elif low == "members" and kind == "replace":
                members = _members_from(value)
            else:
                return scim_error(400, f"Unsupported operation {kind} {path!r}", "invalidPath")
        _set_members(session, g, members)
        audit(session, admin.email or admin.subject, "scim.group_updated", target=g.display_name, details={"members": len(g.members)})
        session.commit()
        return _ok(group_resource(g, request, session))

    @app.delete("/scim/v2/Groups/{gid}")
    def scim_delete_group(gid: str, admin: User = Depends(scim_admin), session=Depends(db, scope="function")):
        g = session.get(DirectoryGroup, gid)
        if g is None:
            return scim_error(404, "Group not found")
        ids = list(g.members or [])
        session.delete(g)
        session.flush()
        for uid in ids:
            u = session.get(User, uid)
            if u is not None:
                sync_memberships(session, u)
        audit(session, admin.email or admin.subject, "scim.group_deleted", target=g.display_name)
        session.commit()
        return Response(status_code=204)


__all__ = ["add_scim_routes", "sync_memberships", "deactivate"]
