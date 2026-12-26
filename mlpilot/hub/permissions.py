"""Named permissions and custom roles.

The four built-in roles are ranked (viewer < data_scientist < approver < admin) and every route checks a
minimum rank. A **custom role** is built on one of them (its *base*, which decides the rank) and then takes
permissions away (``deny``) or adds them back (``allow``) for the actions below, e.g.

* ``analyst``: base ``data_scientist``, deny ``data.export`` and ``data.view_personal`` - trains models but
  can't take data out or see personal data unmasked;
* ``release-manager``: base ``approver``, deny ``data.delete`` and ``models.train``;
* ``auditor``: base ``viewer``, allow ``data.export`` - reads everything and can download reports.

``allow`` only grants the actions listed here, never a higher rank: a custom role built on ``viewer`` with
``models.approve`` still can't reach routes that need the approver rank.
"""

from __future__ import annotations

from sqlalchemy import select

from .db import ROLES, CustomRole, Membership, User, Workspace

PERMISSIONS = {
    "data.upload": "Upload and import datasets",
    "data.export": "Download or export datasets and reports (CSV, Excel, Power BI)",
    "data.delete": "Delete datasets",
    "data.view_personal": "See personal data (Aadhaar, PAN, phone ...) unmasked",
    "models.train": "Run AutoML and training jobs",
    "models.deploy": "Deploy models to dev and staging",
    "models.deploy_production": "Deploy models to production",
    "models.approve": "Approve promotions to production",
    "notebooks.run": "Start notebook kernels and run code",
    "members.manage": "Add, change and remove workspace members",
    "reports.manage": "Create, schedule and deliver reports",
}

BASE = {
    "viewer": set(),
    "data_scientist": {"data.upload", "data.export", "models.train", "models.deploy", "notebooks.run", "reports.manage"},
}
BASE["approver"] = BASE["data_scientist"] | {"data.delete", "data.view_personal", "models.approve", "models.deploy_production"}
BASE["admin"] = set(PERMISSIONS)


def denied(session, user, ws, permission: str) -> bool:
    """True when the user's custom role in ``ws`` explicitly takes ``permission`` away (built-in roles: never)."""
    if getattr(user, "is_admin", False):
        return False
    role = membership_role(session, user, ws)
    if role is None or role in ROLES:
        return False
    cr = custom_role(session, role)
    return bool(cr and permission in (cr.deny or []))


def custom_role(session, name: str) -> CustomRole | None:
    return session.scalar(select(CustomRole).where(CustomRole.name == name))


def base_of(session, role: str | None) -> str | None:
    """The built-in role whose rank ``role`` has (a custom role that was deleted counts as viewer)."""
    if role is None or role in ROLES:
        return role
    cr = custom_role(session, role)
    return cr.base if cr else "viewer"


def granted(session, role: str | None) -> set[str]:
    if role is None:
        return set()
    if role in ROLES:
        return set(BASE[role])
    cr = custom_role(session, role)
    if cr is None:
        return set()
    return (set(BASE[cr.base]) - set(cr.deny or [])) | (set(cr.allow or []) & set(PERMISSIONS))


def membership_role(session, user: User, ws: Workspace) -> str | None:
    """The role name as stored (built-in or custom); platform admins are ``admin``."""
    if user.is_admin:
        return "admin"
    m = session.scalar(select(Membership).where(Membership.user_id == user.id, Membership.workspace_id == ws.id))
    return m.role if m else None


def has(session, user: User, ws: Workspace, permission: str) -> bool:
    from .security import token_limits
    confined = token_limits().get("workspace")
    if confined and ws.name != confined:
        return False
    return permission in granted(session, membership_role(session, user, ws))


def check(session, user: User, ws: Workspace, permission: str) -> None:
    from .security import AuthError
    if permission not in PERMISSIONS:
        raise ValueError(f"unknown permission {permission!r}")
    if not has(session, user, ws, permission):
        role = membership_role(session, user, ws)
        raise AuthError(403, f"Your role ('{role}') in workspace '{ws.name}' doesn't allow this: "
                             f"{PERMISSIONS[permission].lower()} ({permission})")


def valid_role(session, role: str) -> bool:
    return role in ROLES or custom_role(session, role) is not None


def rank(session, role: str | None) -> int:
    return ROLES.get(base_of(session, role) or "", 0)


__all__ = ["PERMISSIONS", "BASE", "base_of", "granted", "has", "check", "valid_role", "rank", "custom_role"]
