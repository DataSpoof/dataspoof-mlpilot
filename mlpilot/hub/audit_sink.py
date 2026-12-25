"""Copy every audit entry out of the Hub as it is committed, and raise alerts on security events.

The audit log in the database is hash-chained, so edits show up, but someone who controls the database can
still delete its tail. A copy elsewhere, which the Hub can only append to, closes that gap.

``AC_HUB_AUDIT_SINK`` (comma-separated, several allowed):

``file:///var/log/mlpilot/audit.jsonl``
    One JSON line per entry, opened for appending only (make the file append-only with ``chattr +a``, or ship it
    with your log agent).
``syslog://siem.internal:514`` / ``syslog+tcp://...``
    RFC 5424 syslog over UDP or TCP, JSON in the message, for Splunk, QRadar, Sentinel, Wazuh...
``https://siem.example/hook``
    POSTed as JSON (``AC_HUB_AUDIT_SINK_TOKEN`` is sent as a Bearer token). Plain http is refused.

``AC_HUB_ALERT_WEBHOOK`` gets a short message (Slack/Teams-compatible ``{"text": ...}``) for security events:
lockouts, wrong second-factor codes, keys and tokens created for others, member and role changes, production
approvals, and a broken audit chain. Sending never blocks or fails a request: failures are logged and retried
once."""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import threading
import time
from urllib.parse import urlparse

log = logging.getLogger("mlpilot.hub.audit")

ALERTS = {
    "security.lockout": "Sign-in lockout: repeated failed sign-ins",
    "security.mfa_failed": "Wrong second-factor code",
    "security.audit_chain_broken": "The audit log's hash chain is broken",
    "token.created": "API token created",
    "service_account.created": "Service account created",
    "deployment_key.created": "Deployment key created",
    "member.role_set": "Workspace role changed",
    "member.removed": "Workspace member removed",
    "promotion.approved": "Model approved for production",
    "mfa.removed": "Second factor removed from an account",
}


def _alert_worthy(entry: dict) -> bool:
    a = entry.get("action", "")
    if a == "token.created":                      # only tokens made for someone else, or unrestricted long ones
        d = entry.get("details") or {}
        return entry.get("target") not in (None, entry.get("actor")) and d.get("scopes") == "all"
    return a in ALERTS


class _Sender:
    def __init__(self):
        self.q: queue.Queue = queue.Queue(maxsize=10000)
        self.thread = None
        self.lock = threading.Lock()

    def put(self, item):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, daemon=True, name="mlpilot-audit-sink")
                self.thread.start()
        try:
            self.q.put_nowait(item)
        except queue.Full:
            log.error("Audit sink queue is full; an entry was not forwarded")

    def _run(self):
        while True:
            fn, arg = self.q.get()
            for attempt in (1, 2):
                try:
                    fn(arg)
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 2:
                        log.error("Audit sink failed: %s", exc)
                    else:
                        time.sleep(1)
            self.q.task_done()

    def flush(self, timeout: float = 5.0):
        end = time.time() + timeout
        while self.q.unfinished_tasks and time.time() < end:
            time.sleep(0.02)


SENDER = _Sender()
_file_lock = threading.Lock()


def _to_file(path: str, line: str):
    with _file_lock:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)


def _to_syslog(url, line: str):
    u = urlparse(url)
    host, port = u.hostname, u.port or 514
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    msg = f"<110>1 {stamp} {socket.gethostname()} mlpilot-hub - audit - {line}".encode("utf-8")   # facility 13, info
    if u.scheme.endswith("tcp"):
        with socket.create_connection((host, port), timeout=5) as s:
            s.sendall(str(len(msg)).encode() + b" " + msg)                  # octet counting (RFC 6587)
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(msg[:8000], (host, port))


def _post(url: str, body: dict, token: str | None = None):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body, default=str).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "mlpilot-hub",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=10) as r:   # noqa: S310 - https enforced in sinks()
        r.read()


def sinks() -> list[str]:
    out = []
    for raw in (os.environ.get("AC_HUB_AUDIT_SINK") or "").split(","):
        s = raw.strip()
        if not s:
            continue
        scheme = urlparse(s).scheme
        if scheme not in ("file", "syslog", "syslog+udp", "syslog+tcp", "https"):
            raise ValueError(f"AC_HUB_AUDIT_SINK: {s!r} isn't file://, syslog://, syslog+tcp:// or https://")
        out.append(s)
    return out


def _file_path(url: str) -> str:
    from urllib.request import url2pathname
    p = urlparse(url)
    return url2pathname(p.path if not p.netloc else f"//{p.netloc}{p.path}")


def forward(entry: dict) -> None:
    """Send one committed audit entry to every sink, and an alert if it is a security event."""
    line = json.dumps(entry, default=str, sort_keys=True)
    for s in sinks():
        scheme = urlparse(s).scheme
        if scheme == "file":
            SENDER.put((lambda ln, p=_file_path(s): _to_file(p, ln), line))
        elif scheme.startswith("syslog"):
            SENDER.put((lambda ln, u=s: _to_syslog(u, ln), line))
        else:
            from ..secretstore import resolve
            tok = resolve(os.environ.get("AC_HUB_AUDIT_SINK_TOKEN"))
            SENDER.put((lambda body, u=s, t=tok: _post(u, body, t), entry))
    hook = os.environ.get("AC_HUB_ALERT_WEBHOOK")
    if hook and _alert_worthy(entry):
        if not hook.startswith("https://"):
            log.error("AC_HUB_ALERT_WEBHOOK must be an https:// URL")
            return
        from ..secretstore import resolve
        hook = resolve(hook)
        title = ALERTS.get(entry["action"], entry["action"])
        text = (f":rotating_light: MLPilot Hub security event: {title}\n"
                f"by {entry.get('actor')} on {entry.get('target') or '-'}"
                f"{' in ' + entry['workspace'] if entry.get('workspace') else ''}"
                f" from {entry.get('ip') or '-'} at {entry.get('ts')}")
        SENDER.put((lambda body, u=hook: _post(u, body), {"text": text, "event": entry}))


def entry_dict(e) -> dict:
    return {"id": e.id, "ts": e.ts.isoformat() if e.ts else None, "actor": e.actor, "action": e.action,
            "workspace": e.workspace, "target": e.target, "details": e.details, "ip": e.ip, "hash": e.hash,
            "prev_hash": e.prev_hash}


_installed = False


def install() -> None:
    """Forward audit entries after their transaction commits (rolled-back ones are never sent)."""
    global _installed
    if _installed:
        return
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    @event.listens_for(Session, "after_commit")
    def _after_commit(session):
        pending = session.info.pop("audit_out", None)
        if not pending:
            return
        for entry in pending:
            try:
                forward(entry)
            except Exception as exc:  # noqa: BLE001
                log.error("Audit sink failed: %s", exc)

    @event.listens_for(Session, "after_rollback")
    def _after_rollback(session):
        session.info.pop("audit_out", None)
    _installed = True
