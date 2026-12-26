"""Sending finished reports to the people who read them: email with the PDF attached, or a WhatsApp summary.

A report's ``recipients`` are email addresses (``cfo@acme.in``) or WhatsApp numbers (``whatsapp:+919876543210``).
Scheduled reports are delivered after each run; ``POST /api/autobi/reports/{id}/deliver`` sends one now.
Each send is recorded on the report (``deliveries``) and in the audit log.

Email (``AC_HUB_SMTP_URL``): ``smtp://user:pass@smtp.example.com:587`` (STARTTLS, required) or
``smtps://user:pass@smtp.example.com:465`` (TLS from the start); a secret reference works. ``AC_HUB_MAIL_FROM``
is the sender (default: the SMTP user). The message has the headline numbers in the body and the report as
a PDF (and Excel with ``AC_HUB_MAIL_EXCEL=1``).

WhatsApp (WhatsApp Business Platform, Meta Cloud API): ``AC_HUB_WHATSAPP_TOKEN`` (secret reference) and
``AC_HUB_WHATSAPP_PHONE_ID``. WhatsApp only lets a business start a conversation with an approved template:
set ``AC_HUB_WHATSAPP_TEMPLATE`` (and ``AC_HUB_WHATSAPP_LANGUAGE``, default ``en``) to a template whose body
takes two parameters, the report title and its summary. Without a template a plain text message is sent,
which WhatsApp delivers only within 24 hours of the person last messaging you.

``AC_HUB_PUBLIC_URL`` (e.g. ``https://mlpilot.acme.in``) adds a link back to the report in the Hub.
"""

from __future__ import annotations

import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from urllib.parse import unquote, urlsplit

from .db import utcnow

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE = re.compile(r"^whatsapp:\+?[1-9]\d{7,14}$")


def _env(name: str, default: str | None = None) -> str | None:
    from ..secretstore import resolve
    v = os.environ.get(name)
    return (resolve(v) if v else default) or default


def classify(recipient: str) -> str | None:
    r = recipient.strip()
    if PHONE.match(r):
        return "whatsapp"
    if EMAIL.match(r):
        return "email"
    return None


def summary_lines(report: dict, limit: int = 6) -> list[str]:
    lines = [f"{k.get('label')}: {k.get('display') or k.get('value')}" for k in (report.get("kpis") or [])[:limit]
             if k.get("label")]
    text = ((report.get("summary") or {}).get("text") or "").strip()
    if text:
        lines.append("")
        lines.append(re.sub(r"[#*_`]", "", text)[:1200])
    return lines


def _link(report_id: str | None) -> str:
    base = (_env("AC_HUB_PUBLIC_URL") or "").rstrip("/")
    return f"{base}/autobi/reports?report={report_id}" if base and report_id else ""


def send_email(to: str, report: dict, *, report_id: str | None = None) -> None:
    url = _env("AC_HUB_SMTP_URL")
    if not url:
        raise RuntimeError("Email isn't set up: set AC_HUB_SMTP_URL (smtp://user:pass@host:587)")
    u = urlsplit(url)
    if u.scheme not in ("smtp", "smtps"):
        raise RuntimeError("AC_HUB_SMTP_URL must start with smtp:// or smtps://")
    sender = _env("AC_HUB_MAIL_FROM") or unquote(u.username or "")
    if not sender:
        raise RuntimeError("Set AC_HUB_MAIL_FROM (the address reports come from)")
    from ..autobi.report import export
    msg = EmailMessage()
    msg["Subject"] = f"{report.get('title') or 'Report'}"
    msg["From"], msg["To"] = sender, to
    body = summary_lines(report)
    link = _link(report_id)
    msg.set_content("\n".join(body + ([f"\nOpen in MLPilot: {link}"] if link else []) +
                              ["\nThe full report is attached.", "-- Sent by MLPilot"]))
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", report.get("title") or "report").strip("_")[:60] or "report"
    try:
        pdf, _, _ = export(report, "pdf")
        msg.add_attachment(pdf, maintype="application", subtype="pdf", filename=f"{safe}.pdf")
    except Exception:  # noqa: BLE001 - matplotlib missing: send the HTML instead
        html, _, _ = export(report, "html")
        msg.add_attachment(html if isinstance(html, bytes) else html.encode(), maintype="text", subtype="html",
                           filename=f"{safe}.html")
    if os.environ.get("AC_HUB_MAIL_EXCEL") in ("1", "true", "yes"):
        xlsx, _, _ = export(report, "xlsx")
        msg.add_attachment(xlsx, maintype="application", subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           filename=f"{safe}.xlsx")
    ctx = ssl.create_default_context()
    if u.scheme == "smtps":
        server = smtplib.SMTP_SSL(u.hostname, u.port or 465, context=ctx, timeout=30)
    else:
        server = smtplib.SMTP(u.hostname, u.port or 587, timeout=30)
        server.starttls(context=ctx)                    # never send credentials or data in clear text
    try:
        if u.username:
            server.login(unquote(u.username), unquote(u.password or ""))
        server.send_message(msg)
    finally:
        try:
            server.quit()
        except Exception:  # noqa: BLE001
            pass


def send_whatsapp(to: str, report: dict, *, report_id: str | None = None) -> None:
    import requests
    token, phone_id = _env("AC_HUB_WHATSAPP_TOKEN"), _env("AC_HUB_WHATSAPP_PHONE_ID")
    if not token or not phone_id:
        raise RuntimeError("WhatsApp isn't set up: set AC_HUB_WHATSAPP_TOKEN and AC_HUB_WHATSAPP_PHONE_ID")
    api = (_env("AC_HUB_WHATSAPP_API") or "https://graph.facebook.com/v21.0").rstrip("/")
    number = re.sub(r"\D", "", to.split(":", 1)[1])
    title = report.get("title") or "Report"
    summary = " | ".join(x for x in summary_lines(report, 4) if x)[:900]
    link = _link(report_id)
    template = _env("AC_HUB_WHATSAPP_TEMPLATE")
    if template:
        body = {"messaging_product": "whatsapp", "to": number, "type": "template",
                "template": {"name": template, "language": {"code": _env("AC_HUB_WHATSAPP_LANGUAGE", "en")},
                             "components": [{"type": "body", "parameters": [{"type": "text", "text": title[:60]},
                                                                            {"type": "text", "text": summary or "-"}]}]}}
    else:
        text = f"*{title}*\n" + "\n".join(summary_lines(report, 4)) + (f"\n\n{link}" if link else "")
        body = {"messaging_product": "whatsapp", "to": number, "type": "text", "text": {"body": text[:4000], "preview_url": bool(link)}}
    r = requests.post(f"{api}/{phone_id}/messages", json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30)
    if r.status_code >= 400:
        try:
            err = r.json().get("error", {}).get("message", r.text)
        except ValueError:
            err = r.text
        raise RuntimeError(f"WhatsApp refused the message: HTTP {r.status_code}: {str(err)[:200]}")


def deliver(report: dict, recipients: list[str], *, report_id: str | None = None) -> list[dict]:
    """Send ``report`` to every recipient; one result per recipient, failures recorded, never raised."""
    from ..redact import redact
    out = []
    for to in recipients or []:
        channel = classify(to)
        res = {"to": to, "channel": channel, "ok": False, "at": utcnow().isoformat(timespec="seconds")}
        try:
            if channel == "email":
                send_email(to, report, report_id=report_id)
            elif channel == "whatsapp":
                send_whatsapp(to, report, report_id=report_id)
            else:
                raise RuntimeError("not an email address or whatsapp:+<number>")
            res["ok"] = True
        except Exception as exc:  # noqa: BLE001
            # our own messages read as sentences; others (SMTP, network) keep their type for whoever debugs them
            msg = str(exc) if type(exc) is RuntimeError else f"{type(exc).__name__}: {exc}"
            res["error"] = redact(msg)[:300]
        out.append(res)
    return out


__all__ = ["deliver", "send_email", "send_whatsapp", "classify", "summary_lines"]
