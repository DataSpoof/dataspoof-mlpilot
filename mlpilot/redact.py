"""Remove secrets from text before it is logged, returned in an error, or shown as notebook output.

``redact(text)`` replaces anything that looks like a credential (Hub tokens and deployment keys, cloud keys,
GitHub / PyPI / Slack / OpenAI-style tokens, JWTs, private-key blocks, passwords in URLs and ``password=...``
pairs) with ``[redacted]``. ``install_logging_filter()`` applies it to every log record."""

from __future__ import annotations

import logging
import re

MARK = "[redacted]"

PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b(?:ach|mlp)_[A-Za-z0-9_\-]{20,}"),                       # MLPilot Hub tokens and deployment keys
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),                            # AWS access key ids
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(r"\bpypi-[A-Za-z0-9_\-]{40,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}\b"),                        # Slack
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}\b"),                 # Anthropic / OpenAI-style API keys
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),                               # Google API keys
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),   # JWTs
    re.compile(r"(?i)(?<=bearer )[A-Za-z0-9._~+/\-]{16,}=*"),
]
# keep the name, hide the value: password=..., "api_key": "...", ?token=...
_PAIRS = re.compile(r"""(?ix)
    (\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|secret[_-]?key|client[_-]?secret|token|auth)
       ["']?\s*[:=]\s*["']?)
    (?!<)([^\s"'&,;}{]{6,})""")                      # (?!<): leave placeholders such as <token> alone
_URL_PASSWORD = re.compile(r"(\b[a-z][a-z0-9+.\-]*://[^:/\s@]+:)([^@\s/]{3,})(@)", re.I)


def redact(text, extra: tuple = ()) -> str:
    """``text`` with secrets replaced by ``[redacted]``; ``extra`` lists exact values to hide as well."""
    if not text or not isinstance(text, str):
        return text
    for value in extra:
        if value and len(value) >= 8:
            text = text.replace(value, MARK)
    for rx in PATTERNS:
        text = rx.sub(MARK, text)
    text = _URL_PASSWORD.sub(lambda m: m.group(1) + MARK + m.group(3), text)
    return _PAIRS.sub(lambda m: m.group(1) + (m.group(2) if m.group(2) == MARK else MARK), text)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        clean = redact(msg)
        if clean != msg:
            record.msg, record.args = clean, ()
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        return True


_FILTER = RedactingFilter()


def install_logging_filter() -> None:
    """Redact every record handled by the root logger's and uvicorn's handlers."""
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "mlpilot"):
        lg = logging.getLogger(name)
        if _FILTER not in lg.filters:
            lg.addFilter(_FILTER)
        for h in lg.handlers:
            if _FILTER not in h.filters:
                h.addFilter(_FILTER)
