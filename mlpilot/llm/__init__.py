"""A private LLM on your own server: the AI features (AutoBI questions, report summaries, the Performance
Doctor's explanations) use it instead of a cloud API, so data never leaves the company.

Any server with the OpenAI-compatible chat API works: **vLLM** (recommended on a GPU server; see
``deploy/llm``), **SGLang**, **Ollama** or LM Studio. Set:

* ``AC_LLM_URL``    the API base, e.g. ``http://llm:8000/v1``
* ``AC_LLM_MODEL``  the model name (default: the first one the server lists)
* ``AC_LLM_API_KEY`` if the server wants one (a secret reference such as ``env://`` or ``vault://`` works)
* ``AC_LLM_REQUIRE_PRIVATE=1`` refuses a URL that isn't on a private network or this machine

>>> from mlpilot import llm
>>> llm.chat([{"role": "user", "content": "Summarise: sales up 12% in Pune"}])
>>> llm.benchmark()          # time to first token, inter-token latency, tokens per second, prefix-cache effect

Answers to identical requests at temperature 0 are cached in memory (``AC_LLM_CACHE_SIZE``, default 256), and
the server's own prefix cache (vLLM ``--enable-prefix-caching``) makes prompts that share a long beginning,
such as the same schema with different questions, start faster.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import socket
import statistics
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from urllib.parse import urlparse

__all__ = ["LLMError", "configured", "settings", "is_private", "models", "status", "chat", "complete_json",
           "benchmark", "clear_cache"]


class LLMError(RuntimeError):
    pass


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    from ..secretstore import resolve
    return resolve(v)


def configured() -> bool:
    return bool(os.environ.get("AC_LLM_URL"))


def settings() -> dict:
    url = (_env("AC_LLM_URL") or "").rstrip("/")
    return {"url": url, "model": _env("AC_LLM_MODEL"), "api_key": _env("AC_LLM_API_KEY"),
            "timeout": float(os.environ.get("AC_LLM_TIMEOUT", "120")),
            "require_private": os.environ.get("AC_LLM_REQUIRE_PRIVATE") == "1"}


def is_private(url: str) -> bool:
    """Whether ``url`` points at this machine or a private network (10/8, 172.16/12, 192.168/16, fc00::/7 ...),
    i.e. whether prompts stay inside the company. Names are resolved; a name that doesn't resolve counts as
    not private."""
    host = urlparse(url).hostname or ""
    if host in ("localhost",) or host.endswith((".localhost", ".internal", ".local", ".svc", ".cluster.local")):
        return True
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    try:
        return bool(addrs) and all(ipaddress.ip_address(a.split("%")[0]).is_private or
                                   ipaddress.ip_address(a.split("%")[0]).is_loopback for a in addrs)
    except ValueError:
        return False


# ── HTTP (an indirection the tests replace) ────────────────────────────────────────────────────────────
def _open(req: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - the URL is the admin's AC_LLM_URL


def _request(path: str, body: dict | None = None, *, stream: bool = False):
    s = settings()
    if not s["url"]:
        raise LLMError("No private LLM is set up: set AC_LLM_URL (for example http://llm:8000/v1)")
    if not s["url"].startswith(("http://", "https://")):
        raise LLMError("AC_LLM_URL must start with http:// or https://")
    if s["require_private"] and not is_private(s["url"]):
        raise LLMError("AC_LLM_REQUIRE_PRIVATE=1 but AC_LLM_URL isn't on this machine or a private network")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
    if s["api_key"]:
        headers["Authorization"] = f"Bearer {s['api_key']}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(s["url"] + path, data=data, headers=headers, method="POST" if data else "GET")
    try:
        return _open(req, s["timeout"])
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace") if hasattr(exc, "read") else ""
        raise LLMError(f"The LLM server answered {exc.code}: {detail}") from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise LLMError(f"Can't reach the LLM server at {s['url']}: {getattr(exc, 'reason', exc)}") from None


def models() -> list[str]:
    with _request("/models") as r:
        return [m.get("id") for m in (json.loads(r.read()).get("data") or []) if m.get("id")]


_model_lock = threading.Lock()
_default_model: str | None = None


def _model(name: str | None) -> str:
    global _default_model
    name = name or settings()["model"]
    if name:
        return name
    with _model_lock:
        if _default_model is None:
            found = models()
            if not found:
                raise LLMError("The LLM server lists no models; set AC_LLM_MODEL")
            _default_model = found[0]
        return _default_model


def status() -> dict:
    """What the Console shows: configured?, reachable?, the models, whether the server is private, round trip."""
    s = settings()
    out = {"configured": bool(s["url"]), "url": s["url"] or None, "model": s["model"], "reachable": False,
           "models": [], "private": is_private(s["url"]) if s["url"] else None, "error": None, "round_trip_ms": None,
           "cache": {"entries": len(_cache), "hits": _stats["hits"], "misses": _stats["misses"]}}
    if not s["url"]:
        return out
    t = time.perf_counter()
    try:
        out["models"] = models()
        out["reachable"] = True
        out["round_trip_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["model"] = s["model"] or (out["models"][0] if out["models"] else None)
    except LLMError as exc:
        out["error"] = str(exc)
    return out


# ── response cache (identical requests at temperature 0) ──────────────────────────────────────────────
_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()
_stats = {"hits": 0, "misses": 0}


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
        _stats.update(hits=0, misses=0)


def _cache_key(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _cache_get(key: str):
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            _stats["hits"] += 1
            return _cache[key]
        _stats["misses"] += 1
        return None


def _cache_put(key: str, value) -> None:
    size = int(os.environ.get("AC_LLM_CACHE_SIZE", "256"))
    if size <= 0:
        return
    with _cache_lock:
        _cache[key] = value
        while len(_cache) > size:
            _cache.popitem(last=False)


# ── chat ──────────────────────────────────────────────────────────────────────────────────────────────
def _stream(body: dict) -> dict:
    """Stream a completion; measure time to first token and the gaps between tokens."""
    t0 = time.perf_counter()
    first = None
    stamps: list[float] = []
    parts: list[str] = []
    usage = None
    with _request("/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}},
                  stream=True) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    now = time.perf_counter()
                    first = first if first is not None else now
                    stamps.append(now)
                    parts.append(piece)
    end = time.perf_counter()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    tokens = (usage or {}).get("completion_tokens") or len(stamps)
    return {"text": "".join(parts), "ttft_ms": round((first - t0) * 1000, 1) if first else None,
            "itl_ms": round(statistics.median(gaps) * 1000, 2) if gaps else None,
            "total_ms": round((end - t0) * 1000, 1), "completion_tokens": tokens,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "tokens_per_s": round(tokens / (end - first), 1) if first and end > first and tokens > 1 else None}


def chat(messages: list[dict], *, model: str | None = None, max_tokens: int = 800, temperature: float = 0.0,
         json_schema: dict | None = None, stream: bool = False, cache: bool = True) -> str | dict:
    """The reply text. ``stream=True`` returns ``{"text", "ttft_ms", "itl_ms", "total_ms", "tokens_per_s" ...}``."""
    body: dict = {"model": _model(model), "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}
    if stream:
        return _stream(body)
    key = _cache_key(body) if cache and temperature == 0 else None
    if key and (hit := _cache_get(key)) is not None:
        return hit
    with _request("/chat/completions", body) as r:
        res = json.loads(r.read())
    choice = (res.get("choices") or [{}])[0]
    if choice.get("finish_reason") == "length" and json_schema is not None:
        raise LLMError("The LLM's answer was cut off (raise max_tokens)")
    text = ((choice.get("message") or {}).get("content") or "").strip()
    if key:
        _cache_put(key, text)
    return text


def _json_from(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise LLMError("The LLM didn't answer with JSON")
    return json.loads(t[start:end + 1])


def complete_json(system: str, user: str, schema: dict, *, model: str | None = None, max_tokens: int = 2000) -> dict:
    """A JSON object matching ``schema``. Uses the server's structured output where it supports it (vLLM,
    SGLang and recent Ollama do); otherwise parses the JSON out of the reply."""
    messages = [{"role": "system", "content": system + "\nAnswer with one JSON object only."},
                {"role": "user", "content": user}]
    try:
        text = chat(messages, model=model, max_tokens=max_tokens, json_schema=schema)
    except LLMError as exc:
        if "answered 400" not in str(exc):             # no structured-output support: ask for plain JSON
            raise
        text = chat(messages, model=model, max_tokens=max_tokens)
    return _json_from(text)


# ── benchmark ─────────────────────────────────────────────────────────────────────────────────────────
_PREFIX = ("You are the analytics assistant of an Indian mid-size company. The sales table has columns "
           "Invoice_No, Invoice_Date, Customer, City, State, Product, Category, Units, Rate, Taxable_Value, GST_Rate, "
           "CGST, SGST, IGST, Invoice_Value, Salesperson, Channel, Payment_Terms, Days_To_Pay. ") * 6


def _pct(vals: list, q: float):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))], 2)


def benchmark(*, requests: int = 6, concurrency: int = 2, max_tokens: int = 64, model: str | None = None) -> dict:
    """Measure the LLM server: time to first token (TTFT, dominated by prefill of the prompt), inter-token
    latency (ITL, the decode speed people feel as text appears), tokens per second for one request and in
    total under ``concurrency`` parallel requests (continuous batching shows as total throughput rising with
    concurrency), and the prefix-cache effect (the same long prompt beginning, asked twice)."""
    questions = ["Which city sold the most?", "What is the GST share of invoice value?", "Who pays slowest?",
                 "Top 3 products by units?", "Trend of invoice value by month?", "Which channel grows fastest?"]
    name = _model(model)

    def one(q: str) -> dict:
        return _stream({"model": name, "max_tokens": max_tokens, "temperature": 0,
                        "messages": [{"role": "system", "content": _PREFIX}, {"role": "user", "content": q}]})

    cold = one("Say OK.")                                        # loads the prefix into the server's cache
    warm = one("Say OK again.")
    results: list[dict] = []
    errors: list[str] = []
    lock = threading.Lock()
    t0 = time.perf_counter()

    def worker(i: int):
        try:
            r = one(questions[i % len(questions)])
            with lock:
                results.append(r)
        except LLMError as exc:
            with lock:
                errors.append(str(exc))

    for start in range(0, requests, max(1, concurrency)):
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(start, min(requests, start + concurrency))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    wall = time.perf_counter() - t0
    tokens = sum(r["completion_tokens"] or 0 for r in results)
    ttft = [r["ttft_ms"] for r in results]
    out = {"model": name, "requests": len(results), "errors": errors[:3], "concurrency": concurrency,
           "ttft_ms": {"p50": _pct(ttft, 0.5), "p95": _pct(ttft, 0.95)},
           "itl_ms": {"p50": _pct([r["itl_ms"] for r in results], 0.5)},
           "tokens_per_s_single": _pct([r["tokens_per_s"] for r in results], 0.5),
           "tokens_per_s_total": round(tokens / wall, 1) if wall > 0 else None,
           "prefix_cache": {"first_ttft_ms": cold["ttft_ms"], "repeat_ttft_ms": warm["ttft_ms"],
                            "speedup": round(cold["ttft_ms"] / warm["ttft_ms"], 2)
                            if cold["ttft_ms"] and warm["ttft_ms"] else None}}
    findings = []
    pc = out["prefix_cache"]["speedup"]
    if pc is not None and pc < 1.2:
        findings.append("A repeated prompt beginning didn't start faster: turn on prefix caching "
                        "(vLLM --enable-prefix-caching; on by default in SGLang).")
    if out["ttft_ms"]["p95"] and out["ttft_ms"]["p95"] > 2000:
        findings.append("Time to first token is over 2 s at p95: prompts are long for this GPU (prefill-bound). "
                        "Shorten the schema context, or use a smaller or quantised model (AWQ/GPTQ).")
    if out["itl_ms"]["p50"] and out["itl_ms"]["p50"] > 80:
        findings.append("Text appears slowly (over 80 ms per token): decoding is memory-bandwidth-bound. A quantised "
                        "model or speculative decoding (vLLM --speculative-config) helps.")
    if out["tokens_per_s_single"] and out["tokens_per_s_total"] and concurrency > 1 and \
            out["tokens_per_s_total"] < 1.3 * out["tokens_per_s_single"]:
        findings.append("Total throughput barely rises with parallel requests: the server may not batch them "
                        "(use vLLM or SGLang, which batch continuously) or the GPU is already full.")
    out["findings"] = findings
    return out
