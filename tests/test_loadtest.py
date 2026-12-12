"""mlpilot.deploy.loadtest: throughput, latency percentiles, errors and SLO gates."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mlpilot.deploy.loadtest import load_test


class _H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    n = 0
    lock = threading.Lock()

    def _reply(self):
        with _H.lock:
            _H.n += 1
            k = _H.n
        if self.headers.get("Content-Length"):
            self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(0.005)
        status = 500 if self.path.startswith("/flaky") and k % 10 == 0 else 200
        body = b'{"ok": true}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _reply
    do_POST = _reply

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_closed_model_and_slos(server):
    rep = load_test(server + "/predict", method="POST", body={"records": [{"a": 1}]}, duration=1.5, concurrency=8, warmup=0.3,
                    slo={"p95_ms": 500, "error_rate": 0.0, "min_rps": 50})
    assert rep.requests > 100 and rep.ok == rep.requests and rep.passed
    assert 5 <= rep.latency_ms["p50"] < 200 and rep.latency_ms["p99"] >= rep.latency_ms["p50"]
    assert rep.timeline and sum(t["requests"] for t in rep.timeline) == rep.requests
    strict = load_test(server + "/", duration=0.8, concurrency=2, warmup=0.1, slo={"p50_ms": 0.01})
    assert not strict.passed and "FAIL" in strict.summary()


def test_open_model_rate_and_errors(server, tmp_path):
    rep = load_test(server + "/flaky", duration=2.0, rate=100, concurrency=8, warmup=0.2, slo={"error_rate": 0.01})
    assert 150 <= rep.requests <= 230                     # ~100/s held
    assert rep.errors.get("500", 0) > 5 and not rep.passed and 0.05 < rep.error_rate < 0.2
    rep.save(tmp_path / "r.json")
    import json
    assert json.loads((tmp_path / "r.json").read_text())["passed"] is False
    down = load_test("http://127.0.0.1:9/", duration=0.5, concurrency=2, warmup=0.0, timeout=0.5)
    assert down.ok == 0 and down.requests > 0 and set(down.errors) <= {"ConnectionRefusedError", "TimeoutError", "OSError", "timeout"}
    with pytest.raises(ValueError):
        load_test("ftp://x", duration=0.1)
    with pytest.raises(ValueError):
        load_test(server, duration=0.2, slo={"latency": 1})


def test_cli_exit_code(server, tmp_path):
    from mlpilot.deploy.cli import main
    ok = main(["loadtest", server + "/", "--duration", "0.8", "--concurrency", "4", "--p95-ms", "1000", "--out", str(tmp_path / "a.json")])
    bad = main(["loadtest", server + "/flaky", "-X", "POST", "-d", '{"x": 1}', "--duration", "1", "--rate", "60", "--max-error-rate", "0"])
    assert ok == 0 and bad == 1 and (tmp_path / "a.json").exists()
