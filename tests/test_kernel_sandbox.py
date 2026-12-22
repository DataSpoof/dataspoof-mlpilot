"""Notebook and console kernels are held to their own folder (mlpilot.hub.sandbox).

An end-to-end test found a notebook could read the Hub's database, other users' notebooks and any file the Hub's
account can read."""

import os
import shutil
import subprocess
import sys
import time

import pytest

from mlpilot.hub import sandbox


def test_mode_is_chosen_from_the_setting(monkeypatch):
    monkeypatch.setenv("AC_HUB_KERNEL_SANDBOX", "off")
    assert sandbox.mode() == "off"
    monkeypatch.setenv("AC_HUB_KERNEL_SANDBOX", "guard")
    assert sandbox.mode() == "guard"
    monkeypatch.setenv("AC_HUB_KERNEL_SANDBOX", "nonsense")
    with pytest.raises(ValueError):
        sandbox.mode()
    monkeypatch.delenv("AC_HUB_KERNEL_SANDBOX")
    expect = "bwrap" if sys.platform.startswith("linux") and shutil.which("bwrap") else "guard"
    assert sandbox.mode() == expect


def _guarded_python(tmp_path, code: str) -> subprocess.CompletedProcess:
    cwd = tmp_path / "ws" / "me"
    cwd.mkdir(parents=True)
    env = {**os.environ, **sandbox.kernel_env(cwd, "guard"),
           "PYTHONPATH": os.pathsep.join([*sandbox.pythonpath("guard"), os.getcwd()])}
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=300)


def test_guard_keeps_python_code_in_its_folder(tmp_path):
    (tmp_path / "hub.db").write_text("hub database")
    (tmp_path / "ws" / "other").mkdir(parents=True)
    (tmp_path / "ws" / "other" / "nb.txt").write_text("someone else's notebook")
    db, other = (tmp_path / "hub.db").as_posix(), (tmp_path / "ws" / "other" / "nb.txt").as_posix()
    code = f"""
import os, sys, subprocess
def t(name, f):
    try:
        f(); print(name, "allowed")
    except PermissionError:
        print(name, "blocked")
t("own", lambda: (open("mine.txt", "w").write("x"), open("mine.txt").read()))
t("db", lambda: open({db!r}).read())
t("relative", lambda: open("../../hub.db").read())
t("other", lambda: open({other!r}).read())
t("listing", lambda: os.listdir({tmp_path.as_posix()!r}))
t("polars", lambda: __import__("polars").read_csv({db!r}))
t("sqlite", lambda: __import__("sqlite3").connect({db!r}))
t("program", lambda: subprocess.run(["cmd", "/c", "echo"] if os.name == "nt" else ["true"]))
t("os.system", lambda: os.system("echo"))
t("python", lambda: subprocess.run([sys.executable, "-c", "pass"], check=True))
t("python_I", lambda: subprocess.run([sys.executable, "-I", "-c", "pass"]))
t("bare_env", lambda: subprocess.run([sys.executable, "-c", "pass"], env={{}}))
"""
    r = _guarded_python(tmp_path, code)
    got = dict(line.split() for line in r.stdout.splitlines() if line.strip())
    assert got == {"own": "allowed", "db": "blocked", "relative": "blocked", "other": "blocked", "listing": "blocked",
                   "polars": "blocked", "sqlite": "blocked", "program": "blocked", "os.system": "blocked",
                   "python": "allowed", "python_I": "blocked", "bare_env": "blocked"}, r.stdout + r.stderr[-2000:]


def test_guard_lets_ordinary_data_science_run(tmp_path):
    code = """
import tempfile, numpy as np, polars as pl
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
pl.DataFrame({"a": [1, 2, 3]}).write_parquet("t.parquet")
assert pl.read_parquet("t.parquet")["a"].sum() == 6
with tempfile.NamedTemporaryFile(delete=False) as f:
    f.write(b"x")
X = np.random.rand(100, 3); y = (X[:, 0] > .5).astype(int)
assert LogisticRegression().fit(X, y).score(X, y) > .8
assert sum(Parallel(n_jobs=2)(delayed(abs)(-i) for i in range(5))) == 10
print("ok")
"""
    r = _guarded_python(tmp_path, code)
    assert r.stdout.strip().endswith("ok"), r.stderr[-3000:]


@pytest.mark.skipif(not (sys.platform.startswith("linux") and shutil.which("bwrap")), reason="needs Linux with bubblewrap")
def test_bubblewrap_shows_a_kernel_only_its_folder(tmp_path):
    (tmp_path / "hub.db").write_text("hub database")
    cwd = tmp_path / "ws" / "me"
    cwd.mkdir(parents=True)
    code = f"""
import os
open("mine.txt", "w").write("x")
print(os.path.exists({str(tmp_path / 'hub.db')!r}), os.path.exists("/home"), open("mine.txt").read(),
      sorted(p for p in os.listdir("/proc") if p.isdigit()) == ["1", "2"])
"""
    argv = sandbox.bwrap_argv([sys.executable, "-c", code], cwd)
    r = subprocess.run(argv, env={**os.environ, **sandbox.kernel_env(cwd, "bwrap")}, capture_output=True, text=True,
                       timeout=60)
    assert r.stdout.split() == ["False", "False", "x", "True"], r.stderr


def test_a_notebook_kernel_cannot_read_the_hub_database(tmp_path, monkeypatch):
    pytest.importorskip("ipykernel")
    monkeypatch.setenv("AC_HUB_NOTEBOOKS", "1")
    from mlpilot.hub.kernels import KernelPool
    (tmp_path / "hub.db").write_text("hub database")
    pool = KernelPool()
    k = pool.start("u1", "ws", "nb", {}, tmp_path / "ws" / "me")
    try:
        assert k.to_dict()["sandbox"] == sandbox.mode()
        ex = k.submit(f"print(open({(tmp_path / 'hub.db').as_posix()!r}).read())")
        t = time.time()
        while ex.status in ("queued", "running") and time.time() - t < 120:
            time.sleep(0.2)
        assert ex.status == "error"
        assert any("outside this notebook's folder" in (o.get("evalue") or "") or "No such file" in (o.get("evalue") or "")
                   for o in ex.outputs), ex.outputs
    finally:
        pool.shutdown_all()
