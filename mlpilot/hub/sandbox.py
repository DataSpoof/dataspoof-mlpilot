"""Keep notebook and console kernels to their own folder.

A kernel runs code its user typed, on the Hub's machine. Without limits it could read the Hub's database, other
users' notebooks, model artifacts and anything else the Hub's account can read. ``AC_HUB_KERNEL_SANDBOX`` picks how
kernels are held in:

``auto`` (default)
    ``bwrap`` where bubblewrap is installed (Linux), else ``guard``.
``bwrap``
    Each kernel runs in a bubblewrap sandbox: its own folder (read-write), the Python install and system libraries
    (read-only), a private ``/tmp`` and process list. Nothing else of the machine exists inside it; the operating
    system enforces this. The network stays on so ``mlpilot.hub.client`` can reach the Hub (reads go through the
    Hub, with the user's role). Fails to start if bubblewrap is missing.
``guard``
    A guard inside the kernel and every Python process it starts (``mlpilot/hub/_kernel_site/sitecustomize.py``):
    files outside the kernel's folder can't be read or written, other programs can't be started, other processes'
    environments can't be read. It stops ordinary code, not a determined attacker: native code (ctypes, compiled
    extensions) can get around it. Use ``bwrap`` (Linux) or run the Hub in a container where that matters.
``off``
    No limits (the behaviour before 2.5): only for a Hub used by one trusted person.

``AC_HUB_KERNEL_READ_PATHS`` (separated by ``os.pathsep``) adds folders kernels may read, e.g. a shared data drive.

Harder limits:

``AC_HUB_KERNEL_ISOLATION=required``
    Refuse to start a kernel unless the operating system enforces the boundary (``bwrap``). Use it in production.
``AC_HUB_KERNEL_NETWORK=0``
    No network: ``bwrap`` gives the kernel its own empty network namespace; ``guard`` refuses connections to
    anything but this machine. Kernels then can't reach the Hub's API either.
``AC_HUB_KERNEL_MEMORY_MB`` (default 4096), ``AC_HUB_KERNEL_CPU_SECONDS`` (0 = no limit), ``AC_HUB_KERNEL_PROCESSES``
(default 256), ``AC_HUB_KERNEL_FILE_MB`` (largest file a kernel may write, default 2048)
    Operating-system limits (``setrlimit``) on Linux and macOS; on Windows only the cell time limit applies.
``AC_HUB_KERNEL_CELL_SECONDS`` (0 = no limit)
    A cell still running after this long is interrupted, and the kernel restarted if it doesn't stop.
"""

from __future__ import annotations

import json
import os
import shutil
import site
import sys
import sysconfig
from pathlib import Path

MODES = ("auto", "bwrap", "guard", "off")
SITE_DIR = Path(__file__).resolve().parent / "_kernel_site"
GUARD_ENV = "MLPILOT_KERNEL_GUARD"


def mode() -> str:
    """The sandbox kernels get on this machine (``bwrap``, ``guard`` or ``off``)."""
    want = os.environ.get("AC_HUB_KERNEL_SANDBOX", "auto").strip().lower() or "auto"
    if want not in MODES:
        raise ValueError(f"AC_HUB_KERNEL_SANDBOX={want!r}: choose one of {', '.join(MODES)}")
    if want == "auto":
        return "bwrap" if sys.platform.startswith("linux") and shutil.which("bwrap") else "guard"
    if want == "bwrap" and not shutil.which("bwrap"):
        raise RuntimeError("AC_HUB_KERNEL_SANDBOX=bwrap but bubblewrap is not installed (apt install bubblewrap)")
    return want


def check_isolation(m: str) -> None:
    """Refuse a weak sandbox when ``AC_HUB_KERNEL_ISOLATION=required``."""
    if os.environ.get("AC_HUB_KERNEL_ISOLATION", "").strip().lower() == "required" and m != "bwrap":
        raise RuntimeError("Notebooks need operating-system isolation on this Hub (AC_HUB_KERNEL_ISOLATION=required), "
                           "but only the Python guard is available here: run the Hub on Linux with bubblewrap installed")


def network_allowed() -> bool:
    return os.environ.get("AC_HUB_KERNEL_NETWORK", "1").strip().lower() not in ("0", "false", "no", "off")


def _num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def limits() -> dict:
    """The operating-system limits for each kernel (0 = none)."""
    return {"memory_mb": _num("AC_HUB_KERNEL_MEMORY_MB", 4096), "cpu_seconds": _num("AC_HUB_KERNEL_CPU_SECONDS", 0),
            "processes": _num("AC_HUB_KERNEL_PROCESSES", 256), "file_mb": _num("AC_HUB_KERNEL_FILE_MB", 2048),
            "cell_seconds": _num("AC_HUB_KERNEL_CELL_SECONDS", 0)}


_LIMITS_CODE = (
    "import os,resource,sys\n"
    "L=[(resource.RLIMIT_AS,{mem}),(resource.RLIMIT_CPU,{cpu}),(getattr(resource,'RLIMIT_NPROC',None),{nproc}),"
    "(resource.RLIMIT_FSIZE,{fsize}),(resource.RLIMIT_CORE,0)]\n"
    "for r,v in L:\n"
    " if r is not None and v is not None:\n"
    "  try: resource.setrlimit(r,(v,v))\n"
    "  except (ValueError,OSError): pass\n"
    "os.execv(sys.argv[1],sys.argv[1:])\n")


def limited_argv(cmd: list[str]) -> list[str]:
    """``cmd`` started through a tiny Python that sets hard resource limits first (Linux and macOS)."""
    if os.name == "nt" or not cmd:
        return list(cmd)
    lim = limits()
    mb = lambda v: int(v * 1024 * 1024) if v > 0 else None  # noqa: E731
    code = _LIMITS_CODE.format(mem=mb(lim["memory_mb"]) if sys.platform.startswith("linux") else None,
                               cpu=int(lim["cpu_seconds"]) if lim["cpu_seconds"] > 0 else None,
                               nproc=int(lim["processes"]) if lim["processes"] > 0 else None,
                               fsize=mb(lim["file_mb"]))
    return [sys.executable, "-c", code, *cmd]


def describe(m: str | None = None) -> str:
    m = m or mode()
    return {"bwrap": "each kernel in a bubblewrap sandbox: its own folder only (enforced by the operating system)",
            "guard": "kernels limited to their own folder by a guard in Python (stops ordinary code; native code can "
                     "get around it: use Linux with bubblewrap, or a container, for a hard boundary)",
            "off": "no limits: kernels can read every file the Hub can"}[m]


def python_roots() -> list[str]:
    """Folders a kernel reads to run Python and the installed libraries (never the Hub's data)."""
    paths = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
             os.path.dirname(os.path.realpath(sys.executable))}
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        p = sysconfig.get_paths().get(key)
        if p:
            paths.add(p)
    try:
        paths.update(site.getsitepackages())
    except AttributeError:
        pass
    user = getattr(site, "USER_SITE", None)
    if user and os.path.isdir(user):
        paths.add(user)
    for p in sys.path:                                   # e.g. a virtualenv's or an editable install's folders
        if p and os.path.isdir(p) and ("site-packages" in p or "dist-packages" in p):
            paths.add(p)
    return sorted({os.path.realpath(p) for p in paths if p and os.path.exists(p)})


def package_dir() -> str:
    """The ``mlpilot`` package folder (read-only to kernels)."""
    return str(Path(__file__).resolve().parents[1])


def system_read_paths() -> list[str]:
    """Read-only system places libraries need (fonts, certificates, time zones)."""
    if os.name == "nt":
        win = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        return [p for p in (os.path.join(win, "Fonts"),) if os.path.isdir(p)]
    return [p for p in ("/usr/share/fonts", "/usr/local/share/fonts", "/usr/share/zoneinfo", "/etc/ssl", "/etc/pki",
                        "/etc/ca-certificates", "/usr/share/ca-certificates", "/etc/fonts", "/usr/share/matplotlib")
            if os.path.isdir(p)]


def extra_read_paths() -> list[str]:
    raw = os.environ.get("AC_HUB_KERNEL_READ_PATHS", "")
    return [os.path.realpath(p) for p in raw.split(os.pathsep) if p.strip()]


def kernel_env(cwd: Path, m: str) -> dict:
    """Environment entries that keep a kernel's caches and settings in its own folder (and turn the guard on)."""
    cwd = Path(cwd)
    home = cwd / ".home"
    tmp = cwd / ".tmp"
    for d in (home, tmp, cwd / ".ipython", cwd / ".cache"):
        d.mkdir(parents=True, exist_ok=True)
    # the user profile itself stays (Windows needs the real one to start processes); what libraries keep in it is
    # pointed at the kernel's folder instead
    env = {"IPYTHONDIR": str(cwd / ".ipython"), "JUPYTER_CONFIG_DIR": str(home / ".jupyter"),
           "JUPYTER_DATA_DIR": str(home / ".local" / "jupyter"),
           "MPLCONFIGDIR": str(cwd / ".cache" / "matplotlib"), "XDG_CACHE_HOME": str(cwd / ".cache"),
           "XDG_CONFIG_HOME": str(home / ".config"), "JUPYTER_RUNTIME_DIR": str(cwd / ".runtime"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    if os.name == "nt":
        # LOCALAPPDATA stays: a Microsoft Store Python finds its own executable through it (the caches that live
        # there, Jedi's and parso's, are moved by the guard)
        env.update({"APPDATA": str(home / "AppData" / "Roaming"), "TEMP": str(tmp), "TMP": str(tmp)})
        Path(env["APPDATA"]).mkdir(parents=True, exist_ok=True)
    else:
        env["HOME"] = str(home)                   # inside bubblewrap the real home folder doesn't exist
        if m != "bwrap":
            env["TMPDIR"] = str(tmp)
    if m == "guard":
        pkg_root = str(Path(package_dir()).parent)
        cfg = {"rw": [str(cwd)], "cache": str(cwd / ".cache"),
               "ro": [*python_roots(), package_dir(), *system_read_paths(), *extra_read_paths()],
               "list": [pkg_root],
               "python": sorted({os.path.realpath(sys.executable), os.path.realpath(getattr(sys, "_base_executable", sys.executable))}),
               "no_network": not network_allowed()}
        env[GUARD_ENV] = json.dumps(cfg)
    return env


def pythonpath(m: str) -> list[str]:
    """Folders to put first on a kernel's PYTHONPATH."""
    return [str(SITE_DIR)] if m == "guard" else []


def bwrap_argv(cmd: list[str], cwd: Path, *, ro: list[str] | None = None) -> list[str]:
    """``cmd`` wrapped in a bubblewrap sandbox that sees only ``cwd`` (read-write) and read-only system and Python
    folders. The kernel's connection file must be inside ``cwd``."""
    cwd = os.path.realpath(str(cwd))
    args = ["bwrap", "--die-with-parent", "--new-session", "--unshare-user-try", "--unshare-pid", "--unshare-ipc",
            "--unshare-uts", "--unshare-cgroup-try", "--share-net" if network_allowed() else "--unshare-net",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for p in ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/opt/conda"):
        args += ["--ro-bind-try", p, p]
    for p in ("/etc/ssl", "/etc/pki", "/etc/ca-certificates", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf",
              "/etc/host.conf", "/etc/gai.conf", "/etc/passwd", "/etc/group", "/etc/localtime", "/etc/timezone",
              "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/fonts",
              "/etc/mime.types", "/etc/os-release", "/etc/machine-id"):
        args += ["--ro-bind-try", p, p]
    seen = set()
    for p in [*python_roots(), package_dir(), *system_read_paths(), *extra_read_paths(), *(ro or [])]:
        p = os.path.realpath(p)
        if p in seen or p.startswith(cwd + os.sep) or p == cwd:
            continue
        seen.add(p)
        args += ["--ro-bind-try", p, p]
    args += ["--bind", cwd, cwd, "--chdir", cwd, "--setenv", "TMPDIR", "/tmp", "--"]
    return args + list(cmd)
