"""File guard for MLPilot notebook and console kernels (loaded through PYTHONPATH, standard library only).

The Hub puts this folder first on a kernel's PYTHONPATH and describes the guard in ``MLPILOT_KERNEL_GUARD``, so the
guard is installed in the kernel and in every Python process it starts (joblib workers, ``!python``, ``%run``).

It uses Python's audit hooks (PEP 578): reading is allowed only inside the kernel's own folder and the read-only
places Python needs (its install, site-packages, fonts); writing only inside the kernel's folder; starting a program
other than this Python is refused, as is reading another process's environment (where the Hub's secrets are).
Common readers that open files in native code (Polars, PyArrow, pandas' Arrow engine, DuckDB) are checked too.

It is a guard, not a sandbox: native code (ctypes, compiled extensions) can get around it. On Linux the Hub runs
each kernel in bubblewrap instead, which the operating system enforces (``mlpilot.hub.sandbox``).
"""

import json
import os
import sys
import threading


def _install(cfg: dict) -> None:
    norm = os.path.normcase
    is_win = os.name == "nt"

    def real(p: str) -> str:
        try:
            return norm(os.path.realpath(os.path.join(os.getcwd(), p)))
        except (OSError, ValueError):
            return norm(os.path.abspath(p))

    rw = [real(p) for p in cfg.get("rw", []) if p]
    ro = rw + [real(p) for p in cfg.get("ro", []) if p]
    files = {real(p) for p in cfg.get("files", []) if p}
    listable = {real(p) for p in cfg.get("list", []) if p}          # names may be listed, files not read
    python = {norm(os.path.realpath(p)) for p in cfg.get("python", []) if p}
    devices = {"nul", "con", "conin$", "conout$", "/dev/null", "/dev/urandom", "/dev/random", "/dev/zero", "/dev/tty",
               "/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/shm"}

    seen: dict = {}                                     # absolute path -> readable (links can't escape: see os.symlink)

    def inside(path: str, roots) -> bool:
        return any(path == r or path.startswith(r.rstrip("\\/") + os.sep) for r in roots)

    def deny(what: str, path) -> None:
        raise PermissionError(f"{what} {path!r} is outside this notebook's folder. Notebooks on this Hub can use "
                              "files in their own folder and read workspace data through the Hub (mlpilot.hub.client).")

    def check(path, write: bool = False) -> None:
        if path is None or isinstance(path, int):
            return
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not isinstance(path, str):
            path = os.fspath(path)
        if "://" in path[:12] or path.startswith("\\\\.\\pipe\\"):   # URLs (s3://, https://) and named pipes
            return
        low = path.lower().replace("\\\\.\\", "")
        if low in devices or (low.startswith("/dev/fd/") or low.startswith("/proc/self/")):
            return
        if not is_win and (low.startswith("/proc/") or low.startswith("/sys/")):
            if write or not (low.startswith(("/proc/cpuinfo", "/proc/meminfo", "/proc/stat", "/proc/loadavg",
                                             "/sys/fs/cgroup", "/sys/devices/system/cpu"))):
                deny("Writing" if write else "Reading", path)
            return
        if not write:                                   # fast path for reads (imports open thousands of files)
            try:
                a = norm(os.path.abspath(path))
            except (OSError, ValueError):
                a = None
            if a is not None:
                hit = seen.get(a)
                if hit is None:
                    hit = inside(a, ro) or a in files
                    if len(seen) > 20000:
                        seen.clear()
                    seen[a] = hit
                if hit:
                    return
        p = real(path)
        if inside(p, rw) or (not write and (inside(p, ro) or p in files)):
            return
        deny("Writing" if write else "Reading", path)

    def check_glob(path, write=False) -> None:
        """A path that may hold wildcards: check the folder before the first one."""
        if isinstance(path, (list, tuple)):
            for x in path:
                check_glob(x, write)
            return
        if isinstance(path, (str, os.PathLike)):
            s = os.fspath(path)
            cut = min([i for i in (s.find("*"), s.find("?"), s.find("[")) if i >= 0] or [len(s)])
            check(s[:cut] or ".", write) if cut < len(s) else check(s, write)

    def python_program(argv) -> bool:
        """Is this command line this Python (which loads the guard too), without flags that would skip it?"""
        if isinstance(argv, (str, bytes)):
            import shlex
            argv = shlex.split(os.fsdecode(argv), posix=not is_win)
        argv = [os.fsdecode(a) if isinstance(a, bytes) else str(a) for a in (argv or [])]
        if not argv:
            return False
        exe = argv[0].strip('"')
        cand = exe if os.path.isabs(exe) else (__import__("shutil").which(exe) or exe)
        if norm(os.path.realpath(cand)) not in python:
            return False
        for a in argv[1:]:
            if a in ("-c", "-m") or not a.startswith("-"):
                break
            if a.startswith("-") and not a.startswith("--") and any(f in a[1:] for f in "EIS"):
                return False                                    # -E / -I / -S would not load the guard
        return True

    def program(argv, env=None) -> None:
        if env is not None and "MLPILOT_KERNEL_GUARD" not in {os.fsdecode(k) if isinstance(k, bytes) else k for k in env}:
            raise PermissionError("Starting a process without the notebook's environment is turned off on this Hub.")
        if not python_program(argv):
            raise PermissionError("Running other programs from a notebook is turned off on this Hub (only this Python "
                                  "can be started). Ask the Hub's operator if you need a command-line tool.")

    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    busy = threading.local()

    def hook(event: str, args: tuple) -> None:
        if event not in WATCHED or getattr(busy, "on", False):
            return
        busy.on = True
        try:
            if event == "open":
                path, mode, flags = (tuple(args) + (None, None, None))[:3]
                write = bool((flags or 0) & write_flags) or any(c in (mode or "") for c in "wax+")
                check(path, write)
            elif event in ("os.listdir", "os.scandir"):
                d = args[0] if args and args[0] is not None else "."
                if not (isinstance(d, (str, bytes, os.PathLike)) and real(os.fsdecode(d)) in listable):
                    check(d)
            elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
                           "shutil.rmtree", "os.chflags", "os.lchflags", "os.setxattr", "os.removexattr"):
                check(args[0], write=True)
            elif event in ("os.rename", "os.link", "shutil.copyfile", "shutil.copytree", "shutil.move"):
                check(args[0], write=event in ("os.rename", "shutil.move"))
                check(args[1], write=True)
            elif event == "os.symlink":                    # a link may only point at something readable anyway
                src, dst = args[0], args[1]
                check(dst, write=True)
                if isinstance(src, (str, bytes, os.PathLike)):
                    base = os.path.dirname(real(os.fsdecode(dst)))
                    check(os.path.join(base, os.fsdecode(src)))
            elif event == "sqlite3.connect":
                db = args[0] if args else None
                if isinstance(db, (str, bytes, os.PathLike)) and os.fsdecode(db) not in (":memory:", ""):
                    check(db, write=True)
            elif event == "subprocess.Popen":
                executable, argv, _cwd, env = (tuple(args) + (None,) * 4)[:4]
                if isinstance(argv, (str, bytes)):
                    import shlex
                    argv = shlex.split(os.fsdecode(argv), posix=not is_win)
                argv = list(argv) if isinstance(argv, (list, tuple)) else []
                if executable:                     # the program run is `executable`, whatever argv[0] says
                    argv = [executable] + argv[1:]
                program(argv or [executable], env)
                busy.approved = True               # the process this Popen creates next
            elif event in ("os.exec", "os.spawn", "os.posix_spawn"):
                a = list(args)
                if event == "os.spawn":
                    a = a[1:]
                path, argv, env = (a + [None, None, None])[:3]
                program([path] + list(argv or [])[1:], env)
            elif event == "_winapi.CreateProcess":
                # CPython passes a garbled command line to this event on Windows, so it can't be checked here:
                # allow it straight after a checked subprocess.Popen, or from multiprocessing when its program is
                # this Python; refuse anything else.
                if getattr(busy, "approved", False):
                    busy.approved = False
                else:
                    f = sys._getframe(1)           # the Python code that called _winapi.CreateProcess
                    mod = f.f_globals.get("__name__", "") if f is not None else ""
                    if not mod.startswith(("multiprocessing.", "joblib.externals.loky.", "loky.")):
                        raise PermissionError("Running other programs from a notebook is turned off on this Hub.")
                    exe = next((f.f_locals[n] for n in ("python_exe", "path", "exe", "executable")
                                if isinstance(f.f_locals.get(n), str)), None)
                    program([exe] if exe else [])
            elif event in ("os.system", "os.startfile", "os.startfile/2", "pty.spawn"):
                raise PermissionError("Running other programs from a notebook is turned off on this Hub.")
            elif event in ("socket.connect", "socket.sendto", "socket.getaddrinfo") and cfg.get("no_network"):
                addr = args[1] if len(args) > 1 else None
                host = addr[0] if isinstance(addr, tuple) and addr else addr
                if event == "socket.getaddrinfo":
                    host = args[0]
                if isinstance(host, bytes):
                    host = host.decode(errors="replace")
                if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost") and not host.startswith("/"):
                    raise PermissionError("Notebooks on this Hub have no network access (AC_HUB_KERNEL_NETWORK=0).")
        finally:
            busy.on = False

    WATCHED = frozenset({
        "open", "os.listdir", "os.scandir", "os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
        "os.utime", "shutil.rmtree", "os.chflags", "os.lchflags", "os.setxattr", "os.removexattr", "os.rename",
        "os.link", "shutil.copyfile", "shutil.copytree", "shutil.move", "os.symlink", "sqlite3.connect",
        "subprocess.Popen", "os.exec", "os.spawn", "os.posix_spawn", "_winapi.CreateProcess", "os.system",
        "os.startfile", "os.startfile/2", "pty.spawn", "socket.connect", "socket.sendto", "socket.getaddrinfo"})
    sys.addaudithook(hook)

    # ── readers that open files in native code (no audit event): check their path arguments ──────────────
    import functools

    def guarded(fn, write=False, kw=("source", "file", "path", "filepath_or_buffer", "path_or_buf", "where", "uri",
                                     "filename", "fname", "io", "f", "database")):
        if getattr(fn, "_mlpilot_guarded", False):
            return fn

        @functools.wraps(fn)
        def wrapper(*a, **k):
            target = next((k[n] for n in kw if n in k), None)
            if target is None:
                target = next((x for x in a if isinstance(x, (str, os.PathLike, list, tuple))), None)
            if isinstance(target, (str, os.PathLike, list, tuple)):
                check_glob(target, write)
            return fn(*a, **k)
        wrapper._mlpilot_guarded = True
        return wrapper

    def wrap_module(mod, names, write=False):
        for n in names:
            f = getattr(mod, n, None)
            if callable(f):
                try:
                    setattr(mod, n, guarded(f, write))
                except (AttributeError, TypeError):
                    pass

    def wrap_methods(cls, names, write=True, first_arg=True):
        for n in names:
            f = getattr(cls, n, None)
            if callable(f):
                g = guarded(f, write)
                if first_arg:
                    def method(self, *a, _g=f, _w=write, **k):
                        tgt = next((k[x] for x in ("file", "path", "where", "target") if x in k), a[0] if a else None)
                        if isinstance(tgt, (str, os.PathLike)):
                            check_glob(tgt, _w)
                        return _g(self, *a, **k)
                    g = functools.wraps(f)(method)
                try:
                    setattr(cls, n, g)
                except (AttributeError, TypeError):
                    pass

    def after_polars(pl):
        wrap_module(pl, [n for n in dir(pl) if n.startswith(("read_", "scan_"))])
        for cls in (getattr(pl, "DataFrame", None), getattr(pl, "LazyFrame", None)):
            if cls is not None:
                wrap_methods(cls, [n for n in dir(cls) if n.startswith(("write_", "sink_"))])

    def after_pandas(pd):
        wrap_module(pd, [n for n in dir(pd) if n.startswith("read_")])
        if hasattr(pd, "DataFrame"):
            wrap_methods(pd.DataFrame, [n for n in dir(pd.DataFrame) if n.startswith("to_") and n not in
                                        ("to_dict", "to_numpy", "to_records", "to_string", "to_period",
                                         "to_timestamp", "to_xarray", "to_markdown", "to_html", "to_latex")])

    def after_pyarrow_part(mod):
        wrap_module(mod, ["read_table", "read_csv", "read_json", "read_feather", "read_metadata", "read_schema",
                          "dataset", "ParquetFile", "ParquetDataset", "open_csv", "ORCFile", "memory_map",
                          "OSFile", "input_stream", "open_input_file", "open_input_stream", "read_pandas"])
        wrap_module(mod, ["write_table", "write_csv", "write_feather", "write_dataset", "write_to_dataset",
                          "output_stream", "open_output_stream", "ParquetWriter", "create_memory_map"], write=True)

    def after_pyarrow_fs(fs):
        if hasattr(fs, "LocalFileSystem"):
            for n in ("open_input_file", "open_input_stream", "get_file_info", "copy_file"):
                wrap_methods(fs.LocalFileSystem, [n], write=False)
            for n in ("open_output_stream", "open_append_stream", "delete_file", "delete_dir", "create_dir", "move"):
                wrap_methods(fs.LocalFileSystem, [n], write=True)

    def after_duckdb(duckdb):
        """DuckDB reads files from SQL; keep its file access to the notebook's folder."""
        raw_connect = duckdb.connect
        dirs = [os.path.realpath(p).replace("\\", "/") for p in cfg.get("rw", []) if p]

        def lock(con):
            try:
                con.execute("SET allowed_directories = " + "[" + ", ".join("'" + d.replace("'", "''") + "/'"
                                                                            for d in dirs) + "]")
                con.execute("SET enable_external_access = false")
                con.execute("SET lock_configuration = true")
            except Exception:  # noqa: BLE001 - an old DuckDB without allowed_directories: no file access at all
                con.execute("SET enable_external_access = false")
                con.execute("SET lock_configuration = true")
            return con

        @functools.wraps(raw_connect)
        def connect(database=":memory:", *a, **k):
            if isinstance(database, (str, os.PathLike)) and os.fspath(database) not in (":memory:", ""):
                check(database, write=True)
            return lock(raw_connect(database, *a, **k))
        duckdb.connect = connect
        try:
            default = lock(raw_connect(":memory:"))
            for n in ("sql", "query", "execute", "read_csv", "read_parquet", "read_json", "from_csv_auto",
                      "from_parquet", "table", "values", "from_query", "query_df", "from_df", "df", "arrow"):
                m = getattr(default, n, None)
                if m is not None and hasattr(duckdb, n):
                    setattr(duckdb, n, m)
            if hasattr(duckdb, "default_connection"):
                duckdb.default_connection = lambda: default
        except Exception:  # noqa: BLE001
            pass

    def after_jedi(jedi):
        """Completion caches in the notebook's folder (not the shared user cache, which is outside it)."""
        if cfg.get("cache"):
            jedi.settings.cache_directory = os.path.join(cfg["cache"], "jedi")

    def after_parso_cache(cache):
        if cfg.get("cache"):
            cache._default_cache_path = os.path.join(cfg["cache"], "parso")

    def after_psutil(psutil):
        own = os.getpid()
        raw = psutil.Process.environ

        def environ(self):
            if self.pid != own:
                try:
                    if own not in [p.pid for p in self.parents()] and self.pid not in [c.pid for c in psutil.Process(own).children(recursive=True)]:
                        raise PermissionError("Reading another process's environment is turned off on this Hub.")
                except psutil.Error:
                    raise PermissionError("Reading another process's environment is turned off on this Hub.") from None
            return raw(self)
        psutil.Process.environ = environ

    after = {"polars": after_polars, "pandas": after_pandas, "pyarrow.parquet": after_pyarrow_part,
             "pyarrow.csv": after_pyarrow_part, "pyarrow.feather": after_pyarrow_part, "pyarrow.json": after_pyarrow_part,
             "pyarrow.dataset": after_pyarrow_part, "pyarrow.orc": after_pyarrow_part, "pyarrow": after_pyarrow_part,
             "pyarrow.fs": after_pyarrow_fs, "duckdb": after_duckdb, "psutil": after_psutil,
             "jedi.settings": after_jedi, "jedi": after_jedi, "parso.cache": after_parso_cache}

    import importlib.abc

    class _After(importlib.abc.MetaPathFinder):
        """Run the wrappers above right after one of those modules is imported."""

        def find_spec(self, name, path=None, target=None):
            if name not in after:
                return None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                spec = getattr(finder, "find_spec", lambda *a: None)(name, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    fn, run = after[name], spec.loader.exec_module

                    def exec_module(module, _run=run, _fn=fn):
                        _run(module)
                        try:
                            _fn(module)
                        except Exception:  # noqa: BLE001 - a library version we don't know: leave it as it is
                            pass
                    try:
                        spec.loader.exec_module = exec_module     # this module's own loader object
                    except (AttributeError, TypeError):
                        pass
                    return spec
            return None

    sys.meta_path.insert(0, _After())
    for name, fn in after.items():           # already imported (e.g. by the startup code)
        if name in sys.modules:
            try:
                fn(sys.modules[name])
            except Exception:  # noqa: BLE001
                pass


_cfg = os.environ.get("MLPILOT_KERNEL_GUARD")
if _cfg:
    _install(json.loads(_cfg))
del _cfg
