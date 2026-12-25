"""Loading pickled models without letting them run arbitrary code.

A pickle is a small program: unpickling calls whatever functions it names, so a booby-trapped
``model.joblib`` can run ``os.system`` the moment it is loaded. ``safe_load`` unpickles with an
allowlist: only classes and functions from the libraries a fitted model is made of (NumPy, SciPy,
scikit-learn, LightGBM, XGBoost, CatBoost, pandas, Polars, MLPilot's own model classes) can be
rebuilt, and even within those, anything that reads or writes files, evaluates text, imports modules or
starts programs is refused. A refused name raises ``UnsafePickleError`` before it is called.

* ``AC_PICKLE_ALLOW``: extra module prefixes to allow (comma-separated), for your own estimator classes.
* ``load_model(path, trusted=True)`` or ``AC_TRUST_PICKLES=1`` skips the check, for models you built.

This blocks the known ways to run code from a pickle, but an allowlist can't prove a library has no
function that misbehaves when called with chosen arguments. For models from people you don't trust,
also require a signature (``AC_MODEL_PUBLIC_KEY``, see ``mlpilot.security``).
"""

from __future__ import annotations

import os
import pickle

ALLOWED_PREFIXES = ("numpy", "scipy", "sklearn", "lightgbm", "xgboost", "catboost", "joblib.numpy_pickle",
                    "pandas", "polars", "mlpilot", "threadpoolctl")

# modules inside those that touch files, the network, processes or other code
DENIED_PREFIXES = ("numpy.distutils", "numpy.f2py", "numpy.testing", "numpy.ctypeslib", "numpy.lib.npyio",
                   "numpy.lib._npyio_impl", "numpy.lib.format", "numpy.lib._datasource", "numpy.lib.utils",
                   "scipy.io", "scipy.datasets", "scipy.misc", "scipy._lib._testutils",
                   "sklearn.datasets", "sklearn.utils._testing", "sklearn.utils._show_versions", "sklearn.externals",
                   "pandas.io", "pandas.util", "pandas._testing", "pandas.testing", "pandas.plotting",
                   "polars.io", "polars.config", "polars.sql", "polars.plugins", "polars.functions.eager",
                   "mlpilot.hub", "mlpilot.deploy", "mlpilot.connectors", "mlpilot.secretstore", "mlpilot.integrations",
                   "mlpilot.packages", "mlpilot.cli", "mlpilot.security", "mlpilot.safe_pickle", "mlpilot.notebook",
                   "mlpilot.bigdata", "mlpilot.lake", "mlpilot.registry", "mlpilot.llm", "mlpilot.autobi.nl")

DENIED_NAMES = {"eval", "exec", "compile", "open", "system", "popen", "getattr", "setattr", "delattr", "__import__",
                "import_module", "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt",
                "genfromtxt", "fromfile", "tofile", "fromregex", "memmap", "safe_eval", "query", "run", "call",
                "check_call", "check_output", "spawn", "remove", "unlink", "rmtree", "rename", "chmod", "walk",
                "listdir", "scandir", "urlopen", "Request", "connect", "dump", "dumps", "execfile", "breakpoint",
                "globals", "locals", "vars", "input", "help", "exit", "quit", "lookup", "source", "deprecate",
                "sql", "SQLContext", "execute", "shell", "startfile", "spawnv", "kill"}
DENIED_NAME_PREFIXES = ("read_", "scan_", "write_", "sink_", "to_", "from_file", "load_", "save_", "_load", "fetch_")

SAFE_BUILTINS = {"set", "frozenset", "slice", "range", "complex", "bytearray", "bytes", "dict", "list", "tuple",
                 "int", "float", "str", "bool", "object", "NotImplemented", "Ellipsis"}
SAFE_GLOBALS = {("copyreg", "_reconstructor"), ("copyreg", "__newobj__"), ("copyreg", "__newobj_ex__"),
                ("_codecs", "encode"), ("collections", "OrderedDict"), ("collections", "defaultdict"),
                ("collections", "deque"), ("collections", "Counter"), ("datetime", "datetime"), ("datetime", "date"),
                ("datetime", "time"), ("datetime", "timedelta"), ("datetime", "timezone"), ("decimal", "Decimal"),
                ("fractions", "Fraction"), ("uuid", "UUID"), ("functools", "partial"), ("re", "_compile"),
                ("operator", "itemgetter"), ("zoneinfo", "ZoneInfo"), ("pathlib", "PurePosixPath"),
                ("pathlib", "PureWindowsPath"), ("enum", "Enum"), ("_operator", "itemgetter")}


class UnsafePickleError(pickle.UnpicklingError):
    def __init__(self, module: str, name: str):
        self.module, self.name = module, name
        super().__init__(
            f"Refused to load '{module}.{name}' from a pickle: it isn't on the allowlist of classes a model is made "
            f"of, so loading it could run code. If you trust this model, load it with trusted=True, or allow the "
            f"module with AC_PICKLE_ALLOW={module.split('.')[0]}")


def _extra_prefixes() -> tuple:
    return tuple(p.strip() for p in os.environ.get("AC_PICKLE_ALLOW", "").split(",") if p.strip())


def is_allowed(module: str, name: str, extra: tuple = ()) -> bool:
    if (module, name) in SAFE_GLOBALS:
        return True
    if module == "builtins":
        return name in SAFE_BUILTINS
    base = name.split(".")[-1]
    if base in DENIED_NAMES or base.startswith(DENIED_NAME_PREFIXES):
        return False
    if any(module == p or module.startswith(p + ".") for p in DENIED_PREFIXES):
        return False
    return any(module == p or module.startswith(p + ".") for p in (*ALLOWED_PREFIXES, *extra))


def trusted_by_default() -> bool:
    return os.environ.get("AC_TRUST_PICKLES", "").strip().lower() in ("1", "true", "yes")


def safe_load(path, *, allow: tuple = ()):
    """``joblib.load`` with the allowlist (compressed and memory-mapped joblib files work as usual)."""
    from joblib import numpy_pickle as npk
    extra = (*_extra_prefixes(), *allow)

    class _Restricted(npk.NumpyUnpickler):
        def find_class(self, module, name):
            if not is_allowed(module, name, extra):
                raise UnsafePickleError(module, name)
            return super().find_class(module, name)

    path = os.fspath(path)
    with open(path, "rb") as f:
        with npk._validate_fileobject_and_memmap(f, path, None) as (fobj, mmap_mode):
            if isinstance(fobj, str):
                raise UnsafePickleError("joblib", "load_compatibility")   # pre-0.10 joblib format: not supported safely
            try:
                unpickler = _Restricted(path, fobj, True, mmap_mode=mmap_mode)
            except TypeError:                                              # older joblib: no ensure_native_byte_order
                unpickler = _Restricted(path, fobj, mmap_mode=mmap_mode)
            return unpickler.load()
