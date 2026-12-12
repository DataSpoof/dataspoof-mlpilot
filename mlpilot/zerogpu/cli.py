"""``mlpilot zerogpu ...``: the Adaptive Compute Engine from the command line.

    mlpilot zerogpu resources                                  # RAM, cores, SSD, GPU of this machine
    mlpilot zerogpu profile  DATA [--target y] [--level full]  # one-pass profile with sketches
    mlpilot zerogpu plan     DATA --target y --max-memory 4GB  # the 8 answers + every plan compared
    mlpilot zerogpu fit      DATA --target y --max-memory 4GB --out model/ [--approve ALGO] [--resume]
    mlpilot zerogpu predict  MODEL DATA --out scores.parquet
    mlpilot zerogpu dedupe   DATA --out unique.parquet
    mlpilot zerogpu sql      "SELECT ... FROM data" DATA [--out result.parquet]
    mlpilot zerogpu challenge generate|run ...                 # the MLPilot 100GB Challenge

Exit codes: 0 done, 1 failed, 2 a substitution needs approval (``fit`` without ``--approve``), 3 no plan fits.
"""

from __future__ import annotations

import argparse
import json


def add_parser(sub) -> None:
    z = sub.add_parser("zerogpu", help="RAM-independent ML on data larger than memory (Adaptive Compute Engine)")
    zs = z.add_subparsers(dest="zerogpu_cmd", required=True)

    def budget(p):
        p.add_argument("--max-memory", help="process memory limit, e.g. 4GB (default: 70%% of free RAM)")
        p.add_argument("--max-disk", help="temporary SSD limit, e.g. 100GB")
        p.add_argument("--workers", default="auto")
        p.add_argument("--execution", default="adaptive",
                       help="adaptive | zerogpu | hybrid | distributed | in_memory | streaming | out_of_core")
        p.add_argument("--accelerator", default="cpu", help="cpu | gpu | auto")
        p.add_argument("--spill-dir")
        p.add_argument("--objective", default="balanced", help="balanced | accuracy | cost | speed")
        p.add_argument("--json", action="store_true", help="print JSON instead of text")

    def data(p, target=True):
        p.add_argument("data", help="file, folder, glob or bucket prefix (Parquet, CSV, NDJSON, Arrow)")
        if target:
            p.add_argument("--target", help="label column (omit for anomaly detection / clustering)")
            p.add_argument("--algorithm", default="auto")
            p.add_argument("--task", default="auto")
            p.add_argument("--filter", help='JSON predicate pushed to the reader, e.g. \'{"country": "IN"}\'')

    r = zs.add_parser("resources", help="measure this machine")
    budget(r)
    pr = zs.add_parser("profile", help="profile the data in one bounded-memory pass")
    budget(pr)
    data(pr)
    pr.add_argument("--level", default="sample", help="metadata | sample | full")
    pl_ = zs.add_parser("plan", help="answer the 8 questions and compare every execution plan")
    budget(pl_)
    data(pl_)
    pl_.add_argument("--no-pilot", action="store_true", help="skip the pilot fits (faster, no quality estimate)")
    f = zs.add_parser("fit", help="plan and train within the budget")
    budget(f)
    data(f)
    f.add_argument("--out", required=True, help="model directory")
    f.add_argument("--plan", help="plan name from `plan` (default: the recommended one)")
    f.add_argument("--approve", metavar="ALGORITHM", help="approve this substitute when the requested algorithm does not fit")
    f.add_argument("--epochs", type=int)
    f.add_argument("--dedupe", action="store_true", help="skip duplicate rows while training")
    f.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    f.add_argument("--report", help="write the run report (JSON) here")
    p = zs.add_parser("predict", help="score data with a saved ZeroGPU model, streaming to Parquet")
    budget(p)
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p.add_argument("--keep", default="", help="comma-separated columns to copy to the output (e.g. an id)")
    d = zs.add_parser("dedupe", help="drop duplicate rows (exact with DuckDB spill, or Bloom filter)")
    budget(d)
    data(d, target=False)
    d.add_argument("--out", required=True)
    d.add_argument("--method", default="auto", help="auto | exact | bloom")
    d.add_argument("--subset", default="", help="comma-separated key columns (default: every column)")
    s = zs.add_parser("sql", help="run SQL with DuckDB under the memory budget (the data is the table `data`)")
    budget(s)
    s.add_argument("query")
    s.add_argument("data")
    s.add_argument("--out")
    c = zs.add_parser("challenge", help="the MLPilot 100GB Challenge (generate | run)")
    c.add_argument("rest", nargs=argparse.REMAINDER)


def _engine(a):
    from .engine import Engine
    return Engine(a.execution, max_memory=a.max_memory, max_disk=a.max_disk, accelerator=a.accelerator,
                  workers=a.workers if a.workers == "auto" else int(a.workers), spill_dir=a.spill_dir, objective=a.objective)


def _out(a, text: str, obj) -> None:
    print(json.dumps(obj, indent=2, default=str) if a.json else text)


def run(a) -> int:
    from ..bigdata.memory import MemoryBudgetExceeded
    from .substitution import SubstitutionRequired
    cmd = a.zerogpu_cmd
    if cmd == "challenge":
        from .challenge import main as challenge_main
        challenge_main(a.rest)
        return 0
    eng = _engine(a)
    flt = json.loads(a.filter) if getattr(a, "filter", None) else None
    try:
        if cmd == "resources":
            res = eng.resources()
            _out(a, res.summary() + "\n\n" + "\n".join(f"{k}: {v}" for k, v in eng.budget().to_dict().items()),
                 {"resources": res.to_dict(), "budget": eng.budget().to_dict()})
        elif cmd == "profile":
            prof = eng.profile(a.data, a.target, level=a.level, filter=flt)
            _out(a, prof.summary(), prof.to_dict())
        elif cmd == "plan":
            ps = eng.plan(a.data, a.target, algorithm=a.algorithm, task=a.task, filter=flt, pilot=not a.no_pilot)
            _out(a, ps.summary(), ps.to_dict())
            return 0 if ps.recommended else 3
        elif cmd == "fit":
            kw = dict(algorithm=a.algorithm, task=a.task, filter=flt, epochs=a.epochs, dedupe=a.dedupe, resume=a.resume,
                      approve_substitution=a.approve)
            if a.plan:
                ps = eng.plan(a.data, a.target, algorithm=a.algorithm, task=a.task, filter=flt, dedupe=a.dedupe)
                ps.get(a.plan)
                ps.recommended = a.plan
                kw = dict(plan=ps, filter=flt, epochs=a.epochs, dedupe=a.dedupe, resume=a.resume, approve_substitution=a.approve)
            r = eng.fit(a.data, a.target, **kw)
            r.model.save(a.out)
            if a.report:
                from pathlib import Path
                Path(a.report).write_text(json.dumps(r.to_dict(), indent=2, default=str), encoding="utf-8")
            _out(a, r.summary() + f"\n\nmodel saved to {a.out}", r.to_dict())
        elif cmd == "predict":
            from .engine import ZeroGPUModel
            out = eng.predict(ZeroGPUModel.load(a.model), a.data, output=a.out, keep=[c for c in a.keep.split(",") if c] or None)
            _out(a, f"scores written to {out}", {"output": out})
        elif cmd == "dedupe":
            rep = eng.dedupe(a.data, a.out, subset=[c for c in a.subset.split(",") if c] or None, method=a.method)
            _out(a, rep.summary(), rep.__dict__)
        elif cmd == "sql":
            res = eng.sql(a.query, a.data, output=a.out)
            _out(a, str(res) if a.out is None else f"result written to {res}",
                 res.to_dicts() if a.out is None else {"output": res})
    except SubstitutionRequired as e:
        print(str(e))
        print("\nre-run with --approve ALGORITHM to accept one of the alternatives")
        return 2
    except MemoryBudgetExceeded as e:
        print(f"memory budget: {e}")
        return 3
    return 0
