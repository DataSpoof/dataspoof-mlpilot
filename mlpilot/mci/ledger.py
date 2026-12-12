"""The compute ledger: every allocation decision, what was predicted and what actually happened.

The allocator (:func:`mlpilot.mci.allocate`) writes one record per computation it runs. The
:class:`OutcomeModel` reads them back to correct the next predictions:

* **bias**: how far the built-in prior for this kind of action (stage and model family) was off on
  similar data, as a shrunk, similarity-weighted average of past residuals;
* **runtime**: the same for the log of the time taken, which learns this machine's speed;
* **failure risk**: a Beta prior updated by past failures of the same kind of action;
* **calibration**: how often outcomes landed inside the predicted ranges. Ranges are widened (or
  narrowed) until about 80% of past outcomes fall inside the 80% range.

Similarity is a kernel on the data's size and width, the task and the metric, so a record from a
10,000-row binary problem counts fully for another one and much less for a 2-million-row regression.

A ledger is a JSON-lines file you can read, diff and version (``path=``, or ``AC_COMPUTE_LEDGER``);
without a path it lives in memory for one session.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

_Z80 = 1.2816                      # |z| below which 80% of a standard normal lies
_LOG_CAP = 2.5                     # the most one record can move a log-time correction (x12)


@dataclass
class Prediction:
    """What an action is expected to do. ``score`` is on the allocator's normalised scale (higher is
    better), ``seconds`` is the median time and ``seconds_logsd`` the spread of its log."""
    score: float
    score_sd: float
    seconds: float
    seconds_logsd: float
    p_fail: float = 0.03
    notes: list = field(default_factory=list)

    @property
    def mean_seconds(self) -> float:
        return self.seconds * math.exp(0.5 * self.seconds_logsd ** 2)

    def seconds_quantile(self, z: float) -> float:
        return self.seconds * math.exp(z * self.seconds_logsd)

    def to_dict(self) -> dict:
        return {"score": round(self.score, 6), "score_sd": round(self.score_sd, 6), "seconds": round(self.seconds, 4),
                "seconds_logsd": round(self.seconds_logsd, 4), "p_fail": round(self.p_fail, 4)}


class ComputeLedger:
    """Append-only record of compute decisions (JSON lines). ``path=None`` keeps it in memory, unless
    ``AC_COMPUTE_LEDGER`` names a file."""

    def __init__(self, path: str | os.PathLike | None = None):
        p = path if path is not None else os.environ.get("AC_COMPUTE_LEDGER")
        self.path = Path(p).expanduser() if p else None
        self._mem: list[dict] = []
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                      # a torn last line from a crash: skip it, keep the rest
                if isinstance(rec, dict):
                    self._mem.append(rec)

    @classmethod
    def from_records(cls, records) -> "ComputeLedger":
        """An in-memory ledger holding ``records`` (decisions kept somewhere else, a database say)."""
        led = cls.__new__(cls)                     # never reads or writes a file, whatever AC_COMPUTE_LEDGER says
        led.path, led._lock = None, threading.Lock()
        led._mem = [r for r in records if isinstance(r, dict)]
        return led

    def append(self, record: dict) -> None:
        rec = json.loads(json.dumps(record, default=_plain))       # plain JSON only
        with self._lock:
            self._mem.append(rec)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def records(self) -> list[dict]:
        with self._lock:
            return list(self._mem)

    def __len__(self) -> int:
        return len(self._mem)

    def outcomes(self) -> list[dict]:
        """Records of computations that ran (they have an ``actual``)."""
        return [r for r in self.records() if isinstance(r.get("actual"), dict)]

    def calibration(self) -> dict:
        """How good the predictions have been: the share of outcomes inside the predicted 80% ranges
        (score and time), the typical runtime error, and the failure rate."""
        rows = self.outcomes()
        ok = [r for r in rows if not r["actual"].get("failed")]
        zs = [r["z"]["score"] for r in ok if isinstance((r.get("z") or {}).get("score"), (int, float))]
        zt = [r["z"]["seconds"] for r in ok if isinstance((r.get("z") or {}).get("seconds"), (int, float))]
        ratio = [r["actual"]["seconds"] / r["predicted"]["seconds"] for r in ok
                 if r["predicted"].get("seconds") and r["actual"].get("seconds") is not None]
        med = sorted(ratio)[len(ratio) // 2] if ratio else None
        return {"decisions": len(rows), "failures": len(rows) - len(ok),
                "score_within_80": round(sum(abs(z) <= _Z80 for z in zs) / len(zs), 3) if zs else None,
                "seconds_within_80": round(sum(abs(z) <= _Z80 for z in zt) / len(zt), 3) if zt else None,
                "median_time_ratio": round(med, 3) if med is not None else None}


def _plain(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def similarity(a: dict, b: dict) -> float:
    """Kernel weight between two data contexts (1 = same kind of problem)."""
    def logratio(k, scale):
        x, y = a.get(k), b.get(k)
        if not x or not y:
            return 0.0
        return (math.log(max(x, 1)) - math.log(max(y, 1))) / scale
    w = math.exp(-0.5 * (logratio("rows", 1.5) ** 2 + logratio("cols", 1.0) ** 2))
    if a.get("task") != b.get("task"):
        w *= 0.3
    if a.get("metric") != b.get("metric"):
        w *= 0.5
    if a.get("machine") and b.get("machine") and a["machine"] != b["machine"]:
        w *= 0.6                                   # runtimes on another machine say less about this one
    return w


class OutcomeModel:
    """Corrects an action's prior :class:`Prediction` with what the ledger has seen."""

    def __init__(self, ledger: ComputeLedger, *, shrink: float = 3.0, min_calibration: int = 8):
        self.ledger = ledger
        self.shrink = shrink
        self.min_calibration = min_calibration

    def _similar(self, key: dict, ctx: dict) -> list[tuple[float, dict]]:
        out = []
        for r in self.ledger.outcomes():
            a = r.get("action") or {}
            if any(a.get(k) != v for k, v in key.items()):
                continue
            w = similarity(ctx, r.get("context") or {})
            if w > 1e-3:
                out.append((w, r))
        return out

    def _factor(self, field_: str) -> float:
        """Calibration factor for a predicted spread: q80(|z|) / 1.2816 over past outcomes, shrunk to 1
        while there are few of them."""
        zs = [abs(r["z"][field_]) for r in self.ledger.outcomes()
              if not r["actual"].get("failed") and isinstance((r.get("z") or {}).get(field_), (int, float))]
        if not zs:
            return 1.0
        zs.sort()
        q = zs[min(len(zs) - 1, int(0.8 * len(zs)))]
        raw = min(4.0, max(0.5, q / _Z80))
        n = len(zs)
        return 1.0 + (raw - 1.0) * n / (n + self.min_calibration)

    def adjust(self, key: dict, ctx: dict, prior: Prediction) -> tuple[Prediction, dict]:
        """``(corrected prediction, what was learned)``. ``key`` selects comparable past actions
        (stage, family and how much the prior had to go on); residuals are measured against the priors
        those actions had, so corrections don't compound."""
        sim = self._similar(key, ctx)
        info = {"similar": round(sum(w for w, _ in sim), 2)}
        score, sd = prior.score, prior.score_sd
        secs, logsd = prior.seconds, prior.seconds_logsd
        p_fail = prior.p_fail
        if sim:
            ok = [(w, r) for w, r in sim if not r["actual"].get("failed")]
            sres = [(w, r["actual"]["score"] - r["prior"]["score"]) for w, r in ok
                    if isinstance(r["actual"].get("score"), (int, float)) and isinstance((r.get("prior") or {}).get("score"), (int, float))]
            if sres:
                n = sum(w for w, _ in sres)
                bias = sum(w * x for w, x in sres) / (n + self.shrink)
                spread = math.sqrt(sum(w * (x - bias) ** 2 for w, x in sres) / n)
                score += bias
                # what's left to learn: mix the prior's spread with the residuals' own spread
                sd = math.sqrt((self.shrink * prior.score_sd ** 2 + n * spread ** 2) / (self.shrink + n))
                info["score_bias"] = round(bias, 5)
            # a single stall (another job hogging the CPU) can be 100x off; cap each record's pull at ~12x
            tres = [(w, max(-_LOG_CAP, min(_LOG_CAP, math.log(max(r["actual"]["seconds"], 1e-4) / max(r["prior"]["seconds"], 1e-4)))))
                    for w, r in ok if r["actual"].get("seconds") is not None and (r.get("prior") or {}).get("seconds")]
            if tres:
                n = sum(w for w, _ in tres)
                lbias = sum(w * x for w, x in tres) / (n + self.shrink)
                lspread = math.sqrt(sum(w * (x - lbias) ** 2 for w, x in tres) / n)
                secs *= math.exp(lbias)
                logsd = math.sqrt((self.shrink * prior.seconds_logsd ** 2 + n * lspread ** 2) / (self.shrink + n))
                info["time_factor"] = round(math.exp(lbias), 3)
            nf = sum(w for w, r in sim if r["actual"].get("failed"))
            nt = sum(w for w, _ in sim)
            p_fail = (prior.p_fail * 10 + nf) / (10 + nt)          # Beta prior worth 10 observations
        fs, ft = self._factor("score"), self._factor("seconds")
        info["calibration"] = {"score": round(fs, 3), "seconds": round(ft, 3)}
        info["raw_sd"] = {"score": max(sd, 1e-5), "seconds": max(logsd, 0.05)}   # z-scores are measured against these
        return Prediction(score, max(sd * fs, 1e-5), secs, max(logsd * ft, 0.05), min(max(p_fail, 0.0), 0.95), list(prior.notes)), info


__all__ = ["ComputeLedger", "OutcomeModel", "Prediction", "similarity"]
