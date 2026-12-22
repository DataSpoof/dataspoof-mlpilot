"""Automatic algorithm substitution, never silent.

When the algorithm you asked for does not fit the budget (say a random forest on 100 GB with 4 GB of RAM):

1. its memory need is estimated from its memory model (before anything is trained);
2. lower-memory alternatives are listed: the same algorithm on a sample that fits, external-memory
   gradient boosting, incremental learners;
3. the requested algorithm and every alternative are trained on the *same* representative sample and scored on
   the same holdout;
4. the accuracy / memory / runtime trade-off is written out;
5. the engine stops with :class:`SubstitutionRequired` until you approve one
   (``engine.fit(..., approve_substitution="xgboost_external")`` or ``proposal.approve(...)``).

The approval (who, when, which alternative) is recorded in the result.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import getpass

from ..bigdata.memory import format_size

__all__ = ["DEFAULT_ALTERNATIVES", "Substitution", "SubstitutionRequired", "propose_substitution"]

DEFAULT_ALTERNATIVES = {"classification": ["xgboost_external", "hist_gbm", "sgd_logistic", "mlp", "naive_bayes"],
                        "regression": ["xgboost_external", "hist_gbm", "sgd_linear", "mlp"],
                        "clustering": ["kmeans"], "decomposition": ["pca"], "anomaly": ["anomaly"]}


class SubstitutionRequired(RuntimeError):
    """The requested algorithm does not fit; ``.proposal`` holds the alternatives and their trade-offs."""

    def __init__(self, proposal: Substitution):
        self.proposal = proposal
        super().__init__(proposal.summary())


def _secs(s):
    from .planner import _fmt_secs
    return _fmt_secs(s)


@dataclasses.dataclass
class Substitution:
    requested: str
    requested_label: str
    reason: str
    requested_memory: int
    working_budget: int
    metric: str
    higher_is_better: bool
    requested_quality: float | None
    sample_rows: int | None
    alternatives: list
    smallest_memory: int | None = None      # peak RAM of the smallest plan, for when nothing fits
    memory_limit: int | None = None         # max_memory
    approved: str | None = None
    approved_by: str | None = None
    approved_at: str | None = None

    def approve(self, choice: str, *, by: str | None = None) -> Substitution:
        """Approve one alternative by algorithm or plan name (``"recommended"``: the first one listed)."""
        names = {a["algorithm"]: a["plan"] for a in self.alternatives} | {a["plan"]: a["plan"] for a in self.alternatives}
        if choice == "recommended" and self.alternatives:
            choice = self.alternatives[0]["plan"]
        if choice not in names:
            raise ValueError(f"{choice!r} is not one of the proposed alternatives: {sorted(names)}")
        self.approved = names[choice]
        try:
            user = getpass.getuser()
        except Exception:  # noqa: BLE001
            user = "unknown"
        self.approved_by = by or user
        self.approved_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        return self

    def summary(self) -> str:
        lines = [f"Algorithm substitution needs your approval: {self.requested_label} ({self.requested}) does not fit.",
                 f"  why: {self.reason}"]
        rq = "not measured" if self.requested_quality is None else f"{self.requested_quality:.4f}"
        basis = f" on the same {self.sample_rows:,}-row pilot sample" if self.sample_rows else ""
        lines.append(f"  {self.requested} would score {self.metric} {rq}{basis} (if it had the memory)")
        if self.alternatives:
            lines.append("  alternatives (trained on the same sample, scored on the same holdout):")
            for i, a in enumerate(self.alternatives, 1):
                lines.append(f"   {i}. {a['plan']}: {a['tradeoff']}")
        else:
            need = f" (the smallest plan needs ~{format_size(self.smallest_memory)} peak RAM" if self.smallest_memory else ""
            lim = f", max_memory is {format_size(self.memory_limit)})" if need and self.memory_limit else (")" if need else "")
            lines.append(f"  no alternative fits either{need}{lim}: raise max_memory or free memory on this machine, "
                         "then run it again")
            if not self.approved:
                return "\n".join(lines)
        if self.approved:
            lines.append(f"  approved: {self.approved} by {self.approved_by} at {self.approved_at}")
        else:
            first = self.alternatives[0]["algorithm"] if self.alternatives else "<alternative>"
            lines.append(f"  approve with engine.fit(..., approve_substitution={first!r}) - nothing is substituted silently")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def propose_substitution(planset, requested: str) -> Substitution | None:
    """A proposal when no plan of ``requested`` (on all rows) fits; ``None`` when it does."""
    from .algorithms import get_algorithm
    spec = get_algorithm(requested)
    own = [p for p in planset.plans if p.algorithm == requested and not p.train_rows]
    if any(p.fits for p in own):
        return None
    req = own[0] if own else None
    hib = planset.higher_is_better
    rq = req.est_quality if req is not None else None
    pts = planset.pilots.get(requested, {}).get("points") or []
    sample_rows = pts[-1]["rows"] if pts else None
    if rq is None and pts:
        rq = pts[-1]["metric"]
    alts = [p for p in planset.plans if p.fits and (p.algorithm != requested or p.train_rows)]
    alts.sort(key=lambda p: ((-(p.est_quality or -1e18) if hib else (p.est_quality if p.est_quality is not None else 1e18)),
                             p.est_runtime_s or 0))
    out = []
    for p in alts:
        q = p.est_quality
        if q is not None and rq is not None:
            d = q - rq
            better = (d > 0) == hib
            qtxt = (f"{planset.metric} {q:.4f} vs {rq:.4f} ({d:+.4f}, {'better' if better or abs(d) < 1e-4 else 'worse'})")
        else:
            qtxt = f"{planset.metric} {'n/a' if q is None else f'{q:.4f}'}"
        out.append({"plan": p.name, "algorithm": p.algorithm, "label": p.label, "execution": p.execution,
                    "est_quality": q, "est_peak_memory": p.est_peak_memory, "est_runtime_s": p.est_runtime_s,
                    "est_temp_disk": p.est_temp_disk, "est_cost": p.est_cost,
                    "tradeoff": (f"{p.label}, {p.execution}; {qtxt}; peak RAM ~{format_size(p.est_peak_memory)} "
                                 f"(requested needs ~{format_size(req.est_peak_memory) if req else '?'}); "
                                 f"runtime {_secs(p.est_runtime_s)}"
                                 + (f"; temporary SSD {format_size(p.est_temp_disk)}" if p.est_temp_disk else ""))})
    reason = "; ".join(req.reasons) if req is not None else f"{spec.label} is not available in this execution mode"
    return Substitution(requested=requested, requested_label=spec.label, reason=reason,
                        requested_memory=(req.est_peak_memory if req else 0), working_budget=planset.budget.working_bytes,
                        metric=planset.metric, higher_is_better=hib, requested_quality=rq, sample_rows=sample_rows,
                        alternatives=out,
                        smallest_memory=min((p.est_peak_memory for p in planset.plans if p.est_peak_memory), default=None),
                        memory_limit=getattr(planset.budget, "memory_bytes", None))
