"""``AutoPipeline``: point it at data of any size; it plans the execution and runs the right analysis.

>>> ds = mlpilot.bigdata.load("s3://company-data/")
>>> pipe = mlpilot.bigdata.AutoPipeline(execution="auto", memory_limit="8GB", workers="auto")
>>> report = pipe.analyze(ds)          # plan + streaming profile / media scan, never the whole data in RAM
>>> print(report.summary())

Tabular data: a one-pass streaming profile (counts, nulls, ranges, mean / std, approximate distinct,
top values), schema evolution, a quality score on a uniform sample (MLPilot's ``check_quality``) and
duplicate keys. Media (images / audio / video / documents): a distributed per-file scan through
``process_media`` (written to ``work_dir``), summarized, then the modality's dataset report on a sample.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import polars as pl

from .memory import MemoryBudget, format_size


@dataclasses.dataclass
class BigDataReport:
    dataset: Any
    plan: Any
    profile: pl.DataFrame | None
    schema_changes: pl.DataFrame | None
    quality: Any
    media_summary: dict | None
    modality_report: Any
    notes: list

    def summary(self) -> str:
        lines = [self.dataset.summary(), self.plan.summary()]
        if self.schema_changes is not None and self.schema_changes.height:
            lines.append(f"schema changed in {self.schema_changes.height} file(s) (see .schema_changes)")
        if self.profile is not None:
            nulls = self.profile.filter(pl.col("null_pct") > 0).select("column", "null_pct").head(8).to_dicts()
            lines.append("columns with nulls: " + (", ".join(f"{r['column']} {r['null_pct']}%" for r in nulls) or "none"))
        if self.quality is not None:
            lines.append(self.quality.summary().split("\n")[0] + " (on a uniform sample)")
        if self.media_summary:
            lines.append(f"media scan: {self.media_summary}")
        if self.modality_report is not None:
            lines.append(self.modality_report.summary().split("\n")[0] + " (on a sample)")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


class AutoPipeline:
    def __init__(self, *, execution: str = "auto", memory_limit=None, workers="auto", work_dir: str = ".mlpilot_work",
                 sample_rows: int = 200_000, media_sample: int = 500, cost_per_core_hour: float | None = None):
        self.execution, self.memory_limit, self.workers = execution, memory_limit, workers
        self.work_dir, self.sample_rows, self.media_sample = work_dir, sample_rows, media_sample
        self.cost = cost_per_core_hour
        self.budget = MemoryBudget(memory_limit=memory_limit, workers=None if workers == "auto" else int(workers))

    def plan(self, dataset, operation: str = "profile"):
        from .planner import plan
        return plan(dataset, operation=operation, memory_limit=self.memory_limit or self.budget.limit_bytes,
                    workers=self.workers, backend=self.execution, cost_per_core_hour=self.cost)

    def analyze(self, dataset) -> BigDataReport:
        notes: list = []
        p = self.plan(dataset, "profile" if dataset.modality == "tabular" else "decode")
        prof = changes = quality = media = None
        mreport: Any = None
        if dataset.tabular_files:
            prof = dataset.profile()
            changes = dataset.schema_evolution()
            sample = dataset.sample(self.sample_rows)
            try:
                from ..quality import check_quality
                quality = check_quality(sample)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"quality check skipped: {exc}")
            rows = int(prof["count"].max() or 0) if prof.height else 0
            id_like = prof.filter((pl.col("approx_distinct") >= 0.95 * rows) & (pl.col("approx_distinct") <= 1.05 * rows)) if rows else prof.head(0)
            if id_like.height:
                notes.append(f"likely unique keys: {', '.join(id_like['column'].to_list()[:5])}")
        media_files = [f for f in dataset.files if f.format in ("image", "audio", "video", "text")]
        if media_files:
            from .dataset import BigDataset
            from .jobs import job_output
            from .pipelines import process_media
            mds = BigDataset(media_files, storage=dataset.storage, uri=dataset.uri)
            out = str(Path(self.work_dir) / "media_scan")
            rep = process_media(mds, out, backend=p.backend, workers=p.workers if self.workers == "auto" else int(self.workers))
            scan = job_output(out).collect()
            media = {"files": scan.height, "errors": int(scan["error"].is_not_null().sum()) if "error" in scan.columns else 0,
                     "seconds": rep.seconds, "bytes": format_size(mds.total_bytes)}
            sample = [f.path for f in media_files[: self.media_sample]]
            try:
                if mds.modality == "image":
                    from ..vision import load as vload
                    mreport = vload(sample).analyze(encoder="handcrafted", content=False)
                elif mds.modality == "audio":
                    from ..audio import load as aload
                    mreport = aload(sample).analyze()
            except Exception as exc:  # noqa: BLE001
                notes.append(f"modality report skipped: {exc}")
        return BigDataReport(dataset, p, prof, changes, quality, media, mreport, notes)


def load(uri, **storage_options):
    """Open any dataset by URI as a ``BigDataset`` (folder, glob, bucket prefix)."""
    from .dataset import open_dataset
    return open_dataset(uri, **storage_options)
