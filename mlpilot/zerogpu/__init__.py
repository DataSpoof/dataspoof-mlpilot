"""MLPilot ZeroGPU: large-scale data science and machine learning on commodity CPU and memory.

Analyse, clean, featurise and train on datasets larger than RAM without a dedicated GPU. The Adaptive Compute
Engine decides *how* to execute each workload with the least memory, disk and cost:

    from mlpilot import MLPilot

    engine = MLPilot.Engine(execution="adaptive", max_memory="4GB", max_disk="100GB", accelerator="cpu", workers=4)
    plans = engine.plan("transactions.parquet", target="is_fraud")
    print(plans.summary())               # the eight planning questions, candidate plans, the recommendation
    result = engine.fit(data="transactions.parquet", target="is_fraud")
    print(result.summary())              # metrics, runtime, peak RAM, disk read / written, cost, predicted vs actual

Layers

resources      resource_profile (RAM, cores, SSD free + measured speed, GPUs), Budget, MemoryGovernor, IOMeter
sketches       HyperLogLog, KLLQuantiles, BloomFilter, hashing trick (Rust core with a NumPy fallback)
source         one view over files / folders / buckets / frames; Parquet footers; block sampling
profile        profile_data: metadata -> sample -> full (mergeable sketches, multi-process); column roles
reduction      column pruning, predicate pushdown, feature selection, dedupe, incremental aggregation,
               adaptive sample size
featurize      StreamingFeaturizer: fixed-width float32 encoding learned from the profile
algorithms     incremental / external-memory / in-memory learners with memory models; parameter averaging
planner        build_plans: candidate plans (ZeroGPU, Hybrid, Distributed), pilots, runtime / RAM / SSD / cost
substitution   algorithm substitution with trade-offs and explicit approval
engine         Engine: plan, fit (in memory, streaming, out-of-core, distributed), predict, sql, aggregate, dedupe
challenge      the MLPilot 100GB Challenge benchmark harness
cli            ``mlpilot zerogpu resources | profile | plan | fit | predict | dedupe | sql | challenge``

Not every workload belongs on a CPU: see ``WORKLOAD_GPU_GUIDANCE``.
"""

from __future__ import annotations

from .algorithms import (
    ALGORITHMS,
    WORKLOAD_GPU_GUIDANCE,
    AlgorithmSpec,
    algorithms_for,
    get_algorithm,
    merge_learners,
)
from .engine import EXECUTIONS, Engine, EngineResult, ZeroGPUModel
from .featurize import StreamingFeaturizer
from .planner import ExecutionPlan, PlanSet
from .profile import ColumnProfile, DataProfile, profile_data
from .reduction import (
    DedupeReport,
    IncrementalAggregator,
    adaptive_sample_size,
    column_pruning,
    compact,
    dedupe,
    predicate_pushdown,
    select_features,
    small_files,
)
from .resources import (
    Budget,
    DiskBudgetExceeded,
    IOMeter,
    MemoryBudgetExceeded,
    MemoryGovernor,
    ResourceProfile,
    resource_profile,
)
from .sketches import (
    BloomFilter,
    HyperLogLog,
    KLLQuantiles,
    backend,
    hash_buckets,
    hash_rows,
    hash_series,
)
from .source import Source, as_source
from .substitution import Substitution, SubstitutionRequired


class MLPilot:
    """Entry-point namespace: ``from mlpilot import MLPilot; engine = MLPilot.Engine(max_memory="4GB")``."""

    Engine = Engine
    profile = staticmethod(profile_data)
    resources = staticmethod(resource_profile)


__all__ = [
    "ALGORITHMS",
    "EXECUTIONS",
    "WORKLOAD_GPU_GUIDANCE",
    "AlgorithmSpec",
    "BloomFilter",
    "Budget",
    "ColumnProfile",
    "DataProfile",
    "DedupeReport",
    "DiskBudgetExceeded",
    "Engine",
    "EngineResult",
    "ExecutionPlan",
    "HyperLogLog",
    "IOMeter",
    "IncrementalAggregator",
    "KLLQuantiles",
    "MLPilot",
    "MemoryBudgetExceeded",
    "MemoryGovernor",
    "PlanSet",
    "ResourceProfile",
    "Source",
    "StreamingFeaturizer",
    "Substitution",
    "SubstitutionRequired",
    "ZeroGPUModel",
    "adaptive_sample_size",
    "algorithms_for",
    "as_source",
    "backend",
    "column_pruning",
    "compact",
    "dedupe",
    "get_algorithm",
    "hash_buckets",
    "hash_rows",
    "hash_series",
    "merge_learners",
    "predicate_pushdown",
    "profile_data",
    "resource_profile",
    "select_features",
    "small_files",
]
