"""MLPilot Compute Intelligence: measure, skip, predict and plan before spending compute.

* :class:`Profiler` / :func:`profile_pipeline`: where a workflow spends time, CPU, memory and I/O, and why
  (cpu-bound, io-bound, memory-heavy, waiting, single-core), with what to do about the bottleneck.
* :class:`ComputeCache`: computation elimination. Function results keyed by code + data content, and
  pipeline prefixes reused with their fitted state, so unchanged work is loaded instead of recomputed.
* :func:`estimate_frame`, :func:`estimate_training`, :func:`learning_curve`: predicted memory, runtime,
  OOM risk, the batch size that fits, cost, and expected model quality, measured on samples and pilots.
* :class:`Goal`, :func:`plan_goal`, :func:`execute`: "what do you want to accomplish?" Candidate plans
  with expected quality, time, cost and memory, a recommendation with its reasons, then the real run
  compared with the prediction.
* :func:`allocate`, :class:`Utility`, :class:`Action`, :class:`ComputeLedger`: value of computation. One
  decision at a time, run whatever is expected to be worth most more than it costs (cheap looks first
  when they're informative), log the prediction next to the outcome, and learn from the log.

Deterministic measurement first: nothing here guesses where it can measure, and every estimate lists its
assumptions.
"""

from __future__ import annotations

from .allocate import Action, AllocationResult, Decision, Utility, allocate, expected_improvement
from .cache import ComputeCache, fingerprint
from .estimate import (FrameEstimate, LearningCurve, TrainingEstimate, estimate_frame, estimate_training, fit_curve,
                       learning_curve, price_per_hour)
from .planner import ExecutionPlan, ExecutionResult, Goal, PlanSet, execute, plan_goal
from .ledger import ComputeLedger, OutcomeModel, Prediction
from .profiler import ProfileReport, Profiler, StageStats, profile_pipeline

__all__ = ["Profiler", "ProfileReport", "StageStats", "profile_pipeline", "ComputeCache", "fingerprint", "estimate_frame",
           "estimate_training", "learning_curve", "fit_curve", "price_per_hour", "FrameEstimate", "TrainingEstimate", "LearningCurve",
           "Goal", "plan_goal", "execute", "PlanSet", "ExecutionPlan", "ExecutionResult", "allocate", "Utility", "Action",
           "AllocationResult", "Decision", "ComputeLedger", "OutcomeModel", "Prediction", "expected_improvement"]
