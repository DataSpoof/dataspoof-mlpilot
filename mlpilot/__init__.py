from . import _compat
_compat.install()            # `automatedcleaning.*` (the old name) still resolves, e.g. in old pickles

from .cleaning import *
from .steps import *
from . import cleaning as _cleaning, steps as _steps
from .core import (MLPilotWarning, AutomatedCleaningWarning, FunctionStep, NotFittedError, Pipeline, PipelineStepError, PipelineWarning,
                   RunReport, SchemaMismatchError, Step, available_steps, register_function,
                   register_function_namespace, register_step)
from .cleaners import *
from . import quality
from .quality import (ColumnProfile, Contract, ContractError, ContractResult, ContractViolation,
                      Issue, Profile, QualityGate, QualityGateError, QualityReport, QualityWarning,
                      SchemaDiff, ValidateContract, check_quality, compare_schemas, infer_schema,
                      profile)
from . import features
from .features import (DateTimeFeatures, DropLeakage, GroupAggregations, Interactions, LagFeatures,
                       LeakageError, LeakageReport, SelectFeatures, TargetEncode, TextEmbeddings,
                       default_feature_pipeline, detect_leakage)
from . import automl as automl_module
from .automl import AutoCluster, AutoML, TaskInfo, automl, available_models, detect_task
from . import evaluation
from .evaluation import (ErrorReport, EvaluationReport, Explanation, FairnessReport, ModelCard,
                         error_analysis, evaluate_model, explain, fairness_report, model_card,
                         partial_dependence)
from .automl import load_model
from . import registry, deploy, monitoring, insights
from .registry import ModelRegistry, PromotionError, Run, Tracker
from .deploy import batch_score, build_docker, export_model, make_app, score, serve
from .monitoring import Monitor, RetrainPolicy, drift_report, retrain, webhook_alert
from .insights import InsightsReport, find_insights, insights_report
from . import ingestion, scale, security, forecast, anomaly, causal, integrations
from . import media, stats, versioning, feature_store, splitting
from .splitting import SplitResult, check_split, cv_folds, split_data
from . import robustness, poisoning, environments, lineage, secretstore, cicd
from .robustness import RobustnessReport, robustness_report
from .poisoning import PoisoningReport, poisoning_report
from .environments import Environments, ReleaseError
from .lineage import Lineage, LineageGraph
from .secretstore import get_secret
from .versioning import DataRepository, DatasetVersion
from .feature_store import Entity, FeatureStore, FeatureView
from .forecast import Forecaster, reconcile_bottom_up
from .anomaly import AutoAnomaly
from .causal import UpliftModel, estimate_effect, qini
from .scale import to_sql, transform_file
from . import compression
from . import orchestration, supply_chain
from .orchestration import Goal, goal_from_text
from .supply_chain import generate_sbom, scan_model
from . import domains, engines, packages
from .engines import (AudioPipeline, EnginePipeline, EngineResult, ModalityEngine, MultimodalPipeline, TabularPipeline,
                      TextPipeline, VideoPipeline, VisionPipeline, auto_pipeline, detect_modality, list_engines)
from .compression import DtypeReport, OptimizeDtypes, dequantize_vectors, optimize_dtypes, quantize_vectors
from .deploy.quantize import QuantizationReport, quantize_model, quantize_onnx
from .ingestion import (BigQuerySource, IncrementalLoader, IngestResult, RESTSource, SnowflakeSource, SQLSource,
                        infer_types, ingest, read, read_file)

# Every function in steps.py works as a pipeline step by name, e.g. {"step": "normalize_unicode"}.
register_function_namespace(_steps)
# Legacy cleaning.py functions too, except those that prompt for input, write files,
# or don't return a cleaned DataFrame.
register_function_namespace(_cleaning, exclude={
    "clean_data", "load_data", "save_cleaned_data", "save_dashboard", "generate_dashboard",
    "fix_spelling_errors_in_columns", "fix_spelling_errors_in_categorical",
    "correct_categorical_values", "manual_correction", "check_and_handle_imbalance",
    "check_data_types", "check_outliers", "check_skewness", "check_problem_type",
    "print_header", "print_section_header", "preprocess_text", "fix_incorrect_data_types",
})


def __getattr__(name):
    # mlpilot.text, mlpilot.vision and mlpilot.audio load on first use, so `import mlpilot` stays fast
    if name in ("text", "vision", "audio", "bigdata", "zerogpu"):
        import importlib
        return importlib.import_module(f".{name}", __name__)
    if name in ("MLPilot", "Engine"):          # the Adaptive Compute Engine: MLPilot.Engine(...) / mlpilot.Engine(...)
        from . import zerogpu
        return getattr(zerogpu, name)
    raise AttributeError(f"module 'mlpilot' has no attribute {name!r}")
