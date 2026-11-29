"""Modality engines: one contract for tabular, text, image, audio, video and multimodal data.

>>> from mlpilot import engines
>>> print(engines.engines_report())                 # what is installed here, how to add the rest
>>> res = engines.VisionPipeline().fit("images/")   # one sub-folder per class
>>> print(res.summary()); res.save("models/vision")
>>> engines.auto_pipeline("clips/", "label").fit("clips/")    # picks the video engine

Every engine implements :class:`ModalityEngine` (``ingest`` → ``validate`` → ``preprocess`` →
``extract_features`` → model → ``evaluate``) and every pipeline returns the same
:class:`EngineResult`: dataset metadata, configuration, model, metrics, quality report,
reproducibility manifest, execution log and lineage. Other distributions can add engines through
the ``mlpilot.engines`` entry-point group (see :mod:`mlpilot.engines.registry`).
"""

from .base import EnginePipeline, EngineResult, ModalityEngine
from .builtin import (AudioEngine, AudioPipeline, ImageEngine, TabularEngine, TabularPipeline, TextEngine, TextPipeline,
                      VideoEngine, VideoPipeline, VisionPipeline)
from .multimodal import MultimodalEngine, MultimodalPipeline, detect_column_modalities, modality_importance
from .registry import (auto_pipeline, detect_modality, engine_class, engines_report, get_engine, list_engines,
                       register_engine)

__all__ = ["ModalityEngine", "EnginePipeline", "EngineResult", "TabularEngine", "TextEngine", "ImageEngine",
           "AudioEngine", "VideoEngine", "MultimodalEngine", "TabularPipeline", "TextPipeline", "VisionPipeline",
           "AudioPipeline", "VideoPipeline", "MultimodalPipeline", "detect_column_modalities", "modality_importance",
           "list_engines", "engines_report", "get_engine", "engine_class", "register_engine", "detect_modality",
           "auto_pipeline"]
